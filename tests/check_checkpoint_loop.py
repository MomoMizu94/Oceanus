""" Check loop checkpoints with temporary storage and mocked models and tools """

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core import loop
from agent_core.compaction import group_tool_exchanges
from agent_core.memory.recovery import CheckpointError, INTERRUPTED_TOOL_RESULT, save_recovery_checkpoint
from agent_core.memory.session import load_session_state
from agent_core.model_client import ModelOutputTruncatedError
from agent_core.output_recovery import RECOVERY_GUIDANCE
from tests.check_model_truncation import response, tool


class CheckpointLoopTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "session.json"
        self.history = []
        self.active = []
        self.replies = [response().choices[0].message]
        self.model_snapshots = []
        self.model = self.enterContext(patch.object(loop, "call_model", side_effect=self.complete))
        self.compact = self.enterContext(patch.object(loop, "compact_before_request", return_value=None))
        self.handler = Mock(return_value="Completed")
        self.lookup = self.enterContext(patch.object(loop, "get_tool_function", return_value=self.handler))

    def complete(self, *args, **kwargs):
        if self.path.exists():
            self.model_snapshots.append(load_session_state(self.path))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def run_task(self, **options):
        arguments = {
            "conversation_history": self.history,
            "active_messages": self.active,
            "allowed_tools": {"write_file"},
            "checkpoint_path": self.path,
        }
        arguments.update(options)
        return loop.run_agent("Fix the file", **arguments)

    def set_tool_batch(self):
        calls = [tool(call_id="a"), tool(call_id="b")]
        self.replies = [response("tool_calls", None, calls).choices[0].message, response().choices[0].message]

    def fail_save_number(self, number):
        saves = 0

        def save(*args, **kwargs):
            nonlocal saves
            saves += 1
            if saves == number:
                raise CheckpointError("Disk unavailable")
            return save_recovery_checkpoint(*args, **kwargs)

        return self.enterContext(patch.object(loop, "save_recovery_checkpoint", side_effect=save))

    def test_prompt_precedes_model_and_final_answer_is_saved(self):
        attachment = {"id": "image-1.png"}
        self.assertEqual(self.run_task(system_prompt="Current instructions", attachments=[attachment]), "Done.")
        first_history, first_active, workspace = self.model_snapshots[0]
        self.assertEqual(first_history, first_active)
        self.assertEqual(first_history[0]["content"], "Current instructions")
        self.assertEqual(first_history[-1]["attachments"], [attachment])
        self.assertEqual(workspace, Path.cwd().resolve())
        full, active, _ = load_session_state(self.path)
        self.assertEqual(full, self.history)
        self.assertEqual(active, self.active)
        self.assertEqual(full[-1]["content"], "Done.")

    def test_each_tool_sees_checkpoint_of_prior_progress(self):
        self.set_tool_batch()
        snapshots = []

        def execute(**kwargs):
            snapshots.append(load_session_state(self.path)[0])
            self.assertNotIn(INTERRUPTED_TOOL_RESULT, str(self.history))
            return "Completed"

        self.handler.side_effect = execute
        self.assertEqual(self.run_task(), "Done.")
        self.assertEqual(snapshots[0][-2]["content"], INTERRUPTED_TOOL_RESULT)
        self.assertEqual(snapshots[0][-1]["content"], INTERRUPTED_TOOL_RESULT)
        self.assertIn("Completed", snapshots[1][-2]["content"])
        self.assertEqual(snapshots[1][-1]["content"], INTERRUPTED_TOOL_RESULT)
        self.assertNotIn(INTERRUPTED_TOOL_RESULT, str(self.model_snapshots[1]))

    def test_failure_saving_prompt_prevents_model_request(self):
        self.fail_save_number(1)
        self.assertIn("Disk unavailable", self.run_task())
        self.model.assert_not_called()
        self.lookup.assert_not_called()

    def test_initial_cancellation_still_preserves_submitted_prompt(self):
        cancelled = Event()
        cancelled.set()
        self.assertEqual(self.run_task(should_cancel=cancelled.is_set), "Task cancelled.")
        self.model.assert_not_called()
        self.assertEqual(load_session_state(self.path)[0], self.history)
        self.assertEqual(self.history[-1]["content"], "Fix the file")

    def test_unexpected_model_failure_leaves_a_recoverable_checkpoint(self):
        self.replies = [RuntimeError("Provider disconnected")]
        with self.assertRaisesRegex(RuntimeError, "Provider disconnected"):
            self.run_task()
        self.assertEqual(load_session_state(self.path)[0], self.history)
        self.lookup.assert_not_called()

    def test_failure_saving_tool_request_skips_entire_batch(self):
        self.set_tool_batch()
        writer = self.fail_save_number(2)
        self.assertIn("Disk unavailable", self.run_task())
        self.lookup.assert_not_called()
        self.model.assert_called_once()
        self.assertEqual(writer.call_count, 2)
        group_tool_exchanges(self.history)
        self.assertEqual(self.active, self.history)
        for result in self.history[-2:]:
            self.assertIn("skipped", result["content"])
        self.assertEqual(load_session_state(self.path)[0], self.history[:1])

    def test_failure_saving_first_result_skips_remaining_tool(self):
        self.set_tool_batch()
        writer = self.fail_save_number(3)
        self.assertIn("Disk unavailable", self.run_task())
        self.handler.assert_called_once()
        self.model.assert_called_once()
        self.assertEqual(writer.call_count, 3)
        self.assertIn("Completed", self.history[-2]["content"])
        self.assertIn("skipped", self.history[-1]["content"])
        group_tool_exchanges(self.history)
        self.assertEqual(self.active, self.history)
        saved = load_session_state(self.path)[0]
        self.assertEqual(saved[-2]["content"], INTERRUPTED_TOOL_RESULT)
        self.assertEqual(saved[-1]["content"], INTERRUPTED_TOOL_RESULT)

    def test_failure_saving_final_answer_is_reported_but_keeps_live_answer(self):
        self.fail_save_number(2)
        self.assertIn("Disk unavailable", self.run_task())
        self.assertEqual(self.history[-1]["content"], "Done.")
        self.assertEqual(len(load_session_state(self.path)[0]), 1)

    def test_cancellation_saves_skipped_results_without_running_remaining_tools(self):
        self.set_tool_batch()
        cancelled = Event()

        def execute(**kwargs):
            cancelled.set()
            return "Completed"

        self.handler.side_effect = execute
        self.assertEqual(self.run_task(should_cancel=cancelled.is_set), "Task cancelled.")
        self.handler.assert_called_once()
        saved = load_session_state(self.path)[0]
        self.assertEqual(saved, self.history)
        self.assertIn("Completed", saved[-2]["content"])
        self.assertIn("cancelled", saved[-1]["content"])
        group_tool_exchanges(saved)

    def test_compaction_checkpoint_excludes_temporary_retry_guidance(self):
        self.replies = [ModelOutputTruncatedError("Output limit"), response().choices[0].message]

        def compact(messages, *args, **kwargs):
            if self.model.call_count == 0:
                return False
            messages.insert(1, {"role": "assistant", "content": "Compacted summary"})
            return True

        self.compact.side_effect = compact
        self.assertEqual(self.run_task(system_prompt="Keep API"), "Done.")
        full, active, _ = self.model_snapshots[1]
        self.assertNotIn(RECOVERY_GUIDANCE, str(full) + str(active))
        self.assertEqual(active[0]["content"], "Keep API")
        self.assertEqual(active[1]["content"], "Compacted summary")
        self.assertNotIn("Compacted summary", str(full))

    def test_compaction_save_failure_prevents_next_model_request(self):
        def compact(messages, *args, **kwargs):
            messages.insert(0, {"role": "assistant", "content": "Compacted summary"})
            return True

        self.compact.side_effect = compact
        self.fail_save_number(2)
        self.assertIn("Disk unavailable", self.run_task())
        self.model.assert_not_called()

    def test_no_checkpoint_path_keeps_existing_callers_free_of_writes(self):
        with patch.object(loop, "save_recovery_checkpoint") as writer:
            self.assertEqual(self.run_task(checkpoint_path=None), "Done.")
        writer.assert_not_called()
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
