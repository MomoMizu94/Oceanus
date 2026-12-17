""" Exercise compaction at real loop boundaries without model requests """

from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core import compaction_runtime, model_client
from agent_core.cli import main
from agent_core.loop import run_agent
from agent_core.memory.session import load_session_state, save_session
from agent_core.turn_budget import RUNTIME_NOTE_PREFIX
from tests.check_model_truncation import response, tool, with_ollama_status


MODEL = model_client.QWEN_Q4_MODEL


def history_fixture():
    return [
        {"role": "system", "content": "Preserve the public API"},
        {"role": "user", "content": "Find the old bug"},
        {"role": "assistant", "content": "Old detailed findings " * 2000},
        {"role": "user", "content": "What did you find?"},
        {"role": "assistant", "content": "The parser needs a fix"},
        {"role": "user", "content": "Keep tests"},
        {"role": "assistant", "content": "Tests will be preserved"},
    ]


class CompactionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.history = history_fixture()
        self.original = deepcopy(self.history)
        self.active = deepcopy(self.history)
        self.progress = []
        self.seen = []
        self.summary_patch = patch(
            "agent_core.compaction_runtime.generate_compaction_summary",
            return_value="A parser bug was found. No edits made. Preserve tests.",
        )
        self.summary = self.summary_patch.start()
        self.addCleanup(self.summary_patch.stop)
        self.provider_patch = patch("agent_core.loop.call_model", side_effect=self.model)
        self.provider = self.provider_patch.start()
        self.addCleanup(self.provider_patch.stop)
        # Keep HOME, so model profiles come from the test's own home folder, not the real one
        environment = patch.dict(os.environ, {"HOME": os.environ["HOME"]}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def model(self, messages, **kwargs):
        self.seen.append(deepcopy(messages))
        return response().choices[0].message

    def run_task(self, **options):
        settings = {
            "model": MODEL, "conversation_history": self.history,
            "active_messages": self.active, "allowed_tools": set(),
            "on_progress": self.progress.append,
        }
        settings.update(options)
        return run_agent("Fix the parser", **settings)

    def test_below_threshold_does_not_summarize(self):
        self.assertEqual(self.run_task(), "Done.")
        self.summary.assert_not_called()
        self.assertEqual(self.active, self.history)
        self.assertIsNot(self.active[-1], self.history[-1])

    def test_compaction_preserves_full_history_and_refreshes_both_instruction_views(self):
        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=80000):
            answer = self.run_task(system_prompt="Current instructions", reasoning="low")
        self.assertEqual(answer, "Done.")
        self.assertEqual(self.history[1:-2], self.original[1:])
        self.assertLess(len(self.active), len(self.history))
        self.assertEqual(self.active[0]["content"], "Current instructions")
        self.assertEqual(self.history[0]["content"], "Current instructions")
        self.assertEqual(self.summary.call_args.kwargs["current_task"], "Fix the parser")
        self.assertEqual(self.summary.call_args.kwargs["reasoning"], "low")
        self.assertEqual(self.seen[0], self.active[:-1])
        self.assertTrue(any(text.startswith("Conversation compacted:") for text in self.progress))
        self.assertEqual(self.active[-2:], self.history[-2:])

    def test_summary_follows_the_users_words_not_the_unfinished_task_note(self):
        # A message that stopped a task halfway gets a reminder after it, sent as a user message.
        # The summary must still be told what the user asked.
        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=80000):
            self.run_task(continues_unfinished_task=True)
        self.assertEqual(self.summary.call_args.kwargs["current_task"], "Fix the parser")
        self.assertTrue(self.seen[0][-1]["content"].startswith(RUNTIME_NOTE_PREFIX))
        # The kept conversation doesn't keep the reminder
        for message in self.active:
            self.assertNotIn(RUNTIME_NOTE_PREFIX, str(message.get("content")))

    def test_complete_tool_batch_is_present_before_compaction(self):
        first_reply = response("tool_calls", None, [tool("read_file", '{"path":"a"}', "a"),
                                                    tool("read_file", '{"path":"b"}', "b")])
        self.provider.side_effect = [first_reply.choices[0].message, response().choices[0].message]
        handler = Mock(return_value="File text")
        with patch("agent_core.compaction_runtime.estimate_request_tokens", side_effect=[100, 80000]), patch(
            "agent_core.loop.get_tool_function", return_value=handler,
        ):
            answer = self.run_task(allowed_tools={"read_file"})
        self.assertEqual(answer, "Done.")
        self.assertEqual(handler.call_count, 2)
        for view in (self.active, self.history):
            results = [message for message in view if message["role"] == "tool"]
            self.assertEqual([message["tool_call_id"] for message in results], ["a", "b"])
        self.assertEqual(self.provider.call_count, 2)

    def test_second_overflow_stops_without_repeated_summary_or_tool_execution(self):
        first_reply = response("tool_calls", None, [tool("read_file", '{"path":"a"}')])
        self.provider.return_value = first_reply.choices[0].message
        self.provider.side_effect = None
        handler = Mock(return_value="Large result")
        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=80000), patch(
            "agent_core.loop.get_tool_function", return_value=handler,
        ):
            answer = self.run_task(allowed_tools={"read_file"})
        self.assertIn("less than 5 turns after this task's last summary", answer)
        self.summary.assert_called_once()
        self.provider.assert_called_once()
        handler.assert_called_once()
        self.assertEqual(self.active[-1], self.history[-1])
        self.assertEqual(self.active[-1]["role"], "tool")

    def test_summary_failure_stops_and_preserves_both_views(self):
        for error in (TimeoutError("Timed out"), ValueError("Invalid summary"), RuntimeError("Provider failed")):
            with self.subTest(error=error):
                self.history[:] = deepcopy(self.original)
                self.active[:] = deepcopy(self.original)
                self.summary.side_effect = error
                with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=80000):
                    answer = self.run_task()
                self.assertIn("automatic compaction", answer)
                self.assertEqual(self.history, self.active)
                self.assertEqual(self.history[:-1], self.original)
        self.provider.assert_not_called()

    def test_cancellation_during_summary_does_not_commit_or_continue(self):
        cancelled = Event()

        def summary(*args, **kwargs):
            cancelled.set()
            return "Completed summary"

        self.summary.side_effect = summary
        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=80000):
            answer = self.run_task(should_cancel=cancelled.is_set)
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(self.history, self.active)
        self.assertEqual(self.history[:-1], self.original)
        self.provider.assert_not_called()

    def test_candidate_validation_failure_does_not_commit(self):
        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=80000), patch(
            "agent_core.compaction_runtime.build_compacted_context", side_effect=ValueError("Still too large"),
        ):
            answer = self.run_task()
        self.assertIn("Still too large", answer)
        self.assertEqual(self.active, self.history)
        self.provider.assert_not_called()

    def test_character_budget_also_triggers_compaction(self):
        with patch.dict(os.environ, {"OCEANUS_MAX_REQUEST_CHARS": "10000"}):
            self.assertEqual(self.run_task(), "Done.")
        self.summary.assert_called_once()
        self.assertLess(len(self.active), len(self.history))

    def test_oversized_current_task_stops_without_a_summary_request(self):
        self.history.clear()
        self.active.clear()
        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=80000):
            answer = self.run_task()
        self.assertIn("nothing to summarize", answer)
        self.summary.assert_not_called()
        self.provider.assert_not_called()

    def test_unknown_context_does_not_guess_a_budget(self):
        with patch("agent_core.compaction_runtime.estimate_request_tokens") as estimate:
            self.assertEqual(self.run_task(model="openai/gpt-4.1"), "Done.")
        estimate.assert_not_called()
        self.summary.assert_not_called()

    def test_unknown_image_policy_keeps_existing_request_path(self):
        self.active[1]["attachments"] = [{"id": "image-a.png"}]
        with patch.dict(os.environ, {"OCEANUS_OLLAMA_NUM_CTX": "98304"}), patch(
            "agent_core.compaction_runtime.estimate_request_tokens",
        ) as estimate:
            self.assertEqual(self.run_task(model="ollama_chat/other-vision-model"), "Done.")
        estimate.assert_not_called()
        self.summary.assert_not_called()

    def test_qwen_image_reserve_is_forwarded_and_old_image_is_summarized(self):
        attachment = {"id": "image-a.png", "width": 1, "height": 1}
        self.active[1]["attachments"] = [attachment]
        self.history[1]["attachments"] = [deepcopy(attachment)]
        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=80000) as estimate:
            self.assertEqual(self.run_task(), "Done.")
        # Qwen's measured image reserve comes from its tested profile
        self.assertEqual(estimate.call_args.kwargs["image_tokens_per_image"], 16_896)
        # The old image message goes to the summary, and the full transcript keeps the image
        self.assertFalse(any(message.get("attachments") for message in self.active))
        summarized = self.summary.call_args.args[0]
        self.assertTrue(any(message.get("attachments") == [attachment] for message in summarized))
        self.assertEqual(self.history[1]["attachments"], [attachment])

    def test_shared_active_list_is_rejected_before_history_changes(self):
        with self.assertRaises(ValueError):
            self.run_task(active_messages=self.history)
        self.assertEqual(self.history, self.original)

    def test_save_resume_retains_compacted_context_and_full_transcript(self):
        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=80000):
            self.run_task()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            save_session(path, self.history, active_messages=self.active, workspace=Path.cwd())
            history, active, _ = load_session_state(path)
            expected = deepcopy(active)
            self.run_task(conversation_history=history, active_messages=active)
        self.assertEqual(self.seen[-1][:-1], expected)
        self.assertEqual(history[:len(self.history)], self.history)

    def test_cli_resumes_and_saves_both_views(self):
        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=80000):
            self.run_task()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            save_session(path, self.history, active_messages=self.active, workspace=Path.cwd())
            expected = deepcopy(self.active)
            argv = ["oceanus", "Continue", "--resume", str(path), "--save", str(path), "--model", MODEL, "--no-tools"]
            with patch("sys.argv", argv), patch("agent_core.cli.build_system_prompt", return_value="Current instructions"), redirect_stdout(StringIO()):
                main()
            full, active, _ = load_session_state(path)
        self.assertEqual(self.seen[-1][1:-1], expected[1:])
        self.assertGreater(len(full), len(active))
        self.assertEqual(full[-2:], active[-2:])

    def test_real_summary_pipeline_then_normal_completion(self):
        self.summary_patch.stop()
        self.provider_patch.stop()
        replies = [response(content="Parser defect found. Keep tests."), response()]

        def complete(**options):
            return with_ollama_status(replies.pop(0))

        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=80000), patch(
            "agent_core.model_client.completion", side_effect=complete,
        ) as completion:
            self.assertEqual(self.run_task(reasoning="low"), "Done.")
        self.assertEqual(completion.call_count, 2)
        summary_call, task_call = completion.call_args_list
        self.assertFalse(summary_call.kwargs.get("tools"))
        self.assertEqual(summary_call.kwargs["max_completion_tokens"], 8192)
        self.assertEqual(summary_call.kwargs["timeout"], 180)
        self.assertEqual(summary_call.kwargs["max_retries"], 0)
        self.assertEqual(task_call.kwargs["max_completion_tokens"], 24576)
        self.assertLess(len(self.active), len(self.history))


if __name__ == "__main__":
    unittest.main()
