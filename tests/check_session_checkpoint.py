""" Check recovery checkpoint storage without model or tool execution """

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core.memory.recovery import (
    CheckpointError, INTERRUPTED_TOOL_RESULT, save_recovery_checkpoint,
)
from agent_core.memory.session import load_session_state
from tests.check_compaction_groups import tool_request, tool_result


class SessionCheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "sessions" / "session.json"
        self.history = [
            {"role": "user", "content": "Inspect café.py", "attachments": [{"id": "image-1.png"}]},
            tool_request("a", "b"),
            tool_result("a", "Confirmed result"),
        ]
        self.active = [
            {"role": "assistant", "content": "Summary of earlier work"},
            tool_request("a", "b"),
            tool_result("a", "Confirmed result"),
        ]

    def save(self):
        save_recovery_checkpoint(
            self.path, self.history, active_messages=self.active, workspace=self.root,
        )

    def test_creates_directory_and_saves_independent_recoverable_views(self):
        original_history = deepcopy(self.history)
        original_active = deepcopy(self.active)
        self.save()
        history, active, workspace = load_session_state(self.path)
        missing_result = tool_result("b", INTERRUPTED_TOOL_RESULT)
        self.assertEqual(history, original_history + [missing_result])
        self.assertEqual(active, original_active + [missing_result])
        self.assertEqual(workspace, self.root)
        self.assertEqual(self.history, original_history)
        self.assertEqual(self.active, original_active)

    def test_later_checkpoint_replaces_unknown_result_with_recorded_result(self):
        self.save()
        result = tool_result("b", "Edit completed")
        self.history.append(deepcopy(result))
        self.active.append(deepcopy(result))
        self.save()
        history, active, _ = load_session_state(self.path)
        self.assertEqual(history, self.history)
        self.assertEqual(active, self.active)
        self.assertNotIn(INTERRUPTED_TOOL_RESULT, self.path.read_text())

    def test_failed_replace_preserves_last_checkpoint_and_cleans_temporary_file(self):
        self.save()
        previous = self.path.read_bytes()
        self.history.append(tool_result("b", "New result"))
        self.active.append(tool_result("b", "New result"))
        error = OSError("Disk unavailable")
        with patch("agent_core.memory.session.Path.replace", side_effect=error):
            with self.assertRaises(CheckpointError) as caught:
                self.save()
        self.assertIs(caught.exception.__cause__, error)
        self.assertIn("Disk unavailable", str(caught.exception))
        self.assertEqual(self.path.read_bytes(), previous)
        self.assertEqual(list(self.path.parent.glob(".session-*")), [])

    def test_invalid_context_or_unserializable_content_preserves_previous_file(self):
        self.save()
        previous = self.path.read_bytes()
        invalid = [[], [tool_result("orphan")], [{"role": "user", "content": object()}]]
        for active in invalid:
            with self.subTest(active=active):
                with self.assertRaises(CheckpointError):
                    save_recovery_checkpoint(
                        self.path, self.history, active_messages=active, workspace=self.root,
                    )
                self.assertEqual(self.path.read_bytes(), previous)
                self.assertEqual(list(self.path.parent.glob(".session-*")), [])

    def test_directory_creation_failure_is_reported(self):
        self.path.parent.write_text("This is a file, not a directory")
        with self.assertRaises(CheckpointError) as caught:
            self.save()
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(self.path.parent.read_text(), "This is a file, not a directory")

    def test_unexpected_programming_errors_are_not_relabelled(self):
        with patch("agent_core.memory.recovery.prepare_recovery_messages", side_effect=RuntimeError("Bug")):
            with self.assertRaisesRegex(RuntimeError, "Bug") as caught:
                self.save()
        self.assertNotIsInstance(caught.exception, CheckpointError)


if __name__ == "__main__":
    unittest.main()
