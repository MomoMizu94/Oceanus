""" Check full history and active context persistence without model calls """

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core.memory.session import (
    load_session, load_session_state, load_session_with_workspace, save_session,
)


class SessionContextTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "session.json"
        self.history = [
            {"role": "system", "content": "Keep the API stable"},
            {"role": "user", "content": "Inspect this image", "attachments": [
                {"id": "image-1.png", "media_type": "image/png", "width": 200},
            ]},
            {"role": "assistant", "content": "Old detailed findings", "reasoning_content": "Old reasoning"},
            {"role": "user", "content": "Continue"},
        ]
        self.active = [copy.deepcopy(self.history[0]),
                       {"role": "assistant", "content": "Summary of earlier findings"},
                       copy.deepcopy(self.history[1]), copy.deepcopy(self.history[-1])]

    def test_version_two_round_trip_with_and_without_workspace(self):
        original = copy.deepcopy(self.history)
        active_original = copy.deepcopy(self.active)
        cwd = Path.cwd()
        for workspace in (None, self.root):
            with self.subTest(workspace=workspace):
                save_session(self.path, self.history, workspace=workspace, active_messages=self.active)
                document = json.loads(self.path.read_text())
                self.assertEqual(document["version"], 2)
                self.assertEqual(document["messages"], self.history)
                self.assertEqual(document["active_messages"], self.active)
                self.assertEqual(load_session_state(self.path), (self.history, self.active, workspace))
                self.assertEqual(Path.cwd(), cwd)
        self.assertEqual(self.history, original)
        self.assertEqual(self.active, active_original)

    def test_existing_loaders_still_return_full_history(self):
        save_session(self.path, self.history, workspace=self.root, active_messages=self.active)
        self.assertEqual(load_session(self.path), self.history)
        self.assertEqual(load_session_with_workspace(self.path), (self.history, self.root))

    def test_old_save_formats_are_unchanged_without_active_context(self):
        save_session(self.path, self.history)
        self.assertEqual(json.loads(self.path.read_text()), self.history)
        save_session(self.path, self.history, workspace=self.root)
        self.assertEqual(json.loads(self.path.read_text()), {
            "version": 1, "workspace": str(self.root), "messages": self.history,
        })

    def test_legacy_formats_get_independent_active_copies(self):
        for workspace in (None, self.root):
            with self.subTest(workspace=workspace):
                save_session(self.path, self.history, workspace=workspace)
                history, active, restored_workspace = load_session_state(self.path)
                self.assertEqual(active, history)
                self.assertIsNot(active, history)
                active[1]["attachments"][0]["width"] = 999
                self.assertEqual(history, self.history)
                self.assertEqual(restored_workspace, workspace)

    def test_new_format_loads_independent_nested_lists(self):
        save_session(self.path, self.history, active_messages=self.history)
        history, active, workspace = load_session_state(self.path)
        self.assertIsNone(workspace)
        active[1]["attachments"][0]["width"] = 999
        self.assertEqual(history, self.history)
        self.assertEqual(load_session(self.path), self.history)

    def test_tool_pairs_and_unicode_are_preserved_in_both_views(self):
        pair = [
            {"role": "assistant", "tool_calls": [{"id": "a", "type": "function",
                "function": {"name": "read_file", "arguments": '{"path":"café.py"}'}}]},
            {"role": "tool", "tool_call_id": "a", "content": 'α\n\t"quoted" 🐙'},
        ]
        self.history.extend(pair)
        self.active.extend(copy.deepcopy(pair))
        save_session(self.path, self.history, active_messages=self.active)
        history, active, _ = load_session_state(self.path)
        self.assertEqual(history, self.history)
        self.assertEqual(active, self.active)

    def test_failed_replacement_preserves_both_previous_views_and_cleans_temp_file(self):
        save_session(self.path, self.history, active_messages=self.active)
        before = self.path.read_bytes()
        with patch("agent_core.memory.session.Path.replace", side_effect=OSError("Disk failure")):
            with self.assertRaises(OSError):
                save_session(self.path, [{"role": "user", "content": "New"}], active_messages=self.active)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.root.glob(".session-*")), [])

    def test_invalid_active_context_cannot_overwrite_an_existing_file(self):
        save_session(self.path, self.history, active_messages=self.active)
        before = self.path.read_bytes()
        for active in ({}, "text", [None], []):
            with self.subTest(active=active):
                with self.assertRaises(ValueError):
                    save_session(self.path, self.history, active_messages=active)
                self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.root.glob(".session-*")), [])

    def test_create_only_save_preserves_the_first_complete_checkpoint(self):
        save_session(self.path, self.history, active_messages=self.active, overwrite=False)
        before = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            save_session(self.path, [{"role": "user", "content": "Late save"}], overwrite=False)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.root.glob(".session-*")), [])

    def test_invalid_history_cannot_overwrite_an_existing_file(self):
        save_session(self.path, self.history)
        before = self.path.read_bytes()
        for history in (None, {}, "text", [None]):
            with self.subTest(history=history):
                with self.assertRaises(ValueError):
                    save_session(self.path, history, active_messages=self.active)
                self.assertEqual(self.path.read_bytes(), before)

    def test_missing_or_malformed_version_two_context_is_not_silently_ignored(self):
        document = {"version": 2, "workspace": None, "messages": self.history}
        self.path.write_text(json.dumps(document))
        with self.assertRaises(ValueError):
            load_session_state(self.path)
        for active in (None, {}, "text", [None], []):
            with self.subTest(active=active):
                document["active_messages"] = active
                self.path.write_text(json.dumps(document))
                for loader in (load_session_state, load_session_with_workspace, load_session):
                    with self.assertRaises(ValueError):
                        loader(self.path)

    def test_empty_history_and_active_context_must_agree(self):
        save_session(self.path, [], active_messages=[])
        self.assertEqual(load_session_state(self.path), ([], [], None))
        with self.assertRaises(ValueError):
            save_session(self.path, [], active_messages=self.active)
        self.path.write_text(json.dumps({"version": 2, "workspace": None,
                                         "messages": [], "active_messages": self.active}))
        with self.assertRaises(ValueError):
            load_session_state(self.path)

    def test_invalid_workspace_and_version_are_rejected(self):
        for version in (True, 1.0, 3, "2", None):
            with self.subTest(version=version):
                self.path.write_text(json.dumps({"version": version, "workspace": str(self.root),
                    "messages": self.history, "active_messages": self.active}))
                with self.assertRaises(ValueError):
                    load_session_state(self.path)
        for folder in ("relative", 123, "/bad\x00folder"):
            with self.subTest(folder=folder):
                self.path.write_text(json.dumps({"version": 2, "workspace": folder,
                    "messages": self.history, "active_messages": self.active}))
                with self.assertRaises(ValueError):
                    load_session_state(self.path)


if __name__ == "__main__":
    unittest.main()
