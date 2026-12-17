"""Paged reads through the registered tool and real loop; model calls are mocked."""
from contextlib import chdir
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.loop import run_agent
from agent_core.memory.session import load_session, save_session
from agent_core.tools.files import read_file_page, MAX_READ_CHARS
from agent_core.tools.registry import TOOL_REGISTRY, get_tool_schemas
from tests.check_file_tool_status import tool_request
from tests.check_tool_allowlist import final_reply


class FilePageIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.target = self.root / "note.txt"
        self.target.write_text("abcdefgh", encoding="utf-8")
        self.external = self.base / "outside.txt"
        self.external.write_text("abcdefgh", encoding="utf-8")

    def run_read(self, arguments, history=None, **options):
        history = [] if history is None else history
        with chdir(self.root), patch("agent_core.loop.call_model", side_effect=[
            tool_request(("read_file", arguments)), final_reply(),
        ]):
            self.assertEqual(run_agent("Read.", conversation_history=history, **options), "Done.")
        return history, json.loads(history[-2]["content"])

    def test_existing_tool_name_uses_paged_handler_and_strict_schema(self):
        self.assertIs(TOOL_REGISTRY["read_file"]["handler"], read_file_page)
        self.assertNotIn("read_file_page", TOOL_REGISTRY)
        function = get_tool_schemas({"read_file"})[0]["function"]
        self.assertTrue(function["strict"])
        parameters = function["parameters"]
        self.assertFalse(parameters["additionalProperties"])
        self.assertEqual(set(parameters["properties"]), {"path", "offset", "max_chars"})
        self.assertEqual(set(parameters["required"]), {"path", "offset", "max_chars"})
        self.assertEqual(parameters["properties"]["offset"]["minimum"], 0)
        self.assertEqual(parameters["properties"]["max_chars"]["maximum"], MAX_READ_CHARS)
        for key in ("offset", "max_chars"):
            self.assertEqual(parameters["properties"][key]["type"], "integer")
        # A model once passed a line number as the offset, so the schema says which one it is
        offset_description = parameters["properties"]["offset"]["description"]
        self.assertIn("not a line number", offset_description)
        self.assertIn("read_file_lines", offset_description)
        self.assertIn("not lines", function["description"])

    def test_model_receives_page_metadata_and_uses_next_offset(self):
        original = 'α\nPermissionError: denied.\r\n🙂 end'
        self.target.write_bytes(original.encode("utf-8"))
        pages, displayed = [], []
        def model(history, **kwargs):
            if history[-1]["role"] == "tool":
                outer = json.loads(history[-1]["content"])
                self.assertEqual(outer["status"], "success")
                page = json.loads(outer["content"])
                pages.append(page)
                if not page["truncated"]:
                    return final_reply()
                offset = page["next_offset"]
            else:
                offset = 0
            return tool_request(("read_file", {"path": "note.txt", "offset": offset, "max_chars": 10}))

        history = []
        with chdir(self.root), patch("agent_core.loop.call_model", side_effect=model):
            answer = run_agent("Read all pages.", conversation_history=history,
                               on_tool_result=lambda name, text: displayed.append(json.loads(text)))
        self.assertEqual(answer, "Done.")
        self.assertGreater(len(pages), 1)
        self.assertEqual("".join(page["content"] for page in pages), original)
        self.assertEqual(displayed, pages)
        for request, result in zip(history[1:-1:2], history[2:-1:2]):
            self.assertEqual(request["tool_calls"][0]["id"], result["tool_call_id"])

    def test_legacy_path_only_request_uses_bounded_default(self):
        self.target.write_text("a" * 9000, encoding="utf-8")
        _, outer = self.run_read({"path": "note.txt"})
        page = json.loads(outer["content"])
        self.assertEqual(len(page["content"]), 8000)
        self.assertEqual(page["next_offset"], 8000)
        self.assertTrue(page["truncated"])

    def test_external_next_page_needs_new_approval_after_save_and_resume(self):
        approval = Mock(return_value=True)
        history, outer = self.run_read({"path": str(self.external), "offset": 0, "max_chars": 3}, on_file_approval=approval)
        page = json.loads(outer["content"])
        self.assertEqual(page["content"], "abc")
        approval.assert_called_once_with("read", str(self.external))
        session = self.base / "session.json"
        save_session(session, history)
        saved = load_session(session)
        for decision in (False, True):
            with self.subTest(decision=decision):
                approval = Mock(return_value=decision)
                resumed, outer = self.run_read(
                    {"path": str(self.external), "offset": page["next_offset"], "max_chars": 3},
                    history=deepcopy(saved), on_file_approval=approval,
                )
                self.assertEqual(resumed[:len(saved)], saved)
                approval.assert_called_once_with("read", str(self.external))
                self.assertEqual(outer["status"], "success" if decision else "error")
                if decision:
                    self.assertEqual(json.loads(outer["content"])["content"], "def")
                else:
                    self.assertEqual(outer["error_type"], "PermissionError")
                    self.assertNotIn("content", outer)

    def test_invalid_page_arguments_never_prompt_or_open(self):
        for options in ({"offset": -1}, {"offset": True}, {"max_chars": 16001}):
            with self.subTest(options=options), patch.object(Path, "open") as opened:
                approval = Mock(return_value=True)
                _, result = self.run_read({"path": str(self.external), **options}, on_file_approval=approval)
                self.assertEqual(result["error_type"], "ValueError")
                approval.assert_not_called()
                opened.assert_not_called()

    def test_runtime_arguments_cannot_be_overridden_by_model(self):
        for option in ({"workspace_root": str(self.base)}, {"on_file_approval": True}):
            with self.subTest(option=option), patch.object(Path, "open") as opened:
                _, result = self.run_read({"path": str(self.external), **option})
                self.assertEqual(result["error_type"], "TypeError")
                opened.assert_not_called()

    def test_disallowed_read_never_prompts_or_opens(self):
        approval = Mock(return_value=True)
        with patch.object(Path, "open") as opened:
            _, result = self.run_read({"path": str(self.external)}, allowed_tools=set(), on_file_approval=approval)
        self.assertEqual(result["error_type"], "PermissionError")
        approval.assert_not_called()
        opened.assert_not_called()


if __name__ == "__main__":
    unittest.main()
