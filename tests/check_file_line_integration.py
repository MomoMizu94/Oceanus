"""Line reads through the registry, real loop, and CLI. Model calls are mocked."""
from contextlib import chdir, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core.cli import main
from agent_core.loop import run_agent
from agent_core.memory.session import load_session, save_session
from agent_core.tools.files import MAX_READ_LINES, read_file_lines, read_file_page
from agent_core.tools.registry import TOOL_REGISTRY, get_tool_schemas
from tests.check_file_tool_status import tool_request
from tests.check_tool_allowlist import final_reply


class FileLineIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.original = "first\nPermissionError: denied.\r\nthird\nfourth\n"
        self.target = self.root / "note.txt"
        self.target.write_bytes(self.original.encode("utf-8"))
        self.external = self.base / "outside.txt"
        self.external.write_bytes(self.original.encode("utf-8"))

    def run_read(self, arguments=None, history=None, **options):
        if arguments is None:
            arguments = {"path": "note.txt", "start_line": 2, "end_line": 3}
        if history is None:
            history = []
        status = Mock()
        raw_result = Mock()
        with chdir(self.root), patch("agent_core.loop.call_model", side_effect=[
            tool_request(("read_file_lines", arguments)), final_reply(),
        ]) as model:
            answer = run_agent(
                "Read the requested lines.", conversation_history=history,
                on_tool_status=status, on_tool_result=raw_result, **options,
            )
        result = json.loads(history[-2]["content"])
        self.assertEqual(history[-2]["tool_call_id"], "call_0")
        self.assertEqual(result["tool"], "read_file_lines")
        status.assert_called_once_with("read_file_lines", result["status"])
        raw_result.assert_called_once()
        return answer, result, history, model

    def test_schema_exposes_line_arguments_and_preserves_character_reader(self):
        self.assertIs(TOOL_REGISTRY["read_file_lines"]["handler"], read_file_lines)
        self.assertIs(TOOL_REGISTRY["read_file"]["handler"], read_file_page)
        definition = get_tool_schemas({"read_file_lines"})[0]["function"]
        self.assertEqual(definition["name"], "read_file_lines")
        self.assertTrue(definition["strict"])
        parameters = definition["parameters"]
        self.assertEqual(set(parameters["properties"]), {"path", "start_line", "end_line"})
        self.assertEqual(set(parameters["required"]), {"path", "start_line", "end_line"})
        self.assertFalse(parameters["additionalProperties"])
        for name in ["start_line", "end_line"]:
            self.assertEqual(parameters["properties"][name]["type"], "integer")
            self.assertEqual(parameters["properties"][name]["minimum"], 1)

    def test_real_dispatch_reports_success_even_for_error_like_file_text(self):
        answer, result, _, model = self.run_read(allowed_tools={"read_file_lines"})
        self.assertEqual(answer, "Done.")
        self.assertEqual(result["status"], "success")
        payload = json.loads(result["content"])
        self.assertEqual(payload["lines"], [
            {"number": 2, "text": "PermissionError: denied.\r\n"},
            {"number": 3, "text": "third\n"},
        ])
        self.assertEqual(payload["next_line"], 4)
        for call in model.call_args_list:
            self.assertEqual(call.kwargs["allowed_tools"], frozenset({"read_file_lines"}))

    def test_model_can_follow_next_line_and_reconstruct_original_text(self):
        pages = []

        def model(history, **options):
            start = 1
            if history[-1]["role"] == "tool":
                outer = json.loads(history[-1]["content"])
                self.assertEqual(outer["status"], "success")
                page = json.loads(outer["content"])
                pages.append(page)
                if not page["truncated"]:
                    return final_reply()
                start = page["next_line"]
            return tool_request(("read_file_lines", {
                "path": "note.txt", "start_line": start, "end_line": start + 1,
            }))

        with chdir(self.root), patch("agent_core.loop.call_model", side_effect=model):
            answer = run_agent("Read all lines.", allowed_tools={"read_file_lines"})
        self.assertEqual(answer, "Done.")
        self.assertEqual(len(pages), 2)
        self.assertEqual("".join(line["text"] for page in pages for line in page["lines"]), self.original)

    def test_external_next_range_needs_fresh_approval_after_session_resume(self):
        arguments = {"path": str(self.external), "start_line": 1, "end_line": 2}
        approval = Mock(return_value=True)
        _, result, history, _ = self.run_read(arguments, on_file_approval=approval)
        approval.assert_called_once_with("read", str(self.external))
        self.assertEqual(json.loads(result["content"])["next_line"], 3)
        session = self.base / "session.json"
        save_session(session, history)
        saved = load_session(session)
        for decision in [False, True]:
            with self.subTest(decision=decision):
                approval = Mock(return_value=decision)
                _, result, resumed, _ = self.run_read(
                    {"path": str(self.external), "start_line": 3, "end_line": 4},
                    history=deepcopy(saved), on_file_approval=approval,
                )
                self.assertEqual(resumed[:len(saved)], saved)
                approval.assert_called_once_with("read", str(self.external))
                self.assertEqual(result["status"], "success" if decision else "error")

    def test_invalid_ranges_do_not_prompt_or_open(self):
        for extra in [{"start_line": 0}, {"start_line": True}, {"end_line": 1}, {"end_line": MAX_READ_LINES + 2}]:
            arguments = {"path": str(self.external), "start_line": 2, "end_line": 3, **extra}
            approval = Mock(return_value=True)
            with self.subTest(extra=extra), patch.object(Path, "open") as opened:
                _, result, _, _ = self.run_read(arguments, on_file_approval=approval)
            self.assertEqual(result["error_type"], "ValueError")
            approval.assert_not_called()
            opened.assert_not_called()

    def test_missing_approval_and_disallowed_tool_prevent_open(self):
        for options in [{}, {"allowed_tools": set(), "on_file_approval": Mock(return_value=True)}]:
            with self.subTest(options=options), patch.object(Path, "open") as opened:
                _, result, _, _ = self.run_read({
                    "path": str(self.external), "start_line": 1, "end_line": 2,
                }, **options)
            self.assertEqual(result["error_type"], "PermissionError")
            opened.assert_not_called()
            if "on_file_approval" in options:
                options["on_file_approval"].assert_not_called()

    def test_model_cannot_supply_runtime_arguments(self):
        for extra in [{"workspace_root": str(self.base)}, {"on_file_approval": True}, {"on_sensitive_approval": True}]:
            with self.subTest(extra=extra), patch.object(Path, "open") as opened:
                _, result, _, _ = self.run_read({
                    "path": str(self.external), "start_line": 1, "end_line": 2, **extra,
                })
            self.assertEqual(result["error_type"], "TypeError")
            opened.assert_not_called()

    def test_sensitive_external_read_forwards_both_approvals(self):
        target = self.base / ".env"
        target.write_text("FAKE_VALUE=example\n", encoding="utf-8")
        sensitive = Mock(return_value=True)
        external = Mock(return_value=True)
        _, result, _, _ = self.run_read(
            {"path": str(target), "start_line": 1, "end_line": 1},
            on_sensitive_approval=sensitive, on_file_approval=external,
        )
        self.assertEqual(result["status"], "success")
        sensitive.assert_called_once()
        self.assertEqual(sensitive.call_args.args[:2], ("read", str(target)))
        external.assert_called_once_with("read", str(target))

    def test_cancellation_during_approval_skips_remaining_calls(self):
        stop = Event()
        history = []

        def approve_then_cancel(operation, path):
            stop.set()
            return True

        arguments = {"path": str(self.external), "start_line": 1, "end_line": 1}
        reply = tool_request(("read_file_lines", arguments), ("read_file_lines", arguments))
        with chdir(self.root), patch("agent_core.loop.call_model", return_value=reply) as model, patch.object(Path, "open") as opened:
            answer = run_agent(
                "Read lines.", conversation_history=history, should_cancel=stop.is_set,
                on_file_approval=approve_then_cancel,
            )
        self.assertEqual(answer, "Task cancelled.")
        model.assert_called_once()
        opened.assert_not_called()
        messages = [message for message in history if message["role"] == "tool"]
        self.assertEqual([message["tool_call_id"] for message in messages], ["call_0", "call_1"])
        self.assertEqual([json.loads(message["content"])["status"] for message in messages], ["error", "skipped"])

    def test_cli_tool_selection_and_external_approval_use_real_reader(self):
        output = StringIO()
        arguments = {"path": str(self.external), "start_line": 2, "end_line": 3}
        argv = ["oceanus", "Read lines.", "--tools", "read_file_lines", "--save", str(self.base / "session.json")]
        with chdir(self.root), patch("sys.argv", argv), patch(
            "agent_core.loop.call_model", side_effect=[tool_request(("read_file_lines", arguments)), final_reply()]
        ), patch("builtins.input", return_value="y") as approval, redirect_stdout(output):
            main()
        approval.assert_called_once()
        self.assertIn("Operation: read", output.getvalue())
        self.assertIn(str(self.external), output.getvalue())
        self.assertIn("Tool execution (read_file_lines): success", output.getvalue())
        self.assertIn('"number": 2', output.getvalue())


if __name__ == "__main__":
    unittest.main()
