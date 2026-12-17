"""Sensitive read/write/list dispatch and CLI checks. Models are mocked."""

from contextlib import chdir, redirect_stdout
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
from agent_core.sensitive_paths import sensitive_path_reason
from agent_core.tools.directories import list_directory
from agent_core.tools.files import read_file, read_file_page, write_file
from agent_core.tools.registry import get_tool_schemas
from tests.check_tool_allowlist import final_reply, request


class SensitiveIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.target = self.root / ".env"
        self.target.write_text("FAKE_VALUE=sample\n", encoding="utf-8")
        self.folder = self.root / ".aws"
        self.folder.mkdir()
        (self.folder / "config").write_text("Fake configuration", encoding="utf-8")

    def run_tool(self, name="read_file", arguments=None, history=None, **options):
        if arguments is None:
            arguments = {"path": ".env"}
        if history is None:
            history = []
        replies = [request(name, arguments=json.dumps(arguments)), final_reply()]
        with chdir(self.root), patch("agent_core.loop.call_model", side_effect=replies):
            answer = run_agent("Perform the requested operation.",
                               conversation_history=history, **options)
        results = [message for message in history if message["role"] == "tool"]
        return answer, json.loads(results[-1]["content"]), history

    def test_direct_readers_forward_sensitive_approval(self):
        approval = Mock(return_value=True)
        for reader in (read_file, read_file_page):
            with self.subTest(reader=reader.__name__):
                approval.reset_mock()
                content = reader(".env", workspace_root=self.root,
                                 on_sensitive_approval=approval)
                self.assertIn("FAKE_VALUE=sample", content)
                approval.assert_called_once_with("read", str(self.target),
                                                 sensitive_path_reason(self.target))

    def test_loop_read_write_and_list_use_real_tools(self):
        # write_file only creates new files, so the write makes a new protected file
        new_secret = self.root / ".env.production"
        cases = [("read_file", {"path": ".env"}, "read", self.target),
                 ("write_file", {"path": ".env.production", "content": "Fake replacement"},
                  "write", new_secret),
                 ("list_directory", {"path": ".aws"}, "list", self.folder)]
        for name, arguments, operation, target in cases:
            with self.subTest(name=name):
                approval = Mock(return_value=True)
                status = Mock()
                _, result, history = self.run_tool(name, arguments,
                                                  on_sensitive_approval=approval,
                                                  on_tool_status=status)
                self.assertEqual(result["status"], "success")
                approval.assert_called_once_with(operation, str(target), sensitive_path_reason(target))
                status.assert_called_once_with(name, "success")
                self.assertEqual(history[-2]["tool_call_id"], "call_0")
                if name == "read_file":
                    self.assertEqual(json.loads(result["content"])["content"], "FAKE_VALUE=sample\n")
                elif name == "write_file":
                    self.assertEqual(new_secret.read_text(), "Fake replacement")
                else:
                    self.assertEqual(json.loads(result["content"])["entries"],
                                     [{"name": "config", "type": "file"}])

    def test_denied_and_missing_approvals_prevent_file_io(self):
        for options in ({}, {"on_sensitive_approval": Mock(return_value=False)},
                        {"on_sensitive_approval": Mock(return_value="yes")},
                        {"on_sensitive_approval": Mock(return_value=1)}):
            for name, arguments, io_target in (
                    ("read_file", {"path": ".env"}, "pathlib.Path.open"),
                    ("write_file", {"path": ".env", "content": "Changed"}, "pathlib.Path.write_text"),
                    ("list_directory", {"path": ".aws"}, "os.scandir")):
                with self.subTest(name=name, options=options), patch(io_target) as access:
                    _, result, _ = self.run_tool(name, arguments, **options)
                    self.assertEqual(result["error_type"], "PermissionError")
                    access.assert_not_called()
                    self.assertNotIn("FAKE_VALUE", json.dumps(result))

    def test_new_sensitive_file_requires_write_approval(self):
        target = self.root / ".env.local"
        with self.assertRaises(PermissionError):
            write_file(str(target), "Fake", workspace_root=self.root,
                       on_sensitive_approval=Mock(return_value=False))
        self.assertFalse(target.exists())
        approval = Mock(return_value=True)
        write_file(str(target), "Fake", workspace_root=self.root,
                   on_sensitive_approval=approval)
        self.assertEqual(target.read_text(), "Fake")
        self.assertEqual(approval.call_args.args[0], "write")

    def test_sensitive_external_file_still_requires_external_approval(self):
        target = self.base / ".env.local"
        target.write_text("External fake", encoding="utf-8")
        for external_decision in (False, True):
            with self.subTest(external_decision=external_decision):
                sensitive = Mock(return_value=True)
                external = Mock(return_value=external_decision)
                _, result, _ = self.run_tool(arguments={"path": str(target)},
                                             on_sensitive_approval=sensitive,
                                             on_file_approval=external)
                self.assertEqual(result["status"], "success" if external_decision else "error")
                sensitive.assert_called_once()
                external.assert_called_once_with("read", str(target))

    def test_ordinary_internal_file_does_not_prompt(self):
        path = self.root / "ordinary.txt"
        path.write_text("Ordinary", encoding="utf-8")
        sensitive = Mock(return_value=False)
        _, result, _ = self.run_tool(arguments={"path": str(path)}, on_sensitive_approval=sensitive)
        self.assertEqual(result["status"], "success")
        sensitive.assert_not_called()

    def test_listing_permission_does_not_authorize_a_child_read(self):
        approval = Mock(side_effect=[True, False])
        listing = list_directory(".aws", workspace_root=self.root, on_sensitive_approval=approval)
        self.assertIn("config", listing)
        with self.assertRaises(PermissionError):
            read_file_page(".aws/config", workspace_root=self.root, on_sensitive_approval=approval)
        self.assertEqual([call.args[0] for call in approval.call_args_list], ["list", "read"])

    def test_cancellation_during_sensitive_approval_prevents_read(self):
        stop = Event()
        def approve_then_cancel(*args):
            stop.set()
            return True
        with patch.object(Path, "open") as access:
            answer, result, _ = self.run_tool(on_sensitive_approval=approve_then_cancel,
                                             should_cancel=stop.is_set)
            access.assert_not_called()
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(result["error_type"], "PermissionError")

    def test_cancellation_during_external_approval_also_prevents_read(self):
        target = self.base / ".env"
        target.write_text("External fake", encoding="utf-8")
        stop = Event()
        def cancel(*args):
            stop.set()
            return True
        with patch.object(Path, "open") as access:
            answer, result, _ = self.run_tool(arguments={"path": str(target)},
                                             on_sensitive_approval=Mock(return_value=True),
                                             on_file_approval=cancel, should_cancel=stop.is_set)
            access.assert_not_called()
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(result["error_type"], "PermissionError")

    def test_model_cannot_override_runtime_callback(self):
        for name, arguments in (("read_file", {"path": ".env"}),
                                ("write_file", {"path": ".env", "content": "Changed"}),
                                ("list_directory", {"path": ".aws"})):
            with self.subTest(name=name):
                approval = Mock(return_value=True)
                _, result, _ = self.run_tool(name, {**arguments, "on_sensitive_approval": True},
                                             on_sensitive_approval=approval)
                self.assertEqual(result["error_type"], "TypeError")
                approval.assert_not_called()
        self.assertEqual(self.target.read_text(), "FAKE_VALUE=sample\n")
        for schema in get_tool_schemas():
            self.assertNotIn("on_sensitive_approval", schema["function"]["parameters"]["properties"])

    def test_disallowed_tool_never_requests_approval(self):
        approval = Mock(return_value=True)
        _, result, _ = self.run_tool(allowed_tools=set(), on_sensitive_approval=approval)
        self.assertEqual(result["error_type"], "PermissionError")
        approval.assert_not_called()

    def test_resumed_session_requires_fresh_approval(self):
        _, _, history = self.run_tool(on_sensitive_approval=Mock(return_value=True))
        saved = self.base / "session.json"
        save_session(saved, history)
        history = load_session(saved)
        approval = Mock(return_value=False)
        _, result, _ = self.run_tool(history=history, on_sensitive_approval=approval)
        self.assertEqual(result["error_type"], "PermissionError")
        approval.assert_called_once()
        # Denial blocks a new read; it does not erase earlier approved results.
        self.assertIn("FAKE_VALUE", json.dumps(history))
        self.assertNotIn("FAKE_VALUE", json.dumps(result))

    def test_cli_discloses_access_and_saves_actual_outcomes(self):
        for decision in ("n", "y"):
            with self.subTest(decision=decision):
                saved = self.base / "session.json"
                output = StringIO()
                def answer(prompt):
                    shown = output.getvalue()
                    self.assertIn("Sensitive filesystem access", shown)
                    self.assertIn("model provider", shown)
                    self.assertIn("history", shown)
                    self.assertNotIn("FAKE_VALUE", shown)
                    return decision
                argv = ["oceanus", "Read the fixture.", "--tools", "read_file",
                        "--save", str(saved)]
                with chdir(self.root), redirect_stdout(output), patch("sys.argv", argv):
                    with patch("agent_core.loop.call_model", side_effect=[
                        request("read_file", arguments='{"path": ".env"}'), final_reply()
                    ]), patch("builtins.input", side_effect=answer) as prompt:
                        main()
                prompt.assert_called_once()
                result = json.loads(load_session(saved)[-2]["content"])
                self.assertEqual(result["status"], "success" if decision == "y" else "error")
                if decision == "n":
                    self.assertNotIn("FAKE_VALUE", saved.read_text())

    def test_cli_eof_denies_access(self):
        saved = self.base / "session.json"
        with chdir(self.root), redirect_stdout(StringIO()):
            with patch("sys.argv", ["oceanus", "Read fixture.", "--save", str(saved)]), patch(
                "agent_core.loop.call_model", side_effect=[
                    request("read_file", arguments='{"path": ".env"}'), final_reply()]
            ), patch("builtins.input", side_effect=EOFError) as prompt:
                main()
        prompt.assert_called_once()
        self.assertNotIn("FAKE_VALUE", saved.read_text())
        self.assertEqual(json.loads(load_session(saved)[-2]["content"])["error_type"], "PermissionError")


if __name__ == "__main__":
    unittest.main()
