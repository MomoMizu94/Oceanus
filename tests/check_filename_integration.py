"""Filename discovery through the real loop with mocked model responses."""
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core.cli import main
from agent_core.loop import run_agent
from agent_core.tools.discovery import find_files
from agent_core.tools.registry import get_tool_function, get_tool_schemas
from tests.check_tool_allowlist import final_reply, request


def setUpModule():
    # Keep the user's installed skills out of these checks, so scan counts only include the tool's own scans
    patcher = patch.dict(os.environ, {"OCEANUS_SKILL_DIRS": ""})
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class FilenameIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "workspace"
        self.root.mkdir()
        source = self.root / "src"
        source.mkdir()
        (source / "demo.py").write_text("print('example')\n", encoding="utf-8")
        self.outside = self.base / "outside"
        self.outside.mkdir()

    def run_find(self, arguments=None, **options):
        if arguments is None:
            arguments = {"path": ".", "pattern": "*.py"}
        history = []
        status = Mock()
        raw_result = Mock()
        reply = request("find_files", arguments=json.dumps(arguments))
        with chdir(self.root), patch(
            "agent_core.loop.call_model", side_effect=[reply, final_reply()]
        ) as model:
            answer = run_agent(
                "Find Python files.", conversation_history=history,
                on_tool_status=status, on_tool_result=raw_result, **options
            )
        tool_messages = [message for message in history if message["role"] == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0]["tool_call_id"], "call_0")
        result = json.loads(tool_messages[0]["content"])
        self.assertEqual(result["tool"], "find_files")
        status.assert_called_once_with("find_files", result["status"])
        return answer, result, raw_result, model

    def test_registry_exposes_only_model_arguments(self):
        self.assertIs(get_tool_function("find_files"), find_files)
        schemas = get_tool_schemas({"find_files"})
        self.assertEqual(len(schemas), 1)
        definition = schemas[0]["function"]
        self.assertEqual(definition["name"], "find_files")
        self.assertTrue(definition["strict"])
        parameters = definition["parameters"]
        self.assertEqual(set(parameters["properties"]), {"path", "pattern"})
        self.assertEqual(set(parameters["required"]), {"path", "pattern"})
        self.assertFalse(parameters["additionalProperties"])

    def test_real_dispatch_returns_nested_matches_and_reports_status(self):
        approval = Mock(return_value=True)
        answer, result, raw, model = self.run_find(
            allowed_tools={"find_files"}, on_file_approval=approval
        )
        self.assertEqual(answer, "Done.")
        self.assertEqual(result["status"], "success")
        payload = json.loads(result["content"])
        self.assertEqual(payload["path"], str(self.root))
        self.assertEqual(payload["matches"], ["src/demo.py"])
        self.assertFalse(payload["truncated"])
        raw.assert_called_once_with("find_files", result["content"])
        approval.assert_not_called()
        self.assertEqual(model.call_count, 2)
        for call in model.call_args_list:
            self.assertEqual(call.kwargs["allowed_tools"], frozenset({"find_files"}))

    def test_external_and_sensitive_roots_rejected_even_with_other_approvals(self):
        protected = self.root / ".ssh"
        protected.mkdir()
        for target in [self.outside, protected]:
            with self.subTest(target=target):
                approval = Mock(return_value=True)
                with patch("agent_core.tools.discovery.os.scandir") as scan:
                    _, result, _, _ = self.run_find(
                        {"path": str(target), "pattern": "*"},
                        on_file_approval=approval, on_search_approval=approval,
                        on_sensitive_approval=approval,
                    )
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["error_type"], "PermissionError")
                scan.assert_not_called()
                approval.assert_not_called()

    def test_disallowed_tool_never_scans(self):
        with patch("agent_core.tools.discovery.os.scandir") as scan:
            _, result, _, _ = self.run_find(allowed_tools=set())
        self.assertEqual(result["error_type"], "PermissionError")
        scan.assert_not_called()

    def test_model_cannot_override_workspace_or_supply_runtime_options(self):
        for name, value in [
            ("workspace_root", str(self.outside)),
            ("on_file_approval", True),
            ("on_sensitive_approval", True),
            ("on_discovery_approval", None),
            ("max_depth", 999),
        ]:
            with self.subTest(argument=name):
                arguments = {"path": ".", "pattern": "*", name: value}
                with patch("agent_core.tools.discovery.os.scandir") as scan:
                    _, result, _, _ = self.run_find(arguments)
                self.assertEqual(result["error_type"], "TypeError")
                scan.assert_not_called()

    def test_invalid_pattern_fails_before_scan(self):
        with patch("agent_core.tools.discovery.os.scandir") as scan:
            _, result, _, _ = self.run_find({"path": ".", "pattern": "src/*.py"})
        self.assertEqual(result["error_type"], "ValueError")
        scan.assert_not_called()

    def test_cancellation_skips_later_calls_and_preserves_call_ids(self):
        stop = Event()
        history = []
        reply = request("find_files", "find_files", arguments=json.dumps({"path": ".", "pattern": "*.py"}))
        with chdir(self.root), patch("agent_core.loop.call_model", return_value=reply) as model, patch(
            "agent_core.loop.get_tool_function", wraps=get_tool_function
        ) as lookup:
            answer = run_agent(
                "Find files.", conversation_history=history, should_cancel=stop.is_set,
                on_tool_result=lambda name, result: stop.set(),
            )
        self.assertEqual(answer, "Task cancelled.")
        model.assert_called_once()
        lookup.assert_called_once_with("find_files")
        messages = [message for message in history if message["role"] == "tool"]
        self.assertEqual([message["tool_call_id"] for message in messages], ["call_0", "call_1"])
        results = [json.loads(message["content"]) for message in messages]
        self.assertEqual([result["status"] for result in results], ["success", "skipped"])

    def test_cli_accepts_tool_selection_and_displays_real_matches(self):
        output = StringIO()
        reply = request("find_files", arguments=json.dumps({"path": ".", "pattern": "*.py"}))
        with chdir(self.root), patch("sys.argv", ["oceanus", "Find files.", "--tools", "find_files"]), patch(
            "agent_core.loop.call_model", side_effect=[reply, final_reply()]
        ), patch("builtins.input") as prompt, redirect_stdout(output):
            main()
        prompt.assert_not_called()
        self.assertIn("Tool execution (find_files): success", output.getvalue())
        self.assertIn("src/demo.py", output.getvalue())

    def test_external_approval_receives_scope_before_scanning(self):
        (self.outside / "nested").mkdir()
        (self.outside / "nested" / "external.py").touch()
        with patch("agent_core.tools.discovery.os.scandir", wraps=os.scandir) as scan:
            def approve(path, pattern):
                scan.assert_not_called()
                self.assertEqual(path, str(self.outside))
                self.assertEqual(pattern, "*.py")
                return True

            approval = Mock(side_effect=approve)
            _, result, _, _ = self.run_find(
                {"path": str(self.outside), "pattern": "*.py"},
                on_discovery_approval=approval,
            )
        approval.assert_called_once()
        self.assertEqual(result["status"], "success")
        self.assertEqual(json.loads(result["content"])["matches"], ["nested/external.py"])

    def test_external_denial_and_disallowed_tool_prevent_scan(self):
        for decision in [False, "yes", 1]:
            with self.subTest(decision=decision):
                approval = Mock(return_value=decision)
                with patch("agent_core.tools.discovery.os.scandir") as scan:
                    _, result, _, _ = self.run_find(
                        {"path": str(self.outside), "pattern": "*"},
                        on_discovery_approval=approval,
                    )
                self.assertEqual(result["error_type"], "PermissionError")
                approval.assert_called_once()
                scan.assert_not_called()
        approval = Mock(return_value=True)
        with patch("agent_core.tools.discovery.os.scandir") as scan:
            _, result, _, _ = self.run_find(
                {"path": str(self.outside), "pattern": "*"},
                allowed_tools=set(), on_discovery_approval=approval,
            )
        self.assertEqual(result["error_type"], "PermissionError")
        approval.assert_not_called()
        scan.assert_not_called()

    def test_cancellation_during_approval_prevents_scan(self):
        stop = Event()

        def approve_then_cancel(path, pattern):
            stop.set()
            return True

        with patch("agent_core.tools.discovery.os.scandir") as scan:
            answer, result, _, model = self.run_find(
                {"path": str(self.outside), "pattern": "*"},
                on_discovery_approval=approve_then_cancel, should_cancel=stop.is_set,
            )
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(result["error_type"], "PermissionError")
        scan.assert_not_called()
        model.assert_called_once()

    def test_protected_root_cannot_be_authorized_by_discovery_callback(self):
        protected = self.outside / ".ssh"
        protected.mkdir()
        approval = Mock(return_value=True)
        with patch("agent_core.tools.discovery.os.scandir") as scan:
            _, result, _, _ = self.run_find(
                {"path": str(protected), "pattern": "*"},
                on_discovery_approval=approval, on_sensitive_approval=approval,
            )
        self.assertEqual(result["error_type"], "PermissionError")
        approval.assert_not_called()
        scan.assert_not_called()

    def test_cli_requires_fresh_approval_after_session_resume(self):
        from agent_core.memory.session import load_session

        session = self.base / "session.json"
        (self.outside / "external.py").touch()
        for decision in ["y", "n", "y", EOFError()]:
            with self.subTest(decision=decision):
                arguments = ["oceanus", "Find files.", "--tools", "find_files", "--save", str(session)]
                if session.exists():
                    arguments.extend(["--resume", str(session)])
                reply = request("find_files", arguments=json.dumps({"path": str(self.outside), "pattern": "*.py"}))
                output = StringIO()
                with chdir(self.root), patch("sys.argv", arguments), patch(
                    "agent_core.loop.call_model", side_effect=[reply, final_reply()]
                ), patch("builtins.input", side_effect=[decision]) as prompt, patch(
                    "agent_core.tools.discovery.os.scandir", wraps=os.scandir
                ) as scan, redirect_stdout(output):
                    main()
                prompt.assert_called_once()
                expected = "success" if decision == "y" else "error"
                self.assertEqual(scan.call_count, 1 if decision == "y" else 0)
                self.assertIn(f"Tool execution (find_files): {expected}", output.getvalue())
                self.assertIn("recursive filename search", output.getvalue())
                self.assertIn(str(self.outside), output.getvalue())
                self.assertIn("*.py", output.getvalue())
                messages = load_session(session)
                results = [json.loads(message["content"]) for message in messages if message["role"] == "tool"]
                self.assertEqual(results[-1]["status"], expected)


if __name__ == "__main__":
    unittest.main()
