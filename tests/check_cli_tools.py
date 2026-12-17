"""CLI tool selection with mocked model requests and temporary files."""
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core.cli import main
from agent_core.memory.session import load_session, save_session
from agent_core.tools.registry import TOOL_REGISTRY
from tests.check_tool_allowlist import final_reply


class CLIToolTests(unittest.TestCase):
    def parse_tools(self, *flags):
        with patch("sys.argv", ["oceanus", "Test the task.", *flags]), patch(
            "agent_core.cli.run_agent", return_value="Done."
        ) as agent, redirect_stdout(StringIO()):
            main()
        agent.assert_called_once()
        self.assertEqual(agent.call_args.kwargs["model"], "openai/gpt-4.1")
        return agent.call_args.kwargs["allowed_tools"]

    def test_default_preserves_all_registered_tools(self):
        self.assertIsNone(self.parse_tools())

    def test_one_tool(self):
        self.assertEqual(self.parse_tools("--tools", "read_file"), {"read_file"})

    def test_multiple_tools(self):
        self.assertEqual(self.parse_tools("--tools", "read_file", "write_file"),
                         {"read_file", "write_file"})

    def test_no_tools_uses_an_empty_set(self):
        self.assertEqual(self.parse_tools("--no-tools"), set())

    def test_repeated_options_merge_and_duplicate_names_are_removed(self):
        self.assertEqual(
            self.parse_tools("--tools", "read_file", "--tools", "write_file", "read_file"),
            {"read_file", "write_file"},
        )

    def assert_invalid(self, flags):
        error = StringIO()
        with patch("sys.argv", ["oceanus", "Test task.", *flags]), patch(
            "agent_core.cli.run_agent"
        ) as agent, patch("agent_core.cli.load_recovery_session") as load, patch(
            "agent_core.model_client.completion"
        ) as provider, redirect_stderr(error):
            with self.assertRaises(SystemExit) as raised:
                main()
        self.assertEqual(raised.exception.code, 2)
        agent.assert_not_called()
        load.assert_not_called()
        provider.assert_not_called()
        return error.getvalue()

    def test_unknown_and_blank_names_are_rejected(self):
        for name in ("unknown_tool", ""):
            with self.subTest(name=name):
                self.assertIn("invalid choice", self.assert_invalid(["--tools", name]))

    def test_tools_requires_at_least_one_name(self):
        self.assertIn("expected at least one argument", self.assert_invalid(["--tools"]))

    def test_selection_and_no_tools_cannot_be_combined(self):
        for flags in (["--tools", "read_file", "--no-tools"],
                      ["--no-tools", "--tools", "read_file"]):
            with self.subTest(flags=flags):
                self.assertIn("not allowed with argument", self.assert_invalid(flags))

    def test_help_lists_options_and_registered_names(self):
        output = StringIO()
        with patch("sys.argv", ["oceanus", "--help"]), patch(
            "agent_core.cli.run_agent"
        ) as agent, redirect_stdout(output):
            with self.assertRaises(SystemExit) as raised:
                main()
        self.assertEqual(raised.exception.code, 0)
        agent.assert_not_called()
        self.assertIn("--tools", output.getvalue())
        self.assertIn("--no-tools", output.getvalue())
        for name in TOOL_REGISTRY:
            self.assertIn(name, output.getvalue())

    def run_real_loop(self, flags, resume=False):
        with TemporaryDirectory(prefix="oceanus-cli-tools-") as directory:
            root = Path(directory).resolve()
            target = root / "note.txt"
            target.write_text("Original contents.", encoding="utf-8")
            session = root / "session.json"
            saved_history = [{"role": "user", "content": "Earlier task."},
                             {"role": "assistant", "content": "Tools were previously available."}]
            if resume:
                save_session(session, saved_history, workspace=root)

            arguments = {
                "write_file": {"path": str(target), "content": "Unexpected change."},
                "run_shell": {"command": "printf hello"},
                "read_file": {"path": str(target)},
            }
            calls = [{"id": name, "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args)}}
                     for name, args in arguments.items()]
            request = Mock(content=None, tool_calls=[SimpleNamespace(
                id=call["id"], function=SimpleNamespace(**call["function"])
            ) for call in calls])
            request.model_dump.return_value = {"role": "assistant", "tool_calls": calls}
            responses = [SimpleNamespace(choices=[SimpleNamespace(
                             message=message,
                             finish_reason="tool_calls" if message.tool_calls else "stop",
                         )])
                         for message in (request, final_reply())]
            argv = ["oceanus", "Use only the selected tools.", *flags, "--save", str(session)]
            if resume:
                argv.extend(["--resume", str(session)])
            with chdir(root), patch("sys.argv", argv), patch(
                "agent_core.model_client.completion", side_effect=responses
            ) as provider, patch("builtins.input") as approval, patch(
                "agent_core.tools.shell.capture_shell"
            ) as shell, redirect_stdout(StringIO()):
                main()
            approval.assert_not_called()
            shell.assert_not_called()
            self.assertEqual(target.read_text(encoding="utf-8"), "Original contents.")
            self.assertEqual(provider.call_count, 2)
            history = load_session(session)
            if resume:
                # The loop inserts the current system prompt before the older messages.
                self.assertEqual(history[1:3], saved_history)
            results = [message for message in history if message["role"] == "tool"]
            self.assertEqual([message["tool_call_id"] for message in results], list(arguments))
            self.assertEqual(json.loads(results[0]["content"])["error_type"], "PermissionError")
            self.assertIn("PermissionError", results[1]["content"])
            return provider.call_args_list, json.loads(results[2]["content"])

    def test_read_only_selection_filters_requests_and_blocks_write_and_shell(self):
        calls, result = self.run_real_loop(["--tools", "read_file"])
        for call in calls:
            self.assertEqual([tool["function"]["name"] for tool in call.kwargs["tools"]],
                             ["read_file"])
        self.assertEqual(result["status"], "success")
        self.assertEqual(json.loads(result["content"])["content"], "Original contents.")

    def test_no_tools_filters_requests_and_blocks_all_execution(self):
        calls, result = self.run_real_loop(["--no-tools"])
        self.assertTrue(all(call.kwargs["tools"] is None for call in calls))
        self.assertEqual(result["error_type"], "PermissionError")

    def test_no_tools_on_resume_uses_current_cli_selection(self):
        calls, result = self.run_real_loop(["--no-tools"], resume=True)
        self.assertTrue(all(call.kwargs["tools"] is None for call in calls))
        self.assertEqual(result["error_type"], "PermissionError")


if __name__ == "__main__":
    unittest.main()
