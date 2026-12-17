"""Approved installation inspection through CLI, using a mocked model.

The approved case runs system Python and reads interpreter and library paths.
Other cases verify that the command never starts.
"""
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shlex
from agent_core.shell_capture import capture_shell
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core.cli import main
from agent_core.memory.session import load_session
from tests.check_tool_allowlist import final_reply


INSPECTION = (
    "import json, shutil, sys, sysconfig; "
    "print(json.dumps({'python': sys.executable, "
    "'python_on_path': shutil.which('python3'), "
    "'stdlib': sysconfig.get_path('stdlib')}))"
)


class SystemInspectionTests(unittest.TestCase):
    def run_inspection(self, approval="y", permitted=True):
        # Only system tools and this workspace are visible to the shell now.
        command = f"/usr/bin/python3 -c {shlex.quote(INSPECTION)}"
        function = {"name": "run_shell", "arguments": json.dumps({"command": command})}
        request = Mock(content=None, tool_calls=[SimpleNamespace(
            id="inspection", function=SimpleNamespace(**function)
        )])
        request.model_dump.return_value = {"role": "assistant", "tool_calls": [
            {"id": "inspection", "type": "function", "function": function}
        ]}
        responses = [SimpleNamespace(choices=[SimpleNamespace(
                         message=message,
                         finish_reason="tool_calls" if message.tool_calls else "stop",
                     )])
                     for message in (request, final_reply())]
        output = StringIO()
        with TemporaryDirectory(prefix="oceanus-inspection-") as directory:
            root = Path(directory).resolve()
            session = root / "session.json"
            # Read Only still asks before shell commands; Ask mode approves sandboxed ones itself
            argv = ["oceanus", "Inspect the installation without changing it.",
                    "--tools", "run_shell" if permitted else "read_file",
                    "--permission-mode", "read-only",
                    "--save", str(session)]
            with chdir(root), patch("sys.argv", argv), patch(
                "agent_core.model_client.completion", side_effect=responses
            ) as model, patch("builtins.input", return_value=approval,
                             side_effect=EOFError if approval is None else None) as prompt, patch(
                "agent_core.tools.shell.capture_shell", wraps=capture_shell
            ) as process, redirect_stdout(output):
                main()
            self.assertEqual(model.call_count, 2)
            results = [m for m in load_session(session) if m["role"] == "tool"]
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["tool_call_id"], "inspection")
            result = results[0]["content"]
            expected_tools = ["run_shell"] if permitted else ["read_file"]
            for call in model.call_args_list:
                self.assertEqual([t["function"]["name"] for t in call.kwargs["tools"]], expected_tools)
            if permitted:
                prompt.assert_called_once()
                self.assertIn(command, output.getvalue())
                self.assertIn(str(root), output.getvalue())
            else:
                prompt.assert_not_called()
            if permitted and approval == "y":
                process.assert_called_once()
                self.assertEqual(process.call_args.args, (command,))
                self.assertEqual(process.call_args.kwargs["cwd"], str(root))
                self.assertTrue(result.startswith("Exit code: 0\nSTDOUT:\n"), result)
                text = result.split("STDOUT:\n", 1)[1].split("STDERR:\n", 1)[0].strip()
                data = json.loads(text)
                self.assertEqual(data["python"], "/usr/bin/python3")
                self.assertEqual(data["python_on_path"], "/usr/bin/python3")
                # System libraries remain available outside the workspace.
                self.assertTrue(Path(data["stdlib"]).is_relative_to("/usr"))
                self.assertFalse(Path(data["stdlib"]).is_relative_to(root))
            else:
                process.assert_not_called()
                self.assertNotIn('"stdlib"', result)
            return result

    def test_approved_read_only_inspection_runs_outside_workspace(self):
        self.run_inspection()

    def test_denial_or_unavailable_input_prevents_inspection(self):
        for approval in ("n", None):
            with self.subTest(approval=approval):
                result = self.run_inspection(approval=approval)
                self.assertIn("Command denied", result)

    def test_tool_allowlist_prevents_inspection_before_approval(self):
        result = self.run_inspection(permitted=False)
        self.assertIn("PermissionError", result)


if __name__ == "__main__":
    unittest.main()
