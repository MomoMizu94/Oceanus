"""Shell previews and persistent logs, with subprocesses mocked throughout."""
import json
from pathlib import Path
from tests.shell_fixtures import captured_result
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.sensitive_paths import sensitive_path_reason
from agent_core.tools.files import read_file_page
from agent_core.tools.shell import run_shell


def output_logs(result):
    return [json.loads(line.removeprefix("Output log: "))
            for line in result.splitlines() if line.startswith("Output log: ")]


class ShellOutputTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.logs = self.home / ".local/share/oceanus/outputs"
        home_patch = patch.object(Path, "home", return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def run_output(self, stdout="", stderr="", code=0):
        completed = captured_result(stdout, stderr, returncode=code)
        with patch("agent_core.tools.shell.capture_shell", return_value=completed) as process:
            approval = Mock(return_value=True)
            result = run_shell("test command", on_approval=approval)
        approval.assert_called_once_with("test command", str(Path.cwd()))
        process.assert_called_once_with("test command", cwd=str(Path.cwd()), timeout=60)
        return result

    def test_small_outputs_preserve_existing_format_and_do_not_create_logs(self):
        result = self.run_output("hello\n", "warning\n", code=2)
        self.assertEqual(result, "Exit code: 2\nSTDOUT:\nhello\n\nSTDERR:\nwarning\n")
        self.assertFalse(self.logs.exists())

    def test_exact_preview_limit_does_not_create_logs(self):
        result = self.run_output("a" * 4000, "b" * 4000)
        self.assertEqual(result, f"Exit code: 0\nSTDOUT:\n{'a' * 4000}\nSTDERR:\n{'b' * 4000}")
        self.assertFalse(self.logs.exists())

    def test_large_streams_have_separate_logs_and_bounded_previews(self):
        stdout = "α" * 4000 + "STDOUT tail\r\n"
        stderr = "🙂" * 4000 + "STDERR tail\n"
        result = self.run_output(stdout, stderr, code=7)
        self.assertTrue(result.startswith("Exit code: 7\nSTDOUT:\n"))
        self.assertIn("\nSTDERR:\n", result)
        self.assertNotIn("STDOUT tail", result)
        self.assertNotIn("STDERR tail", result)
        self.assertLess(len(result), 10000)
        logs = output_logs(result)
        self.assertEqual(len(logs), 2)
        self.assertNotEqual(logs[0]["path"], logs[1]["path"])
        for log, original in zip(logs, (stdout, stderr)):
            self.assertEqual(Path(log["path"]).read_bytes(), original.encode("utf-8"))
            self.assertEqual(log["original_chars"], len(original))
            self.assertEqual(log["stored_chars"], len(original))
            self.assertEqual(log["next_offset"], 4000)
            self.assertFalse(log["truncated"])

    def test_preview_and_log_truncation_are_distinct(self):
        result = self.run_output("x" * 1_000_001)
        log, = output_logs(result)
        self.assertTrue(log["truncated"])
        self.assertEqual(log["stored_chars"], 1_000_000)
        self.assertEqual(log["original_chars"], 1_000_001)
        self.assertEqual(Path(log["path"]).stat().st_size, 1_000_000)
        self.assertIn("Output beyond stored_chars was not retained.", result)
        self.assertLess(len(result), 6000)

    def test_log_failure_preserves_exit_code_and_preview_without_retrying_command(self):
        for error in (OSError("disk full"), UnicodeError("encoding error")):
            with self.subTest(error=type(error).__name__):
                with patch("agent_core.tools.shell.save_output_log", side_effect=error):
                    result = self.run_output("x" * 4001, "error details", code=9)
                self.assertTrue(result.startswith("Exit code: 9\nSTDOUT:\n" + "x" * 4000))
                self.assertIn("STDERR:\nerror details", result)
                self.assertIn("omitted output was not retained", result)
                self.assertEqual(output_logs(result), [])
        self.assertFalse(self.logs.exists())

    def test_one_log_failure_does_not_prevent_saving_the_other_stream(self):
        from agent_core.output_store import save_output_log
        calls = 0
        def fail_first(text):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("disk error")
            return save_output_log(text)
        with patch("agent_core.tools.shell.save_output_log", side_effect=fail_first):
            result = self.run_output("a" * 4001, "b" * 4001)
        log, = output_logs(result)
        self.assertEqual(Path(log["path"]).read_text(), "b" * 4001)
        self.assertIn("omitted output was not retained", result)

    def test_unapproved_commands_do_not_execute_or_create_logs(self):
        with patch("agent_core.tools.shell.capture_shell") as process:
            for approval in (None, Mock(return_value=False)):
                self.assertIn("denied", run_shell("test command", on_approval=approval))
            process.assert_not_called()
        self.assertFalse(self.logs.exists())

    def test_saved_tail_requires_sensitive_and_external_approval(self):
        workspace = self.home / "workspace"
        workspace.mkdir()
        log, = output_logs(self.run_output("a" * 4000 + "Tail after preview"))
        with self.assertRaises(PermissionError):
            read_file_page(log["path"], offset=log["next_offset"], workspace_root=workspace)
        approval = Mock(return_value=True)
        sensitive_approval = Mock(return_value=True)
        # Output logs are protected even when external-file access is approved.
        with self.assertRaises(PermissionError):
            read_file_page(log["path"], workspace_root=workspace, on_file_approval=approval)
        approval.assert_not_called()
        # Sensitive approval alone also cannot grant access outside the workspace.
        with self.assertRaises(PermissionError):
            read_file_page(log["path"], workspace_root=workspace,
                           on_sensitive_approval=sensitive_approval)
        sensitive_approval.reset_mock()
        page = json.loads(read_file_page(log["path"], offset=log["next_offset"],
                                        workspace_root=workspace, on_file_approval=approval,
                                        on_sensitive_approval=sensitive_approval))
        self.assertEqual(page["content"], "Tail after preview")
        self.assertFalse(page["truncated"])
        approval.assert_called_once_with("read", log["path"])
        sensitive_approval.assert_called_once_with(
            "read", log["path"], sensitive_path_reason(Path(log["path"]))
        )


if __name__ == "__main__":
    unittest.main()
