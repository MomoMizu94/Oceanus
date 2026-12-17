"""Verify that bounded shell capture launches commands only through Bubblewrap."""
import json
import os
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import shell_capture, shell_sandbox


class CaptureFixture:
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix="oceanus-capture-test-", dir="/tmp")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.root = self.base / "workspace"
        self.root.mkdir()
        (self.root / ".env").write_text("FAKE_TOKEN=fixture-only")
        (self.base / "outside.txt").write_text("Private fixture")


class SandboxCapturePreparationTests(CaptureFixture, unittest.TestCase):
    def test_launch_arguments_environment_and_cleanup_after_launch_failure(self):
        command = "printf '%s' 'quoted text'; printf error >&2"
        captured = {}

        def fail_to_start(arguments, **options):
            captured["arguments"] = arguments
            captured["options"] = options
            # Locate the temporary file cover, not the earlier system mounts.
            destination = arguments.index(str(self.root / ".env"))
            captured["cover"] = Path(arguments[destination - 1])
            self.assertTrue(captured["cover"].exists())
            raise OSError("Fixture launch failure")

        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-parent-key"}):
            with patch.object(shell_capture.subprocess, "Popen", side_effect=fail_to_start) as launch:
                with self.assertRaisesRegex(OSError, "Fixture launch failure"):
                    shell_capture.capture_shell(command, cwd=str(self.root))
        launch.assert_called_once()
        arguments = captured["arguments"]
        self.assertEqual(arguments[0], shell_sandbox.find_bubblewrap())
        self.assertEqual(arguments[-4:], ["--", "/bin/sh", "-c", command])
        self.assertEqual(arguments.count("--chdir"), 1)
        self.assertEqual(arguments[arguments.index("--chdir") + 1], str(self.root))
        self.assertFalse(captured["options"]["shell"])
        self.assertEqual(captured["options"]["cwd"], "/")
        self.assertEqual(captured["options"]["env"], shell_sandbox.build_shell_environment())
        self.assertNotIn("OPENAI_API_KEY", captured["options"]["env"])
        self.assertFalse(captured["cover"].parent.exists())

    def test_missing_bubblewrap_never_falls_back_to_host_shell(self):
        with patch.object(shell_sandbox, "find_bubblewrap", side_effect=RuntimeError("Missing fixture launcher")):
            with patch.object(shell_capture.subprocess, "Popen") as launch:
                with self.assertRaisesRegex(RuntimeError, "Missing fixture launcher"):
                    shell_capture.capture_shell("printf unsafe", cwd=str(self.root))
        launch.assert_not_called()

    def test_disallowed_link_stops_before_launch(self):
        (self.root / "outside").symlink_to(self.base / "outside.txt")
        with patch.object(shell_capture.subprocess, "Popen") as launch:
            with self.assertRaises(PermissionError):
                shell_capture.capture_shell("printf unsafe", cwd=str(self.root))
        launch.assert_not_called()


class SandboxCaptureRuntimeTests(CaptureFixture, unittest.TestCase):
    def test_command_has_workspace_access_but_no_secrets_or_other_host_files(self):
        code = """
import json, os, socket, sys
from pathlib import Path
Path("created.txt").write_text("Created")
print(json.dumps({
    "secret": Path(".env").read_text(),
    "outside": (Path(sys.argv[1]) / "outside.txt").exists(),
    "key": os.environ.get("OPENAI_API_KEY"),
    "home": os.environ["HOME"],
    "interfaces": [name for index, name in socket.if_nameindex()],
}))
"""
        command = shlex.join(["/usr/bin/python3", "-c", code, str(self.base)])
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-parent-key"}):
            result = shell_capture.capture_shell(command, cwd=str(self.root))
        self.assertEqual(result["returncode"], 0, result["stderr"])
        self.assertEqual(json.loads(result["stdout"]["content"]), {
            "secret": "", "outside": False, "key": None,
            "home": shell_sandbox.SANDBOX_HOME, "interfaces": ["lo"],
        })
        self.assertEqual((self.root / "created.txt").read_text(), "Created")
        self.assertEqual((self.root / ".env").read_text(), "FAKE_TOKEN=fixture-only")

    def test_pipes_quotes_and_redirection_are_interpreted_inside_sandbox(self):
        result = shell_capture.capture_shell(
            "printf '%s' 'hello world' | tr a-z A-Z > result.txt; cat result.txt; printf warning >&2",
            cwd=str(self.root),
        )
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(result["stdout"]["content"], "HELLO WORLD")
        self.assertEqual(result["stderr"]["content"], "warning")
        self.assertEqual((self.root / "result.txt").read_text(), "HELLO WORLD")

    def test_bubblewrap_setup_failure_does_not_execute_command(self):
        original_builder = shell_capture.build_sandbox_base_args

        def invalid_mount(**options):
            arguments = original_builder(**options)
            # This deliberately missing source makes Bubblewrap fail before exec.
            arguments.extend(["--ro-bind", str(self.base / "missing"), "/missing"])
            return arguments

        with patch.object(shell_capture, "build_sandbox_base_args", side_effect=invalid_mount):
            result = shell_capture.capture_shell("printf unsafe > launched.txt", cwd=str(self.root))
        self.assertNotEqual(result["returncode"], 0)
        self.assertFalse((self.root / "launched.txt").exists())
        self.assertFalse(result["timed_out"])
        self.assertIn("bwrap:", result["stderr"]["content"])


if __name__ == "__main__":
    unittest.main()

