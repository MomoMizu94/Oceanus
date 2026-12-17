"""Detect root replacement during inspection without launching any command."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import shell_sandbox


class WorkspaceIdentityTests(unittest.TestCase):
    def test_replaced_root_aborts_preparation_and_closes_handle(self):
        with TemporaryDirectory(prefix="oceanus-root-identity-", dir="/tmp") as temporary:
            base = Path(temporary)
            root = base / "workspace"
            root.mkdir()
            outside = base / "outside"
            outside.mkdir()
            real_inspect = shell_sandbox.inspect_workspace
            real_open = os.open
            opened = []

            def record_open(path, flags, *args, **kwargs):
                descriptor = real_open(path, flags, *args, **kwargs)
                if Path(path) == root:
                    opened.append(descriptor)
                return descriptor

            def replace_after_scan(path):
                inspection = real_inspect(path)
                root.rename(base / "original")
                root.symlink_to(outside, target_is_directory=True)
                return inspection

            with patch.object(shell_sandbox.os, "open", side_effect=record_open):
                with patch.object(shell_sandbox, "inspect_workspace", side_effect=replace_after_scan):
                    with self.assertRaises(shell_sandbox.ShellSandboxError):
                        with shell_sandbox.workspace_mount_args(root):
                            self.fail("Changed workspace must not be yielded")
            self.assertEqual(len(opened), 1)
            with self.assertRaises(OSError):
                os.fstat(opened[0])


if __name__ == "__main__":
    unittest.main()

