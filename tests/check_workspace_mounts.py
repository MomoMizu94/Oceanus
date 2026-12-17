"""Workspace mounts use fake secrets in temporary directories, never real credentials."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import shell_sandbox


class WorkspaceMountFixture:
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix="oceanus-mount-test-", dir="/tmp")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.secret = self.root / ".env"
        self.secret.write_text("FAKE_TOKEN=fixture-only\n")
        self.private = self.root / ".ssh"
        self.private.mkdir()
        (self.private / "note.txt").write_text("Fake private fixture.")
        (self.root / "ordinary.txt").write_text("Before")
        (self.base / "outside.txt").write_text("Outside fixture.")

    def assert_originals_unchanged(self):
        self.assertEqual(self.secret.read_text(), "FAKE_TOKEN=fixture-only\n")
        self.assertEqual((self.private / "note.txt").read_text(), "Fake private fixture.")


class WorkspaceMountTests(WorkspaceMountFixture, unittest.TestCase):
    def test_mount_order_and_placeholder_lifetime(self):
        # The workspace comes first. Later mounts cover its protected entries.
        with shell_sandbox.workspace_mount_args(self.root) as workspace:
            arguments = workspace["arguments"]
            root_fd, = workspace["pass_fds"]
            self.assertEqual(arguments[:3], ["--bind-fd", str(root_fd), str(self.root)])
            self.assertEqual(os.fstat(root_fd).st_ino, self.root.stat().st_ino)
            masks = {}
            for index, argument in enumerate(arguments):
                if argument == "--ro-bind":
                    masks[arguments[index + 2]] = Path(arguments[index + 1])
            self.assertEqual(set(masks), {str(self.secret), str(self.private)})
            empty_file = masks[str(self.secret)]
            empty_directory = masks[str(self.private)]
            self.assertEqual(empty_file.read_bytes(), b"")
            self.assertEqual(list(empty_directory.iterdir()), [])
            self.assertFalse(empty_file.is_relative_to(self.root))
            self.assertNotIn("--chdir", arguments)
        self.assertFalse(empty_file.parent.exists())
        with self.assertRaises(OSError):
            os.fstat(root_fd)
        self.assert_originals_unchanged()

    def test_placeholders_are_removed_when_the_caller_fails(self):
        with self.assertRaisesRegex(RuntimeError, "Fixture failure"):
            with shell_sandbox.workspace_mount_args(self.root) as workspace:
                arguments = workspace["arguments"]
                root_fd, = workspace["pass_fds"]
                source = Path(arguments[arguments.index("--ro-bind") + 1])
                raise RuntimeError("Fixture failure")
        self.assertFalse(source.parent.exists())
        with self.assertRaises(OSError):
            os.fstat(root_fd)
        self.assert_originals_unchanged()

    def test_base_arguments_accept_one_explicit_working_directory(self):
        arguments = shell_sandbox.build_sandbox_base_args(working_directory=str(self.root))
        self.assertEqual(arguments.count("--chdir"), 1)
        self.assertEqual(arguments[arguments.index("--chdir") + 1], str(self.root))

    def test_preparation_does_not_read_protected_contents(self):
        # Creating an empty placeholder is allowed; opening a protected fixture is not.
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            if path == self.secret or path.is_relative_to(self.private):
                raise AssertionError("Setup must not read protected contents")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", guarded_open):
            with shell_sandbox.workspace_mount_args(self.root):
                pass

    def test_external_link_fails_before_placeholders_are_created(self):
        (self.root / "external").symlink_to(self.base / "outside.txt")
        with patch.object(shell_sandbox, "TemporaryDirectory") as temporary:
            with self.assertRaises(PermissionError):
                with shell_sandbox.workspace_mount_args(self.root):
                    self.fail("The invalid workspace must not be yielded")
        temporary.assert_not_called()

    def test_changed_protected_entry_aborts_setup(self):
        original_inspect = shell_sandbox.inspect_workspace

        def changed_after_inspection(root):
            inspection = original_inspect(root)
            self.secret.unlink()
            self.secret.symlink_to(self.root / "ordinary.txt")
            return inspection

        with patch.object(shell_sandbox, "inspect_workspace", side_effect=changed_after_inspection):
            with self.assertRaises(PermissionError):
                with shell_sandbox.workspace_mount_args(self.root):
                    self.fail("A changed entry must stop preparation")


class WorkspaceMountRuntimeTests(WorkspaceMountFixture, unittest.TestCase):
    def run_inside(self, code):
        with shell_sandbox.workspace_mount_args(self.root) as workspace:
            arguments = shell_sandbox.build_sandbox_base_args(working_directory=str(self.root))
            arguments.extend(workspace["arguments"])
            arguments.extend(["--", "/usr/bin/python3", "-S", "-c", code, str(self.base)])
            result = subprocess.run(
                arguments, cwd="/", env=shell_sandbox.build_shell_environment(),
                pass_fds=workspace["pass_fds"],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return json.loads(result.stdout)

    def test_workspace_writes_persist_and_protected_contents_are_hidden(self):
        result = self.run_inside("""
import json, os, sys
from pathlib import Path
Path("ordinary.txt").write_text("After")
Path("created.txt").write_text("Created")
print(json.dumps({
    "cwd": os.getcwd(),
    "secret": Path(".env").read_text(),
    "private_entries": [path.name for path in Path(".ssh").iterdir()],
    "outside_visible": (Path(sys.argv[1]) / "outside.txt").exists(),
    "file_read_only": bool(os.statvfs(".env").f_flag & os.ST_RDONLY),
    "directory_read_only": bool(os.statvfs(".ssh").f_flag & os.ST_RDONLY),
}))
""")
        self.assertEqual(result["cwd"], str(self.root))
        self.assertEqual(result["secret"], "")
        self.assertEqual(result["private_entries"], [])
        self.assertFalse(result["outside_visible"])
        self.assertTrue(result["file_read_only"])
        self.assertTrue(result["directory_read_only"])
        self.assertEqual((self.root / "ordinary.txt").read_text(), "After")
        self.assertEqual((self.root / "created.txt").read_text(), "Created")
        self.assert_originals_unchanged()

    def test_masks_cannot_be_written_removed_renamed_or_replaced(self):
        result = self.run_inside("""
import json
from pathlib import Path
actions = {
    "write_file": lambda: Path(".env").write_text("Changed"),
    "unlink_file": lambda: Path(".env").unlink(),
    "rename_file": lambda: Path(".env").rename("moved"),
    "chmod_file": lambda: Path(".env").chmod(0o777),
    "write_directory": lambda: Path(".ssh/new").write_text("Changed"),
    "remove_directory": lambda: Path(".ssh").rmdir(),
    "rename_directory": lambda: Path(".ssh").rename("moved-dir"),
    "chmod_directory": lambda: Path(".ssh").chmod(0o777),
}
blocked = {}
for name, action in actions.items():
    try:
        action()
    except OSError:
        blocked[name] = True
    else:
        blocked[name] = False
print(json.dumps(blocked))
""")
        self.assertTrue(all(result.values()), result)
        self.assert_originals_unchanged()

    def test_directory_alias_and_child_process_still_see_masks(self):
        (self.root / "alias").symlink_to(self.root, target_is_directory=True)
        (self.root / "python").symlink_to("/usr/bin/python3")
        result = self.run_inside("""
import json, subprocess
from pathlib import Path
child = subprocess.run(
    ["./python", "-S", "-c",
     "from pathlib import Path; print(repr(Path('alias/.env').read_text()))"],
    check=True, capture_output=True, text=True,
)
print(json.dumps({
    "child": child.stdout.strip(),
    "alias_private": list(Path("alias/.ssh").iterdir()),
}))
""")
        self.assertEqual(result, {"child": "''", "alias_private": []})
        self.assert_originals_unchanged()


if __name__ == "__main__":
    unittest.main()

