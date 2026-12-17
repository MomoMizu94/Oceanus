"""Probe shell isolation with disposable fixtures, never real credentials."""
import errno
import json
import os
from pathlib import Path
import shlex
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import shell_capture
from agent_core.shell_capture import capture_shell


class SandboxIsolationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix="oceanus-isolation-", dir="/tmp")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.outside = self.base / "outside.txt"
        self.outside.write_text("FAKE_OUTSIDE_SECRET")
        self.secret = self.root / ".env"
        self.secret.write_text("FAKE_WORKSPACE_SECRET")
        private = self.root / ".ssh"
        private.mkdir()
        (private / "note.txt").write_text("FAKE_DIRECTORY_SECRET")

    def run_python(self, source, *arguments):
        command = shlex.join(["/usr/bin/python3", "-S", "-c", source, *map(str, arguments)])
        result = capture_shell(command, cwd=str(self.root), timeout=10)
        self.assertEqual(result["returncode"], 0, result["stderr"]["content"])
        self.assertFalse(result["timed_out"])
        self.assertFalse(result["capture_incomplete"])
        self.assertEqual(result["stderr"]["content"], "")
        return json.loads(result["stdout"]["content"])

    def test_nested_covers_survive_renaming_their_parent_directory(self):
        nested = self.root / "src"
        nested.mkdir()
        (nested / ".env").write_text("FAKE_NESTED_SECRET")
        (nested / ".ssh").mkdir()
        (nested / ".ssh" / "note").write_text("FAKE_NESTED_DIRECTORY_SECRET")
        result = self.run_python("""
import json
from pathlib import Path
folder = Path("src")
try:
    folder.rename("renamed")
except OSError:
    renamed = False
else:
    renamed = True
    folder = Path("renamed")
(folder / "ordinary.txt").write_text("Allowed edit")
print(json.dumps({
    "renamed": renamed,
    "secret": (folder / ".env").read_text(),
    "private_entries": [path.name for path in (folder / ".ssh").iterdir()],
}))
""")
        self.assertEqual(result["secret"], "")
        self.assertEqual(result["private_entries"], [])
        actual = self.root / ("renamed" if result["renamed"] else "src")
        self.assertEqual((actual / ".env").read_text(), "FAKE_NESTED_SECRET")
        self.assertEqual((actual / ".ssh" / "note").read_text(), "FAKE_NESTED_DIRECTORY_SECRET")
        self.assertEqual((actual / "ordinary.txt").read_text(), "Allowed edit")

    def test_new_symlink_and_proc_paths_cannot_reach_outside_fixture(self):
        result = self.run_python("""
import json, sys
from pathlib import Path
outside = Path(sys.argv[1])
Path("new-link").symlink_to(outside)
attempts = [
    outside,
    Path("new-link"),
    Path("/proc/self/root") / outside.relative_to("/"),
    Path("/proc/1/root") / outside.relative_to("/"),
    Path("/proc/self/cwd/../outside.txt"),
]
readable = []
for path in attempts:
    try:
        path.read_text()
    except OSError:
        readable.append(False)
    else:
        readable.append(True)
print(json.dumps(readable))
""", self.outside)
        self.assertEqual(result, [False] * 5)
        self.assertEqual(self.outside.read_text(), "FAKE_OUTSIDE_SECRET")

    def test_even_inheritable_host_file_descriptors_are_closed(self):
        # An open host file must not become a back door around filesystem mounts.
        descriptor = os.open(self.outside, os.O_RDONLY)
        try:
            os.set_inheritable(descriptor, True)
            result = self.run_python("""
import json, os, sys
from pathlib import Path
leaked = []
for path in Path("/proc/self/fd").iterdir():
    try:
        target = os.readlink(path)
    except OSError:
        continue
    if target == sys.argv[1]:
        leaked.append(path.name)
print(json.dumps(leaked))
""", self.outside)
        finally:
            os.close(descriptor)
        self.assertEqual(result, [])

    def test_workspace_handle_cannot_bypass_covers_inside_command(self):
        result = self.run_python("""
import json, os
from pathlib import Path
exposed = []
for descriptor in Path("/proc/self/fd").iterdir():
    try:
        text = (descriptor / ".env").read_text()
    except OSError:
        continue
    if text:
        exposed.append(descriptor.name)
print(json.dumps(exposed))
""")
        self.assertEqual(result, [])

    def test_workspace_replacement_before_launch_cannot_expose_other_directory(self):
        outside_directory = self.base / "replacement"
        outside_directory.mkdir()
        (outside_directory / "note.txt").write_text("FAKE_OUTSIDE_SECRET")
        (self.root / "note.txt").write_text("Original workspace")
        real_launch = shell_capture.subprocess.Popen

        def replace_before_launch(*arguments, **options):
            # Simulate another host process changing the name after inspection.
            self.root.rename(self.base / "original-workspace")
            self.root.symlink_to(outside_directory, target_is_directory=True)
            return real_launch(*arguments, **options)

        with patch.object(shell_capture.subprocess, "Popen", side_effect=replace_before_launch):
            result = capture_shell("cat note.txt", cwd=str(self.root), timeout=10)
        self.assertNotIn("FAKE_OUTSIDE_SECRET", result["stdout"]["content"])
        if result["returncode"] == 0:
            self.assertEqual(result["stdout"]["content"], "Original workspace")
        else:
            # A launcher may reject the changed path instead of mounting the handle.
            self.assertIn("bwrap:", result["stderr"]["content"])

    def test_hard_links_and_replacement_cannot_bypass_covers(self):
        result = self.run_python("""
import json, os
from pathlib import Path
Path("replacement").write_text("Replacement")
Path("replacement-directory").mkdir()
actions = {
    "hard_link": lambda: os.link(".env", "alias"),
    "replace_file": lambda: os.replace("replacement", ".env"),
    "replace_directory": lambda: os.replace("replacement-directory", ".ssh"),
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
        self.assertEqual(self.secret.read_text(), "FAKE_WORKSPACE_SECRET")
        self.assertEqual((self.root / ".ssh" / "note.txt").read_text(), "FAKE_DIRECTORY_SECRET")

    def test_command_cannot_remount_cover_or_create_user_namespace(self):
        result = self.run_python("""
import ctypes, json
from pathlib import Path
libc = ctypes.CDLL(None, use_errno=True)
# MS_REMOUNT | MS_BIND requests a writable remount of the existing file cover.
mount_result = libc.mount(None, b".env", None, 32 | 4096, None)
mount_errno = ctypes.get_errno()
# CLONE_NEWUSER would create a new user namespace if it were permitted.
userns_result = libc.unshare(0x10000000)
userns_errno = ctypes.get_errno()
print(json.dumps({
    "mount_result": mount_result, "mount_errno": mount_errno,
    "userns_result": userns_result, "userns_errno": userns_errno,
    "secret": Path(".env").read_text(),
}))
""")
        self.assertEqual(result["mount_result"], -1)
        self.assertEqual(result["mount_errno"], errno.EPERM)
        self.assertEqual(result["userns_result"], -1)
        # Bubblewrap normally exhausts the namespace limit. Some hosts deny the
        # operation directly instead. Either way, no namespace may be created.
        self.assertIn(result["userns_errno"], (errno.EPERM, errno.ENOSPC))
        self.assertEqual(result["secret"], "")
        self.assertEqual(self.secret.read_text(), "FAKE_WORKSPACE_SECRET")

    def test_host_loopback_service_is_unreachable(self):
        # Listen locally without contacting any external network or service.
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            port = listener.getsockname()[1]
            result = self.run_python("""
import json, socket, sys
with socket.socket() as client:
    client.settimeout(1)
    code = client.connect_ex(("127.0.0.1", int(sys.argv[1])))
print(json.dumps(code))
""", port)
        self.assertNotEqual(result, 0)


if __name__ == "__main__":
    unittest.main()

