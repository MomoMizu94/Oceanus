"""Symlink target policy. Uses temporary fixtures and system-path metadata only."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import shell_sandbox


class SandboxSymlinkTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix='oceanus-link-test-')
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.root = self.base / 'workspace'
        self.root.mkdir()
        self.home = self.base / 'home'
        self.home.mkdir()
        home_patch = patch.object(Path, 'home', return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def test_internal_file_directory_and_root_links_are_allowed(self):
        file_path = self.root / 'ordinary.txt'
        file_path.touch()
        directory = self.root / 'src'
        directory.mkdir()
        for index, target in enumerate([file_path, directory, self.root]):
            link = self.root / f'link-{index}'
            link.symlink_to(target)
            with self.subTest(target=target):
                self.assertEqual(shell_sandbox.validate_workspace_symlink(link, self.root), target)

    def test_relative_link_and_relative_target_use_workspace(self):
        (self.root / 'ordinary.txt').touch()
        (self.root / 'relative-link').symlink_to('ordinary.txt')
        target = shell_sandbox.validate_workspace_symlink(Path('relative-link'), self.root)
        self.assertEqual(target, self.root / 'ordinary.txt')

    def test_internal_link_chain_is_resolved(self):
        target = self.root / 'ordinary.txt'
        target.touch()
        (self.root / 'second').symlink_to('ordinary.txt')
        first = self.root / 'first'
        first.symlink_to('second')
        self.assertEqual(shell_sandbox.validate_workspace_symlink(first, self.root), target)

    def test_system_interpreter_link_is_allowed_without_reading_it(self):
        target = Path('/usr/bin/python3').resolve(strict=True)
        link = self.root / 'python'
        link.symlink_to('/usr/bin/python3')
        with patch.object(Path, 'open', side_effect=AssertionError('No file content reads')):
            self.assertEqual(shell_sandbox.validate_workspace_symlink(link, self.root), target)

    def test_protected_targets_and_link_names_are_rejected(self):
        target = self.root / '.env'
        target.touch()
        directory = self.root / '.ssh'
        directory.mkdir()
        nested = directory / 'ordinary.txt'
        nested.touch()
        ordinary = self.root / 'ordinary.txt'
        ordinary.touch()
        pairs = [('innocent', target), ('directory-link', directory),
                 ('nested-link', nested), ('private.key', ordinary)]
        for name, destination in pairs:
            link = self.root / name
            link.symlink_to(destination)
            with self.subTest(name=name):
                with self.assertRaises(PermissionError):
                    shell_sandbox.validate_workspace_symlink(link, self.root)

    def test_other_host_paths_and_workspace_name_prefixes_are_rejected(self):
        other = self.base / 'workspace-copy'
        other.mkdir()
        instructions = self.home / '.oceanus'
        instructions.mkdir()
        for index, target in enumerate([self.home, other, instructions, Path('/proc'), Path('/etc')]):
            link = self.root / f'outside-{index}'
            link.symlink_to(target)
            with self.subTest(target=target):
                with self.assertRaises(PermissionError):
                    shell_sandbox.validate_workspace_symlink(link, self.root)

    def test_target_under_directory_with_protected_filename_is_rejected(self):
        directory = self.root / '.env.local'
        directory.mkdir()
        target = directory / 'ordinary.txt'
        target.touch()
        link = self.root / 'alias'
        link.symlink_to(target)
        with self.assertRaises(PermissionError):
            shell_sandbox.validate_workspace_symlink(link, self.root)

    def test_path_outside_workspace_or_through_external_parent_is_rejected(self):
        target = self.root / 'ordinary.txt'
        target.touch()
        outside_link = self.base / 'outside-link'
        outside_link.symlink_to(target)
        external_parent = self.root / 'external-parent'
        external_parent.symlink_to(self.base, target_is_directory=True)
        for path in [outside_link, Path('../outside-link'), external_parent / 'outside-link']:
            with self.subTest(path=path):
                with self.assertRaises(PermissionError):
                    shell_sandbox.validate_workspace_symlink(path, self.root)

    def test_non_symlink_and_missing_targets_fail(self):
        ordinary = self.root / 'ordinary.txt'
        ordinary.touch()
        with self.assertRaises(ValueError):
            shell_sandbox.validate_workspace_symlink(ordinary, self.root)
        dangling = self.root / 'dangling'
        dangling.symlink_to(self.root / 'missing')
        with self.assertRaises(FileNotFoundError):
            shell_sandbox.validate_workspace_symlink(dangling, self.root)

    def test_circular_symlinks_fail(self):
        first = self.root / 'first'
        second = self.root / 'second'
        first.symlink_to(second)
        second.symlink_to(first)
        with self.assertRaises((OSError, RuntimeError)):
            shell_sandbox.validate_workspace_symlink(first, self.root)

    def test_pipe_and_hard_link_targets_are_rejected(self):
        pipe = self.root / 'pipe'
        os.mkfifo(pipe)
        file_path = self.root / 'ordinary.txt'
        file_path.touch()
        os.link(file_path, self.root / 'alias.txt')
        for name, target in [('pipe-link', pipe), ('hard-link', file_path)]:
            link = self.root / name
            link.symlink_to(target)
            with self.subTest(target=target):
                with self.assertRaises(PermissionError):
                    shell_sandbox.validate_workspace_symlink(link, self.root)

    def test_symlink_retargeting_is_checked_on_each_call(self):
        target = self.root / 'ordinary.txt'
        target.touch()
        link = self.root / 'link'
        link.symlink_to(target)
        self.assertEqual(shell_sandbox.validate_workspace_symlink(link, self.root), target)
        link.unlink()
        link.symlink_to(self.home)
        with self.assertRaises(PermissionError):
            shell_sandbox.validate_workspace_symlink(link, self.root)

    def test_configured_system_paths_are_used_for_both_mounts_and_link_checks(self):
        paths = ('/usr', '/bin', '/sbin', '/lib', '/lib64')
        self.assertEqual(shell_sandbox.SYSTEM_READ_PATHS, paths)
        with patch.object(shell_sandbox, 'find_bubblewrap', return_value='/usr/bin/bwrap'):
            arguments = shell_sandbox.build_sandbox_base_args()
        mounts = []
        for index, argument in enumerate(arguments):
            if argument == '--ro-bind':
                self.assertEqual(arguments[index + 1], arguments[index + 2])
                mounts.append(arguments[index + 1])
        self.assertEqual(mounts, [path for path in paths if Path(path).is_dir()])
        link = self.root / 'python'
        link.symlink_to('/usr/bin/python3')
        with patch.object(shell_sandbox, 'SYSTEM_READ_PATHS', ()):
            with self.assertRaises(PermissionError):
                shell_sandbox.validate_workspace_symlink(link, self.root)


if __name__ == '__main__':
    unittest.main()
