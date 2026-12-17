"""Workspace entry metadata checks. No sandbox launches or secret-file reads."""
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent_core import shell_sandbox


class SandboxEntryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix='oceanus-entry-test-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_ordinary_file_and_directory(self):
        file_path = self.root / 'main.py'
        file_path.write_text('print(1)', encoding='utf-8')
        directory = self.root / 'src'
        directory.mkdir()
        self.assertEqual(shell_sandbox.classify_workspace_entry(file_path), 'file')
        self.assertEqual(shell_sandbox.classify_workspace_entry(directory), 'directory')

    def test_protected_files_use_existing_name_policy(self):
        for name in ['.env', '.ENV.example', 'credentials.json', 'private.key']:
            path = self.root / name
            path.write_text('Fake fixture only.', encoding='utf-8')
            with self.subTest(name=name), patch.object(
                Path, 'open', side_effect=AssertionError('Must not read file contents')
            ):
                self.assertEqual(shell_sandbox.classify_workspace_entry(path), 'protected_file')

    def test_protected_directories_and_files_inside_them(self):
        for name in ['.ssh', '.aws', '.local/share/oceanus/sessions']:
            directory = self.root / name
            directory.mkdir(parents=True)
            file_path = directory / 'ordinary-name.txt'
            file_path.touch()
            with self.subTest(name=name):
                self.assertEqual(shell_sandbox.classify_workspace_entry(directory), 'protected_directory')
                self.assertEqual(shell_sandbox.classify_workspace_entry(file_path), 'protected_file')

        # A directory with a protected filename must also be hidden as a whole.
        # The later tree walk must not descend into protected directories.
        env_directory = self.root / '.env'
        env_directory.mkdir()
        self.assertEqual(shell_sandbox.classify_workspace_entry(env_directory), 'protected_directory')

    def test_symlinks_are_identified_without_following_the_target(self):
        file_path = self.root / 'ordinary.txt'
        file_path.touch()
        protected = self.root / '.env'
        protected.touch()
        for index, target in enumerate([file_path, self.root, self.root / 'missing', protected]):
            link = self.root / f'link-{index}'
            link.symlink_to(target)
            with self.subTest(target=target), patch.object(
                Path, 'resolve', side_effect=AssertionError('Must not resolve symlink targets')
            ), patch.object(Path, 'open', side_effect=AssertionError('Must not open symlink targets')):
                # A symlink classification is not permission to expose its target.
                self.assertEqual(shell_sandbox.classify_workspace_entry(link), 'symlink')

    def test_protected_symlinks_are_rejected_instead_of_followed_for_masking(self):
        target = self.root / 'ordinary.txt'
        target.write_text('Keep this file.', encoding='utf-8')
        for name in ['.env', 'private.key']:
            link = self.root / name
            link.symlink_to(target)
            with self.subTest(name=name):
                with self.assertRaises(PermissionError):
                    shell_sandbox.classify_workspace_entry(link)
        self.assertEqual(target.read_text(encoding='utf-8'), 'Keep this file.')

    def test_hard_linked_files_are_rejected_under_every_name(self):
        original = self.root / '.env'
        original.write_text('Fake fixture.', encoding='utf-8')
        alias = self.root / 'ordinary.txt'
        os.link(original, alias)
        for path in [original, alias]:
            with self.subTest(path=path):
                with self.assertRaises(PermissionError):
                    shell_sandbox.classify_workspace_entry(path)
        self.assertEqual(original.read_text(encoding='utf-8'), 'Fake fixture.')

    def test_named_pipe_is_rejected_without_opening_it(self):
        path = self.root / 'pipe'
        os.mkfifo(path)
        with patch.object(Path, 'open', side_effect=AssertionError('Opening a pipe may block')):
            with self.assertRaises(PermissionError):
                shell_sandbox.classify_workspace_entry(path)

    def test_socket_and_device_metadata_are_rejected(self):
        for mode in [stat.S_IFSOCK, stat.S_IFCHR, stat.S_IFBLK]:
            info = SimpleNamespace(st_mode=mode, st_nlink=1)
            with self.subTest(mode=mode), patch.object(Path, 'lstat', return_value=info):
                with self.assertRaises(PermissionError):
                    shell_sandbox.classify_workspace_entry(self.root / 'special')

    def test_missing_and_uninspectable_entries_are_not_silently_skipped(self):
        path = self.root / 'missing'
        with self.assertRaises(FileNotFoundError):
            shell_sandbox.classify_workspace_entry(path)
        error = PermissionError('Fixture metadata inaccessible')
        with patch.object(Path, 'lstat', side_effect=error):
            with self.assertRaises(PermissionError) as caught:
                shell_sandbox.classify_workspace_entry(path)
        self.assertIs(caught.exception, error)


if __name__ == '__main__':
    unittest.main()
