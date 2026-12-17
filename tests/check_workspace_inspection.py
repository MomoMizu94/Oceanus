"""Bounded sandbox preparation scan. No model requests or sandbox launches."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import shell_sandbox


class WorkspaceInspectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix='oceanus-inspection-')
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.home = self.base / 'home'
        self.home.mkdir()
        self.root = self.base / 'workspace'
        self.root.mkdir()
        home_patch = patch.object(Path, 'home', return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def test_empty_workspace_returns_resolved_root_and_empty_lists(self):
        result = shell_sandbox.inspect_workspace(self.root)
        self.assertEqual(result, {'root': self.root, 'protected_files': [],
                                  'protected_directories': [], 'symlinks': []})

    def test_nested_paths_are_collected_without_reading_contents(self):
        nested = self.root / 'src' / 'nested'
        nested.mkdir(parents=True)
        (self.root / '.env').touch()
        (nested / 'private.key').touch()
        (nested / 'ordinary.py').touch()
        protected_directory = self.root / '.ssh'
        protected_directory.mkdir()
        (protected_directory / 'secret.txt').touch()
        link = self.root / 'nested-link'
        link.symlink_to(nested, target_is_directory=True)
        real_scandir = os.scandir
        scanned = []

        def observe_scan(path):
            scanned.append(Path(path))
            if Path(path) == protected_directory:
                raise AssertionError('Protected directories must not be entered')
            return real_scandir(path)

        with patch.object(Path, 'open', side_effect=AssertionError('No content reads')), patch.object(
            shell_sandbox.os, 'scandir', side_effect=observe_scan
        ):
            result = shell_sandbox.inspect_workspace(self.root)
        self.assertEqual(result['protected_files'], [self.root / '.env', nested / 'private.key'])
        self.assertEqual(result['protected_directories'], [protected_directory])
        self.assertEqual(result['symlinks'], [link])
        self.assertEqual(set(scanned), {self.root, self.root / 'src', nested})

    def test_generated_and_hidden_directories_are_not_excluded_from_inspection(self):
        expected = []
        for name in ['.git', '.venv', 'node_modules', 'build']:
            directory = self.root / name
            directory.mkdir()
            path = directory / '.env'
            path.touch()
            expected.append(path)
        self.assertEqual(shell_sandbox.inspect_workspace(self.root)['protected_files'], sorted(expected))

    def test_symlink_cycles_and_external_targets_are_collected_without_traversal(self):
        outside = self.base / 'outside'
        outside.mkdir()
        (outside / '.env').touch()
        for name, target in [('cycle', self.root), ('external', outside),
                             ('dangling', self.base / 'missing')]:
            (self.root / name).symlink_to(target)
        result = shell_sandbox.inspect_workspace(self.root)
        self.assertEqual(result['symlinks'], [self.root / name for name in ['cycle', 'dangling', 'external']])
        self.assertEqual(result['protected_files'], [])

    def test_entry_budget_accepts_boundary_and_rejects_next_entry(self):
        for name in ['a.txt', 'b.txt']:
            (self.root / name).touch()
        with patch.object(shell_sandbox, 'MAX_WORKSPACE_ENTRIES', 2):
            shell_sandbox.inspect_workspace(self.root)
            (self.root / 'c.txt').touch()
            with self.assertRaises(ValueError):
                shell_sandbox.inspect_workspace(self.root)

    def test_entry_budget_is_shared_across_directories(self):
        nested = self.root / 'src'
        nested.mkdir()
        (nested / 'a.txt').touch()
        (nested / 'b.txt').touch()
        with patch.object(shell_sandbox, 'MAX_WORKSPACE_ENTRIES', 2):
            with self.assertRaises(ValueError):
                shell_sandbox.inspect_workspace(self.root)

    def test_depth_counts_subdirectories_and_fails_instead_of_skipping(self):
        nested = self.root / 'src'
        nested.mkdir()
        (nested / '.env').touch()
        with patch.object(shell_sandbox, 'MAX_WORKSPACE_DEPTH', 1):
            self.assertEqual(shell_sandbox.inspect_workspace(self.root)['protected_files'], [nested / '.env'])
            (nested / 'too-deep').mkdir()
            with self.assertRaises(ValueError):
                shell_sandbox.inspect_workspace(self.root)

    def test_unreadable_directory_aborts_the_scan(self):
        error = PermissionError('Fixture directory unreadable')
        with patch.object(shell_sandbox.os, 'scandir', side_effect=error):
            with self.assertRaises(PermissionError) as caught:
                shell_sandbox.inspect_workspace(self.root)
        self.assertIs(caught.exception, error)

    def test_entry_disappearing_during_inspection_aborts_the_scan(self):
        path = self.root / 'ordinary.txt'
        path.touch()
        real_classify = shell_sandbox.classify_workspace_entry

        def remove_before_inspection(target):
            if target == path:
                target.unlink()
            return real_classify(target)

        with patch.object(shell_sandbox, 'classify_workspace_entry', side_effect=remove_before_inspection):
            with self.assertRaises(FileNotFoundError):
                shell_sandbox.inspect_workspace(self.root)

    def test_queued_directory_replaced_by_symlink_is_rejected_before_scan(self):
        child = self.root / 'src'
        child.mkdir()
        outside = self.base / 'outside'
        outside.mkdir()
        real_classify = shell_sandbox.classify_workspace_entry

        def replace_after_classification(path):
            kind = real_classify(path)
            if path == child and kind == 'directory':
                child.rmdir()
                child.symlink_to(outside, target_is_directory=True)
            return kind

        with patch.object(shell_sandbox, 'classify_workspace_entry', side_effect=replace_after_classification):
            with self.assertRaises(PermissionError):
                shell_sandbox.inspect_workspace(self.root)

    def test_special_files_and_hard_links_abort_instead_of_being_skipped(self):
        pipe = self.root / 'pipe'
        os.mkfifo(pipe)
        with self.assertRaises(PermissionError):
            shell_sandbox.inspect_workspace(self.root)
        pipe.unlink()
        original = self.root / '.env'
        original.touch()
        os.link(original, self.root / 'alias.txt')
        with self.assertRaises(PermissionError):
            shell_sandbox.inspect_workspace(self.root)

    def test_invalid_workspace_is_rejected_before_scanning(self):
        with patch.object(shell_sandbox.os, 'scandir') as scan:
            with self.assertRaises(PermissionError):
                shell_sandbox.inspect_workspace(self.home)
        scan.assert_not_called()


if __name__ == '__main__':
    unittest.main()
