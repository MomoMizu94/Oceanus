"""Workspace root policy without mounting directories or reading their contents."""
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import shell_sandbox


class SandboxWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix='oceanus-root-test-')
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.home = self.base / 'home'
        self.project = self.home / 'projects' / 'demo'
        self.project.mkdir(parents=True)
        self.runtime_home = self.base / 'runtime-home'
        self.runtime_home.mkdir()
        home_patch = patch.object(Path, 'home', return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)
        runtime_patch = patch.object(shell_sandbox, 'SANDBOX_HOME', str(self.runtime_home))
        runtime_patch.start()
        self.addCleanup(runtime_patch.stop)

    def test_project_under_home_and_temporary_project_are_allowed(self):
        temporary_project = self.base / 'temporary-project'
        temporary_project.mkdir()
        for path in [self.project, temporary_project]:
            with self.subTest(path=path):
                self.assertEqual(shell_sandbox.validate_workspace_root(path), path)

    def test_relative_and_tilde_paths_are_resolved(self):
        with chdir(self.home):
            self.assertEqual(shell_sandbox.validate_workspace_root(Path('projects/demo')), self.project)
        with patch.dict('os.environ', {'HOME': str(self.home)}):
            self.assertEqual(shell_sandbox.validate_workspace_root(Path('~/projects/demo')), self.project)

    def test_missing_directory_and_regular_file_are_rejected(self):
        with self.assertRaises(FileNotFoundError):
            shell_sandbox.validate_workspace_root(self.base / 'missing')
        file_path = self.project / 'ordinary.txt'
        file_path.write_text('Fixture', encoding='utf-8')
        with self.assertRaises(NotADirectoryError):
            shell_sandbox.validate_workspace_root(file_path)

    def test_home_and_ancestors_are_rejected(self):
        for path in [self.home, self.base, Path('/')]:
            with self.subTest(path=path):
                with self.assertRaises(PermissionError):
                    shell_sandbox.validate_workspace_root(path)

    def test_system_roots_and_descendants_are_rejected(self):
        for name in ['/usr', '/usr/bin', '/bin', '/sbin', '/lib', '/lib64',
                     '/proc', '/dev', '/sys', '/etc', '/run']:
            path = Path(name)
            if not path.is_dir():
                continue
            with self.subTest(path=path):
                with self.assertRaises(PermissionError):
                    shell_sandbox.validate_workspace_root(path)

    def test_runtime_home_ancestors_and_descendants_are_rejected(self):
        child = self.runtime_home / 'child'
        child.mkdir()
        for path in [self.runtime_home, child, self.base, Path('/tmp')]:
            with self.subTest(path=path):
                with self.assertRaises(PermissionError):
                    shell_sandbox.validate_workspace_root(path)

    def test_sensitive_and_personal_instruction_roots_are_rejected(self):
        for name in ['.ssh', '.env', '.aws', '.oceanus', '.oceanus/nested',
                     '.local/share/oceanus/sessions', '.local/share/oceanus/outputs']:
            path = self.home / name
            path.mkdir(parents=True, exist_ok=True)
            with self.subTest(path=path):
                with self.assertRaises(PermissionError):
                    shell_sandbox.validate_workspace_root(path)

    def test_symlink_to_an_ordinary_project_returns_its_real_path(self):
        alias = self.base / 'project-link'
        alias.symlink_to(self.project, target_is_directory=True)
        self.assertEqual(shell_sandbox.validate_workspace_root(alias), self.project)

    def test_symlink_cannot_hide_a_forbidden_target_or_sensitive_name(self):
        for name, target in [('home-link', self.home), ('system-link', Path('/usr')),
                             ('runtime-link', self.runtime_home), ('.ssh', self.project)]:
            alias = self.base / name
            alias.symlink_to(target, target_is_directory=True)
            with self.subTest(alias=alias):
                with self.assertRaises(PermissionError):
                    shell_sandbox.validate_workspace_root(alias)

    def test_similar_names_are_not_treated_as_children(self):
        for name in ['home-copy', 'runtime-home-copy']:
            path = self.base / name
            path.mkdir()
            self.assertEqual(shell_sandbox.validate_workspace_root(path), path)

    def test_validation_does_not_open_files_scan_contents_or_launch_processes(self):
        with patch.object(Path, 'open', side_effect=AssertionError('Unexpected file read')), patch(
            'os.scandir', side_effect=AssertionError('Unexpected directory scan')
        ), patch('subprocess.Popen', side_effect=AssertionError('Unexpected process')):
            self.assertEqual(shell_sandbox.validate_workspace_root(self.project), self.project)


if __name__ == '__main__':
    unittest.main()
