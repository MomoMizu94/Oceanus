"""File-tool boundary tests. All files are temporary; model responses are mocked."""
from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core.guardrails import resolve_workspace_path
from agent_core.loop import run_agent
from agent_core.tools.files import read_file, write_file


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.root = base / 'workspace'
        self.outside = base / 'workspace-other'
        self.root.mkdir()
        self.outside.mkdir()
        (self.root / 'inside.txt').write_text('Inside', encoding='utf-8')
        (self.outside / 'outside.txt').write_text('Outside', encoding='utf-8')

    def test_allowed_paths_and_new_file(self):
        for path in ['inside.txt', './inside.txt', str(self.root / 'inside.txt')]:
            self.assertEqual(read_file(path, workspace_root=self.root), 'Inside')
        (self.root / 'sub').mkdir()
        self.assertEqual(read_file('sub/../inside.txt', workspace_root=self.root), 'Inside')
        write_file('sub/new.txt', 'New', workspace_root=self.root)
        self.assertEqual((self.root / 'sub/new.txt').read_text(), 'New')

    def test_write_file_refuses_an_existing_file_and_leaves_it_unchanged(self):
        # A model once replaced a whole game this way. Existing files are changed with edit_file.
        with self.assertRaisesRegex(FileExistsError, "edit_file") as refusal:
            write_file('inside.txt', 'Updated', workspace_root=self.root)
        self.assertEqual((self.root / 'inside.txt').read_text(), 'Inside')
        # Another model moved the refused file away with the shell, so the message forbids that too
        self.assertIn("Don't delete, move or rename the existing file", str(refusal.exception))

    def test_write_file_refuses_too_much_text_before_touching_the_disk(self):
        limit = 16_000
        write_file('exact.txt', 'x' * limit, workspace_root=self.root)
        self.assertEqual(len((self.root / 'exact.txt').read_text()), limit)
        with self.assertRaisesRegex(ValueError, "16,000"):
            write_file('too-long.txt', 'x' * (limit + 1), workspace_root=self.root)
        self.assertFalse((self.root / 'too-long.txt').exists())

    def test_outside_paths_never_reach_file_io(self):
        paths = ['../workspace-other/outside.txt', str(self.outside / 'outside.txt')]
        for path in paths:
            with self.subTest(path=path):
                with patch.object(Path, 'read_text') as read:
                    with self.assertRaises(PermissionError):
                        read_file(path, workspace_root=self.root)
                    read.assert_not_called()
                with patch.object(Path, 'write_text') as write:
                    with self.assertRaises(PermissionError):
                        write_file(path, 'Overwrite', workspace_root=self.root)
                    write.assert_not_called()
        with self.assertRaises(PermissionError):
            write_file(str(self.outside / 'new.txt'), 'New', workspace_root=self.root)
        self.assertFalse((self.outside / 'new.txt').exists())
        self.assertEqual((self.outside / 'outside.txt').read_text(), 'Outside')

    def test_symlinks(self):
        (self.root / 'internal-link').symlink_to(self.root / 'inside.txt')
        self.assertEqual(read_file('internal-link', workspace_root=self.root), 'Inside')
        (self.root / 'external-link').symlink_to(self.outside / 'outside.txt')
        (self.root / 'external-dir').symlink_to(self.outside, target_is_directory=True)
        (self.root / 'dangling-link').symlink_to(self.outside / 'new.txt')
        for path in ['external-link', 'external-dir/outside.txt', 'external-dir/new.txt', 'dangling-link']:
            with self.subTest(path=path):
                with self.assertRaises(PermissionError):
                    read_file(path, workspace_root=self.root)
                with self.assertRaises(PermissionError):
                    write_file(path, 'Overwrite', workspace_root=self.root)
        self.assertFalse((self.outside / 'new.txt').exists())
        self.assertEqual((self.outside / 'outside.txt').read_text(), 'Outside')

    def test_explicit_root_and_home_expansion(self):
        with chdir(self.outside):
            self.assertEqual(read_file('inside.txt', workspace_root=self.root), 'Inside')
        with self.assertRaises(PermissionError):
            resolve_workspace_path('~/oceanus-workspace-check.txt', self.root)

    def test_missing_files_and_parent_directory(self):
        with self.assertRaises(FileNotFoundError):
            read_file('missing.txt', workspace_root=self.root)
        with self.assertRaises(FileNotFoundError):
            write_file('missing/new.txt', 'New', workspace_root=self.root)
        self.assertFalse((self.root / 'missing').exists())

    def run_tool(self, name, arguments):
        function = {'name': name, 'arguments': json.dumps(arguments)}
        request = Mock(content=None, tool_calls=[SimpleNamespace(id='call_1', function=SimpleNamespace(**function))])
        request.model_dump.return_value = {
            'role': 'assistant',
            'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': function}],
        }
        reply = Mock(content='Done.', tool_calls=[])
        reply.model_dump.return_value = {'role': 'assistant', 'content': 'Done.'}
        history = []
        with chdir(self.root), patch('agent_core.loop.call_model', side_effect=[request, reply]):
            self.assertEqual(run_agent('Test file tool', conversation_history=history), 'Done.')
        self.assertEqual(history[-2]['role'], 'tool')
        self.assertEqual(history[-2]['tool_call_id'], 'call_1')
        return json.loads(history[-2]['content'])

    def test_loop_passes_root_and_returns_denial(self):
        result = self.run_tool('read_file', {'path': 'inside.txt'})
        self.assertEqual(result, {
            'tool': 'read_file',
            'status': 'success',
            'content': result['content'],
        })
        self.assertEqual(json.loads(result['content']), {
            'path': str(self.root / 'inside.txt'), 'offset': 0,
            'content': 'Inside', 'truncated': False, 'next_offset': None,
        })

        result = self.run_tool('write_file', {
            'path': 'new.txt',
            'content': 'Created',
        })
        self.assertEqual(result['tool'], 'write_file')
        self.assertEqual(result['status'], 'success')
        self.assertEqual((self.root / 'new.txt').read_text(), 'Created')

        for name in ['read_file', 'write_file']:
            args = {'path': '../workspace-other/outside.txt'}
            if name == 'write_file':
                args['content'] = 'Overwrite'

            result = self.run_tool(name, args)
            self.assertEqual(result['tool'], name)
            self.assertEqual(result['status'], 'error')
            self.assertEqual(result['error_type'], 'PermissionError')
            self.assertNotIn('content', result)

        self.assertEqual((self.outside / 'outside.txt').read_text(), 'Outside')

    def test_model_cannot_override_workspace_root(self):
        result = self.run_tool('read_file', {
            'path': str(self.outside / 'outside.txt'),
            'workspace_root': str(self.outside),
        })
        self.assertEqual(result['status'], 'error')
        self.assertEqual(result['error_type'], 'TypeError')
        self.assertNotIn('content', result)
        self.assertNotIn('Outside', result['message'])

    def test_file_contents_do_not_determine_status(self):
        for content in [
            '',
            'PermissionError: access denied.',
            'Quotes " and newline\n日本語',
        ]:
            with self.subTest(content=content):
                (self.root / 'inside.txt').write_text(
                    content, encoding='utf-8'
                )
                result = self.run_tool('read_file', {'path': 'inside.txt'})
                self.assertEqual(result, {
                    'tool': 'read_file',
                    'status': 'success',
                    'content': result['content'],
                })
                self.assertEqual(json.loads(result['content'])['content'], content)


if __name__ == '__main__':
    unittest.main()
