"""External file approval checks using temporary files and mocked model replies."""
from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core.loop import run_agent
from agent_core.tools.files import read_file, write_file


class FileApprovalTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.root = base / 'workspace'
        self.root.mkdir()
        self.external = base / 'external.txt'
        self.external.write_text('Original', encoding='utf-8')
        self.path = str(self.external)

    def test_internal_access_needs_no_approval(self):
        approval = Mock(return_value=False)
        write_file('local.txt', 'Local', workspace_root=self.root, on_file_approval=approval)
        self.assertEqual(read_file('local.txt', workspace_root=self.root, on_file_approval=approval), 'Local')
        approval.assert_not_called()

    def test_only_exact_true_allows_access(self):
        for decision in [False, None, 1, 'yes']:
            approval = Mock(return_value=decision)
            with self.subTest(decision=decision):
                with patch.object(Path, 'read_text') as read:
                    with self.assertRaises(PermissionError):
                        read_file(self.path, workspace_root=self.root, on_file_approval=approval)
                    read.assert_not_called()
                with patch.object(Path, 'write_text') as write:
                    with self.assertRaises(PermissionError):
                        write_file(self.path, 'Changed', workspace_root=self.root, on_file_approval=approval)
                    write.assert_not_called()
        with self.assertRaises(PermissionError):
            read_file(self.path, workspace_root=self.root)
        with self.assertRaises(PermissionError):
            write_file(self.path, 'Changed', workspace_root=self.root)
        self.assertEqual(self.external.read_text(), 'Original')

    def test_read_and_write_ask_separately_each_time(self):
        approval = Mock(side_effect=[True, True, False, True])
        for _ in range(2):
            self.assertEqual(read_file(self.path, workspace_root=self.root, on_file_approval=approval), 'Original')
        # write_file only creates new files, so the writes go to a new external file
        new_external = self.external.with_name('external-new.txt')
        new_path = str(new_external)
        with self.assertRaises(PermissionError):
            write_file(new_path, 'Changed', workspace_root=self.root, on_file_approval=approval)
        self.assertFalse(new_external.exists())
        write_file(new_path, 'Changed', workspace_root=self.root, on_file_approval=approval)
        self.assertEqual(new_external.read_text(), 'Changed')
        self.assertEqual([c.args for c in approval.call_args_list], [('read', self.path), ('read', self.path), ('write', new_path), ('write', new_path)])

    def test_new_external_file_requires_approval(self):
        path = self.external.parent / 'new.txt'
        with self.assertRaises(PermissionError):
            write_file(str(path), 'New', workspace_root=self.root)
        self.assertFalse(path.exists())
        approval = Mock(return_value=True)
        write_file(str(path), 'New', workspace_root=self.root, on_file_approval=approval)
        self.assertEqual(path.read_text(), 'New')
        approval.assert_called_once_with('write', str(path))

    def test_symlink_approval_uses_resolved_target(self):
        (self.root / 'link').symlink_to(self.external)
        approval = Mock(return_value=True)
        self.assertEqual(read_file('link', workspace_root=self.root, on_file_approval=approval), 'Original')
        approval.assert_called_once_with('read', self.path)

    def test_target_changed_during_approval_is_rejected(self):
        other = self.external.parent / 'other.txt'
        other.write_text('Other', encoding='utf-8')
        def change_target(operation, path):
            # Only a file created by this test is removed.
            self.external.unlink()
            self.external.symlink_to(other)
            return True
        with self.assertRaisesRegex(PermissionError, 'Path changed'):
            write_file(self.path, 'Changed', workspace_root=self.root, on_file_approval=change_target)
        self.assertEqual(other.read_text(), 'Other')

    def run_external_read(self, approval, history, stop=None, extra=None):
        args = {'path': self.path, **(extra or {})}
        function = {'name': 'read_file', 'arguments': json.dumps(args)}
        request = Mock(content=None, tool_calls=[SimpleNamespace(id='call_1', function=SimpleNamespace(**function))])
        request.model_dump.return_value = {'role': 'assistant', 'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': function}]}
        reply = Mock(content='Done.', tool_calls=[])
        reply.model_dump.return_value = {'role': 'assistant', 'content': 'Done.'}
        with chdir(self.root), patch('agent_core.loop.call_model', side_effect=[request, reply]) as model:
            answer = run_agent('Read the external file.', conversation_history=history, on_file_approval=approval, should_cancel=stop.is_set if stop else None)
        return answer, model.call_count

    def test_history_does_not_grant_or_deny_future_access(self):
        history = []
        approval = Mock(side_effect=[False, True, False])
        for expected in ['PermissionError', 'Original', 'PermissionError']:
            answer, calls = self.run_external_read(approval, history)
            self.assertEqual(answer, 'Done.')
            self.assertEqual(calls, 2)
            self.assertIn(expected, history[-2]['content'])
            history = json.loads(json.dumps(history))
        self.assertEqual(approval.call_count, 3)

    def test_cancel_during_approval_prevents_read(self):
        stop = Event()
        def cancel_then_approve(operation, path):
            stop.set()
            return True
        history = []
        with patch.object(Path, 'open') as read:
            answer, calls = self.run_external_read(cancel_then_approve, history, stop)
            read.assert_not_called()
        self.assertEqual(answer, 'Task cancelled.')
        self.assertEqual(calls, 1)
        self.assertEqual(history[-1]['tool_call_id'], 'call_1')
        self.assertIn('PermissionError', history[-1]['content'])

    def test_model_cannot_supply_approval_callback(self):
        approval = Mock(return_value=True)
        history = []
        self.run_external_read(approval, history, extra={'on_file_approval': True})
        approval.assert_not_called()
        self.assertIn('TypeError', history[-2]['content'])


if __name__ == '__main__':
    unittest.main()
