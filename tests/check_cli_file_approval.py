"""CLI external-file approval checks. No live model or shell calls."""
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core.cli import main
from agent_core.guardrails import approve_file


class CLIFileApprovalTests(unittest.TestCase):
    def test_only_y_approves(self):
        for answer, expected in [('y', True), ('Y', True), (' y ', True), ('', False), ('n', False), ('yes', False)]:
            with self.subTest(answer=answer), patch('builtins.input', return_value=answer), redirect_stdout(StringIO()):
                self.assertIs(approve_file('read', '/example/file.txt'), expected)

    def test_eof_and_unknown_operation_deny(self):
        with patch('builtins.input', side_effect=EOFError), redirect_stdout(StringIO()):
            self.assertFalse(approve_file('write', '/example/file.txt'))
        with patch('builtins.input') as prompt:
            self.assertFalse(approve_file('delete', '/example/file.txt'))
            prompt.assert_not_called()

    def test_write_prompt_describes_operation(self):
        output = StringIO()
        with patch('builtins.input', return_value='n'), redirect_stdout(output):
            approve_file('write', '/example/file.txt')
        self.assertIn('Operation: write', output.getvalue())
        self.assertIn('Resolved path: /example/file.txt', output.getvalue())
        self.assertIn('overwrite its entire contents', output.getvalue())

    def run_cli(self, tool, allow, internal=False, eof=False):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / 'workspace'
            root.mkdir()
            target = (root if internal else base) / 'file.txt'
            # write_file only creates new files, so only a read needs the file to exist first
            if tool != 'write_file':
                target.write_text('Original', encoding='utf-8')
            args = {'path': str(target)}
            if tool == 'write_file':
                args['content'] = 'Changed'
            function = {'name': tool, 'arguments': json.dumps(args)}
            request = Mock(content=None, tool_calls=[SimpleNamespace(id='call_1', function=SimpleNamespace(**function))])
            request.model_dump.return_value = {'role': 'assistant', 'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': function}]}
            reply = Mock(content='Finished.', tool_calls=[])
            reply.model_dump.return_value = {'role': 'assistant', 'content': 'Finished.'}
            tool_results = []
            def model(history, **kwargs):
                if len(history) == 2:
                    return request
                tool_results.append(history[-1]['content'])
                return reply
            output = StringIO()
            with chdir(root), patch('sys.argv', ['oceanus', 'Test task', '--model', 'ollama_chat/qwen2.5:7b']), patch('agent_core.loop.call_model', side_effect=model), patch('builtins.input', return_value='y' if allow else 'n', side_effect=EOFError if eof else None) as prompt, patch('agent_core.tools.shell.capture_shell') as process, redirect_stdout(output):
                main()
            process.assert_not_called()
            self.assertEqual(prompt.call_count, 0 if internal else 1)
            permitted = internal or (allow and not eof)
            if permitted:
                self.assertNotIn('PermissionError', tool_results[0])
                self.assertIn('Original' if tool == 'read_file' else 'Wrote', tool_results[0])
            else:
                self.assertIn('PermissionError', tool_results[0])
                self.assertNotIn('Original', tool_results[0])
            if tool == 'write_file':
                if permitted:
                    self.assertEqual(target.read_text(), 'Changed')
                else:
                    self.assertFalse(target.exists())
            else:
                self.assertEqual(target.read_text(), 'Original')
            if not internal:
                self.assertIn(str(target), output.getvalue())

    def test_cli_external_read_approval_and_denial(self):
        for allow in [False, True]:
            with self.subTest(allow=allow):
                self.run_cli('read_file', allow)

    def test_cli_external_write_approval_and_denial(self):
        for allow in [False, True]:
            with self.subTest(allow=allow):
                self.run_cli('write_file', allow)

    def test_cli_eof_denies_access(self):
        self.run_cli('read_file', True, eof=True)
        self.run_cli('write_file', True, eof=True)

    def test_cli_internal_access_does_not_prompt(self):
        self.run_cli('read_file', False, internal=True)
        self.run_cli('write_file', False, internal=True)


if __name__ == '__main__':
    unittest.main()
