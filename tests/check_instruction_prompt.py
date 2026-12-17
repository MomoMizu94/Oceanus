"""Personal prompt composition and history refresh, with no model requests."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core import instructions
from agent_core.loop import run_agent
from agent_core.memory.session import load_session, save_session


class InstructionPromptTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.home = Path(self.temporary.name)
        self.path = self.home / '.oceanus' / 'AGENTS.md'
        home_patch = patch.object(instructions.Path, 'home', return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)
        self.base = 'Built-in instructions: require tool approval.'

    def write(self, text):
        self.path.parent.mkdir(exist_ok=True)
        self.path.write_bytes(text.encode('utf-8'))

    def run_turn(self, history):
        prompt = instructions.build_system_prompt(self.base)
        seen = []
        reply = Mock(content='Done.', tool_calls=[])
        reply.model_dump.return_value = {'role': 'assistant', 'content': 'Done.'}

        def model(messages, **kwargs):
            seen.append(deepcopy(messages))
            return reply

        with patch('agent_core.loop.call_model', side_effect=model):
            run_agent('Continue.', system_prompt=prompt, conversation_history=history)
        self.assertEqual(len(seen), 1)
        return seen[0]

    def test_missing_empty_and_whitespace_keep_base_exactly(self):
        self.assertEqual(instructions.build_system_prompt(self.base), self.base)
        for text in ['', ' \t\r\n']:
            with self.subTest(text=text):
                self.write(text)
                self.assertEqual(instructions.build_system_prompt(self.base), self.base)

    def test_built_in_and_personal_text_are_preserved(self):
        personal = '  Prefer named values.\r\nExplain 日本語.\n'
        self.write(personal)
        prompt = instructions.build_system_prompt(self.base)
        self.assertTrue(prompt.startswith(self.base + '\n\n'))
        self.assertTrue(prompt.endswith(personal))
        self.assertEqual(prompt.count(personal), 1)

    def test_source_and_priority_are_explained(self):
        self.write('Prefer short answers.')
        prompt = instructions.build_system_prompt(self.base)
        self.assertIn('~/.oceanus/AGENTS.md', prompt)
        self.assertIn("explicit requests take precedence", prompt)
        self.assertIn('do not override the built-in rules', prompt)
        self.assertIn('operation approvals', prompt)

    def test_changes_and_removal_are_observed_without_accumulation(self):
        self.write('FIRST_PERSONAL_RULE')
        first = instructions.build_system_prompt(self.base)
        self.write('SECOND_PERSONAL_RULE')
        second = instructions.build_system_prompt(self.base)
        self.assertIn('FIRST_PERSONAL_RULE', first)
        self.assertNotIn('FIRST_PERSONAL_RULE', second)
        self.assertEqual(second.count('SECOND_PERSONAL_RULE'), 1)
        self.path.unlink()
        self.assertEqual(instructions.build_system_prompt(self.base), self.base)

    def test_load_errors_propagate(self):
        for error in [PermissionError('Fixture denied'), ValueError('Fixture invalid')]:
            with self.subTest(error=type(error).__name__), patch.object(
                instructions, 'load_personal_instructions', side_effect=error
            ):
                with self.assertRaises(type(error)) as caught:
                    instructions.build_system_prompt(self.base)
                self.assertIs(caught.exception, error)

    def test_fresh_turn_receives_combined_prompt(self):
        self.write('PERSONAL_RULE')
        seen = self.run_turn([])
        self.assertEqual(seen, [
            {'role': 'system', 'content': instructions.build_system_prompt(self.base)},
            {'role': 'user', 'content': 'Continue.'},
        ])

    def test_resumed_history_replaces_old_rules_and_preserves_tool_messages(self):
        self.write('OLD_PERSONAL_RULE')
        history = [
            {'role': 'system', 'content': instructions.build_system_prompt(self.base)},
            {'role': 'user', 'content': 'Read a file.'},
            {'role': 'assistant', 'tool_calls': [{
                'id': 'call_1', 'type': 'function',
                'function': {'name': 'read_file', 'arguments': '{"path":"note.txt"}'},
            }]},
            {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'Saved file contents.'},
            {'role': 'assistant', 'content': 'Finished reading.'},
        ]
        previous = deepcopy(history[1:])
        session_path = self.home / 'session.json'
        save_session(session_path, history)
        self.write('NEW_PERSONAL_RULE')
        resumed = load_session(session_path)
        seen = self.run_turn(resumed)
        self.assertEqual(seen[0]['content'], instructions.build_system_prompt(self.base))
        self.assertNotIn('OLD_PERSONAL_RULE', seen[0]['content'])
        self.assertEqual(seen[1:-1], previous)
        self.assertEqual(sum(message['role'] == 'system' for message in resumed), 1)
        save_session(session_path, resumed)
        self.assertEqual(load_session(session_path), resumed)

    def test_removed_personal_file_restores_base_on_next_turn(self):
        self.write('OLD_PERSONAL_RULE')
        history = []
        self.run_turn(history)
        previous = deepcopy(history[1:])
        self.path.unlink()
        seen = self.run_turn(history)
        self.assertEqual(seen[0], {'role': 'system', 'content': self.base})
        self.assertEqual(seen[1:-1], previous)
        self.assertEqual(sum(message['role'] == 'system' for message in history), 1)


if __name__ == '__main__':
    unittest.main()
