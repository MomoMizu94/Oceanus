"""Current prompts on fresh and resumed sessions. No live model calls."""
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.resources import files
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest
from unittest.mock import Mock, patch

from agent_core.cli import main
from agent_core.loop import run_agent
from agent_core.memory.session import load_session, save_session
from tests.skill_catalog import built_in_catalog


def setUpModule():
    # Keep the user's installed skills out of the expected prompt; only built-in skills are listed
    patcher = patch.dict(os.environ, {"OCEANUS_SKILL_DIRS": ""})
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class SessionPromptTests(unittest.TestCase):
    def test_cli_uses_shared_turn_default_and_preserves_explicit_override(self):
        with TemporaryDirectory() as directory:
            for arguments, expected in (([], 30), (["--max-turns", "7"], 7)):
                with self.subTest(arguments=arguments):
                    argv = ["oceanus", "Explain.", *arguments]
                    with patch("agent_core.instructions.Path.home", return_value=Path(directory)), patch(
                        "sys.argv", argv
                    ), patch("agent_core.cli.run_agent", return_value="Done.") as run, redirect_stdout(StringIO()):
                        main()
                    self.assertEqual(run.call_args.kwargs["max_turns"], expected)

    def run_turn(self, history, prompt, task='Continue.'):
        reply = Mock(content='Done.', tool_calls=[])
        reply.model_dump.return_value = {'role': 'assistant', 'content': 'Done.'}
        seen = []

        def model(messages, **kwargs):
            seen.append(deepcopy(messages))
            return reply

        with patch('agent_core.loop.call_model', side_effect=model):
            answer = run_agent(task, system_prompt=prompt, conversation_history=history)
        self.assertEqual(answer, 'Done.')
        self.assertEqual(len(seen), 1)
        return seen[0]

    def test_fresh_session_receives_supplied_prompt(self):
        history = []
        seen = self.run_turn(history, 'Current instructions.')
        self.assertEqual(seen, [
            {'role': 'system', 'content': 'Current instructions.'},
            {'role': 'user', 'content': 'Continue.'},
        ])

    def test_resumed_session_replaces_old_leading_prompt(self):
        history = [
            {'role': 'system', 'content': 'Old instructions.'},
            {'role': 'user', 'content': 'Earlier task.'},
            {'role': 'assistant', 'content': 'Earlier answer.'},
        ]
        previous_messages = deepcopy(history[1:])
        seen = self.run_turn(history, 'Current instructions.')
        self.assertEqual(seen[0], {'role': 'system', 'content': 'Current instructions.'})
        self.assertEqual(seen[1:3], previous_messages)
        self.assertEqual(history[0], seen[0])

    def test_history_without_a_leading_prompt_gets_one(self):
        history = [{'role': 'user', 'content': 'Earlier task.'}]
        previous_messages = deepcopy(history)
        seen = self.run_turn(history, 'Current instructions.')
        self.assertEqual(seen[0], {'role': 'system', 'content': 'Current instructions.'})
        self.assertEqual(seen[1:2], previous_messages)

    def test_repeated_turns_do_not_accumulate_system_messages(self):
        history = []
        self.run_turn(history, 'First instructions.', task='First task.')
        self.run_turn(history, 'Updated instructions.', task='Second task.')
        self.assertEqual([message for message in history if message['role'] == 'system'], [
            {'role': 'system', 'content': 'Updated instructions.'},
        ])
        self.assertEqual([message['content'] for message in history if message['role'] == 'user'],
                         ['First task.', 'Second task.'])

    def test_no_supplied_prompt_preserves_existing_instructions(self):
        history = [{'role': 'system', 'content': 'Keep these instructions.'}]
        seen = self.run_turn(history, '')
        self.assertEqual(seen[0], {'role': 'system', 'content': 'Keep these instructions.'})

    def test_prompt_update_preserves_saved_tool_messages(self):
        history = [{'role': 'system', 'content': 'Old instructions.'}]
        contents = [
            'Legacy plain-text file contents.',
            json.dumps({'tool': 'read_file', 'status': 'success',
                        'content': 'PermissionError: access denied.\n日本語'}),
        ]
        for index, content in enumerate(contents):
            call_id = f'call_{index}'
            history.extend([
                {'role': 'user', 'content': 'Read the file.'},
                {'role': 'assistant', 'tool_calls': [{
                    'id': call_id, 'type': 'function',
                    'function': {'name': 'read_file', 'arguments': '{"path":"note.txt"}'},
                }]},
                {'role': 'tool', 'tool_call_id': call_id, 'content': content},
                {'role': 'assistant', 'content': 'Read finished.'},
            ])
        previous_messages = deepcopy(history[1:])
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'session.json'
            save_session(path, history)
            resumed = load_session(path)
            seen = self.run_turn(resumed, 'Current instructions.')
            self.assertEqual(seen[0]['content'], 'Current instructions.')
            self.assertEqual(seen[1:-1], previous_messages)
            # Loading and running do not overwrite the file without an explicit save.
            self.assertEqual(load_session(path), history)
            save_session(path, resumed)
            self.assertEqual(load_session(path), resumed)

    def test_cli_resume_sends_current_prompt_and_saves_it(self):
        from agent_core.permissions import PermissionMode, permission_instructions
        current_prompt = files('agents.coding').joinpath('system_prompt.md').read_text(encoding='utf-8')
        current_prompt += built_in_catalog() + permission_instructions(PermissionMode.ASK)
        old_history = [
            {'role': 'system', 'content': 'Outdated saved instructions.'},
            {'role': 'user', 'content': 'Earlier task.'},
            {'role': 'assistant', 'content': 'Earlier answer.'},
        ]
        reply = Mock(content='Done.', tool_calls=[])
        reply.model_dump.return_value = {'role': 'assistant', 'content': 'Done.'}
        seen = []

        def model(messages, **kwargs):
            seen.append(deepcopy(messages))
            return reply

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'session.json'
            save_session(path, old_history)
            argv = ['oceanus', 'Continue.', '--resume', str(path), '--save', str(path),
                    '--workspace', str(Path.cwd())]
            with patch('agent_core.instructions.Path.home', return_value=Path(directory)), patch('sys.argv', argv), patch('agent_core.loop.call_model', side_effect=model), redirect_stdout(StringIO()):
                main()
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0][0], {'role': 'system', 'content': current_prompt})
            self.assertEqual(seen[0][1:-1], old_history[1:])
            saved = load_session(path)
            self.assertEqual(saved[0]['content'], current_prompt)
            self.assertEqual(saved[1:3], old_history[1:])


if __name__ == '__main__':
    unittest.main()
