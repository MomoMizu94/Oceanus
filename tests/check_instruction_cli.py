"""CLI personal instructions with fake homes, saved sessions, and mocked models."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.resources import files
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest
from unittest.mock import Mock, patch

from agent_core import cli, instructions
from agent_core.memory.session import load_session, save_session
from agent_core.permissions import PermissionMode, permission_instructions
from tests.skill_catalog import built_in_catalog


def setUpModule():
    # Keep the user's installed skills out of the expected prompt; only built-in skills are listed
    patcher = patch.dict(os.environ, {"OCEANUS_SKILL_DIRS": ""})
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class InstructionCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.home = Path(self.temporary.name)
        self.personal = self.home / '.oceanus' / 'AGENTS.md'
        self.session = self.home / 'session.json'
        home_patch = patch.object(Path, 'home', return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)
        self.base = files('agents.coding').joinpath('system_prompt.md').read_text(encoding='utf-8')
        self.permission_text = built_in_catalog() + permission_instructions(PermissionMode.ASK)

    def write(self, data):
        self.personal.parent.mkdir(exist_ok=True)
        self.personal.write_bytes(data)

    def run_cli(self, *options):
        seen = []
        reply = Mock(content='Done.', tool_calls=[])
        reply.model_dump.return_value = {'role': 'assistant', 'content': 'Done.'}

        def model(messages, **kwargs):
            seen.append(deepcopy(messages))
            self.assertEqual(kwargs['allowed_tools'], frozenset())
            return reply

        argv = ['oceanus', 'Explain this project.', '--no-tools', *options]
        with patch('sys.argv', argv), patch('agent_core.loop.call_model', side_effect=model), patch(
            'builtins.input', side_effect=AssertionError('Instructions need no approval')
        ), redirect_stdout(StringIO()):
            cli.main()
        self.assertEqual(len(seen), 1)
        return seen[0]

    def test_absent_personal_file_keeps_builtin_prompt(self):
        seen = self.run_cli()
        self.assertEqual(seen[0], {'role': 'system', 'content': self.base + self.permission_text})
        self.assertFalse(self.personal.exists())

    def test_personal_instructions_are_sent_and_saved_without_approval(self):
        self.write('Prefer named values.\nExplain ä.\n'.encode('utf-8'))
        expected = instructions.build_system_prompt(self.base) + self.permission_text
        seen = self.run_cli('--save', str(self.session))
        self.assertEqual(seen[0], {'role': 'system', 'content': expected})
        saved = load_session(self.session)
        self.assertEqual(saved[0], seen[0])
        self.assertEqual(saved[-1], {'role': 'assistant', 'content': 'Done.'})

    def test_resume_reloads_changes_and_removal_without_erasing_conversation(self):
        self.write(b'OLD_PERSONAL_RULE')
        self.run_cli('--save', str(self.session))
        for contents in [b'NEW_PERSONAL_RULE', None]:
            with self.subTest(contents=contents):
                previous = load_session(self.session)[1:]
                if contents is None:
                    self.personal.unlink()
                else:
                    self.write(contents)
                expected = instructions.build_system_prompt(self.base) + self.permission_text
                seen = self.run_cli('--resume', str(self.session), '--save', str(self.session))
                self.assertEqual(seen[0], {'role': 'system', 'content': expected})
                self.assertNotIn('OLD_PERSONAL_RULE', seen[0]['content'])
                self.assertEqual(seen[1:-1], previous)
                saved = load_session(self.session)
                self.assertEqual(saved[0], seen[0])
                self.assertEqual(sum(message['role'] == 'system' for message in saved), 1)

    def assert_load_failure(self):
        original = [{'role': 'system', 'content': 'Saved instructions.'}]
        save_session(self.session, original, workspace=Path.cwd())
        original_bytes = self.session.read_bytes()
        errors = StringIO()
        argv = ['oceanus', 'Continue.', '--resume', str(self.session), '--save', str(self.session)]
        with patch('sys.argv', argv), patch('agent_core.cli.run_agent') as agent, patch(
            'agent_core.loop.save_recovery_checkpoint'
        ) as save, redirect_stdout(StringIO()), redirect_stderr(errors):
            with self.assertRaises(SystemExit) as caught:
                cli.main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("Could not load instructions", errors.getvalue())
        agent.assert_not_called()
        save.assert_not_called()
        self.assertEqual(self.session.read_bytes(), original_bytes)
        return errors.getvalue()

    def test_invalid_personal_files_stop_before_agent_or_save(self):
        for data in [b'\xff', b'bad\x00instructions', b'x' * (instructions.MAX_INSTRUCTION_BYTES + 1)]:
            with self.subTest(size=len(data)):
                self.write(data)
                errors = self.assert_load_failure()
                self.assertIn(str(self.personal), errors)

    def test_unreadable_personal_file_stops_before_agent_or_save(self):
        real_open = Path.open

        def open_fixture(path, *args, **kwargs):
            if path == self.personal:
                raise PermissionError('Fixture instructions are unreadable')
            return real_open(path, *args, **kwargs)

        with patch.object(Path, 'open', new=open_fixture):
            errors = self.assert_load_failure()
        self.assertIn('Fixture instructions are unreadable', errors)


if __name__ == '__main__':
    unittest.main()
