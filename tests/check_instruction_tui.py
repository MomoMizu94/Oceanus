"""Personal instructions through Textual's real worker and mocked model calls."""
import asyncio
from contextlib import chdir
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest
from unittest.mock import Mock, patch

from agent_core.prompt_editor import PromptEditor
from agent_core.permissions import permission_instructions, PermissionMode
from textual.widgets import Select

from agent_core.instructions import build_system_prompt
from agent_core.memory.session import load_session, save_session
from agent_core.tui import OceanusApp
from tests.skill_catalog import built_in_catalog


async def until(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


def setUpModule():
    # Keep the user's installed skills out of the expected prompt; only built-in skills are listed
    patcher = patch.dict(os.environ, {"OCEANUS_SKILL_DIRS": ""})
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class InstructionTUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.home = Path(self.temporary.name)
        workspace = self.home / 'project'
        workspace.mkdir()
        self.enterContext(chdir(workspace))
        self.personal = self.home / '.oceanus' / 'AGENTS.md'
        home_patch = patch.object(Path, 'home', return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)
        discovery_patch = patch('agent_core.tui.list_ollama_models', return_value=[])
        discovery_patch.start()
        self.addCleanup(discovery_patch.stop)
        self.seen = []

    def write(self, data):
        self.personal.parent.mkdir(exist_ok=True)
        self.personal.write_bytes(data)

    def model(self, messages, **kwargs):
        self.seen.append(deepcopy(messages))
        reply = Mock(content='Done.', tool_calls=[])
        reply.model_dump.return_value = {'role': 'assistant', 'content': 'Done.'}
        return reply

    async def submit(self, app, pilot):
        task_input = app.query_one('#task-input', PromptEditor)
        task_input.focus()
        task_input.text = 'Continue the task.'
        await pilot.press('enter')
        await until(lambda: not app.busy)
        await app.workers.wait_for_complete()
        self.assertFalse(task_input.disabled)
        self.assertFalse(app.query_one('#model-select', Select).disabled)
        self.assertIs(app.focused, task_input)
        self.assertEqual(len(app.screen_stack), 1)

    async def test_reload_errors_removal_and_recovery_in_same_app(self):
        with patch('agent_core.loop.call_model', side_effect=self.model) as model:
            app = OceanusApp()
            base_prompt = app.coding_prompt
            with patch.object(app, 'write_message', wraps=app.write_message) as display:
                async with app.run_test(size=(100, 35)) as pilot:
                    await until(lambda: not app.query_one('#task-input', PromptEditor).disabled)
                    await self.submit(app, pilot)
                    self.assertEqual(self.seen[-1][0]['content'], base_prompt + built_in_catalog() + permission_instructions(PermissionMode.ASK))

                    for data in [b'FIRST_PERSONAL_RULE', b'SECOND_PERSONAL_RULE']:
                        self.write(data)
                        await self.submit(app, pilot)
                        self.assertEqual(self.seen[-1][0]['content'], build_system_prompt(base_prompt) + built_in_catalog() + permission_instructions(PermissionMode.ASK))
                        self.assertEqual(app.coding_prompt, base_prompt)

                    saved_bytes = app.session_path.read_bytes()
                    previous = deepcopy(app.conversation_history)
                    calls = model.call_count
                    for data in [b'bad\xff', b'bad\x00instructions', b'x' * (64 * 1024 + 1)]:
                        with self.subTest(size=len(data)):
                            self.write(data)
                            display.reset_mock()
                            await self.submit(app, pilot)
                            self.assertEqual(model.call_count, calls)
                            self.assertEqual(app.conversation_history, previous)
                            self.assertEqual(app.session_path.read_bytes(), saved_bytes)
                            errors = [call.args[0] for call in display.call_args_list
                                      if call.kwargs.get('kind') == 'error']
                            self.assertEqual(len(errors), 1)
                            self.assertIn(str(self.personal), errors[0])

                    with patch('agent_core.instructions.load_personal_instructions',
                               side_effect=PermissionError('Fixture cannot be read')):
                        display.reset_mock()
                        await self.submit(app, pilot)
                    self.assertEqual(model.call_count, calls)
                    self.assertEqual(app.conversation_history, previous)
                    self.assertTrue(any('Fixture cannot be read' in call.args[0]
                                        for call in display.call_args_list))

                    self.write(b'RECOVERED_PERSONAL_RULE')
                    await self.submit(app, pilot)
                    self.assertEqual(model.call_count, calls + 1)
                    self.assertEqual(self.seen[-1][0]['content'], build_system_prompt(base_prompt) + built_in_catalog() + permission_instructions(PermissionMode.ASK))
                    self.personal.unlink()
                    await self.submit(app, pilot)
                    self.assertEqual(self.seen[-1][0]['content'], base_prompt + built_in_catalog() + permission_instructions(PermissionMode.ASK))
                    self.assertEqual(sum(message['role'] == 'system'
                                         for message in app.conversation_history), 1)

    async def test_resumed_session_refreshes_and_saves_current_instructions(self):
        self.write(b'OLD_PERSONAL_RULE')
        app = OceanusApp()
        old_history = [
            {'role': 'system', 'content': build_system_prompt(app.coding_prompt)},
            {'role': 'user', 'content': 'Read note.txt.'},
            {'role': 'assistant', 'tool_calls': [{
                'id': 'call_1', 'type': 'function',
                'function': {'name': 'read_file', 'arguments': '{"path":"note.txt"}'},
            }]},
            {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'Earlier file text.'},
            {'role': 'assistant', 'content': 'Read finished.'},
        ]
        session = self.home / 'resume.json'
        save_session(session, old_history, workspace=app.workspace)
        self.write(b'CURRENT_PERSONAL_RULE')
        with patch('agent_core.loop.call_model', side_effect=self.model):
            async with app.run_test(size=(100, 35)) as pilot:
                await until(lambda: not app.query_one('#task-input', PromptEditor).disabled)
                app.restore_session(session)
                await self.submit(app, pilot)
                seen = self.seen[-1]
                self.assertEqual(seen[0]['content'], build_system_prompt(app.coding_prompt) + built_in_catalog() + permission_instructions(PermissionMode.ASK))
                self.assertNotIn('OLD_PERSONAL_RULE', seen[0]['content'])
                self.assertEqual(seen[1:-1], old_history[1:])
                self.assertEqual(load_session(session), app.conversation_history)


if __name__ == '__main__':
    unittest.main()
