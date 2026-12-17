""" Check per-task turn limits without model requests """
import asyncio
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from agent_core.cli import main
from agent_core.loop import DEFAULT_MAX_TURNS
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp
from agent_core.turn_selector import TurnSelector


async def until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


class TurnCLITests(unittest.TestCase):
    def test_default_and_explicit_limit(self):
        self.assertEqual(DEFAULT_MAX_TURNS, 30)
        with TemporaryDirectory() as directory, chdir(directory), patch.object(Path, 'home', return_value=Path(directory)), patch(
            'agent_core.cli.build_system_prompt', return_value='Base'
        ), patch('agent_core.cli.prepare_skill_prompt', return_value=('Base', [])):
            for selected in (None, 10, 50):
                arguments = ['oceanus', 'Hello', '--save', str(Path(directory) / 'session.json')]
                if selected is not None:
                    arguments.extend(['--max-turns', str(selected)])
                with patch('sys.argv', arguments), patch('agent_core.cli.run_agent', return_value='Done') as run, redirect_stdout(StringIO()):
                    main()
                self.assertEqual(run.call_args.kwargs['max_turns'], selected or 30)


class TurnTUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.enterContext(chdir(self.root))
        self.enterContext(patch.object(Path, 'home', return_value=self.root))
        self.enterContext(patch('agent_core.tui.list_ollama_models', return_value=[]))
        self.enterContext(patch('agent_core.tui.build_system_prompt', return_value='Base'))
        self.enterContext(patch('agent_core.tui.prepare_skill_prompt', return_value=('Base', [])))

    async def test_submission_locks_limit_and_next_task_uses_new_selection(self):
        entered = Event()
        release = Event()
        self.addCleanup(release.set)
        calls = []

        def run(*args, **kwargs):
            calls.append(kwargs)
            entered.set()
            if not release.wait(8):
                raise TimeoutError('Test did not release task')
            return 'Done'

        with patch('agent_core.tui.run_agent', side_effect=run):
            app = OceanusApp()
            async with app.run_test(size=(100, 35)) as pilot:
                editor = app.query_one(PromptEditor)
                selector = app.query_one(TurnSelector)
                await until(lambda: not editor.disabled)
                self.assertEqual(selector.max_turns, 30)
                selector.value = 50
                await pilot.pause()
                editor.text = 'Hello'
                editor.focus()
                await pilot.press('enter')
                await until(entered.is_set)
                self.assertTrue(selector.disabled)
                selector.value = 100
                await pilot.pause()
                self.assertEqual(selector.value, 50)
                self.assertEqual(selector.max_turns, 50)
                self.assertEqual(calls[0]['max_turns'], 50)
                release.set()
                await until(lambda: not app.busy)
                self.assertFalse(selector.disabled)
                selector.value = 10
                await pilot.pause()
                editor.text = 'Another task'
                editor.focus()
                await pilot.press('enter')
                await until(lambda: len(calls) == 2 and not app.busy)
                self.assertEqual(calls[1]['max_turns'], 10)


if __name__ == '__main__':
    unittest.main()
