"""Headless checks. Model requests and shell execution are mocked."""
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch
from tests.shell_fixtures import captured_result

# Optional alternate source file for testing a proposed implementation.
if len(sys.argv) > 1:
    spec = importlib.util.spec_from_file_location('agent_core.tui', sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

from agent_core.tui import OceanusApp
from agent_core.approval_screen import ShellApprovalScreen
from agent_core.prompt_editor import PromptEditor
from agent_core.permission_selector import PermissionSelector
from agent_core.permissions import PermissionMode
from textual.widgets import Select


def reply(shell=False):
    function = {'name': 'run_shell', 'arguments': '{"command":"printf hello"}'}
    calls = [SimpleNamespace(id='call_1', function=SimpleNamespace(**function))] if shell else []
    result = Mock(content=None if shell else 'Done.', tool_calls=calls)
    message = {'role': 'assistant', 'content': result.content}
    if shell:
        message['tool_calls'] = [{'id': 'call_1', 'type': 'function', 'function': function}]
    result.model_dump.return_value = message
    return result


async def until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


async def submit(app, pilot):
    # Exercise a mode that asks before running a shell command
    app.query_one(PermissionSelector).value = PermissionMode.READ_ONLY.value
    app.query_one('#task-input', PromptEditor).text = 'Test task'
    await pilot.press('enter')


async def check_model_wait():
    started, release = Event(), Event()

    def model_wait(*args, **kwargs):
        started.set()
        if not release.wait(8):
            raise TimeoutError('Test did not release the model mock')
        return reply(shell=True)

    with TemporaryDirectory() as directory, patch('agent_core.loop.call_model', side_effect=model_wait) as model, patch('agent_core.tools.shell.capture_shell') as process, patch('agent_core.tui.list_ollama_models', return_value=['qwen2.5:7b']):
        app = OceanusApp()
        app.session_path = Path(directory) / 'session.json'
        try:
            async with app.run_test(size=(100, 35)) as pilot:
                await pilot.press('escape', 'ctrl+x')
                assert not app.cancel_event.is_set()
                await submit(app, pilot)
                await until(started.is_set)
                await pilot.press('escape')
                assert app.cancel_event.is_set() and app.busy
                editor = app.query_one('#task-input', PromptEditor)
                editor.text = 'Follow-up during cancellation'
                await pilot.press('enter')
                assert not app.pending_messages and editor.text == 'Follow-up during cancellation'
                assert app.query_one('#model-select', Select).disabled
                await app.invoke_prompt_command('exit')
                assert app.is_running and app.busy
                release.set()
                await until(lambda: not app.busy)
                assert [m['role'] for m in app.conversation_history] == ['system', 'user']
                process.assert_not_called()
                model.assert_called_once()
                assert not app.query_one('#task-input', PromptEditor).disabled

                model.side_effect = None
                model.return_value = reply()
                await submit(app, pilot)
                await until(lambda: not app.busy)
                assert not app.cancel_event.is_set()
                assert app.conversation_history[-1]['content'] == 'Done.'
                document = json.loads(app.session_path.read_text())
                assert document["messages"] == app.conversation_history
                assert document["workspace"] == str(app.workspace)
        finally:
            release.set()
    print('Model wait, repeated/idle cancellation, quit guard, new task and saving: passed')


async def check_approval(cancel):
    resumed, release = Event(), Event()

    def model_reply(messages, **kwargs):
        if messages[-1]['role'] != 'tool':
            return reply(shell=True)
        resumed.set()
        if not release.wait(8):
            raise TimeoutError('Test did not release the second model call')
        return reply()

    with patch('agent_core.loop.call_model', side_effect=model_reply) as model, patch('agent_core.tools.shell.capture_shell') as process, patch('agent_core.tui.list_ollama_models', return_value=['qwen2.5:7b']):
        app = OceanusApp()
        async with app.run_test(size=(100, 35)) as pilot:
            await submit(app, pilot)
            await until(lambda: isinstance(app.screen, ShellApprovalScreen))
            await pilot.press('ctrl+x')
            assert isinstance(app.screen, ShellApprovalScreen)
            assert not app.cancel_event.is_set()
            await pilot.press('escape')
            try:
                await until(resumed.is_set)
                assert len(app.screen_stack) == 1 and not app.cancel_event.is_set()
                if cancel:
                    await pilot.press('escape')
                    assert app.cancel_event.is_set()
            finally:
                release.set()
            await until(lambda: not app.busy)
            process.assert_not_called()
            assert app.cancel_event.is_set() == cancel
            assert model.call_count == 2
            results = [m for m in app.conversation_history if m['role'] == 'tool']
            assert results[0]['tool_call_id'] == 'call_1'
            assert 'denied' in results[0]['content'].lower()
            assert len(app.screen_stack) == 1
    print(f'Approval dialog, cancel={cancel}: passed')


async def check_running_shell():
    started, release = Event(), Event()

    def process_wait(*args, **kwargs):
        started.set()
        if not release.wait(8):
            raise TimeoutError('Test did not release the shell mock')
        return captured_result(stdout='hello')

    with patch('agent_core.loop.call_model', return_value=reply(shell=True)) as model, patch('agent_core.tools.shell.capture_shell', side_effect=process_wait) as process, patch('agent_core.tui.list_ollama_models', return_value=['qwen2.5:7b']):
        app = OceanusApp()
        try:
            async with app.run_test(size=(100, 35)) as pilot:
                await submit(app, pilot)
                await until(lambda: isinstance(app.screen, ShellApprovalScreen))
                await pilot.press('y')
                await until(started.is_set)
                await pilot.press('escape')
                assert app.busy and app.cancel_event.is_set()
                release.set()
                await until(lambda: not app.busy)
                model.assert_called_once()
                process.assert_called_once()
                assert 'hello' in app.conversation_history[-1]['content']
        finally:
            release.set()
    print('Running shell finishes and preserves output without another model call: passed')


async def main():
    with TemporaryDirectory() as directory, patch.object(Path, 'home', return_value=Path(directory)):
        await check_model_wait()
        await check_approval(cancel=True)
        await check_approval(cancel=False)
        await check_running_shell()


asyncio.run(main())
print('TUI cancellation checks passed.')
