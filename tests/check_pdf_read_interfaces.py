""" PDF reads through CLI and TUI with mocked model responses """
import asyncio
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core.cli import main
from agent_core.file_approval_screen import FileApprovalScreen
from agent_core.memory.session import load_session
from agent_core.permission_selector import PermissionSelector
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp
from tests.check_tool_allowlist import request, final_reply


def pdf_request(path):
    arguments = {'path': str(path), 'page': 1, 'offset': 0, 'max_chars': 8000}
    return request('read_pdf', arguments=json.dumps(arguments))


async def until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


def setUpModule():
    # These checks cover approval dialogs for tools that skills normally switch on,
    # so start the TUI with every tool available, as before skills existed
    from agent_core.tools.registry import TOOL_REGISTRY
    patcher = patch("agent_core.tui.CORE_TOOLS", frozenset(TOOL_REGISTRY))
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class PDFReadCLITests(unittest.TestCase):
    def test_cli_allowlist_and_read_approval(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / 'workspace'
            root.mkdir()
            home = base / 'home'
            home.mkdir()
            target = base / 'external.pdf'
            target.write_bytes(b'%PDF-1.4\nfixture')
            session = base / 'session.json'
            for decision in ('n', 'y'):
                argv = ['oceanus', 'Read the PDF', '--tools', 'read_pdf',
                        '--permission-mode', 'read-only', '--save', str(session)]
                output = StringIO()
                with chdir(root), patch.object(Path, 'home', return_value=home), patch(
                    'sys.argv', argv
                ), patch('agent_core.loop.call_model', side_effect=[pdf_request(target), final_reply()]), patch(
                    'agent_core.tools.pdf.extract_pdf_page', return_value=(1, 'Evidence')
                ) as parser, patch('builtins.input', return_value=decision) as approval, redirect_stdout(output):
                    main()
                approval.assert_called_once()
                result = json.loads(next(message['content'] for message in load_session(session)
                                         if message['role'] == 'tool'))
                self.assertEqual(result['status'], 'success' if decision == 'y' else 'error')
                if decision == 'y':
                    parser.assert_called_once()
                    self.assertIn('Evidence', result['content'])
                else:
                    parser.assert_not_called()


class PDFReadTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_external_read_denial_and_approval(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / 'workspace'
            root.mkdir()
            home = base / 'home'
            home.mkdir()
            target = base / 'external.pdf'
            target.write_bytes(b'%PDF-1.4\nfixture')
            with chdir(root), patch.object(Path, 'home', return_value=home), patch(
                'agent_core.tui.list_ollama_models', return_value=[]
            ), patch('agent_core.loop.call_model') as model, patch(
                'agent_core.tools.pdf.extract_pdf_page', return_value=(1, 'PDF evidence')
            ) as parser:
                app = OceanusApp()
                async with app.run_test(size=(100, 38)) as pilot:
                    editor = app.query_one(PromptEditor)
                    await until(lambda: not editor.disabled)
                    app.query_one(PermissionSelector).value = 'read-only'
                    for key in ('escape', 'n', 'y'):
                        parser.reset_mock()
                        model.side_effect = [pdf_request(target), final_reply()]
                        editor.text = 'Read the PDF'
                        editor.focus()
                        await pilot.press('enter')
                        await until(lambda: isinstance(app.screen, FileApprovalScreen))
                        self.assertEqual(app.screen.operation, 'read')
                        self.assertEqual(app.screen.path, str(target))
                        parser.assert_not_called()
                        await pilot.press(key)
                        await until(lambda: not app.busy)
                        await app.workers.wait_for_complete()
                        result = json.loads([message['content'] for message in app.conversation_history
                                             if message['role'] == 'tool'][-1])
                        self.assertEqual(result['status'], 'success' if key == 'y' else 'error')
                        if key == 'y':
                            parser.assert_called_once()
                            self.assertEqual(json.loads(result['content'])['page'], 1)
                        else:
                            parser.assert_not_called()


if __name__ == '__main__':
    unittest.main()
