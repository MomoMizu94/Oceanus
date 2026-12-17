""" PDF-specific disclosure and real CLI/TUI dispatch with mocked providers """
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from agent_core.cli import main
from agent_core.fetch_approval import describe_pdf_fetch, describe_page_fetch
from agent_core.fetch_approval_screen import FetchApprovalScreen
from agent_core.memory.session import load_session
from agent_core.permission_selector import PermissionSelector
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp
from tests.check_pdf_read_interfaces import until
from tests.check_tool_allowlist import request, final_reply
from tests.check_web_pdf import URL, encoded_reply


def pdf_request():
    return request('fetch_pdf', arguments=json.dumps({'url': URL, 'page': 1, 'offset': 0,
                                                    'max_chars': 8000, 'expected_sha256': None}))


def setUpModule():
    # These checks cover approval dialogs for tools that skills normally switch on,
    # so start the TUI with every tool available, as before skills existed
    from agent_core.tools.registry import TOOL_REGISTRY
    patcher = patch("agent_core.tui.CORE_TOOLS", frozenset(TOOL_REGISTRY))
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class WebPDFCLITests(unittest.TestCase):
    def test_pdf_disclosure_and_page_disclosure_keep_separate_limits(self):
        pdf = describe_pdf_fetch(URL)
        page = describe_page_fetch(URL)
        self.assertIn('10485760', pdf)
        self.assertIn('60 seconds to download and 30 seconds to extract', pdf)
        self.assertIn('no PDF file is saved', pdf)
        self.assertIn('entire PDF again', pdf)
        self.assertIn('2097152', page)
        self.assertNotIn('10485760', page)

    def test_cli_correct_approval_and_saved_text_only(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            session = base / 'session.json'
            for decision in ('n', 'y'):
                output = StringIO()
                argv = ['oceanus', 'Read the PDF', '--tools', 'fetch_pdf', '--save', str(session)]
                with chdir(base), patch.object(Path, 'home', return_value=base), patch(
                    'sys.argv', argv
                ), patch('agent_core.loop.call_model', side_effect=[pdf_request(), final_reply()]), patch(
                    'agent_core.fetch_runtime._collect_fetch_reply', return_value=encoded_reply()
                ) as download, patch('agent_core.tools.web_pdf.extract_pdf_page', return_value=(1, 'Evidence')), patch(
                    'builtins.input', return_value=decision
                ) as approval, redirect_stdout(output):
                    main()
                approval.assert_called_once_with('Fetch this PDF? [y/N]: ')
                self.assertIn('10485760', output.getvalue())
                history = load_session(session)
                result = json.loads(next(message['content'] for message in history if message['role'] == 'tool'))
                self.assertEqual(result['status'], 'success' if decision == 'y' else 'error')
                self.assertEqual(download.call_count, 1 if decision == 'y' else 0)
                self.assertNotIn('body_base64', session.read_text())


class WebPDFTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_pdf_approval_and_denial(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            with chdir(base), patch.object(Path, 'home', return_value=base), patch(
                'agent_core.tui.list_ollama_models', return_value=[]
            ), patch('agent_core.loop.call_model') as model, patch(
                'agent_core.fetch_runtime._collect_fetch_reply', return_value=encoded_reply()
            ) as download, patch('agent_core.tools.web_pdf.extract_pdf_page', return_value=(1, 'PDF evidence')):
                app = OceanusApp()
                async with app.run_test(size=(100, 38)) as pilot:
                    editor = app.query_one(PromptEditor)
                    await until(lambda: not editor.disabled)
                    app.query_one(PermissionSelector).value = 'read-only'
                    for key in ('escape', 'n', 'y'):
                        download.reset_mock()
                        model.side_effect = [pdf_request(), final_reply()]
                        editor.text = 'Read the PDF'
                        editor.focus()
                        await pilot.press('enter')
                        await until(lambda: isinstance(app.screen, FetchApprovalScreen))
                        self.assertEqual(app.screen.heading, 'Fetch this PDF?')
                        self.assertEqual(app.screen.description, describe_pdf_fetch(URL))
                        self.assertEqual(app.focused.id, 'deny')
                        download.assert_not_called()
                        await pilot.press(key)
                        await until(lambda: not app.busy)
                        await app.workers.wait_for_complete()
                        result = json.loads([message['content'] for message in app.conversation_history
                                             if message['role'] == 'tool'][-1])
                        self.assertEqual(result['status'], 'success' if key == 'y' else 'error')
                        self.assertEqual(download.call_count, 1 if key == 'y' else 0)

    async def test_cancellation_before_and_after_dialog(self):
        app = OceanusApp()
        app.cancel_event.set()
        with patch.object(app, 'push_screen_wait', new_callable=AsyncMock) as show:
            self.assertFalse(await app.show_pdf_fetch_approval(URL))
            show.assert_not_called()
        app.cancel_event.clear()
        async def approve_then_cancel(screen):
            app.cancel_event.set()
            return True
        with patch.object(app, 'push_screen_wait', side_effect=approve_then_cancel):
            self.assertFalse(await app.show_pdf_fetch_approval(URL))


if __name__ == '__main__':
    unittest.main()
