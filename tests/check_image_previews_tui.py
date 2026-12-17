"""Check inline previews without a model or image-generation service."""

import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Collapsible, Markdown, Static

from agent_core.conversation_message import ConversationMessage
from agent_core.image_attachments import save_image_bytes
from agent_core.image_preview import ImagePreview
from agent_core.memory.session import load_session, save_session
from agent_core.tui import OceanusApp
from tests.check_conversation_images import image_bytes


class PreviewApp(App):
    def __init__(self, entries):
        super().__init__()
        self.entries = entries

    def compose(self) -> ComposeResult:
        with VerticalScroll(id='conversation'):
            yield from self.entries


async def wait_for_previews(app):
    async with asyncio.timeout(10):
        while any(not item.loaded and not item.failed for item in app.query(ImagePreview)):
            await asyncio.sleep(0.01)


class ImagePreviewTUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.picture = self.root / 'lake.png'
        self.picture.write_bytes(image_bytes())
        home = patch('pathlib.Path.home', return_value=self.root)
        home.start()
        self.addCleanup(home.stop)

    async def test_attachment_tool_and_downloaded_image_previews(self):
        attachment = save_image_bytes(image_bytes())
        result = json.dumps({'path': str(self.picture), 'media_type': 'image/png'})
        messages = [
            ConversationMessage('user', '[Image 1]', attachments=[attachment], workspace=self.root),
            ConversationMessage('tool', result, workspace=self.root),
            ConversationMessage('assistant', 'Downloaded: ![Lake](lake.png)', workspace=self.root),
        ]
        app = PreviewApp(messages)
        async with app.run_test(size=(90, 55)) as pilot:
            await wait_for_previews(app)
            await pilot.pause()
            self.assertEqual(len(app.query(ImagePreview)), 3)
            for preview in app.query(ImagePreview):
                self.assertFalse(preview.query_one(Collapsible).collapsed)
                self.assertTrue(preview.loaded)
                self.assertIn('800 × 400', str(preview.query_one('.preview-caption', Static).content))
                self.assertLessEqual(preview.query_one('.preview-frame').size.height, 12)
            details = messages[1].query_one(Collapsible)
            self.assertTrue(details.collapsed)
            self.assertTrue(messages[1].query_one(ImagePreview).display)
            self.assertNotIn(messages[1].query_one(ImagePreview), details.query(ImagePreview))
            await pilot.resize_terminal(28, 30)
            await pilot.pause()
            for preview in app.query(ImagePreview):
                self.assertLessEqual(preview.size.width, 28)

    async def test_click_toggles_only_that_image_and_reuses_thumbnail(self):
        (self.root / 'other.png').write_bytes(image_bytes())
        entry = ConversationMessage('assistant', 'lake.png other.png', workspace=self.root)
        app = PreviewApp([entry])
        async with app.run_test(size=(80, 40)) as pilot:
            first, second = list(entry.query(ImagePreview))
            switch = first.query_one(Collapsible)
            title = switch.query_one('CollapsibleTitle')
            self.assertEqual(switch.title, 'Preview')
            await wait_for_previews(app)
            self.assertFalse(switch.collapsed)
            self.assertTrue(first.loaded)
            self.assertTrue(second.loaded)
            thumbnail = first.image_widget.image
            await pilot.click(first.image_widget)
            self.assertTrue(switch.collapsed)
            self.assertFalse(second.query_one(Collapsible).collapsed)
            await pilot.click(title)
            self.assertFalse(switch.collapsed)
            await pilot.click(title)
            self.assertTrue(switch.collapsed)
            await pilot.click(title)
            self.assertFalse(switch.collapsed)
            self.assertIs(first.image_widget.image, thumbnail)

    async def test_missing_image_is_nonfatal_and_other_content_remains(self):
        entry = ConversationMessage('assistant', '![Missing](gone.png) Still readable', workspace=self.root)
        app = PreviewApp([entry])
        async with app.run_test() as pilot:
            await wait_for_previews(app)
            await pilot.pause()
            preview = entry.query_one(ImagePreview)
            self.assertTrue(preview.failed)
            self.assertFalse(preview.query_one('.preview-frame').display)
            self.assertIn('Still readable', entry.text)

    async def test_portrait_and_wide_previews_fit_the_frame(self):
        entries = []
        for name, size in [('portrait.png', (400, 1200)), ('wide.png', (1200, 200))]:
            (self.root / name).write_bytes(image_bytes(size))
            entries.append(ConversationMessage('assistant', f'![Image]({name})', workspace=self.root))
        app = PreviewApp(entries)
        async with app.run_test(size=(80, 40)) as pilot:
            await wait_for_previews(app)
            await pilot.pause()
            for preview in app.query(ImagePreview):
                frame = preview.query_one('.preview-frame')
                self.assertGreater(preview.image_widget.size.height, 0)
                self.assertLessEqual(preview.image_widget.size.height, frame.size.height)
                self.assertLessEqual(preview.image_widget.size.width, frame.size.width)

    async def test_unknown_home_directory_shows_unavailable(self):
        entry = ConversationMessage('user', '~missing-oceanus-user-932/plot.png', workspace=self.root)
        async with PreviewApp([entry]).run_test():
            preview = entry.query_one(ImagePreview)
            await wait_for_previews(entry)
            self.assertTrue(preview.failed)
            self.assertIn('Preview unavailable', str(preview.query_one('.preview-caption', Static).content))

    async def test_normal_app_startup_renders_first_mention_of_tiny_png(self):
        self.picture.write_bytes(image_bytes((2, 2)))
        app = PreviewApp([])
        observed = {}

        async def show_reply(pilot):
            try:
                reply = ConversationMessage('assistant', '[Updated plot](lake.png)', workspace=self.root)
                await app.query_one(VerticalScroll).mount(reply)
                await pilot.pause()
                await app.workers.wait_for_complete()
                await pilot.pause()
                preview = reply.query_one(ImagePreview)
                observed['caption'] = str(preview.query_one('.preview-caption', Static).content)
                observed['size'] = preview.image_widget.size
            finally:
                app.exit()

        # run_async uses the same worker scheduling as the interactive terminal
        loop = asyncio.get_running_loop()
        self.addCleanup(loop.set_task_factory, loop.get_task_factory())
        await app.run_async(headless=True, auto_pilot=show_reply)
        self.assertEqual(observed['caption'], 'lake.png · 2 × 2')
        self.assertGreater(observed['size'].width, 0)
        self.assertGreater(observed['size'].height, 0)

    async def test_later_mentions_refresh_one_preview_and_preserve_its_toggle(self):
        cache = {}
        def message(kind):
            return ConversationMessage(kind, 'lake.png', workspace=self.root, request_previews=cache)

        original = message('user')
        app = PreviewApp([original])
        async with app.run_test() as pilot:
            await wait_for_previews(app)
            preview = original.query_one(ImagePreview)
            original_image = preview.image_widget.image
            preview.query_one(Collapsible).collapsed = True
            await app.query_one(VerticalScroll).mount(message('assistant'))
            await app.workers.wait_for_complete()
            self.assertIs(preview.image_widget.image, original_image)

            self.picture.write_bytes(image_bytes((200, 100)))
            reply = message('assistant')
            await app.query_one(VerticalScroll).mount(reply)
            await app.workers.wait_for_complete()
            self.assertIs(reply.image_links[self.picture], preview)
            self.assertEqual(len(app.query(ImagePreview)), 1)
            self.assertEqual(preview.image_widget.image.size, (200, 100))
            self.assertTrue(preview.query_one(Collapsible).collapsed)

    async def test_replay_uses_saved_workspace_and_preserves_history(self):
        original_cwd = Path.cwd()
        self.addCleanup(os.chdir, original_cwd)
        workspace = self.root / 'project'
        workspace.mkdir()
        (workspace / 'lake.png').write_bytes(image_bytes())
        attachment = save_image_bytes(image_bytes())
        result = json.dumps({'path': 'lake.png', 'media_type': 'image/png'})
        history = [
            {'role': 'user', 'content': '[Image 1]', 'attachments': [attachment]},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'img1', 'type': 'function', 'function': {'name': 'generate_image', 'arguments': '{}'}},
            ]},
            {'role': 'tool', 'tool_call_id': 'img1', 'content': json.dumps({
                'tool': 'generate_image', 'status': 'success', 'content': result,
            })},
            {'role': 'assistant', 'content': '![Lake](lake.png)'},
        ]
        before = deepcopy(history)
        session = self.root / 'session.json'
        save_session(session, history, workspace=workspace)
        restored = load_session(session)
        with patch('agent_core.tui.list_ollama_models', return_value=[]):
            app = OceanusApp()
            async with app.run_test(size=(90, 35)) as pilot:
                await pilot.pause()
                app.apply_session(session, restored, workspace)
                await pilot.pause()
                await wait_for_previews(app)
                self.assertEqual(len(app.query(ImagePreview)), 2)
                self.assertTrue(all(preview.loaded for preview in app.query(ImagePreview)))
                self.assertEqual(len(app.query('ConversationMessage.assistant ImagePreview')), 0)
                self.assertEqual(app.conversation_history, before)
                self.assertNotIn('thumbnail', session.read_text())

    async def test_reply_links_to_first_preview_and_new_request_gets_its_own(self):
        (self.root / 'other.png').write_bytes(image_bytes())
        with patch('agent_core.tui.list_ollama_models', return_value=[]):
            app = OceanusApp()
            app.workspace = self.root
            async with app.run_test(size=(90, 50)) as pilot:
                app.write_user_message('Draw a lake')
                app.write_message(json.dumps({'path': str(self.picture)}), kind='tool')
                app.write_message('![Lake](./lake.png) and `other.png`', kind='assistant')
                await pilot.pause()
                first = app.query_one('ConversationMessage.tool ImagePreview', ImagePreview)
                reply = app.query_one('ConversationMessage.assistant', ConversationMessage)
                self.assertEqual([p.reference.source for p in reply.query(ImagePreview)], ['other.png'])
                self.assertIn('![Lake](./lake.png)', reply.query_one(Markdown).source)

                app.write_user_message('Draw a different lake at the same path')
                app.write_message(json.dumps({'path': 'lake.png'}), kind='tool')
                await pilot.pause()
                await wait_for_previews(app)
                self.assertEqual(len(app.query('ConversationMessage.tool ImagePreview')), 2)
                switch = first.query_one(Collapsible)
                switch.collapsed = True
                link = reply.query_one(Markdown)
                link.post_message(Markdown.LinkClicked(link, './lake.png'))
                await pilot.pause()
                self.assertFalse(switch.collapsed)

    async def test_new_preview_does_not_interrupt_scrollback(self):
        with patch('agent_core.tui.list_ollama_models', return_value=[]):
            app = OceanusApp()
            app.workspace = self.root
            async with app.run_test(size=(80, 25)) as pilot:
                await pilot.pause()
                app.write_message('Earlier output\n' * 60, kind='assistant')
                await pilot.pause()
                conversation = app.query_one('#conversation', VerticalScroll)
                conversation.scroll_home(animate=False)
                await pilot.pause()
                position = conversation.scroll_y
                app.write_message('![Lake](lake.png)', kind='assistant')
                await pilot.pause()
                await wait_for_previews(app)
                self.assertTrue(app.query_one(ImagePreview).loaded)
                self.assertEqual(conversation.scroll_y, position)


if __name__ == '__main__':
    unittest.main()
