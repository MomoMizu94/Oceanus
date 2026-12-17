"""Submit and resume real image payloads with mocked clipboard and model calls"""

import asyncio
import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core.conversation_message import ConversationMessage
from agent_core.memory.session import load_session
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp
from tests.check_image_validation import image_bytes
from tests.check_model_truncation import response


class ImageTUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = image_bytes()
        patches = [
            patch.object(Path, "home", return_value=self.root),
            patch("agent_core.tui.list_ollama_models", return_value=[]),
            patch("agent_core.tui.build_system_prompt", return_value="Test instructions"),
        ]
        for replacement in patches:
            replacement.start()
            self.addCleanup(replacement.stop)
        self.clipboard = self.start_patch("agent_core.prompt_editor.read_clipboard_image", return_value=self.data)
        self.provider = self.start_patch("agent_core.model_client.completion", return_value=response())
        self.capability = self.start_patch("agent_core.model_client.supports_vision", return_value=True)

    def start_patch(self, target, **options):
        replacement = patch(target, **options)
        result = replacement.start()
        self.addCleanup(replacement.stop)
        return result

    async def ready(self, app, pilot):
        async with asyncio.timeout(5):
            while app.query_one(PromptEditor).disabled:
                await asyncio.sleep(0.01)
        await pilot.pause()
        return app.query_one(PromptEditor)

    async def paste(self, app, pilot):
        await pilot.press("ctrl+v")
        await app.workers.wait_for_complete()
        await pilot.pause()

    async def send(self, app, pilot):
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

    def sent_users(self):
        messages = self.provider.call_args.kwargs["messages"]
        return [message for message in messages if message["role"] == "user"]

    def saved_users(self, app):
        return [message for message in app.conversation_history if message["role"] == "user"]

    def decode(self, part):
        return base64.b64decode(part["image_url"]["url"].split(",", 1)[1], validate=True)

    async def test_paste_send_and_save_preserve_reordered_images_and_labels(self):
        app = OceanusApp()
        async with app.run_test() as pilot:
            editor = await self.ready(app, pilot)
            editor.load_text("Compare these: ")
            editor.move_cursor(editor.document.end)
            await self.paste(app, pilot)
            second_data = image_bytes("JPEG", (3, 2))
            self.clipboard.return_value = second_data
            editor.move_cursor((0, 0))
            await self.paste(app, pilot)
            text = editor.text
            attachments = editor.get_attachments()
            with patch.object(app, "request_approval") as shell:
                with patch.object(app, "request_file_approval") as files:
                    with patch.object(app, "request_sensitive_approval") as sensitive:
                        await self.send(app, pilot)
            shell.assert_not_called()
            files.assert_not_called()
            sensitive.assert_not_called()
            parts = self.sent_users()[0]["content"]
            self.assertEqual(parts[0]["text"], text)
            self.assertEqual(parts[1]["text"], "[Image 2]")
            self.assertEqual(self.decode(parts[2]), second_data)
            self.assertEqual(parts[3]["text"], "[Image 1]")
            self.assertEqual(self.decode(parts[4]), self.data)
            self.assertEqual(self.saved_users(app)[0]["attachments"], attachments)
            self.assertEqual(editor.text, "")
            self.assertEqual(editor.get_attachments(), [])
            editor.undo()
            self.assertEqual(editor.text, "")
            message = app.query_one("ConversationMessage.user", ConversationMessage)
            self.assertEqual(message.text, text)
            self.assertEqual(message.heading, "You · 2 images")
            saved = load_session(app.session_path)
            self.assertEqual(saved, app.conversation_history)
            self.assertNotIn("data:image/", app.session_path.read_text())

    async def test_saved_session_restores_labels_and_sends_private_copy_on_followup(self):
        app = OceanusApp()
        async with app.run_test() as pilot:
            editor = await self.ready(app, pilot)
            await self.paste(app, pilot)
            await self.send(app, pilot)
            path = app.session_path
            attachment = self.saved_users(app)[0]["attachments"][0]

        restored = OceanusApp()
        async with restored.run_test() as pilot:
            editor = await self.ready(restored, pilot)
            restored.restore_session(path)
            await pilot.pause()
            entry = restored.query_one("ConversationMessage.user", ConversationMessage)
            self.assertEqual(entry.text, "[Image 1]")
            self.assertEqual(entry.heading, "You · 1 image")
            editor.load_text("Explain that image further")
            await self.send(restored, pilot)
            users = self.sent_users()
            self.assertEqual(users[0]["content"][1]["text"], "[Image 1]")
            self.assertEqual(self.decode(users[0]["content"][2]), self.data)
            self.assertEqual(users[1]["content"], "Explain that image further")
            self.assertEqual(self.saved_users(restored)[0]["attachments"], [attachment])
            self.assertNotIn("attachments", self.saved_users(restored)[1])

    async def test_typed_label_sends_only_text(self):
        app = OceanusApp()
        async with app.run_test() as pilot:
            editor = await self.ready(app, pilot)
            editor.load_text("What does [Image 1] mean?")
            await self.send(app, pilot)
            self.assertEqual(self.sent_users()[0]["content"], "What does [Image 1] mean?")
            self.capability.assert_not_called()
            self.assertNotIn("attachments", self.saved_users(app)[0])
            self.assertEqual(app.query_one("ConversationMessage.user", ConversationMessage).heading, "You")

    async def test_unsupported_model_keeps_submitted_image_for_retry(self):
        self.capability.return_value = False
        app = OceanusApp()
        async with app.run_test() as pilot:
            editor = await self.ready(app, pilot)
            await self.paste(app, pilot)
            await self.send(app, pilot)
            self.provider.assert_not_called()
            self.assertEqual(len(self.saved_users(app)[0]["attachments"]), 1)
            replies = app.query("ConversationMessage.assistant")
            self.assertIn("Image support is not confirmed", replies.last().text)
            self.capability.return_value = True
            editor.load_text("Try again")
            await self.send(app, pilot)
            self.assertEqual(self.decode(self.sent_users()[0]["content"][2]), self.data)

    async def test_missing_copy_is_reported_without_sending_only_text(self):
        app = OceanusApp()
        async with app.run_test() as pilot:
            editor = await self.ready(app, pilot)
            await self.paste(app, pilot)
            attachment = editor.get_attachments()[0]
            stored = self.root / ".local/share/oceanus/sessions/attachments" / attachment["id"]
            stored.unlink()
            await self.send(app, pilot)
            self.provider.assert_not_called()
            self.assertIn("Could not prepare image attachments", app.query("ConversationMessage.assistant").last().text)
            self.assertEqual(self.saved_users(app)[0]["attachments"], [attachment])

    async def test_provider_failure_keeps_image_history_and_reports_error(self):
        self.provider.side_effect = OSError("Provider unavailable")
        app = OceanusApp()
        async with app.run_test() as pilot:
            await self.ready(app, pilot)
            await self.paste(app, pilot)
            await self.send(app, pilot)
            self.assertFalse(app.busy)
            self.assertEqual(len(self.saved_users(app)[0]["attachments"]), 1)
            error = app.query_one("ConversationMessage.error", ConversationMessage)
            self.assertIn("Provider unavailable", error.text)
            self.assertEqual(load_session(app.session_path), app.conversation_history)

    async def test_cancellation_keeps_image_for_a_later_turn(self):
        app = OceanusApp()

        def cancelled_reply(**options):
            app.cancel_event.set()
            return response()

        self.provider.side_effect = cancelled_reply
        async with app.run_test() as pilot:
            editor = await self.ready(app, pilot)
            await self.paste(app, pilot)
            await self.send(app, pilot)
            self.assertEqual(len(self.saved_users(app)[0]["attachments"]), 1)
            self.assertEqual(app.query("ConversationMessage.assistant").last().text, "Task cancelled.")
            self.provider.side_effect = None
            editor.load_text("Continue")
            await self.send(app, pilot)
            self.assertEqual(self.decode(self.sent_users()[0]["content"][2]), self.data)

    async def test_pending_paste_blocks_queued_submission_and_session_picker(self):
        app = OceanusApp()
        async with app.run_test() as pilot:
            editor = await self.ready(app, pilot)
            editor.paste_pending = True
            app.post_message(PromptEditor.Submitted("Queued text"))
            await pilot.pause()
            with patch.object(app, "push_screen") as push:
                app.action_continue_session()
            push.assert_not_called()
            self.provider.assert_not_called()
            self.assertEqual(app.conversation_history, [])
            self.assertFalse(app.busy)
            editor.paste_pending = False


if __name__ == "__main__":
    unittest.main()
