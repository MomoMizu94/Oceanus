""" Checks for the /image command, with image generation faked """

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core.conversation_message import ConversationMessage
from agent_core.image_profile_selector import ImageProfileSelector
from agent_core.permissions import PermissionMode
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp


# A made-up profile, so no real model names are stored in the tests
USER_PROFILES = {"example": {"graph": "sdxl", "label": "Example", "checkpoint": "example-sdxl.safetensors"}}


class ImageTuiTestCase(unittest.IsolatedAsyncioTestCase):
    """ Starts the app with the chat model and image generation faked """

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        self.chat_model = self.enterContext(patch("agent_core.tui.run_agent", return_value="Done."))
        self.image = self.enterContext(patch(
            "agent_core.tui.generate_image_for_user",
            return_value=json.dumps({"path": str(self.root / "picture.png"), "media_type": "image/png"}),
        ))
        # The picker reads the user's real config file at start, so fake it
        self.file_profile = {"profile": "z-image-base", "profiles": USER_PROFILES}
        self.enterContext(patch("agent_core.image_profile_selector.load_image_config",
                                side_effect=lambda: self.file_profile))
        self.app = OceanusApp()
        self.app.session_path = self.root / "session.json"

    async def submit(self, pilot, text):
        editor = self.app.query_one(PromptEditor)
        editor.focus()
        editor.load_text(text)
        await pilot.press("enter")
        await self.app.workers.wait_for_complete()
        await pilot.pause()

    def messages(self, kind):
        found = []
        for message in self.app.query(ConversationMessage):
            if message.has_class(kind):
                found.append(message)
        return found


class ImageCommandTests(ImageTuiTestCase):
    async def test_request_goes_to_the_image_job_and_never_to_the_chat_model(self):
        async with self.app.run_test() as pilot:
            await self.submit(pilot, "/image a red fox in the snow")
            self.chat_model.assert_not_called()
            call = self.image.call_args
            self.assertEqual(call.args[0], "a red fox in the snow")
            self.assertRegex(call.args[1], r"^image-\d{8}-\d{6}\.png$")
            self.assertEqual(call.args[2], "square")
            self.assertEqual(call.kwargs["workspace_root"], self.root.resolve())
            self.assertEqual(call.kwargs["active_model"], self.app.model)
            # The chat model's conversation stays as it was
            self.assertEqual(self.app.conversation_history, [])
            self.assertEqual(len(self.messages("tool")), 1)
            self.assertFalse(self.app.busy)
            self.assertFalse(self.app.query_one(PromptEditor).disabled)

    async def test_errors_are_shown_and_the_editor_unlocks(self):
        self.image.side_effect = ValueError("/image needs a prompt-writing model.")
        async with self.app.run_test() as pilot:
            await self.submit(pilot, "/image a red fox")
            self.assertEqual(len(self.messages("error")), 1)
            self.assertFalse(self.app.busy)

    async def test_command_without_words_waits_for_them(self):
        async with self.app.run_test() as pilot:
            await self.submit(pilot, "/image")
            self.assertEqual(self.app.query_one(PromptEditor).text, "/image ")
            self.image.assert_not_called()
            self.chat_model.assert_not_called()

    async def test_busy_app_refuses_instead_of_queueing_for_the_chat_model(self):
        async with self.app.run_test() as pilot:
            self.app.busy = True
            await self.submit(pilot, "/image a red fox")
            self.image.assert_not_called()
            self.assertEqual(self.app.pending_messages, [])

    async def test_full_access_approves_and_other_modes_ask(self):
        asked = []

        def ask_user(*arguments):
            asked.append(arguments)
            return True

        async with self.app.run_test():
            self.assertTrue(self.app.image_approval(PermissionMode.FULL, "file", ask_user, "write", "x.png"))
            self.assertEqual(asked, [])
            self.assertTrue(self.app.image_approval(PermissionMode.ASK, "file", ask_user, "write", "x.png"))
            self.assertEqual(asked, [("write", "x.png")])
            self.app.cancel_event.set()
            self.assertFalse(self.app.image_approval(PermissionMode.FULL, "file", ask_user, "write", "x.png"))


class ImageProfilePickerTests(ImageTuiTestCase):
    """ The Image picker and /imagemodel """

    async def test_picker_starts_from_the_config_file(self):
        self.file_profile = {"profile": "example", "profiles": USER_PROFILES}
        async with self.app.run_test():
            self.assertEqual(self.app.query_one(ImageProfileSelector).value, "example")

    async def test_broken_config_starts_with_z_image(self):
        self.file_profile = None

        def broken():
            raise ValueError("not valid JSON")

        with patch("agent_core.image_profile_selector.load_image_config", side_effect=broken):
            async with self.app.run_test():
                self.assertEqual(self.app.query_one(ImageProfileSelector).value, "z-image-base")

    async def test_imagemodel_opens_the_picker(self):
        async with self.app.run_test() as pilot:
            await self.submit(pilot, "/imagemodel")
            self.assertTrue(self.app.query_one(ImageProfileSelector).expanded)

    async def test_choice_reaches_image_command_and_chat_tasks(self):
        async with self.app.run_test() as pilot:
            self.app.query_one(ImageProfileSelector).value = "example"
            await self.submit(pilot, "/image a red fox")
            self.assertEqual(self.image.call_args.kwargs["image_profile"], "example")
            await self.submit(pilot, "draw a red fox")
            self.assertEqual(self.chat_model.call_args.kwargs["image_profile"], "example")

    async def test_running_task_keeps_its_profile(self):
        async with self.app.run_test():
            selector = self.app.query_one(ImageProfileSelector)
            selector.set_task_busy(True)
            self.assertTrue(selector.disabled)
            selector.value = "example"
            self.assertEqual(selector.image_profile, "z-image-base")
            selector.set_task_busy(False)
            self.assertEqual(selector.value, "z-image-base")


if __name__ == "__main__":
    unittest.main()
