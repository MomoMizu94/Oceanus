"""Pass selected attachments through the agent loop and saved sessions"""

import base64
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core import image_attachments, model_client
from agent_core.loop import run_agent
from agent_core.memory.session import load_session, save_session
from tests.check_image_validation import image_bytes
from tests.check_model_truncation import response, tool


class ImageLoopTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        home = patch.object(Path, "home", return_value=self.root)
        home.start()
        self.addCleanup(home.stop)
        environment = patch.dict(os.environ, {"OCEANUS_MAX_REQUEST_CHARS": "512000"})
        environment.start()
        self.addCleanup(environment.stop)
        source = self.root / "screenshot.png"
        self.data = image_bytes()
        source.write_bytes(self.data)
        self.attachment = image_attachments.save_image_attachment(source)
        source.unlink()
        capability_patch = patch.object(model_client, "supports_vision", return_value=True)
        self.capability = capability_patch.start()
        self.addCleanup(capability_patch.stop)
        provider_patch = patch.object(model_client, "completion", return_value=response())
        self.provider = provider_patch.start()
        self.addCleanup(provider_patch.stop)

    def image_bytes_sent(self, request_index=0, message_index=0):
        messages = self.provider.call_args_list[request_index].kwargs["messages"]
        for part in messages[message_index]["content"]:
            if part["type"] == "image_url":
                encoded = part["image_url"]["url"].split(",", 1)[1]
                return base64.b64decode(encoded, validate=True)
        self.fail("No image was sent")

    def test_new_attachment_reaches_model_without_extra_approval(self):
        history = []
        approval = Mock()
        text = "  Explain\r\nthis screenshot\n"
        answer = run_agent(
            text, conversation_history=history, attachments=[self.attachment],
            allowed_tools=set(), on_approval=approval,
            on_file_approval=approval, on_sensitive_approval=approval,
        )
        self.assertEqual(answer, "Done.")
        self.assertEqual(history[0], {
            "role": "user", "content": text, "attachments": [self.attachment],
        })
        self.assertEqual(self.image_bytes_sent(), self.data)
        approval.assert_not_called()

    def test_image_only_task_works(self):
        history = []
        run_agent("", conversation_history=history, attachments=[self.attachment])
        self.assertEqual(history[0]["content"], "")
        self.assertEqual(self.image_bytes_sent(), self.data)

    def test_none_and_empty_attachments_preserve_text_only_history(self):
        for attachments in (None, []):
            with self.subTest(attachments=attachments):
                history = []
                run_agent("Hello", conversation_history=history, attachments=attachments)
                self.assertEqual(history[0], {"role": "user", "content": "Hello"})
        self.capability.assert_not_called()

    def test_attachment_snapshot_survives_changes_to_callers_list(self):
        selected = [deepcopy(self.attachment)]
        expected = deepcopy(selected)
        history = []

        def change_draft(_):
            selected[0]["id"] = "image-missing.png"
            selected[0]["name"] = "changed"
            selected.clear()

        run_agent("Explain", conversation_history=history, attachments=selected,
                  on_progress=change_draft)
        self.assertEqual(history[0]["attachments"], expected)
        self.assertEqual(self.image_bytes_sent(), self.data)

    def test_invalid_attachment_container_does_not_change_history(self):
        for attachments in ("image-abc.png", {}, (), 0):
            with self.subTest(attachments=attachments):
                history = [{"role": "system", "content": "Existing instructions"}]
                before = deepcopy(history)
                with self.assertRaises(ValueError):
                    run_agent("Explain", conversation_history=history,
                              system_prompt="New instructions", attachments=attachments)
                self.assertEqual(history, before)
        self.provider.assert_not_called()

    def test_attachment_is_added_once_across_tool_turns(self):
        self.provider.side_effect = [
            response("tool_calls", None, [tool("read_file", '{"path":"demo.py"}')]),
            response(),
        ]
        history = []
        with patch("agent_core.loop.get_tool_function", return_value=Mock(return_value="example")):
            run_agent("Compare the code and screenshot", conversation_history=history,
                      attachments=[self.attachment], allowed_tools={"read_file"})
        self.assertEqual([message["role"] for message in history], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(self.image_bytes_sent(0), self.data)
        self.assertEqual(self.image_bytes_sent(1), self.data)
        self.assertEqual(len(history[0]["attachments"]), 1)
        for message in history[1:]:
            self.assertNotIn("attachments", message)

    def test_saved_session_resumes_using_private_copy(self):
        history = []
        run_agent("Describe", conversation_history=history, attachments=[self.attachment])
        path = self.root / "session.json"
        save_session(path, history)
        self.assertNotIn("data:image/", path.read_text())
        restored = load_session(path)
        run_agent("Explain more", conversation_history=restored)
        self.assertEqual(self.image_bytes_sent(1), self.data)
        self.assertEqual(restored[2], {"role": "user", "content": "Explain more"})

    def test_cancellation_keeps_submitted_metadata_without_loading_or_sending(self):
        history = []
        with patch.object(image_attachments, "load_image_attachment") as load:
            answer = run_agent("Explain", conversation_history=history,
                               attachments=[self.attachment], should_cancel=lambda: True)
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(history[0]["attachments"], [self.attachment])
        load.assert_not_called()
        self.capability.assert_not_called()
        self.provider.assert_not_called()

    def test_unsupported_model_keeps_attachment_for_a_later_retry(self):
        self.capability.return_value = False
        history = []
        answer = run_agent("Explain", conversation_history=history, attachments=[self.attachment])
        self.assertIn("Image support is not confirmed", answer)
        self.assertEqual(history[0]["attachments"], [self.attachment])
        self.provider.assert_not_called()
        self.capability.return_value = True
        run_agent("Try again", conversation_history=history)
        self.assertEqual(self.image_bytes_sent(), self.data)


if __name__ == "__main__":
    unittest.main()
