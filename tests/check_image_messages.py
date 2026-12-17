"""Prepare image conversations with separate text and image limits"""

import base64
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import image_attachments, model_client
from agent_core.memory.session import load_session, save_session
from tests.check_image_validation import image_bytes


class ImageMessageTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "attachments"
        self.data = image_bytes()
        source = self.root / "screenshot.png"
        source.write_bytes(self.data)
        self.attachment = image_attachments.save_image_attachment(
            source, attachment_dir=self.directory,
        )
        source.unlink()
        environment = patch.dict(os.environ, {"OCEANUS_MAX_REQUEST_CHARS": "512000"})
        environment.start()
        self.addCleanup(environment.stop)
        provider = patch.object(model_client, "completion")
        self.provider = provider.start()
        self.addCleanup(provider.stop)
        self.addCleanup(self.provider.assert_not_called)

    def message(self, text="Explain this screenshot", count=1):
        attachments = []
        for _ in range(count):
            attachments.append(deepcopy(self.attachment))
        return {"role": "user", "content": text, "attachments": attachments}

    def prepare(self, messages, tools=None):
        return model_client.prepare_model_messages(
            messages, tools, attachment_dir=self.directory,
        )

    def test_text_only_messages_and_tool_calls_are_preserved_without_aliasing(self):
        history = [
            {"role": "system", "content": "Instructions"},
            {"role": "user", "content": "  hello\r\n"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call-1", "type": "function", "function": {
                    "name": "read_file", "arguments": '{"path":"example.py"}',
                }},
            ]},
            {"role": "tool", "tool_call_id": "call-1", "content": "result"},
        ]
        before = deepcopy(history)
        with patch.object(model_client, "build_user_content") as build:
            prepared = self.prepare(history)
        build.assert_not_called()
        self.assertEqual(prepared, history)
        prepared[2]["tool_calls"][0]["function"]["name"] = "changed"
        self.assertEqual(history, before)

    def test_images_expand_in_order_and_local_metadata_is_removed(self):
        history = [self.message("  First\n", 2), {"role": "assistant", "content": "Answer"},
                   self.message("Second", 1)]
        before = deepcopy(history)
        prepared = self.prepare(history)
        self.assertEqual(history, before)
        for index, text, count in ((0, "  First\n", 2), (2, "Second", 1)):
            message = prepared[index]
            self.assertNotIn("attachments", message)
            self.assertEqual(message["content"][0], {"type": "text", "text": text})
            self.assertEqual(len(message["content"]), count + 1)
            for part in message["content"][1:]:
                encoded = part["image_url"]["url"].split(",", 1)[1]
                self.assertEqual(base64.b64decode(encoded, validate=True), self.data)
        self.assertEqual(prepared[1], history[1])

    def test_empty_attachments_and_image_only_prompts(self):
        history = [self.message("text", 0), self.message("", 1)]
        prepared = self.prepare(history)
        self.assertEqual(prepared[0], {"role": "user", "content": "text"})
        self.assertEqual(len(prepared[1]["content"]), 1)
        self.assertEqual(prepared[1]["content"][0]["type"], "image_url")

    def test_text_budget_exact_boundary_includes_tools_and_metadata(self):
        history = [self.message()]
        tools = [{"type": "function", "function": {"name": "demo", "description": "Tool text"}}]
        payload = {"messages": history, "tools": tools}
        size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        os.environ["OCEANUS_MAX_REQUEST_CHARS"] = str(size)
        self.prepare(history, tools)
        os.environ["OCEANUS_MAX_REQUEST_CHARS"] = str(size - 1)
        with patch.object(model_client, "build_user_content") as build:
            with self.assertRaises(model_client.RequestBudgetExceededError):
                self.prepare(history, tools)
        build.assert_not_called()

    def test_eight_images_fit_and_ninth_fails_before_loading(self):
        history = [self.message(count=4), self.message(count=4)]
        self.prepare(history)
        history.append(self.message())
        with patch.object(model_client, "build_user_content") as build:
            with self.assertRaises(model_client.RequestBudgetExceededError):
                self.prepare(history)
        build.assert_not_called()

    def test_per_message_limit_is_checked_before_loading_earlier_images(self):
        history = [self.message(), self.message(count=5)]
        with patch.object(model_client, "build_user_content") as build:
            with self.assertRaises(model_client.RequestBudgetExceededError):
                self.prepare(history)
        build.assert_not_called()

    def test_encoded_budget_counts_all_occurrences_across_messages(self):
        encoded = base64.b64encode(self.data).decode("ascii")
        one_image_chars = len("data:image/png;base64," + encoded)
        history = [self.message(), self.message()]
        with patch.object(model_client, "MAX_REQUEST_IMAGE_CHARS", one_image_chars * 2):
            self.prepare(history)
        with patch.object(model_client, "MAX_REQUEST_IMAGE_CHARS", one_image_chars * 2 - 1):
            with self.assertRaises(model_client.RequestBudgetExceededError):
                self.prepare(history)

    def test_claimed_sizes_and_media_types_cannot_bypass_actual_payload_budget(self):
        message = self.message()
        message["attachments"][0]["size_bytes"] = 0
        message["attachments"][0]["media_type"] = "image/jpeg"
        message["attachments"][0]["path"] = "/tmp/unrelated"
        prepared = self.prepare([message])
        url = prepared[0]["content"][1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/png;base64,"))
        with patch.object(model_client, "MAX_REQUEST_IMAGE_CHARS", len(url) - 1):
            with self.assertRaises(model_client.RequestBudgetExceededError):
                self.prepare([message])

    def test_preparation_does_not_add_base64_to_saved_sessions(self):
        history = [self.message()]
        self.prepare(history)
        path = self.root / "session.json"
        save_session(path, history)
        self.assertNotIn("data:image/", path.read_text())
        restored = load_session(path)
        self.assertEqual(self.prepare(restored), self.prepare(history))

    def test_failed_later_attachment_preserves_all_source_history(self):
        history = [self.message(), self.message()]
        history[1]["attachments"][0]["id"] = "image-missing.png"
        before = deepcopy(history)
        with self.assertRaises(model_client.ModelResponseError):
            self.prepare(history)
        self.assertEqual(history, before)

    def test_image_budget_failure_preserves_source_history(self):
        history = [self.message()]
        before = deepcopy(history)
        with patch.object(model_client, "MAX_REQUEST_IMAGE_CHARS", 1):
            with self.assertRaises(model_client.RequestBudgetExceededError):
                self.prepare(history)
        self.assertEqual(history, before)

    def test_malformed_histories_fail_before_loading(self):
        cases = [None, {}, [None], [{"role": "user", "content": 3}]]
        for history in cases:
            with self.subTest(history=history):
                with patch.object(model_client, "build_user_content") as build:
                    with self.assertRaises(model_client.ModelResponseError):
                        self.prepare(history)
                build.assert_not_called()

    def test_malformed_attachments_fail_before_loading(self):
        invalid = [None, "image-abc.png", {}, [None], ["image-abc.png"], [{}], [{"id": 3}]]
        for attachments in invalid:
            with self.subTest(attachments=attachments):
                message = {"role": "user", "content": "Text", "attachments": attachments}
                with patch.object(model_client, "build_user_content") as build:
                    with self.assertRaises(model_client.ModelResponseError):
                        self.prepare([self.message(), message])
                build.assert_not_called()

    def test_nonuser_attachments_and_raw_content_blocks_are_rejected(self):
        for role in ("system", "assistant", "tool"):
            message = self.message()
            message["role"] = role
            with self.subTest(role=role):
                with self.assertRaises(model_client.ModelResponseError):
                    self.prepare([message])
        for url in ("https://example.org/image.png", "file:///tmp/image.png", "data:image/png;base64,AAAA"):
            message = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}
            with self.subTest(url=url):
                with patch.object(model_client, "build_user_content") as build:
                    with self.assertRaises(model_client.ModelResponseError):
                        self.prepare([message])
                build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
