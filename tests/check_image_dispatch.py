"""Send prepared image content only after capability and budget checks"""

import base64
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import image_attachments, model_client
from agent_core.loop import run_agent
from tests.check_image_validation import image_bytes
from tests.check_model_truncation import response, with_ollama_status


class ImageDispatchTests(unittest.TestCase):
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
        self.data = image_bytes()
        source = self.root / "screenshot.png"
        source.write_bytes(self.data)
        self.attachment = image_attachments.save_image_attachment(source)
        source.unlink()

    def history(self):
        return [{"role": "user", "content": "Explain\nthis", "attachments": [self.attachment]}]

    def test_confirmed_image_request_sends_prepared_copy(self):
        history = self.history()
        before = deepcopy(history)
        with patch.object(model_client, "supports_vision", return_value=True) as supports:
            with patch.object(model_client, "completion", return_value=response()) as provider:
                model_client.call_completion(history, model="openai/example", use_tools=False)
        supports.assert_called_once_with(model="openai/example")
        sent = provider.call_args.kwargs["messages"]
        self.assertNotIn("attachments", sent[0])
        self.assertEqual(sent[0]["content"][0], {"type": "text", "text": "Explain\nthis"})
        encoded = sent[0]["content"][1]["image_url"]["url"].split(",", 1)[1]
        self.assertEqual(base64.b64decode(encoded, validate=True), self.data)
        self.assertEqual(history, before)

    def test_unsupported_model_stops_without_completion_or_history_changes(self):
        history = self.history()
        before = deepcopy(history)
        with patch.object(model_client, "supports_vision", return_value=False):
            with patch.object(model_client, "completion") as provider:
                with self.assertRaises(model_client.ModelResponseError):
                    model_client.call_completion(history, model="openai/text-only")
        provider.assert_not_called()
        self.assertEqual(history, before)

    def test_text_only_and_empty_attachments_skip_capability_checks(self):
        for history in ([{"role": "user", "content": "text"}],
                        [{"role": "user", "content": "text", "attachments": []}]):
            with self.subTest(history=history):
                with patch.object(model_client, "require_image_support") as check:
                    with patch.object(model_client, "completion", return_value=response()):
                        model_client.call_completion(history, use_tools=False)
                check.assert_not_called()

    def test_text_and_image_budgets_stop_before_capability_and_completion(self):
        cases = [patch.dict(os.environ, {"OCEANUS_MAX_REQUEST_CHARS": "1"}),
                 patch.object(model_client, "MAX_REQUEST_IMAGE_CHARS", 1),
                 patch.object(model_client, "MAX_REQUEST_IMAGES", 0)]
        for budget in cases:
            with budget:
                with patch.object(model_client, "require_image_support") as check:
                    with patch.object(model_client, "completion") as provider:
                        with self.assertRaises(model_client.RequestBudgetExceededError):
                            model_client.call_completion(self.history())
                check.assert_not_called()
                provider.assert_not_called()

    def test_invalid_raw_image_content_stops_before_capability_and_completion(self):
        history = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.org/image.png"}},
        ]}]
        with patch.object(model_client, "require_image_support") as check:
            with patch.object(model_client, "completion") as provider:
                with self.assertRaises(model_client.ModelResponseError):
                    model_client.call_completion(history)
        check.assert_not_called()
        provider.assert_not_called()

    def test_older_images_trigger_one_check_even_when_latest_prompt_is_text(self):
        history = self.history() + [{"role": "assistant", "content": "Answer"}]
        history += self.history() + [{"role": "user", "content": "Continue"}]
        with patch.object(model_client, "require_image_support") as check:
            with patch.object(model_client, "completion", return_value=response()):
                model_client.call_completion(history, model="openai/example")
        check.assert_called_once_with("openai/example")

    def test_model_switch_checks_again_and_does_not_reuse_prior_approval(self):
        history = self.history()
        with patch.object(model_client, "supports_vision", side_effect=[True, False]) as supports:
            with patch.object(model_client, "completion", return_value=response()) as provider:
                model_client.call_completion(history, model="openai/vision")
                with self.assertRaises(model_client.ModelResponseError):
                    model_client.call_completion(history, model="openai/text-only")
        self.assertEqual(supports.call_count, 2)
        provider.assert_called_once()

    def test_local_images_preserve_native_completion_status(self):
        def complete(**options):
            return with_ollama_status(response())

        with patch.object(model_client, "ollama_supports_images", return_value=True) as local:
            with patch.object(model_client, "supports_vision") as catalog:
                with patch.object(model_client, "completion", side_effect=complete) as provider:
                    model_client.call_completion(self.history(), model="ollama_chat/owner/custom:Q5")
        local.assert_called_once_with("owner/custom:Q5")
        catalog.assert_not_called()
        provider.assert_called_once()

    def test_lookup_failure_stops_completion_and_is_reported_by_agent_loop(self):
        history = self.history()
        with patch.object(model_client, "ollama_supports_images", side_effect=TimeoutError()):
            with patch.object(model_client, "completion") as provider:
                answer = run_agent("Continue", conversation_history=history, model="ollama_chat/custom")
        provider.assert_not_called()
        self.assertIn("Couldn't check model image support", answer)
        self.assertIn("attachments", history[0])
        self.assertEqual(history[-1], {"role": "user", "content": "Continue"})


if __name__ == "__main__":
    unittest.main()
