"""Check reported image support without using a live Ollama server or provider"""

from http.client import HTTPException
from io import BytesIO
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import URLError

from agent_core import model_client, model_discovery


class OllamaImageCapabilityTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("OLLAMA_API_BASE", None)

    def reply(self, payload):
        return BytesIO(json.dumps(payload).encode("utf-8"))

    def test_exact_tag_is_sent_to_show_without_prompt_or_image_data(self):
        response = self.reply({"capabilities": ["completion", "vision", "tools"]})
        with patch.object(model_discovery, "urlopen", return_value=response) as opened:
            self.assertTrue(model_discovery.ollama_supports_images("owner/custom:Q5_K_M"))
        request = opened.call_args.args[0]
        # Every Ollama call shares one default address, the same one model listing uses
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/show")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(json.loads(request.data), {"model": "owner/custom:Q5_K_M", "verbose": False})
        self.assertEqual(opened.call_args.kwargs, {"timeout": 3})

    def test_configured_base_and_chat_endpoint_are_respected(self):
        for base in ("http://127.0.0.1:12345", "http://127.0.0.1:12345/", "http://127.0.0.1:12345/api/chat"):
            with self.subTest(base=base):
                with patch.dict(os.environ, {"OLLAMA_API_BASE": base}):
                    with patch.object(model_discovery, "urlopen", return_value=self.reply({"capabilities": ["vision"]})) as opened:
                        self.assertTrue(model_discovery.ollama_supports_images("custom"))
                self.assertEqual(opened.call_args.args[0].full_url, "http://127.0.0.1:12345/api/show")

    def test_text_only_and_empty_capabilities_return_false(self):
        for capabilities in ([], ["completion", "tools"], ["Vision"]):
            with self.subTest(capabilities=capabilities):
                with patch.object(model_discovery, "urlopen", return_value=self.reply({"capabilities": capabilities})):
                    self.assertFalse(model_discovery.ollama_supports_images("custom"))

    def test_malformed_or_missing_capabilities_raise_instead_of_guessing(self):
        payloads = [None, [], {}, {"capabilities": None}, {"capabilities": "vision"},
                    {"capabilities": {"vision": True}}, {"capabilities": ["vision", None]}]
        for payload in payloads:
            with self.subTest(payload=payload):
                with patch.object(model_discovery, "urlopen", return_value=self.reply(payload)):
                    with self.assertRaises(ValueError):
                        model_discovery.ollama_supports_images("custom")

    def test_response_size_boundary_is_enforced(self):
        data = json.dumps({"capabilities": ["vision"]}).encode("utf-8")
        with patch.object(model_discovery, "MAX_MODEL_INFO_BYTES", len(data)):
            with patch.object(model_discovery, "urlopen", return_value=BytesIO(data)):
                self.assertTrue(model_discovery.ollama_supports_images("custom"))
            with patch.object(model_discovery, "urlopen", return_value=BytesIO(data + b" ")):
                with self.assertRaises(ValueError):
                    model_discovery.ollama_supports_images("custom")

    def test_invalid_json_encoding_and_transport_errors_propagate(self):
        for data in (b"not json", b"\xff"):
            with self.subTest(data=data):
                with patch.object(model_discovery, "urlopen", return_value=BytesIO(data)):
                    with self.assertRaises(ValueError):
                        model_discovery.ollama_supports_images("custom")
        for error in (URLError("offline"), TimeoutError(), HTTPException("broken")):
            with self.subTest(error=type(error).__name__):
                with patch.object(model_discovery, "urlopen", side_effect=error):
                    with self.assertRaises(type(error)):
                        model_discovery.ollama_supports_images("custom")

    def test_invalid_name_makes_no_request(self):
        for name in (None, 1, "", " "):
            with self.subTest(name=name):
                with patch.object(model_discovery, "urlopen") as opened:
                    with self.assertRaises(ValueError):
                        model_discovery.ollama_supports_images(name)
                opened.assert_not_called()


class ModelImageCapabilityTests(unittest.TestCase):
    def test_local_models_use_exact_server_tag_without_catalog_guess(self):
        for model in ("ollama_chat/owner/custom:Q5", "ollama/owner/custom:Q5"):
            with self.subTest(model=model):
                with patch.object(model_client, "ollama_supports_images", return_value=True) as local:
                    with patch.object(model_client, "supports_vision") as catalog:
                        model_client.require_image_support(model)
                local.assert_called_once_with("owner/custom:Q5")
                catalog.assert_not_called()

    def test_openai_models_use_the_openai_client_lookup(self):
        with patch.object(model_client, "ollama_supports_images") as local:
            with patch.object(model_client, "supports_vision", return_value=True) as catalog:
                model_client.require_image_support("openai/example-vision")
        local.assert_not_called()
        catalog.assert_called_once_with(model="openai/example-vision")

    def test_only_explicit_true_allows_images(self):
        for model, lookup in (("ollama_chat/custom", "ollama_supports_images"),
                              ("openai/custom", "supports_vision")):
            for value in (False, None, 1, "true"):
                with self.subTest(model=model, value=value):
                    with patch.object(model_client, lookup, return_value=value):
                        with self.assertRaises(model_client.ModelResponseError):
                            model_client.require_image_support(model)

    def test_lookup_failure_becomes_actionable_model_error(self):
        for error in (URLError("offline"), TimeoutError(), ValueError("bad reply"), HTTPException()):
            with self.subTest(error=type(error).__name__):
                with patch.object(model_client, "ollama_supports_images", side_effect=error):
                    with self.assertRaises(model_client.ModelResponseError) as caught:
                        model_client.require_image_support("ollama_chat/custom")
                self.assertIs(caught.exception.__cause__, error)


if __name__ == "__main__":
    unittest.main()
