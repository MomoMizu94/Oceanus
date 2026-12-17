"""Check per-request output and timeout settings without contacting a model"""

import copy
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from agent_core import model_client
from agent_core.chat_reply import OllamaStatus
from tests.check_ollama_truncation import native_response


class CompletionOptionTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in ("OCEANUS_MAX_COMPLETION_TOKENS", "OCEANUS_OLLAMA_NUM_CTX",
                     "OCEANUS_MAX_REQUEST_CHARS"):
            os.environ.pop(name, None)
        self.history = [{"role": "user", "content": "Summarize the completed work"}]
        # OpenAI replies ignore ollama_status, so one fake reply works for both kinds of model
        self.response = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop")],
            ollama_status=OllamaStatus(stop_reason="stop", prompt_tokens=None, output_tokens=None),
        )

    def complete(self, **options):
        return self.response

    def test_overrides_are_forwarded_for_local_and_cloud_calls(self):
        with patch("agent_core.model_client.completion", side_effect=self.complete) as provider:
            for model in (model_client.DEFAULT_MODEL, model_client.QWEN_Q4_MODEL):
                with self.subTest(model=model):
                    result = model_client.call_completion(
                        self.history, model=model, use_tools=False,
                        output_tokens=2048, timeout_seconds=120,
                    )
                    options = provider.call_args.kwargs
                    self.assertIs(result, self.response)
                    self.assertEqual(options["max_completion_tokens"], 2048)
                    self.assertEqual(options["timeout"], 120)
                    self.assertIsNone(options["tools"])
                    self.assertEqual(options["messages"], self.history)

    def test_overrides_do_not_change_environment_or_the_next_call(self):
        os.environ["OCEANUS_MAX_COMPLETION_TOKENS"] = "8192"
        with patch("agent_core.model_client.completion", side_effect=self.complete) as provider:
            model_client.call_completion(self.history, output_tokens=1024, timeout_seconds=0.5)
            self.assertEqual(provider.call_args.kwargs["max_completion_tokens"], 1024)
            self.assertEqual(provider.call_args.kwargs["timeout"], 0.5)
            model_client.call_completion(self.history)
            self.assertEqual(provider.call_args.kwargs["max_completion_tokens"], 8192)
            self.assertNotIn("timeout", provider.call_args.kwargs)
        self.assertEqual(os.environ["OCEANUS_MAX_COMPLETION_TOKENS"], "8192")

    def test_none_uses_normal_qwen_defaults(self):
        with patch("agent_core.model_client.completion", side_effect=self.complete) as provider:
            model_client.call_completion(
                self.history, model=model_client.QWEN_Q4_MODEL,
                output_tokens=None, timeout_seconds=None,
            )
        options = provider.call_args.kwargs
        self.assertEqual(options["max_completion_tokens"], 24_576)
        self.assertEqual(options["num_ctx"], 98_304)
        self.assertEqual(options["think"], "medium")
        self.assertNotIn("timeout", options)

    def test_invalid_output_limits_fail_before_dispatch(self):
        with patch("agent_core.model_client.completion") as provider:
            for value in (0, -1, True, False, 1.5, "2048", []):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "output_tokens"):
                        model_client.call_completion(self.history, output_tokens=value)
            provider.assert_not_called()

    def test_invalid_timeouts_fail_before_dispatch(self):
        invalid = (0, -1, True, False, "120", [], float("inf"),
                   float("-inf"), float("nan"))
        with patch("agent_core.model_client.completion") as provider:
            for value in invalid:
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "timeout_seconds"):
                        model_client.call_completion(self.history, timeout_seconds=value)
            provider.assert_not_called()

    def test_output_override_still_needs_room_inside_ollama_context(self):
        os.environ["OCEANUS_OLLAMA_NUM_CTX"] = "2048"
        with patch("agent_core.model_client.completion") as provider:
            for value in (2048, 4096):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(model_client.ModelResponseError, "Leave room"):
                        model_client.call_completion(
                            self.history, model=model_client.QWEN_Q4_MODEL, output_tokens=value,
                        )
            provider.assert_not_called()

    def test_context_diagnosis_uses_the_override_not_the_chat_default(self):
        os.environ["OCEANUS_OLLAMA_NUM_CTX"] = "8192"

        def complete_at_context_limit(**options):
            self.response.ollama_status = OllamaStatus(stop_reason="length", prompt_tokens=8092, output_tokens=100)
            return self.response

        with patch("agent_core.model_client.completion", side_effect=complete_at_context_limit):
            with self.assertRaisesRegex(model_client.ModelContextLimitError, "1,024-token"):
                model_client.call_completion(
                    self.history, model=model_client.QWEN_Q4_MODEL, output_tokens=1024,
                )

    def test_native_output_truncation_remains_visible_to_the_caller(self):
        def complete_at_output_limit(**options):
            self.response.ollama_status = OllamaStatus(stop_reason="length", prompt_tokens=100, output_tokens=1024)
            return self.response

        with patch("agent_core.model_client.completion", side_effect=complete_at_output_limit):
            response = model_client.call_completion(
                self.history, model=model_client.QWEN_Q4_MODEL, output_tokens=1024,
            )
        self.assertEqual(response.choices[0].finish_reason, "length")

    def test_timeout_failure_does_not_modify_history(self):
        original = copy.deepcopy(self.history)
        error = TimeoutError("Request timed out")
        with patch("agent_core.model_client.completion", side_effect=error):
            with self.assertRaises(TimeoutError) as caught:
                model_client.call_completion(self.history, output_tokens=1024, timeout_seconds=1)
        self.assertIs(caught.exception, error)
        self.assertEqual(self.history, original)

    def test_real_ollama_adapter_receives_output_limit_and_timeout(self):
        chat_requests = []

        def post(base_url, payload, timeout_seconds):
            chat_requests.append({"data": json.dumps(payload), "timeout": timeout_seconds})
            return json.dumps(native_response(with_tools=False))

        # Fake Ollama at the client's only network call
        with patch("agent_core.ollama_chat.post_chat", side_effect=post):
            model_client.call_completion(
                self.history, model=model_client.QWEN_Q4_MODEL, use_tools=False,
                reasoning="low", output_tokens=2048, timeout_seconds=12.5,
            )
        self.assertEqual(len(chat_requests), 1)
        sent = chat_requests[0]
        payload = json.loads(sent["data"])
        self.assertEqual(payload["options"]["num_predict"], 2048)
        self.assertEqual(payload["options"]["num_ctx"], 98_304)
        self.assertEqual(payload["think"], "low")
        timeout = sent["timeout"]
        if isinstance(timeout, httpx.Timeout):
            timeout = timeout.read
        self.assertEqual(timeout, 12.5)


if __name__ == "__main__":
    unittest.main()
