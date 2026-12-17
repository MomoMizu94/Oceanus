"""Output-limit configuration checks. All provider calls are mocked."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent_core.model_client import call_completion, call_model
from tests.check_model_truncation import with_ollama_status


SETTING = "OCEANUS_MAX_COMPLETION_TOKENS"


class ModelLimitTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(SETTING, None)
        provider_patch = patch("agent_core.model_client.completion")
        self.provider = provider_patch.start()
        self.addCleanup(provider_patch.stop)

    def test_default_limit_is_4096(self):
        result = call_completion([])
        self.assertIs(result, self.provider.return_value)
        self.assertEqual(self.provider.call_args.kwargs["max_completion_tokens"], 4096)

    def test_configured_limit_reaches_cloud_and_local_requests(self):
        def complete(**kwargs):
            # Give the reply the status the real Ollama client attaches
            return with_ollama_status(self.provider.return_value)

        self.provider.side_effect = complete
        for model in ("openai/gpt-4.1", "ollama_chat/qwen2.5:7b"):
            with self.subTest(model=model):
                os.environ[SETTING] = "2048"
                history = [{"role": "user", "content": "Hello."}]
                call_completion(history, model=model, use_tools=False)
                options = self.provider.call_args.kwargs
                self.assertEqual(options["max_completion_tokens"], 2048)
                self.assertEqual(options["model"], model)
                self.assertEqual(options["messages"], history)
                self.assertIsNot(options["messages"], history)
                self.assertIsNone(options["tools"])

    def test_invalid_configuration_never_calls_provider(self):
        for value in ("", " ", "0", "-1", "1.5", "many", "True"):
            with self.subTest(value=value):
                os.environ[SETTING] = value
                self.provider.reset_mock()
                with self.assertRaisesRegex(ValueError, SETTING):
                    call_completion([])
                self.provider.assert_not_called()

    def test_positive_boundary_and_surrounding_whitespace(self):
        for value, expected in (("1", 1), (" 2048 ", 2048)):
            with self.subTest(value=value):
                os.environ[SETTING] = value
                call_completion([])
                self.assertEqual(
                    self.provider.call_args.kwargs["max_completion_tokens"], expected
                )

    def test_setting_is_read_for_each_request(self):
        for value in ("1024", "2048"):
            os.environ[SETTING] = value
            call_completion([])
        self.assertEqual(
            [call.kwargs["max_completion_tokens"] for call in self.provider.call_args_list],
            [1024, 2048],
        )

    def test_agent_wrapper_preserves_message_and_tool_selection(self):
        os.environ[SETTING] = "2048"
        message = SimpleNamespace(content="Done.", tool_calls=None)
        self.provider.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")]
        )
        result = call_model([], allowed_tools={"read_file"})
        self.assertIs(result, message)
        options = self.provider.call_args.kwargs
        self.assertEqual(options["max_completion_tokens"], 2048)
        self.assertEqual(
            [tool["function"]["name"] for tool in options["tools"]], ["read_file"]
        )


if __name__ == "__main__":
    unittest.main()
