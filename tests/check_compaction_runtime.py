"""Check summary generation and retry controls with all model traffic mocked"""

import copy
import json
import os
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

from agent_core import compaction_runtime, model_client
from agent_core.compaction import (
    COMPACTION_SUMMARY_PROMPT, MAX_COMPACTION_SUMMARY_CHARS, TARGET_COMPACTION_SUMMARY_CHARS,
)
from agent_core.chat_reply import ModelConnectionError
from tests.check_compaction_groups import tool_request, tool_result


def summary_response(content="Completed work\nParser tests passed", finish_reason="stop"):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=None,
                              function_call=None, refusal=None)
    choice = SimpleNamespace(finish_reason=finish_reason, message=message)
    return SimpleNamespace(choices=[choice])


class CompactionRuntimeTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("OCEANUS_OLLAMA_NUM_CTX", None)
        self.messages = [tool_request("a"), tool_result("a", "Tests passed")]
        self.messages[0]["reasoning_content"] = "Original reasoning"
        self.original = copy.deepcopy(self.messages)
        counter_patch = patch("agent_core.compaction.estimate_request_tokens", return_value=100)
        self.counter = counter_patch.start()
        self.addCleanup(counter_patch.stop)
        provider_patch = patch("agent_core.model_client.call_completion", return_value=summary_response())
        self.provider = provider_patch.start()
        self.addCleanup(provider_patch.stop)

    def generate(self, **options):
        arguments = {"current_task": "Continue fixing the parser", "model": model_client.QWEN_Q4_MODEL}
        arguments.update(options)
        return compaction_runtime.generate_compaction_summary(self.messages, **arguments)

    def test_valid_summary_uses_matching_budget_no_tools_and_no_retries(self):
        text = "  Completed work\nTests passed\n"
        self.provider.return_value = summary_response(text)
        self.assertEqual(self.generate(reasoning="high"), text)
        self.provider.assert_called_once()
        options = self.provider.call_args.kwargs
        self.assertEqual(options["model"], model_client.QWEN_Q4_MODEL)
        self.assertFalse(options["use_tools"])
        self.assertFalse(options["allow_retries"])
        self.assertEqual(options["reasoning"], "high")
        self.assertEqual(options["output_tokens"], 8192)
        self.assertEqual(options["timeout_seconds"], 180)
        request = self.provider.call_args.args[0]
        self.assertEqual(self.counter.call_args.args[0], request)
        payload = json.loads(request[1]["content"])
        self.assertNotIn("reasoning_content", payload["older_messages"][0])
        self.assertEqual(self.messages, self.original)

    def test_default_reasoning_is_left_to_model_client(self):
        self.generate()
        self.assertIsNone(self.provider.call_args.kwargs["reasoning"])

    def test_exact_character_boundary_is_accepted_but_overflow_is_not_cut(self):
        longest = "ä" * MAX_COMPACTION_SUMMARY_CHARS
        self.provider.return_value = summary_response(longest)
        self.assertEqual(self.generate(), longest)
        self.provider.return_value = summary_response(longest + "ä")
        with self.assertRaisesRegex(model_client.ModelResponseError, "character limit"):
            self.generate()
        self.assertEqual(self.messages, self.original)

    def test_the_prompt_asks_for_less_than_the_limit(self):
        # Models overshoot a character count, so the request leaves room below the limit
        self.assertIn(f"at most {TARGET_COMPACTION_SUMMARY_CHARS} characters", COMPACTION_SUMMARY_PROMPT)
        self.assertLessEqual(TARGET_COMPACTION_SUMMARY_CHARS * 1.5, MAX_COMPACTION_SUMMARY_CHARS)

    def test_blank_and_nontext_content_are_rejected(self):
        for content in (None, "", " \n\t", 123, []):
            with self.subTest(content=content):
                self.provider.return_value = summary_response(content)
                with self.assertRaises(model_client.ModelResponseError):
                    self.generate()
        self.assertEqual(self.messages, self.original)

    def test_only_a_complete_stop_is_accepted(self):
        for reason in ("length", "tool_calls", "content_filter", None, "unknown"):
            with self.subTest(reason=reason):
                self.provider.return_value = summary_response(finish_reason=reason)
                with self.assertRaisesRegex(model_client.ModelResponseError, "not completed"):
                    self.generate()
        self.assertEqual(self.messages, self.original)

    def test_tool_requests_and_refusals_are_rejected_even_with_stop(self):
        cases = [("tool_calls", [{"id": "unexpected"}]),
                 ("function_call", {"name": "run_shell"}),
                 ("refusal", "I cannot summarize this")]
        for name, value in cases:
            with self.subTest(name=name):
                response = summary_response()
                setattr(response.choices[0].message, name, value)
                self.provider.return_value = response
                with self.assertRaises(model_client.ModelResponseError):
                    self.generate()

    def test_malformed_or_multiple_choices_are_rejected(self):
        valid = summary_response().choices[0]
        cases = [None, SimpleNamespace(), SimpleNamespace(choices=None),
                 SimpleNamespace(choices=[]), SimpleNamespace(choices=[valid, valid]),
                 SimpleNamespace(choices=[None]),
                 SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop")])]
        for response in cases:
            with self.subTest(response=response):
                self.provider.return_value = response
                with self.assertRaises(model_client.ModelResponseError):
                    self.generate()
        response = summary_response()
        response.choices[0].message.role = "user"
        self.provider.return_value = response
        with self.assertRaises(model_client.ModelResponseError):
            self.generate()

    def test_budget_overflow_prevents_dispatch_and_preserves_history(self):
        self.counter.return_value = 100_000
        with self.assertRaisesRegex(ValueError, "input budget"):
            self.generate()
        self.provider.assert_not_called()
        self.assertEqual(self.messages, self.original)

    def test_unknown_context_prevents_dispatch(self):
        with self.assertRaisesRegex(model_client.ModelResponseError, "known model context"):
            self.generate(model="ollama_chat/unknown-context-model")
        self.counter.assert_not_called()
        self.provider.assert_not_called()

    def test_timeout_and_provider_errors_propagate_without_another_attempt(self):
        for error in (TimeoutError("Timed out"), model_client.ModelContextLimitError("Full")):
            with self.subTest(error=error):
                self.provider.reset_mock()
                self.provider.side_effect = error
                with self.assertRaises(type(error)) as caught:
                    self.generate()
                self.assertIs(caught.exception, error)
                self.provider.assert_called_once()
                self.assertEqual(self.messages, self.original)

    def test_cancellation_before_preparation_prevents_work(self):
        with self.assertRaises(InterruptedError):
            self.generate(should_cancel=Mock(return_value=True))
        self.counter.assert_not_called()
        self.provider.assert_not_called()

    def test_cancellation_after_preparation_prevents_dispatch(self):
        with self.assertRaises(InterruptedError):
            self.generate(should_cancel=Mock(side_effect=[False, True]))
        self.counter.assert_called_once()
        self.provider.assert_not_called()

    def test_summary_request_gets_the_cancel_check(self):
        # The model client streams this request, so Esc can stop it halfway
        def cancel_check():
            return False

        self.generate(should_cancel=cancel_check)
        self.assertIs(self.provider.call_args.kwargs["should_cancel"], cancel_check)

    def test_cancellation_during_request_discards_even_an_invalid_reply(self):
        cancelled = Event()

        def dispatch(request, **options):
            cancelled.set()
            return None

        self.provider.side_effect = dispatch
        with self.assertRaises(InterruptedError):
            self.generate(should_cancel=cancelled.is_set)
        self.provider.assert_called_once()
        self.assertEqual(self.messages, self.original)


class CompletionRetryTests(unittest.TestCase):
    def test_retry_disable_options_are_scoped_to_one_call(self):
        with patch("agent_core.model_client.completion", return_value=summary_response()) as provider:
            model_client.call_completion([], allow_retries=False)
            options = provider.call_args.kwargs
            self.assertEqual(options["max_retries"], 0)
            # The old LiteLLM retry options aren't sent anymore
            self.assertNotIn("num_retries", options)
            self.assertNotIn("retry_policy", options)
            model_client.call_completion([])
            self.assertNotIn("max_retries", provider.call_args.kwargs)

    def test_invalid_retry_flag_never_dispatches(self):
        with patch("agent_core.model_client.completion") as provider:
            for flag in (0, 1, None, "false", []):
                with self.subTest(flag=flag):
                    with self.assertRaisesRegex(ValueError, "allow_retries"):
                        model_client.call_completion([], allow_retries=flag)
            provider.assert_not_called()

    def test_real_ollama_client_does_not_retry_http_failure(self):
        chat_requests = []

        def post(url, **options):
            # Fake Ollama answering with a server error; post_chat's own handling runs for real
            chat_requests.append(url)
            request = httpx.Request("POST", url)
            return httpx.Response(500, request=request, json={"error": "Test failure"})

        with patch("agent_core.ollama_chat.httpx.post", side_effect=post):
            with self.assertRaisesRegex(ModelConnectionError, "HTTP 500: Test failure"):
                model_client.call_completion(
                    [{"role": "user", "content": "Summary"}],
                    model=model_client.QWEN_Q4_MODEL, use_tools=False,
                    output_tokens=8192, timeout_seconds=180, allow_retries=False,
                )
        self.assertEqual(len(chat_requests), 1)
        self.assertTrue(chat_requests[0].endswith("/api/chat"))

if __name__ == "__main__":
    unittest.main()
