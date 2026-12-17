""" Checks for the OpenAI client, with no network """

# The expected requests match what LiteLLM sent. Both were compared on 21
# conversations before LiteLLM was replaced (2026-12-02).
import json
import unittest
from unittest.mock import Mock, patch

import httpx
import openai

from agent_core import model_client, openai_chat
from agent_core.chat_reply import ModelConnectionError, ModelTimeoutError


def answer(message: dict, reason: str = "stop") -> dict:
    """ Build an answer in the shape OpenAI returns """
    return {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "gpt-4.1-2025-04-14",
            "choices": [{"index": 0, "finish_reason": reason, "message": message}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 9, "total_tokens": 59}}


class RequestTests(unittest.TestCase):
    def test_messages_are_sent_unchanged(self):
        messages = [{"role": "assistant", "content": "", "reasoning_content": "kept as before"}]
        request = openai_chat.build_request("openai/gpt-4.1", messages, tools=[{"type": "function"}],
                                            max_completion_tokens=100, sampling={"seed": 3})
        self.assertEqual(request, {"messages": messages, "model": "gpt-4.1", "max_completion_tokens": 100,
                                   "tools": [{"type": "function"}], "seed": 3})

    def test_empty_tools_are_left_out(self):
        request = openai_chat.build_request("openai/gpt-4.1", [], tools=[], max_completion_tokens=10)
        self.assertNotIn("tools", request)

    def test_image_support(self):
        for model, expected in (("openai/gpt-4.1", True), ("openai/gpt-4o-mini", True), ("openai/o4-mini", True),
                                ("openai/o1-mini", False), ("openai/gpt-3.5-turbo", False)):
            with self.subTest(model=model):
                self.assertEqual(openai_chat.supports_images(model), expected)


class ReplyTests(unittest.TestCase):
    def test_tool_call_reply(self):
        reply = openai_chat.parse_reply(answer({
            "role": "assistant", "content": None, "refusal": None, "annotations": [],
            "tool_calls": [{"id": "call_a", "type": "function",
                            "function": {"name": "read_file", "arguments": "{\"path\":\"ä.txt\"}"}}],
        }, "tool_calls"))
        choice = reply.choices[0]
        self.assertEqual(choice.finish_reason, "tool_calls")
        # The saved message has no empty "annotations" list or other extra fields
        self.assertEqual(choice.message.model_dump(exclude_none=True), {
            "role": "assistant",
            "tool_calls": [{"function": {"arguments": "{\"path\":\"ä.txt\"}", "name": "read_file"},
                            "id": "call_a", "type": "function"}],
        })
        self.assertEqual(reply.model, "gpt-4.1-2025-04-14")
        self.assertEqual((reply.usage.prompt_tokens, reply.usage.completion_tokens), (50, 9))

    def test_text_reply(self):
        reply = openai_chat.parse_reply(answer({"role": "assistant", "content": "Done."}))
        self.assertEqual(reply.choices[0].message.model_dump(exclude_none=True), {"content": "Done.", "role": "assistant"})


class SendTests(unittest.TestCase):
    def fake_client(self, *, result=None, error=None):
        """ Replace the openai client with one that returns or raises what the test needs """
        client = Mock()
        if error is not None:
            client.chat.completions.create.side_effect = error
        else:
            client.chat.completions.create.return_value = Mock(model_dump=Mock(return_value=result))
        return patch("agent_core.openai_chat.openai.OpenAI", return_value=client)

    def test_retries_and_timeout_reach_the_client(self):
        with self.fake_client(result=answer({"role": "assistant", "content": "Hi"})) as make_client:
            openai_chat.complete("openai/gpt-4.1", [], max_completion_tokens=10, timeout=12.5, max_retries=0)
        make_client.assert_called_once_with(max_retries=0)
        self.assertEqual(make_client.return_value.chat.completions.create.call_args.kwargs["timeout"], 12.5)
        with self.fake_client(result=answer({"role": "assistant", "content": "Hi"})) as make_client:
            openai_chat.complete("openai/gpt-4.1", [], max_completion_tokens=10)
        make_client.assert_called_once_with(max_retries=2)

    def test_errors_become_connection_errors(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        cases = [
            (openai.APITimeoutError(request=request), ModelTimeoutError, "did not answer in time"),
            (openai.APIConnectionError(request=request), ModelConnectionError, "Could not reach OpenAI"),
            (openai.AuthenticationError("Bad key", response=httpx.Response(401, request=request), body=None),
             ModelConnectionError, "HTTP 401: Bad key"),
            (openai.OpenAIError("The api_key client option must be set"), ModelConnectionError, "api_key"),
        ]
        for error, error_type, text in cases:
            with self.subTest(error=type(error).__name__), self.fake_client(error=error):
                with self.assertRaisesRegex(error_type, text):
                    openai_chat.complete("openai/gpt-4.1", [], max_completion_tokens=10)

    def test_unknown_options_are_refused(self):
        with self.assertRaisesRegex(TypeError, "num_ctx"):
            openai_chat.complete("openai/gpt-4.1", [], max_completion_tokens=10, num_ctx=4096)


class RoutingTests(unittest.TestCase):
    def test_model_name_picks_the_client(self):
        with patch("agent_core.ollama_chat.complete") as ollama, patch("agent_core.openai_chat.complete") as openai_client:
            model_client.completion(model="ollama_chat/qwen", messages=[], max_completion_tokens=1)
            model_client.completion(model="openai/gpt-4.1", messages=[], max_completion_tokens=1)
        ollama.assert_called_once()
        openai_client.assert_called_once()

    def test_unknown_provider_is_refused_before_sending(self):
        with self.assertRaisesRegex(model_client.ModelResponseError, "Unsupported model 'mistral/large'"):
            model_client.completion(model="mistral/large", messages=[], max_completion_tokens=1)


if __name__ == "__main__":
    unittest.main()
