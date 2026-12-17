"""The direct Ollama client: message conversion, requests, replies and errors. No network.

Expected values match what LiteLLM sent and saved, checked against LiteLLM's own
conversion on 1,613 recorded messages before it was replaced (2026-12-02).
"""
import json
import os
import unittest
from unittest.mock import patch

import httpx

from agent_core import ollama_chat
from agent_core.chat_reply import ModelConnectionError, ModelTimeoutError, OllamaStatus


PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQABpfZFQAAAAABJRU5ErkJggg=="


def raw_reply(message: dict, reason: str = "stop") -> str:
    return json.dumps({
        "model": "qwen", "message": message, "done": True, "done_reason": reason,
        "prompt_eval_count": 100, "eval_count": 20,
    })


class MessageConversionTests(unittest.TestCase):
    def test_assistant_tool_call_becomes_native(self):
        message = {
            "role": "assistant", "content": "", "reasoning_content": "Look first.",
            "tool_calls": [{"id": "call_1", "type": "function",
                            "function": {"name": "read_file", "arguments": "{\"path\": \"\\u00e4.txt\"}"}}],
        }
        self.assertEqual(json.dumps(ollama_chat.to_ollama_message(message)), json.dumps({
            "role": "assistant", "thinking": "Look first.", "content": "", "images": [],
            "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "ä.txt"}}}],
        }))

    def test_tool_result_keeps_its_call_id(self):
        message = {"role": "tool", "tool_call_id": "call_1", "content": "{\"tool\": \"read_file\"}"}
        self.assertEqual(ollama_chat.to_ollama_message(message), {
            "role": "tool", "content": "{\"tool\": \"read_file\"}", "images": [], "tool_call_id": "call_1",
        })

    def test_images_become_base64_and_text_parts_join(self):
        message = {"role": "user", "content": [
            {"type": "text", "text": "[Image 1]"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG}},
            {"type": "text", "text": "What is this?"},
        ]}
        self.assertEqual(ollama_chat.to_ollama_message(message), {
            "role": "user", "content": "[Image 1]What is this?", "images": [PNG],
        })

    def test_missing_content_and_thinking(self):
        self.assertEqual(ollama_chat.to_ollama_message({"role": "assistant", "content": None, "reasoning_content": None}),
                         {"role": "assistant", "content": "", "images": []})
        self.assertEqual(ollama_chat.to_ollama_message({"role": "assistant", "content": "", "reasoning_content": ""}),
                         {"role": "assistant", "thinking": "", "content": "", "images": []})


class PayloadTests(unittest.TestCase):
    def test_payload_options_and_optional_fields(self):
        payload = ollama_chat.build_payload(
            "ollama_chat/qwen:27b", [{"role": "user", "content": "Hi"}], tools=[{"type": "function"}],
            num_predict=16384, num_ctx=98304, think="medium", keep_alive="15m", sampling={"seed": 1},
        )
        self.assertEqual(payload["model"], "qwen:27b")
        self.assertEqual(payload["options"], {"seed": 1, "num_predict": 16384, "num_ctx": 98304})
        self.assertEqual(payload["think"], "medium")
        self.assertEqual(payload["keep_alive"], "15m")
        self.assertFalse(payload["stream"])

    def test_empty_tools_and_unset_fields_are_left_out(self):
        payload = ollama_chat.build_payload("ollama_chat/qwen", [], tools=[], num_predict=10)
        self.assertEqual(set(payload), {"model", "messages", "options", "stream"})
        self.assertEqual(payload["options"], {"num_predict": 10})


class ReplyTests(unittest.TestCase):
    def test_tool_call_reply_matches_the_saved_format(self):
        reply = ollama_chat.parse_reply(raw_reply({
            "role": "assistant", "content": "", "thinking": "Check it.",
            "tool_calls": [{"id": "call_x", "function": {"index": 0, "name": "read_file", "arguments": {"path": "ä"}}}],
        }), "ollama_chat/qwen")
        choice = reply.choices[0]
        self.assertEqual(choice.finish_reason, "tool_calls")
        self.assertEqual(json.dumps(choice.message.model_dump(exclude_none=True)), json.dumps({
            "content": "", "role": "assistant",
            "tool_calls": [{"function": {"arguments": "{\"path\": \"\\u00e4\"}", "name": "read_file"},
                            "id": "call_x", "type": "function"}],
            "reasoning_content": "Check it.",
        }))
        self.assertEqual((reply.usage.prompt_tokens, reply.usage.completion_tokens), (100, 20))
        self.assertEqual(reply.model, "ollama_chat/qwen")

    def test_text_reply_without_thinking(self):
        reply = ollama_chat.parse_reply(raw_reply({"role": "assistant", "content": "Done."}), "ollama_chat/qwen")
        self.assertEqual(reply.choices[0].finish_reason, "stop")
        self.assertEqual(reply.choices[0].message.model_dump(exclude_none=True), {"content": "Done.", "role": "assistant"})
        self.assertIsNone(reply.choices[0].message.tool_calls)

    def test_length_and_missing_call_ids(self):
        reply = ollama_chat.parse_reply(raw_reply({"role": "assistant", "content": "Half"}, "length"), "ollama_chat/qwen")
        self.assertEqual(reply.choices[0].finish_reason, "length")
        reply = ollama_chat.parse_reply(raw_reply({"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "a", "arguments": {}}}]}), "ollama_chat/qwen")
        self.assertRegex(reply.choices[0].message.tool_calls[0].id, r"^call_[0-9a-f]{8}$")


class StatusTests(unittest.TestCase):
    """ Checks for reading how Ollama says a request ended """

    def test_finished_answers_keep_their_reason_and_counts(self):
        for reason in ("stop", "length"):
            with self.subTest(reason=reason):
                reply = ollama_chat.parse_reply(raw_reply({"role": "assistant", "content": "x"}, reason), "qwen")
                self.assertEqual(reply.ollama_status, OllamaStatus(reason, 100, 20))

    def test_unfinished_or_unknown_answers_have_no_reason(self):
        cases = [
            {"done_reason": "stop"},                    # "done" is missing
            {"done": False, "done_reason": "stop"},
            {"done": "true", "done_reason": "stop"},    # text, not true
            {"done": True},                              # no reason
            {"done": True, "done_reason": "unload"},
            {"done": True, "done_reason": None},
        ]
        for fields in cases:
            with self.subTest(fields=fields):
                self.assertIsNone(ollama_chat.read_status(fields).stop_reason)

    def test_bad_counts_are_left_empty(self):
        for count in (None, -1, 1.5, "100", True):
            with self.subTest(count=count):
                status = ollama_chat.read_status({"done": True, "done_reason": "stop",
                                                  "prompt_eval_count": count, "eval_count": count})
                self.assertEqual((status.prompt_tokens, status.output_tokens), (None, None))
                # The reply's usage shows bad counts as 0 instead of failing
                raw = json.dumps({"message": {"role": "assistant", "content": "x"}, "done": True,
                                  "done_reason": "stop", "prompt_eval_count": count, "eval_count": count})
                usage = ollama_chat.parse_reply(raw, "qwen").usage
                self.assertEqual((usage.prompt_tokens, usage.completion_tokens, usage.total_tokens), (0, 0, 0))
        status = ollama_chat.read_status({"done": True, "done_reason": "stop", "prompt_eval_count": 0, "eval_count": 0})
        self.assertEqual((status.prompt_tokens, status.output_tokens), (0, 0))

    def test_answers_that_are_not_json_objects_are_refused_without_their_text(self):
        for raw in ("secret text that isn't JSON", "[1, 2]", ""):
            with self.subTest(raw=raw):
                with self.assertRaises(ModelConnectionError) as caught:
                    ollama_chat.parse_reply(raw, "qwen")
                self.assertNotIn("secret", str(caught.exception))


class ConnectionTests(unittest.TestCase):
    def test_base_url_from_environment(self):
        cases = {None: "http://127.0.0.1:11434", "http://gpu:11434/": "http://gpu:11434",
                 "http://gpu:11434/api/chat": "http://gpu:11434"}
        for value, expected in cases.items():
            with self.subTest(value=value), patch.dict(os.environ, clear=False):
                os.environ.pop("OLLAMA_API_BASE", None)
                if value is not None:
                    os.environ["OLLAMA_API_BASE"] = value
                self.assertEqual(ollama_chat.ollama_base_url(), expected)

    def test_http_failures_become_connection_errors(self):
        request = httpx.Request("POST", "http://x/api/chat")
        cases = [
            (httpx.ReadTimeout("slow", request=request), ModelTimeoutError, "did not answer within 5"),
            (httpx.ConnectError("refused", request=request), ModelConnectionError, "Could not reach Ollama"),
            (httpx.Response(404, json={"error": "model not found"}, request=request), ModelConnectionError,
             "HTTP 404: model not found"),
        ]
        for outcome, error_type, text in cases:
            with self.subTest(outcome=type(outcome).__name__):
                side_effect = outcome if isinstance(outcome, Exception) else None
                with patch("agent_core.ollama_chat.httpx.post", side_effect=side_effect, return_value=outcome):
                    with self.assertRaisesRegex(error_type, text):
                        ollama_chat.post_chat("http://x", {}, 5)

    def test_complete_returns_the_reply_with_its_status_and_rejects_unknown_options(self):
        raw = raw_reply({"role": "assistant", "content": "Hi"})
        with patch("agent_core.ollama_chat.post_chat", return_value=raw) as post:
            reply = ollama_chat.complete("ollama_chat/qwen", [{"role": "user", "content": "Hi"}],
                                         max_completion_tokens=10, temperature=0, max_retries=0)
        self.assertEqual(reply.choices[0].message.content, "Hi")
        self.assertEqual(reply.ollama_status, OllamaStatus(stop_reason="stop", prompt_tokens=100, output_tokens=20))
        self.assertEqual(post.call_args.args[1]["options"], {"temperature": 0, "num_predict": 10})
        # The old LiteLLM options are refused instead of silently ignored
        for option in ("logger_fn", "num_retries", "retry_policy"):
            with self.subTest(option=option), self.assertRaisesRegex(TypeError, option):
                ollama_chat.complete("ollama_chat/qwen", [], max_completion_tokens=10, **{option: 0})
        with self.assertRaisesRegex(TypeError, "frequency_penalty"):
            ollama_chat.complete("ollama_chat/qwen", [], max_completion_tokens=10, frequency_penalty=1)


if __name__ == "__main__":
    unittest.main()
