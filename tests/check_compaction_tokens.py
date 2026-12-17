"""Check request estimates without calling a model"""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_core import compaction
from agent_core.compaction import estimate_request_tokens, should_compact, token_counter


MODEL = "ollama_chat/qwen3.8:27b-q4_K_M"


class CompactionTokenTests(unittest.TestCase):
    def test_estimate_includes_all_request_fields_without_changing_history(self):
        messages = [
            {"role": "system", "content": "Keep the existing API"},
            {"role": "user", "content": "Fix café.py\nKeep its tests"},
            {"role": "assistant", "content": None,
             "reasoning_content": "Inspect the current implementation",
             "tool_calls": [{"id": "call_1", "type": "function",
                             "function": {"name": "read_file",
                                          "arguments": '{"path":"café.py"}'}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "return 42"},
        ]
        tools = [{"type": "function", "function": {
            "name": "read_file", "description": "Read a workspace file",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}}},
        }}]
        original_messages = copy.deepcopy(messages)
        original_tools = copy.deepcopy(tools)

        with patch("agent_core.compaction.token_counter", return_value=100) as counter:
            result = estimate_request_tokens(messages, tools, model=MODEL)

        self.assertEqual(result, 135)
        counter.assert_called_once()
        self.assertEqual(counter.call_args.kwargs["model"], MODEL)
        counted_payload = json.loads(counter.call_args.kwargs["text"])
        self.assertEqual(counted_payload, {"messages": messages, "tools": tools})
        self.assertEqual(messages, original_messages)
        self.assertEqual(tools, original_tools)

    def test_padding_rounds_up(self):
        for raw_count, expected in [(1, 2), (4, 6), (100, 135), (101, 137)]:
            with self.subTest(raw_count=raw_count):
                with patch("agent_core.compaction.token_counter", return_value=raw_count):
                    result = estimate_request_tokens([], None, model=MODEL)
                self.assertEqual(result, expected)

    def test_empty_tool_list_and_none_have_the_same_estimate_input(self):
        counted_texts = []
        for tools in (None, []):
            with patch("agent_core.compaction.token_counter", return_value=10) as counter:
                estimate_request_tokens([], tools, model=MODEL)
                counted_texts.append(counter.call_args.kwargs["text"])
        self.assertEqual(counted_texts[0], counted_texts[1])

    def test_plain_messages_with_empty_attachments_are_allowed(self):
        message = {"role": "user", "content": "Hello", "attachments": []}
        with patch("agent_core.compaction.token_counter", return_value=10):
            self.assertEqual(estimate_request_tokens([message], None, model=MODEL), 14)

    def test_images_are_rejected_before_counting(self):
        cases = [
            {"role": "user", "content": "Explain", "attachments": [{"id": "image-1"}]},
            {"role": "user", "content": [{"type": "image_url", "image_url": {
                "url": "data:image/png;base64,example"}}]},
        ]
        for message in cases:
            with self.subTest(message=message):
                with patch("agent_core.compaction.token_counter") as counter:
                    with self.assertRaises(ValueError):
                        estimate_request_tokens([message], None, model=MODEL)
                    counter.assert_not_called()

    def test_invalid_messages_are_rejected_before_counting(self):
        cases = [None, {}, "text", [None], [{"content": 123}],
                 [{"attachments": None}], [{"attachments": {}}]]
        for messages in cases:
            with self.subTest(messages=messages):
                with patch("agent_core.compaction.token_counter") as counter:
                    with self.assertRaises(ValueError):
                        estimate_request_tokens(messages, None, model=MODEL)
                    counter.assert_not_called()

    def test_invalid_models_and_tools_are_rejected(self):
        with patch("agent_core.compaction.token_counter") as counter:
            for model in (None, "", "  ", 123):
                with self.subTest(model=model):
                    with self.assertRaises(ValueError):
                        estimate_request_tokens([], None, model=model)
            for tools in ({}, "tools", [None]):
                with self.subTest(tools=tools):
                    with self.assertRaises(ValueError):
                        estimate_request_tokens([], tools, model=MODEL)
            counter.assert_not_called()

    def test_invalid_counter_results_cannot_make_a_request_appear_small(self):
        for count in (0, -1, True, False, 1.5, "100", None):
            with self.subTest(count=count):
                with patch("agent_core.compaction.token_counter", return_value=count):
                    with self.assertRaises(ValueError):
                        estimate_request_tokens([], None, model=MODEL)

    def test_counter_failure_preserves_history_and_is_not_hidden(self):
        messages = [{"role": "user", "content": "Keep this task"}]
        original = copy.deepcopy(messages)
        with patch("agent_core.compaction.token_counter", side_effect=RuntimeError("Unavailable")):
            with self.assertRaisesRegex(RuntimeError, "Unavailable"):
                estimate_request_tokens(messages, None, model=MODEL)
        self.assertEqual(messages, original)

    def test_padded_estimate_can_trigger_the_budget_policy(self):
        with patch("agent_core.compaction.token_counter", return_value=63_000):
            estimate = estimate_request_tokens([], None, model=MODEL)
        self.assertFalse(should_compact(63_000, 98_304, 16_384))
        self.assertTrue(should_compact(estimate, 98_304, 16_384))


class TokenCounterTests(unittest.TestCase):
    """ Checks for the real cl100k counter, with no network """

    def test_counts_match_known_cl100k_counts(self):
        # These counts are the ones LiteLLM's counter gave for the same short texts
        for text, expected in (("hello world", 2), ("Jäsennin lukee rivin.", 10), ("", 0)):
            with self.subTest(text=text):
                self.assertEqual(token_counter(model=MODEL, text=text), expected)

    def test_special_markers_count_as_plain_text(self):
        # A tool result that contains <|endoftext|> must not stop the count with an error
        self.assertGreater(token_counter(model=MODEL, text="before <|endoftext|> after"), 3)

    def test_changed_tokenizer_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            broken_file = Path(folder) / "cl100k_base.tiktoken"
            broken_file.write_bytes(compaction.CL100K_FILE.read_bytes() + b"\n")
            compaction.cl100k_encoding.cache_clear()
            try:
                with patch("agent_core.compaction.CL100K_FILE", broken_file):
                    with self.assertRaisesRegex(ValueError, "doesn't match"):
                        token_counter(model=MODEL, text="hello")
            finally:
                # Later tests load the real file again
                compaction.cl100k_encoding.cache_clear()


if __name__ == "__main__":
    unittest.main()
