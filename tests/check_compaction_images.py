""" Check image reserves without loading files or calling a model """

import copy
import json
import unittest
from unittest.mock import patch

from agent_core.compaction import build_compacted_context, estimate_request_tokens, should_compact


MODEL = "ollama_chat/qwen3.8:27b-q4_K_M"


def image_message(*image_ids):
    attachments = []
    for image_id in image_ids:
        attachments.append({"id": image_id})
    return {"role": "user", "content": "Explain", "attachments": attachments}


class CompactionImageTests(unittest.TestCase):
    def estimate(self, messages, reserve=1000):
        return estimate_request_tokens(
            messages, None, model=MODEL, image_tokens_per_image=reserve,
        )

    def test_image_reserve_is_added_to_padded_text(self):
        with patch("agent_core.compaction.token_counter", return_value=100):
            self.assertEqual(self.estimate([image_message("a")]), 1135)

    def test_every_occurrence_counts_across_messages(self):
        messages = [image_message("a", "a"), image_message("b", "a")]
        with patch("agent_core.compaction.token_counter", return_value=100):
            self.assertEqual(self.estimate(messages), 4135)

    def test_empty_attachments_do_not_consume_image_reserve(self):
        with patch("agent_core.compaction.token_counter", return_value=100):
            self.assertEqual(self.estimate([image_message()]), 135)

    def test_image_only_message_is_counted(self):
        message = image_message("a")
        message["content"] = ""
        with patch("agent_core.compaction.token_counter", return_value=100):
            self.assertEqual(self.estimate([message]), 1135)

    def test_claimed_dimensions_do_not_reduce_the_image_reserve(self):
        message = image_message("a")
        message["attachments"][0].update(width=1, height=1, size_bytes=0)
        original = copy.deepcopy(message)
        with patch("agent_core.compaction.token_counter", return_value=100) as counter:
            self.assertEqual(self.estimate([message]), 1135)
        payload = json.loads(counter.call_args.kwargs["text"])
        self.assertEqual(payload["messages"], [original])
        self.assertEqual(message, original)

    def test_missing_reserve_stops_before_text_counting(self):
        with patch("agent_core.compaction.token_counter") as counter:
            with self.assertRaisesRegex(ValueError, "Image attachments"):
                self.estimate([image_message("a")], reserve=None)
            counter.assert_not_called()

    def test_invalid_reserve_is_rejected_even_without_images(self):
        with patch("agent_core.compaction.token_counter") as counter:
            for reserve in (True, False, 0, -1, 1.5, "1000"):
                with self.subTest(reserve=reserve):
                    with self.assertRaises(ValueError):
                        self.estimate([], reserve=reserve)
            counter.assert_not_called()

    def test_malformed_attachments_stop_before_text_counting(self):
        invalid = [None, {}, "a", [None], [{}], [{"id": " "}], [{"id": 1}]]
        with patch("agent_core.compaction.token_counter") as counter:
            for attachments in invalid:
                with self.subTest(attachments=attachments):
                    message = {"role": "user", "content": "Explain", "attachments": attachments}
                    with self.assertRaises(ValueError):
                        self.estimate([message])
            counter.assert_not_called()

    def test_other_roles_cannot_contain_attachments(self):
        with patch("agent_core.compaction.token_counter") as counter:
            for role in ("assistant", "system", "tool", None):
                with self.subTest(role=role):
                    message = image_message("a")
                    message["role"] = role
                    with self.assertRaises(ValueError):
                        self.estimate([message])
            counter.assert_not_called()

    def test_provider_image_content_is_not_tokenized_as_base64_text(self):
        message = {"role": "user", "content": [{"type": "image_url", "image_url": {
            "url": "data:image/png;base64,example"}}]}
        with patch("agent_core.compaction.token_counter") as counter:
            with self.assertRaises(ValueError):
                self.estimate([message])
            counter.assert_not_called()

    def test_images_can_cross_the_compaction_threshold(self):
        with patch("agent_core.compaction.token_counter", return_value=100):
            text_only = self.estimate([image_message()])
            with_image = self.estimate([image_message("a")])
        self.assertFalse(should_compact(text_only, 2000, 500, reserve_tokens=365))
        self.assertTrue(should_compact(with_image, 2000, 500, reserve_tokens=365))


class CompactedImageBudgetTests(unittest.TestCase):
    def setUp(self):
        # The image is in the current request, so the smaller context keeps it
        current_request = image_message("a")
        current_request["content"] = "Continue"
        self.messages = [
            {"role": "user", "content": "Explain"},
            {"role": "assistant", "content": "Earlier findings " * 200},
            current_request,
        ]
        self.original = copy.deepcopy(self.messages)

    def build(self, context_tokens):
        return build_compacted_context(
            self.messages, "Earlier work", None, model=MODEL,
            context_tokens=context_tokens, output_tokens=100, reserve_tokens=100,
            keep_recent_groups=1, image_tokens_per_image=1000,
        )

    def test_candidate_preserves_image_and_uses_same_reserve_for_both_estimates(self):
        with patch("agent_core.compaction.token_counter", side_effect=[1000, 100]):
            candidate = self.build(context_tokens=1336)
        self.assertEqual(candidate[1], self.messages[2])
        self.assertEqual(self.messages, self.original)
        candidate[1]["attachments"][0]["id"] = "changed"
        self.assertEqual(self.messages, self.original)

    def test_retained_images_can_prevent_candidate_from_fitting(self):
        with patch("agent_core.compaction.token_counter", side_effect=[1000, 100]):
            with self.assertRaisesRegex(ValueError, "input budget"):
                self.build(context_tokens=1335)
        self.assertEqual(self.messages, self.original)


if __name__ == "__main__":
    unittest.main()
