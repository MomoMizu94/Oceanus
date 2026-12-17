"""Check that compaction keeps tool requests and results together"""

import copy
import unittest

from agent_core.compaction import group_tool_exchanges


def tool_request(*call_ids):
    calls = []
    for call_id in call_ids:
        calls.append({
            "id": call_id,
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path":"demo.py"}'},
        })
    return {"role": "assistant", "content": None, "tool_calls": calls}


def tool_result(call_id, content="File contents"):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


class CompactionGroupTests(unittest.TestCase):
    def test_empty_history_has_no_groups(self):
        self.assertEqual(group_tool_exchanges([]), [])

    def test_ordinary_messages_each_have_their_own_group(self):
        messages = [
            {"role": "system", "content": "Follow workspace instructions"},
            {"role": "user", "content": "Explain the code"},
            {"role": "assistant", "content": "Here is the explanation"},
        ]
        expected = [[messages[0]], [messages[1]], [messages[2]]]
        self.assertEqual(group_tool_exchanges(messages), expected)

    def test_batch_stays_together_with_results_in_arrival_order(self):
        messages = [
            {"role": "user", "content": "Read both files"},
            tool_request("call_a", "call_b"),
            tool_result("call_b"),
            tool_result("call_a"),
            {"role": "assistant", "content": "Both files reviewed"},
        ]
        expected = [[messages[0]], messages[1:4], [messages[4]]]
        self.assertEqual(group_tool_exchanges(messages), expected)

    def test_several_batches_in_one_task_remain_separate(self):
        messages = [
            tool_request("call_a"), tool_result("call_a"),
            tool_request("call_b"), tool_result("call_b"),
        ]
        self.assertEqual(group_tool_exchanges(messages), [messages[:2], messages[2:]])

    def test_error_and_cancellation_results_still_complete_a_batch(self):
        messages = [
            tool_request("call_a", "call_b"),
            tool_result("call_a", "PermissionError: access denied"),
            tool_result("call_b", "Tool skipped: task cancelled before execution."),
        ]
        self.assertEqual(group_tool_exchanges(messages), [messages])

    def test_nested_metadata_is_preserved_and_independent_of_history(self):
        messages = [
            {"role": "user", "content": "Explain this screenshot", "attachments": [
                {"id": "image-1.png", "media_type": "image/png", "width": 200, "height": 100},
            ]},
            tool_request("call_a"), tool_result("call_a"),
        ]
        messages[1]["reasoning_content"] = "Compare the source with the image"
        original = copy.deepcopy(messages)
        groups = group_tool_exchanges(messages)
        flattened = []
        for group in groups:
            flattened.extend(group)
        self.assertEqual(flattened, original)

        groups[0][0]["attachments"][0]["width"] = 999
        groups[1][0]["tool_calls"][0]["function"]["arguments"] = "{}"
        self.assertEqual(messages, original)

    def test_none_and_empty_tool_calls_are_ordinary_messages(self):
        for calls in (None, []):
            with self.subTest(calls=calls):
                message = {"role": "assistant", "content": "Done", "tool_calls": calls}
                self.assertEqual(group_tool_exchanges([message]), [[message]])

    def test_incomplete_batches_are_rejected_without_changing_history(self):
        cases = [
            [tool_request("call_a")],
            [tool_request("call_a", "call_b"), tool_result("call_a")],
            [tool_request("call_a"), {"role": "user", "content": "Continue"}],
            [tool_request("call_a"), {"role": "assistant", "content": "Done"}],
            [tool_request("call_a"), {"role": "system", "content": "New instructions"}],
        ]
        for messages in cases:
            with self.subTest(messages=messages):
                original = copy.deepcopy(messages)
                with self.assertRaises(ValueError):
                    group_tool_exchanges(messages)
                self.assertEqual(messages, original)

    def test_orphan_unknown_and_duplicate_results_are_rejected(self):
        cases = [
            [tool_result("call_a")],
            [tool_request("call_a"), tool_result("call_b")],
            [tool_request("call_a"), tool_result("call_a"), tool_result("call_a")],
        ]
        for messages in cases:
            with self.subTest(messages=messages):
                with self.assertRaises(ValueError):
                    group_tool_exchanges(messages)

    def test_invalid_tool_call_ids_are_rejected(self):
        for call_id in (None, "", "  ", 123, True, []):
            with self.subTest(call_id=call_id):
                with self.assertRaises(ValueError):
                    group_tool_exchanges([tool_request(call_id)])
        with self.assertRaises(ValueError):
            group_tool_exchanges([tool_request("same", "same")])

    def test_invalid_result_ids_are_rejected(self):
        for call_id in (None, "", 123, True, []):
            with self.subTest(call_id=call_id):
                with self.assertRaises(ValueError):
                    group_tool_exchanges([tool_request("call_a"), tool_result(call_id)])

    def test_invalid_message_and_call_structures_are_rejected(self):
        cases = [
            None, {}, "messages", [None], [{}], [{"role": "unknown"}],
            [{"role": "assistant", "tool_calls": {}}],
            [{"role": "assistant", "tool_calls": [None]}],
            [{"role": "assistant", "tool_calls": [{}]}],
            [{"role": "user", "tool_calls": [{"id": "call_a"}]}],
        ]
        for messages in cases:
            with self.subTest(messages=messages):
                with self.assertRaises(ValueError):
                    group_tool_exchanges(messages)


if __name__ == "__main__":
    unittest.main()
