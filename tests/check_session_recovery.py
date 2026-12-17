""" Check interrupted tool batches without running tools or models """

from copy import deepcopy
import unittest

from agent_core.compaction import group_tool_exchanges
from agent_core.memory.recovery import INTERRUPTED_TOOL_RESULT, prepare_recovery_messages
from tests.check_compaction_groups import tool_request, tool_result


class SessionRecoveryTests(unittest.TestCase):
    def test_complete_history_is_preserved(self):
        history = [
            {"role": "user", "content": "Read the files"},
            tool_request("a", "b"),
            tool_result("b", "PermissionError: denied"),
            tool_result("a", "File contents"),
            {"role": "assistant", "content": "Done"},
        ]
        self.assertEqual(prepare_recovery_messages(history), history)
        self.assertEqual(prepare_recovery_messages([]), [])

    def test_missing_results_are_marked_in_request_order(self):
        history = [tool_request("a", "b")]
        original = deepcopy(history)
        recovered = prepare_recovery_messages(history)
        self.assertEqual(recovered, history + [
            tool_result("a", INTERRUPTED_TOOL_RESULT),
            tool_result("b", INTERRUPTED_TOOL_RESULT),
        ])
        self.assertEqual(history, original)
        group_tool_exchanges(recovered)

    def test_partial_batch_keeps_confirmed_results(self):
        history = [tool_request("a", "b", "c"), tool_result("b", "Edited file")]
        recovered = prepare_recovery_messages(history)
        self.assertEqual(recovered[:2], history)
        self.assertEqual(recovered[2:], [
            tool_result("a", INTERRUPTED_TOOL_RESULT),
            tool_result("c", INTERRUPTED_TOOL_RESULT),
        ])
        self.assertEqual(prepare_recovery_messages(recovered), recovered)
        group_tool_exchanges(recovered)

    def test_nested_data_is_copied_without_loading_images(self):
        history = [
            {"role": "user", "content": "Inspect", "attachments": [{"id": "image-1.png"}]},
            tool_request("a"),
        ]
        original = deepcopy(history)
        recovered = prepare_recovery_messages(history)
        recovered[0]["attachments"][0]["id"] = "changed.png"
        recovered[1]["tool_calls"][0]["function"]["arguments"] = "{}"
        self.assertEqual(history, original)

    def test_full_and_compacted_histories_keep_their_own_prefixes(self):
        full = [{"role": "user", "content": "Old details"}, tool_request("a")]
        active = [{"role": "assistant", "content": "Summary of earlier details"}, tool_request("a")]
        recovered_full = prepare_recovery_messages(full)
        recovered_active = prepare_recovery_messages(active)
        self.assertEqual(recovered_full[0], full[0])
        self.assertEqual(recovered_active[0], active[0])
        self.assertEqual(recovered_full[-1], recovered_active[-1])

    def test_invalid_history_is_not_silently_repaired(self):
        invalid = [
            None, {}, [None],
            [tool_result("orphan")],
            [tool_request("a"), tool_result("other")],
            [tool_request("a"), tool_result("a"), tool_result("a")],
            [tool_request("a", "a")],
            [tool_request("")],
            [tool_request("a"), {"role": "user", "content": "Continue"}],
            [tool_request("a"), {"role": "assistant", "content": "Done"}],
            [{"role": "assistant", "tool_calls": {}}],
        ]
        for history in invalid:
            with self.subTest(history=history):
                original = deepcopy(history)
                with self.assertRaises(ValueError):
                    prepare_recovery_messages(history)
                self.assertEqual(history, original)


if __name__ == "__main__":
    unittest.main()
