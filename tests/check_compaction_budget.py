"""Check the compaction threshold without calling a model"""

import unittest

from agent_core.compaction import should_compact


class CompactionBudgetTests(unittest.TestCase):
    def test_current_qwen_threshold_includes_the_boundary(self):
        cases = [(0, False), (77_823, False), (77_824, True),
                 (77_825, True), (98_304, True)]
        for input_tokens, expected in cases:
            with self.subTest(input_tokens=input_tokens):
                result = should_compact(input_tokens, 98_304, 16_384)
                self.assertIs(result, expected)

    def test_larger_output_allowance_triggers_compaction_sooner(self):
        self.assertFalse(should_compact(70_000, 98_304, 16_384))
        self.assertTrue(should_compact(70_000, 98_304, 32_768))

    def test_smaller_context_uses_its_own_threshold(self):
        self.assertFalse(should_compact(20_479, 32_768, 8192))
        self.assertTrue(should_compact(20_480, 32_768, 8192))

    def test_custom_margin_leaves_more_room(self):
        self.assertFalse(should_compact(75_000, 98_304, 16_384))
        self.assertTrue(should_compact(75_000, 98_304, 16_384, reserve_tokens=8192))

    def test_zero_margin_still_reserves_output_tokens(self):
        self.assertFalse(should_compact(81_919, 98_304, 16_384, reserve_tokens=0))
        self.assertTrue(should_compact(81_920, 98_304, 16_384, reserve_tokens=0))

    def test_invalid_token_counts_are_rejected(self):
        valid = {"input_tokens": 100, "context_tokens": 98_304,
                 "output_tokens": 16_384, "reserve_tokens": 4096}
        for name in valid:
            for value in (-1, True, False, 1.5, "100", None):
                with self.subTest(name=name, value=value):
                    arguments = valid.copy()
                    arguments[name] = value
                    with self.assertRaises(ValueError):
                        should_compact(**arguments)

    def test_context_and_output_must_be_positive(self):
        with self.assertRaises(ValueError):
            should_compact(0, 0, 16_384)
        with self.assertRaises(ValueError):
            should_compact(0, 98_304, 0)

    def test_settings_must_leave_room_for_input(self):
        cases = [(20_480, 16_384, 4096), (16_384, 16_384, 0),
                 (4096, 8192, 0)]
        for context_tokens, output_tokens, reserve_tokens in cases:
            with self.subTest(context=context_tokens, output=output_tokens,
                              reserve=reserve_tokens):
                with self.assertRaises(ValueError):
                    should_compact(0, context_tokens, output_tokens,
                                   reserve_tokens=reserve_tokens)


if __name__ == "__main__":
    unittest.main()
