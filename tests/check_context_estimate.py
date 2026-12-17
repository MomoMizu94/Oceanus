""" Checks for the context estimate, with layer details recorded from real models """

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import context_estimate
from agent_core.context_estimate import (
    FALLBACK_CONTEXT_TOKENS, MAX_AUTOMATIC_CONTEXT_TOKENS, MIN_CONTEXT_TOKENS,
    estimate_context_tokens, history_sizes, read_amd_free_memory, read_free_graphics_memory,
)


MIB = 2**20
GIB = 2**30

# Recorded from Ollama's /api/show on 2026-12-03, keeping only the fields the estimate reads.
# Qwen keeps a full history in every fourth layer only.
QWEN = {
    "general.architecture": "qwen35", "qwen35.attention.head_count": 24,
    "qwen35.attention.head_count_kv": 4, "qwen35.attention.key_length": 256,
    "qwen35.attention.value_length": 256, "qwen35.block_count": 65,
    "qwen35.context_length": 262144, "qwen35.embedding_length": 5120,
    "qwen35.full_attention_interval": 4,
}
# Devstral keeps a full history in every layer
DEVSTRAL = {
    "general.architecture": "mistral3", "mistral3.attention.head_count": 32,
    "mistral3.attention.head_count_kv": 8, "mistral3.attention.key_length": 128,
    "mistral3.attention.value_length": 128, "mistral3.block_count": 40,
    "mistral3.context_length": 393216, "mistral3.embedding_length": 5120,
}
# Gemma looks back only 1,024 tokens in five of every six layers
GEMMA_WINDOW_LAYERS = ([True] * 5 + [False]) * 10
GEMMA = {
    "general.architecture": "gemma4", "gemma4.attention.head_count": 32,
    "gemma4.attention.head_count_kv": [16 if short else 4 for short in GEMMA_WINDOW_LAYERS],
    "gemma4.attention.key_length": 512, "gemma4.attention.key_length_swa": 256,
    "gemma4.attention.sliding_window": 1024,
    "gemma4.attention.sliding_window_pattern": GEMMA_WINDOW_LAYERS,
    "gemma4.attention.value_length": 512, "gemma4.attention.value_length_swa": 256,
    "gemma4.block_count": 60, "gemma4.context_length": 262144, "gemma4.embedding_length": 5376,
}


class HistorySizeTests(unittest.TestCase):
    def test_recorded_models(self):
        # Qwen: 16 full layers x 4 heads x (256 + 256) values x 2 bytes
        self.assertEqual(history_sizes(QWEN), (65_536, 0))
        # Devstral: 40 layers x 8 heads x (128 + 128) values x 2 bytes
        self.assertEqual(history_sizes(DEVSTRAL), (163_840, 0))
        # Gemma: 10 full layers per token, plus 50 window layers x 1,024 tokens
        self.assertEqual(history_sizes(GEMMA), (81_920, 50 * 16 * 512 * 2 * 1024))

    def test_width_and_heads_stand_in_for_missing_lengths(self):
        details = dict(DEVSTRAL)
        del details["mistral3.attention.key_length"]
        del details["mistral3.attention.value_length"]
        # 5120 wide / 32 heads = 160 values each for key and value
        self.assertEqual(history_sizes(details), (40 * 8 * 320 * 2, 0))

    def test_details_that_dont_say_enough(self):
        for name, change in (
            ("no architecture", lambda details: details.pop("general.architecture")),
            ("no layer count", lambda details: details.pop("mistral3.block_count")),
            ("no stored heads", lambda details: details.pop("mistral3.attention.head_count_kv")),
            ("text instead of a number", lambda details: details.update({"mistral3.block_count": "40"})),
            ("per-layer list of the wrong length", lambda details: details.update(
                {"mistral3.attention.head_count_kv": [8, 8]})),
        ):
            with self.subTest(name):
                details = dict(DEVSTRAL)
                change(details)
                self.assertIsNone(history_sizes(details))


class EstimateTests(unittest.TestCase):
    def test_measured_machine(self):
        # 25,120 MiB free and the real file sizes, as measured on the 32 GB card
        free = 25_120 * MIB
        tokens, note = estimate_context_tokens(QWEN, 16_919 * MIB, free)
        # The tested value is 98,304. The estimate stays a little below it.
        self.assertEqual(tokens, 90_112)
        self.assertIn("25,120 MiB free graphics memory", note)
        self.assertIn("64 KiB per context token", note)
        self.assertEqual(estimate_context_tokens(DEVSTRAL, 14_474 * MIB, free)[0], 49_152)
        self.assertEqual(estimate_context_tokens(GEMMA, 19_441 * MIB, free)[0], 28_672)

    def test_results_are_rounded_down_and_kept_in_range(self):
        # A huge card still stops at the automatic upper limit
        self.assertEqual(estimate_context_tokens(QWEN, 16 * GIB, 200 * GIB)[0], MAX_AUTOMATIC_CONTEXT_TOKENS)
        # The model's trained context is also an upper limit
        small_model = dict(DEVSTRAL, **{"mistral3.context_length": 20_000})
        self.assertEqual(estimate_context_tokens(small_model, 1 * GIB, 200 * GIB)[0], 20_000)
        # Every result is a multiple of 4,096
        tokens, _ = estimate_context_tokens(DEVSTRAL, 14 * GIB, 23 * GIB)
        self.assertEqual(tokens % 4096, 0)

    def test_a_model_that_barely_fits_gets_the_minimum_and_a_warning(self):
        tokens, note = estimate_context_tokens(DEVSTRAL, 20 * GIB, 21 * GIB)
        self.assertEqual(tokens, MIN_CONTEXT_TOKENS)
        self.assertIn("may not fit in graphics memory", note)

    def test_fallbacks_say_why(self):
        cases = (
            ("graphics memory couldn't be read", QWEN, 16 * GIB, None),
            ("didn't report the model's size", QWEN, None, 24 * GIB),
            ("didn't say enough", {"general.architecture": "new"}, 16 * GIB, 24 * GIB),
        )
        for reason, details, weights, free in cases:
            with self.subTest(reason):
                tokens, note = estimate_context_tokens(details, weights, free)
                self.assertEqual(tokens, FALLBACK_CONTEXT_TOKENS)
                self.assertIn(reason, note)


class MemoryReaderTests(unittest.TestCase):
    def test_nvidia_cards_are_added_up(self):
        finished = subprocess.CompletedProcess([], 0, stdout="25120\n1000\n", stderr="")
        with patch.object(context_estimate.subprocess, "run", return_value=finished):
            self.assertEqual(read_free_graphics_memory(), 26_120 * MIB)

    def test_amd_cards_come_from_linux_files(self):
        with TemporaryDirectory() as folder:
            device = Path(folder) / "card1" / "device"
            device.mkdir(parents=True)
            (device / "mem_info_vram_total").write_text(str(16 * GIB))
            (device / "mem_info_vram_used").write_text(str(2 * GIB))
            # A card without these files, such as a display adapter, is skipped
            (Path(folder) / "card0" / "device").mkdir(parents=True)
            self.assertEqual(read_amd_free_memory(Path(folder)), 14 * GIB)

    def test_no_readable_card_gives_none(self):
        with patch.object(context_estimate.subprocess, "run", side_effect=FileNotFoundError), \
                patch.object(context_estimate, "read_amd_free_memory", return_value=None):
            self.assertIsNone(read_free_graphics_memory())
        broken = subprocess.CompletedProcess([], 0, stdout="[N/A]\n", stderr="")
        with patch.object(context_estimate.subprocess, "run", return_value=broken):
            self.assertIsNone(context_estimate.read_nvidia_free_memory())


if __name__ == "__main__":
    unittest.main()
