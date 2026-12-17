""" Checks that a reply whose thinking runs past its budget is stopped early and retried """

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import model_client
from agent_core.loop import run_agent
from agent_core.model_profiles import check_profile_value
from agent_core.thinking_budget import ThinkingBudget
from tests.check_model_truncation import response, tool, with_ollama_status


class FakeStreamingModel:
    """ Stands in for Ollama: streams thinking pieces, then answers """

    def __init__(self, thinking_lengths: list[int], replies: list):
        # How many thinking pieces each request streams before its answer
        self.thinking_lengths = list(thinking_lengths)
        self.replies = list(replies)
        self.calls = []
        self.pieces_sent = []

    def __call__(self, **options):
        self.calls.append(options)
        on_delta = options.get("on_delta")
        should_cancel = options.get("should_cancel")
        pieces = self.thinking_lengths.pop(0)
        sent = 0
        for _ in range(pieces):
            # The real stream checks for cancellation between pieces and then stops
            if should_cancel is not None and should_cancel():
                self.pieces_sent.append(sent)
                raise InterruptedError("The model request was cancelled")
            if on_delta is not None:
                on_delta("thinking", "x")
            sent += 1
        self.pieces_sent.append(sent)
        reply = self.replies.pop(0)
        reason = reply.choices[0].finish_reason
        if reason == "tool_calls":
            reason = "stop"
        return with_ollama_status(reply, reason)


class ThinkingBudgetTests(unittest.TestCase):

    def setUp(self):
        # A scratch home folder with a profile that gives Qwen a budget of 5 thinking tokens
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"HOME": str(home)}))
        self.write_profile({"thinking_budget_tokens": 5})
        self.progress = []

    def write_profile(self, settings: dict) -> None:
        folder = Path(os.environ["HOME"]) / ".oceanus"
        folder.mkdir(exist_ok=True)
        model_name = model_client.QWEN_Q4_MODEL.removeprefix("ollama_chat/")
        profiles = {"ollama": {model_name: settings}}
        (folder / "model-profiles.json").write_text(json.dumps(profiles))

    def run_task(self, fake, **options):
        arguments = {
            "model": model_client.QWEN_Q4_MODEL, "conversation_history": [],
            "on_progress": self.progress.append, "allowed_tools": {"write_file"},
        }
        arguments.update(options)
        with patch("agent_core.model_client.completion", side_effect=fake), \
                patch("agent_core.loop.get_tool_function", return_value=lambda **kwargs: "Wrote file"):
            return run_agent("Build the level", **arguments)

    def test_runaway_thinking_is_stopped_early_and_the_next_turns_think_on_low(self):
        fake = FakeStreamingModel(
            [1000, 0, 3],
            [response("tool_calls", None, [tool()]), response(content="Done.")],
        )
        answer = self.run_task(fake)
        self.assertEqual(answer, "Done.")
        # The first reply stopped just past the budget, long before its 1,000 pieces
        self.assertEqual(fake.pieces_sent[0], 6)
        # The retry runs without thinking, then thinking comes back on low
        modes = [call["think"] for call in fake.calls]
        self.assertEqual(modes, ["medium", False, "low"])
        notices = [message for message in self.progress if "budget" in message]
        self.assertEqual(len(notices), 1)
        self.assertIn("Thinking passed its budget of 5 tokens", notices[0])
        self.assertIn("then set to low for the rest of this task.", notices[0])

    def test_a_default_of_true_comes_back_as_true_not_low(self):
        # A model that only knows on and off can't step down to a level
        self.write_profile({"thinking_budget_tokens": 5, "default_reasoning": True})
        fake = FakeStreamingModel(
            [1000, 0, 3],
            [response("tool_calls", None, [tool()]), response(content="Done.")],
        )
        self.assertEqual(self.run_task(fake), "Done.")
        modes = [call["think"] for call in fake.calls]
        self.assertEqual(modes, [True, False, True])
        self.assertTrue(any("Thinking is off for this retry only." in message for message in self.progress))

    def test_thinking_within_the_budget_is_left_alone(self):
        fake = FakeStreamingModel([5], [response(content="Done.")])
        self.assertEqual(self.run_task(fake), "Done.")
        self.assertEqual(fake.pieces_sent, [5])
        self.assertFalse(any("budget" in message for message in self.progress))

    def test_esc_during_runaway_thinking_still_reads_as_cancelled(self):
        cancelled = [False]
        thinking_pieces = [0]

        def should_cancel():
            return cancelled[0]

        def forward(event, text):
            # Esc arrives with the 6th piece, the same moment the budget of 5 runs out
            if event == "thinking":
                thinking_pieces[0] += 1
                if thinking_pieces[0] > 5:
                    cancelled[0] = True

        fake = FakeStreamingModel([1000], [])
        answer = self.run_task(fake, should_cancel=should_cancel, on_model_stream=forward)
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(len(fake.calls), 1)

    def test_the_screen_sees_every_piece_and_learns_the_reply_was_dropped(self):
        events = []
        fake = FakeStreamingModel([1000, 0], [response(content="Done.")])
        self.run_task(fake, on_model_stream=lambda event, text: events.append((event, text)))
        names = [event for event, _ in events]
        first_end = names.index("end")
        first_reply = names[:first_end]
        self.assertEqual(first_reply[0], "start")
        self.assertEqual(first_reply.count("thinking"), 6)
        # The stopped reply is dropped, and the retry's reply is kept
        self.assertEqual(events[first_end], ("end", "discarded"))
        self.assertEqual(events[-1], ("end", "kept"))

    def test_without_a_budget_nothing_is_counted_or_stopped(self):
        self.write_profile({})
        fake = FakeStreamingModel([50], [response(content="Done.")])
        self.assertEqual(self.run_task(fake), "Done.")
        self.assertEqual(fake.pieces_sent, [50])


class BudgetCounterTests(unittest.TestCase):

    def test_only_thinking_counts_and_every_piece_is_passed_on(self):
        seen = []
        budget = ThinkingBudget(2, forward=lambda kind, text: seen.append(kind))
        for kind in ("thinking", "content", "thinking", "content"):
            budget.on_delta(kind, "x")
        self.assertFalse(budget.exceeded)
        budget.on_delta("thinking", "x")
        self.assertTrue(budget.exceeded)
        self.assertEqual(len(seen), 5)
        self.assertIn("2 tokens", str(budget.error()))

    def test_the_profile_setting_must_be_a_whole_number_above_zero(self):
        check_profile_value("thinking_budget_tokens", 12288)
        check_profile_value("thinking_budget_tokens", None)
        for bad_value in (0, -1, 1.5, "12000", True):
            with self.assertRaises(ValueError):
                check_profile_value("thinking_budget_tokens", bad_value)


if __name__ == "__main__":
    unittest.main()
