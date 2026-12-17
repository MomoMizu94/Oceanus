""" Checks that old thinking is left out of requests but kept in the saved conversation """

from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import model_client
from agent_core.loop import run_agent
from agent_core.model_profiles import check_profile_value, get_model_profile
from agent_core.thinking_history import THINKING_TRIM_BATCH, replies_keeping_thinking, trim_old_thinking
from tests.check_model_truncation import response, tool, with_ollama_status


def reply(thinking: str) -> dict:
    return {"role": "assistant", "content": "", "reasoning_content": thinking, "tool_calls": [tool()]}


def result() -> dict:
    return {"role": "tool", "tool_call_id": "call_1", "content": "ok"}


def thinking_in(messages: list[dict]) -> list[str]:
    """ Return the thinking texts a request still carries, oldest first """
    texts = []
    for message in messages:
        if "reasoning_content" in message:
            texts.append(message["reasoning_content"])
    return texts


class TrimOldThinkingTests(unittest.TestCase):

    def test_only_the_replies_since_the_last_cut_keep_thinking(self):
        messages = [
            {"role": "user", "content": "First task"}, reply("old task"), result(),
            {"role": "user", "content": "Second task"},
        ]
        for name in ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine"):
            messages.extend([reply(name), result()])
        saved = deepcopy(messages)
        # With 2, a cycle is 2 + 5 = 7 replies. Reply 7 was a cut, so only 8 and 9 keep thinking.
        trimmed = trim_old_thinking(messages, 2)
        self.assertEqual(thinking_in(trimmed), ["eight", "nine"])
        # Everything else in the request stays the same
        self.assertEqual(len(trimmed), len(messages))
        self.assertEqual(trimmed[4]["tool_calls"], messages[4]["tool_calls"])
        # The saved conversation keeps all its thinking
        self.assertEqual(messages, saved)

    def test_zero_leaves_out_all_thinking(self):
        messages = [{"role": "user", "content": "Task"}, reply("one"), result()]
        self.assertEqual(thinking_in(trim_old_thinking(messages, 0)), [])

    def test_a_task_with_fewer_replies_keeps_them_all(self):
        messages = [{"role": "user", "content": "Task"}, reply("one"), result(), reply("two")]
        self.assertEqual(thinking_in(trim_old_thinking(messages, 3)), ["one", "two"])

    def test_replies_without_thinking_still_count_as_turns(self):
        # A reply from a retry with thinking off is still one of the newest turns
        no_thinking = {"role": "assistant", "content": "", "tool_calls": [tool()]}
        messages = [{"role": "user", "content": "Task"}]
        for name in ("one", "two", "three", "four", "five"):
            messages.extend([reply(name), result()])
        messages.extend([no_thinking, result()])
        self.assertEqual(thinking_in(trim_old_thinking(messages, 1)), [])

    def test_all_kept_thinking_is_left_out_at_once_every_eight_replies(self):
        kept = [replies_keeping_thinking(count, 3) for count in range(1, 18)]
        self.assertEqual(kept, [1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1])
        self.assertEqual(THINKING_TRIM_BATCH, 5)

    def test_requests_keep_the_same_start_between_cuts(self):
        # Ollama reuses what it read last time only when the new request starts with the old one
        messages = [{"role": "user", "content": "Task"}]
        previous_request = None
        start_changed_at = []
        for number in range(1, 18):
            messages.extend([reply(f"thought {number}"), result()])
            request = trim_old_thinking(messages, 3)
            if previous_request is not None and request[:len(previous_request)] != previous_request:
                start_changed_at.append(number)
            previous_request = request
        # Only the replies where thinking is cut change the start
        self.assertEqual(start_changed_at, [8, 16])

    def test_each_cut_starts_where_the_last_cut_request_ended(self):
        # Qwen's model can only go back to a point saved at the end of an earlier request.
        # A cut that starts exactly there lets Ollama read on from that point.
        messages = [{"role": "user", "content": "Task"}]
        previous_request = trim_old_thinking(messages, 3)
        last_cut_length = len(previous_request)
        for number in range(1, 30):
            messages.extend([reply(f"thought {number}"), result()])
            request = trim_old_thinking(messages, 3)
            first_change = None
            for index in range(len(previous_request)):
                if request[index] != previous_request[index]:
                    first_change = index
                    break
            if first_change is not None:
                self.assertEqual(first_change, last_cut_length, f"cut at reply {number}")
                last_cut_length = len(request)
            previous_request = request


class LoopRequestTests(unittest.TestCase):

    def setUp(self):
        # A scratch home folder, so Qwen's profile comes from Oceanus's tested values
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"HOME": str(home)}))
        self.requests = []

    def complete(self, **options):
        self.requests.append(deepcopy(options["messages"]))
        reply_object = self.replies.pop(0)
        reason = reply_object.choices[0].finish_reason
        if reason == "tool_calls":
            reason = "stop"
        return with_ollama_status(reply_object, reason)

    def thinking_reply(self, number: int):
        reply_object = response("tool_calls", None, [tool(call_id=f"call_{number}")])
        reply_object.choices[0].message.reasoning_content = f"thought {number}"
        return reply_object

    def run_task(self, model: str, history: list[dict]):
        with patch("agent_core.model_client.completion", side_effect=self.complete), \
                patch("agent_core.loop.get_tool_function", return_value=lambda **kwargs: "Wrote file"):
            return run_agent(
                "Build the level", model=model, conversation_history=history,
                allowed_tools={"write_file"},
            )

    def test_qwen_requests_leave_old_thinking_out_every_eight_replies(self):
        self.assertEqual(get_model_profile(model_client.QWEN_Q4_MODEL)["recent_thinking_turns"], 3)
        earlier_task = [{"role": "user", "content": "First task"}, reply("old task"), result()]
        history = deepcopy(earlier_task)
        self.replies = [self.thinking_reply(number) for number in range(1, 9)]
        self.replies.append(response(content="Done."))
        self.assertEqual(self.run_task(model_client.QWEN_Q4_MODEL, history), "Done.")
        self.assertEqual(thinking_in(self.requests[0]), [])
        # After seven replies, all seven still carry their thinking
        seven = [f"thought {number}" for number in range(1, 8)]
        self.assertEqual(thinking_in(self.requests[-2]), seven)
        # After the eighth, all eight lose it together
        self.assertEqual(thinking_in(self.requests[-1]), [])
        # The saved conversation keeps all of it, including the earlier task's thinking
        saved = thinking_in(history)
        expected = ["old task"] + [f"thought {number}" for number in range(1, 9)]
        self.assertEqual(saved, expected)

    def test_other_models_still_get_all_their_thinking_back(self):
        self.assertIsNone(get_model_profile("ollama_chat/another")["recent_thinking_turns"])
        history = [{"role": "user", "content": "First task"}, reply("old task"), result()]
        self.replies = [self.thinking_reply(number) for number in range(1, 6)]
        self.replies.append(response(content="Done."))
        self.run_task("ollama_chat/another", history)
        expected = ["old task", "thought 1", "thought 2", "thought 3", "thought 4", "thought 5"]
        self.assertEqual(thinking_in(self.requests[-1]), expected)

    def test_the_profile_setting_allows_null_zero_and_whole_numbers(self):
        for good_value in (None, 0, 3):
            check_profile_value("recent_thinking_turns", good_value)
        for bad_value in (-1, 1.5, "3", True):
            with self.assertRaises(ValueError):
                check_profile_value("recent_thinking_turns", bad_value)

    def test_a_user_file_can_turn_trimming_off(self):
        folder = Path(os.environ["HOME"]) / ".oceanus"
        folder.mkdir()
        model_name = model_client.QWEN_Q4_MODEL.removeprefix("ollama_chat/")
        profiles = {"ollama": {model_name: {"recent_thinking_turns": None}}}
        (folder / "model-profiles.json").write_text(json.dumps(profiles))
        self.assertIsNone(get_model_profile(model_client.QWEN_Q4_MODEL)["recent_thinking_turns"])


if __name__ == "__main__":
    unittest.main()
