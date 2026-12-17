""" Checks for clearing old file and search results before summarizing """

from copy import deepcopy
import os
import unittest
from unittest.mock import Mock, patch

from agent_core import model_client
from agent_core.compaction import CLEARED_NOTE_START, clear_old_tool_results
from agent_core.compaction_runtime import compact_before_request
from agent_core.loop import run_agent
from agent_core.skills import previously_loaded_skills
from tests.check_model_truncation import response, tool
from tests.check_compaction_selection import load_call, load_result


MODEL = model_client.QWEN_Q4_MODEL
# Qwen's tested profile: 98,304 context - 24,576 reply - 4,096 margin
INPUT_ROOM = 69_632


def exchange(call_id: str, name: str, result: str, arguments: str = '{"path":"notes.txt"}') -> list[dict]:
    """ Return one tool request from the model and its result """
    return [
        {"role": "assistant", "content": None, "tool_calls": [tool(name, arguments, call_id)]},
        {"role": "tool", "tool_call_id": call_id, "content": result},
    ]


def recent_exchanges() -> list[dict]:
    """ Return four small exchanges, which are the newest and always stay whole """
    messages = []
    for number in range(4):
        messages.extend(exchange(f"recent{number}", "read_file", "short"))
    return messages


def count_content(messages, tools, **options) -> int:
    """ Stand in for the token estimate: one token per character of content """
    total = 0
    for message in messages:
        total += len(message.get("content") or "")
    return total


class ClearingTests(unittest.TestCase):
    def test_old_large_reads_become_notes(self):
        messages = [
            {"role": "system", "content": "Instructions"},
            {"role": "user", "content": "Fix the parser"},
            *exchange("old", "read_file", "x" * 5000, '{"path":"parser.py","offset":0}'),
            *recent_exchanges(),
        ]
        original = deepcopy(messages)
        cleared, count = clear_old_tool_results(messages)

        self.assertEqual(count, 1)
        note = cleared[3]["content"]
        self.assertTrue(note.startswith(CLEARED_NOTE_START))
        self.assertIn("read_file returned 5,000 characters for parser.py", note)
        self.assertIn("Run the same call again", note)
        # The model's request stays, so it can see the exact arguments to repeat
        self.assertEqual(cleared[2], original[2])
        # Everything else is unchanged, and the messages passed in stay whole
        self.assertEqual(cleared[:3] + cleared[4:], original[:3] + original[4:])
        self.assertEqual(messages, original)

    def test_what_stays(self):
        messages = [
            {"role": "user", "content": "Check things"},
            # Too short to be worth a note
            *exchange("small", "read_file", "x" * 999),
            # Output that can't be had again for free
            *exchange("shell", "run_shell", "x" * 5000, '{"command":"pytest"}'),
            *exchange("web", "fetch_page", "x" * 5000, '{"url":"https://example.com"}'),
            # The newest four exchanges, even when large
            *exchange("new0", "read_file", "x" * 5000),
            *exchange("new1", "search_files", "x" * 5000),
            *exchange("new2", "list_directory", "x" * 5000),
            *exchange("new3", "find_files", "x" * 5000),
        ]
        cleared, count = clear_old_tool_results(messages)
        self.assertEqual(count, 0)
        self.assertEqual(cleared, messages)

    def test_a_note_is_never_cleared_again(self):
        messages = [
            {"role": "user", "content": "Read it"},
            *exchange("old", "read_pdf", "x" * 5000),
            *recent_exchanges(),
        ]
        cleared_once, first_count = clear_old_tool_results(messages)
        cleared_twice, second_count = clear_old_tool_results(cleared_once)
        self.assertEqual(first_count, 1)
        self.assertEqual(second_count, 0)
        self.assertEqual(cleared_twice, cleared_once)

    def test_unreadable_arguments_leave_out_the_path(self):
        messages = [
            {"role": "user", "content": "Read it"},
            *exchange("old", "read_file", "x" * 5000, "not json"),
            *recent_exchanges(),
        ]
        cleared, _ = clear_old_tool_results(messages)
        self.assertIn("read_file returned 5,000 characters. Run", cleared[2]["content"])


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        # Keep HOME, so the profile comes from the test's own home folder
        environment = patch.dict(os.environ, {"HOME": os.environ["HOME"]}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        estimate = patch("agent_core.compaction_runtime.estimate_request_tokens", side_effect=count_content)
        estimate.start()
        self.addCleanup(estimate.stop)
        summary = patch(
            "agent_core.compaction_runtime.generate_compaction_summary", return_value="Older work: parser read.",
        )
        self.summary = summary.start()
        self.addCleanup(summary.stop)
        self.progress = []

    def compact(self, messages, **options):
        return compact_before_request(messages, [], model=MODEL, on_progress=self.progress.append, **options)

    def test_below_the_limit_nothing_changes(self):
        messages = [{"role": "user", "content": "Hi"}, *exchange("old", "read_file", "x" * 5000), *recent_exchanges()]
        original = deepcopy(messages)
        self.assertIsNone(self.compact(messages))
        self.assertEqual(messages, original)

    def test_clearing_that_leaves_plenty_of_room_skips_the_summary(self):
        messages = [{"role": "user", "content": "Fix the parser"}]
        for number in range(3):
            messages.extend(exchange(f"old{number}", "read_file", "x" * 30_000))
        messages.extend(recent_exchanges())

        self.assertEqual(self.compact(messages), "cleared")
        self.summary.assert_not_called()
        cleared_results = [m for m in messages if (m.get("content") or "").startswith(CLEARED_NOTE_START)]
        self.assertEqual(len(cleared_results), 3)
        self.assertIn("Cleared 3 old file and search results", self.progress[0])

    def test_clearing_that_leaves_little_room_still_summarizes(self):
        messages = [
            {"role": "user", "content": "Fix the parser"},
            # 70,000 characters that clearing can't touch, which is above 70% of the room
            {"role": "assistant", "content": "Long findings " * 5000},
            {"role": "user", "content": "Go on"},
            *exchange("old", "read_file", "x" * 10_000),
            {"role": "user", "content": "Now fix it"},
            *recent_exchanges(),
        ]
        self.assertGreater(count_content(messages, []), INPUT_ROOM)

        self.assertEqual(self.compact(messages), "summarized")
        # The summary reads the full file, so it can keep facts the model never wrote down
        summarized = self.summary.call_args.args[0]
        tool_results = [m for m in summarized if m["role"] == "tool"]
        self.assertEqual(tool_results[0]["content"], "x" * 10_000)

    def test_a_failed_summary_falls_back_to_the_cleared_copy(self):
        messages = [
            {"role": "user", "content": "Fix the parser"},
            # 63,000 characters: too much with the old read, and enough room once it's cleared
            {"role": "assistant", "content": "Long findings " * 4500},
            {"role": "user", "content": "Go on"},
            *exchange("old", "read_file", "x" * 10_000),
            {"role": "user", "content": "Now fix it"},
            *recent_exchanges(),
        ]
        self.assertGreater(count_content(messages, []), INPUT_ROOM)
        self.summary.side_effect = model_client.ModelResponseError("The model timed out")

        # The cleared copy fits, though it leaves less room than the target
        self.assertEqual(self.compact(messages), "cleared")
        tool_results = [m["content"] for m in messages if m["role"] == "tool"]
        self.assertTrue(tool_results[0].startswith(CLEARED_NOTE_START))
        self.assertIn("Summarizing failed: The model timed out", self.progress[-1])

    def test_soon_after_a_summary_any_room_will_do(self):
        messages = [
            {"role": "user", "content": "Fix the parser"},
            {"role": "assistant", "content": "x" * 60_000},
            *exchange("old", "read_file", "x" * 20_000),
            *recent_exchanges(),
        ]
        self.assertEqual(self.compact(messages, summary_allowed=False), "cleared")
        self.summary.assert_not_called()

    def test_soon_after_a_summary_nothing_to_clear_still_stops(self):
        messages = [
            {"role": "user", "content": "Fix the parser"},
            {"role": "assistant", "content": "x" * 80_000},
            *recent_exchanges(),
        ]
        original = deepcopy(messages)
        with self.assertRaisesRegex(model_client.ModelResponseError, "less than 5 turns"):
            self.compact(messages, summary_allowed=False)
        self.assertEqual(messages, original)

    def test_a_summary_keeps_the_loaded_skill_before_itself(self):
        load_request = {"role": "assistant", "content": "", "tool_calls": [load_call("load", "unslop")]}
        messages = [
            {"role": "user", "content": "Fix the parser"},
            load_request, load_result("load", "unslop"),
            {"role": "assistant", "content": "Long findings " * 5000},
            {"role": "user", "content": "Now fix it"},
            *recent_exchanges(),
        ]
        self.assertEqual(self.compact(messages), "summarized")
        self.assertEqual(messages[:2], [load_request, load_result("load", "unslop")])
        self.assertTrue(messages[2]["content"].endswith("Older work: parser read."))
        self.assertEqual(messages[3], {"role": "user", "content": "Now fix it"})
        self.assertEqual(previously_loaded_skills(messages), ["unslop"])

    def test_when_only_a_skill_load_is_old_it_is_summarized_as_before(self):
        # Shell results can't be cleared, so the four newest exchanges fill the context
        messages = [
            {"role": "user", "content": "Fix the parser"},
            {"role": "assistant", "content": "", "tool_calls": [load_call("load", "unslop")]},
            load_result("load", "unslop", body="Write plainly. " * 200),
        ]
        for number in range(4):
            messages.extend(exchange(f"recent{number}", "run_shell", "y" * 18_000))
        self.assertGreater(count_content(messages, []), INPUT_ROOM)

        self.assertEqual(self.compact(messages), "summarized")
        summarized = self.summary.call_args.args[0]
        self.assertEqual(summarized[1]["tool_call_id"], "load")
        self.assertEqual(previously_loaded_skills(messages), [])

    def test_kept_loads_that_leave_no_room_are_summarized_too(self):
        # Only a short line is left to summarize, and the summary is longer than that line
        messages = [
            {"role": "user", "content": "Fix the parser"},
            {"role": "assistant", "content": "Loading", "tool_calls": [load_call("load", "unslop")]},
            load_result("load", "unslop", body="Write plainly. " * 200),
        ]
        for number in range(4):
            messages.extend(exchange(f"recent{number}", "run_shell", "y" * 18_000))

        self.assertEqual(self.compact(messages), "summarized")
        self.summary.assert_called_once()
        self.assertEqual(self.summary.call_args.args[0], [{"role": "assistant", "content": "Loading"}])
        self.assertEqual(previously_loaded_skills(messages), [])
        self.assertEqual(messages[1], {"role": "user", "content": "Fix the parser"})


class LoopTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {"HOME": os.environ["HOME"]}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def test_full_history_keeps_the_results_and_clearing_doesnt_use_up_the_summary(self):
        history = [{"role": "user", "content": "Earlier task"}]
        for number in range(3):
            history.extend(exchange(f"old{number}", "read_file", "x" * 30_000))
        history.extend(recent_exchanges())
        history.append({"role": "assistant", "content": "Earlier answer"})
        active = deepcopy(history)
        seen = []

        def model(messages, **options):
            seen.append(deepcopy(messages))
            return response().choices[0].message

        with patch("agent_core.compaction_runtime.estimate_request_tokens", side_effect=count_content), \
                patch("agent_core.loop.call_model", side_effect=model):
            answer = run_agent(
                "Fix the parser", model=MODEL, conversation_history=history,
                active_messages=active, allowed_tools=set(),
            )

        self.assertEqual(answer, "Done.")
        # The model saw notes, and the working context keeps them for later requests
        sent_results = [m["content"] for m in seen[0] if m["role"] == "tool"]
        self.assertEqual(sum(text.startswith(CLEARED_NOTE_START) for text in sent_results), 3)
        kept_results = [m["content"] for m in active if m["role"] == "tool"]
        self.assertEqual(sum(text.startswith(CLEARED_NOTE_START) for text in kept_results), 3)
        # The full history still has every original result
        for message in history:
            if message["role"] == "tool":
                self.assertFalse(message["content"].startswith(CLEARED_NOTE_START))

    def test_each_clearing_leaves_this_tasks_summary_available(self):
        calls = []

        def compact(messages, tools, **options):
            calls.append(not options["summary_allowed"])
            return ["cleared", "summarized", None][len(calls) - 1]

        replies = [
            response("tool_calls", None, [tool("read_file", '{"path":"a"}', "a")]).choices[0].message,
            response("tool_calls", None, [tool("read_file", '{"path":"b"}', "b")]).choices[0].message,
            response().choices[0].message,
        ]
        with patch("agent_core.loop.compact_before_request", side_effect=compact), \
                patch("agent_core.loop.call_model", side_effect=replies), \
                patch("agent_core.loop.get_tool_function", return_value=Mock(return_value="text")):
            answer = run_agent("Read two files", model=MODEL, allowed_tools={"read_file"})
        self.assertEqual(answer, "Done.")
        # A clearing doesn't count, so the next check may still summarize. After that it may not.
        self.assertEqual(calls, [False, False, True])

    def test_a_task_may_summarize_again_five_turns_after_its_last_summary(self):
        allowed = []
        summary_turns = []

        def compact(messages, tools, **options):
            allowed.append(options["summary_allowed"])
            turn = len(allowed)
            # Summarize on the first turn, and again as soon as it's allowed
            if turn == 1 or (turn > 1 and options["summary_allowed"]):
                summary_turns.append(turn)
                return "summarized"
            return None

        replies = []
        for number in range(1, 9):
            call = tool("read_file", f'{{"path":"{number}"}}', f"call_{number}")
            replies.append(response("tool_calls", None, [call]).choices[0].message)
        replies.append(response().choices[0].message)
        with patch("agent_core.loop.compact_before_request", side_effect=compact), \
                patch("agent_core.loop.call_model", side_effect=replies), \
                patch("agent_core.loop.get_tool_function", return_value=Mock(return_value="text")):
            answer = run_agent("Read nine files", model=MODEL, allowed_tools={"read_file"})
        self.assertEqual(answer, "Done.")
        self.assertEqual(allowed, [True, False, False, False, False, True, False, False, False])
        self.assertEqual(summary_turns, [1, 6])


if __name__ == "__main__":
    unittest.main()
