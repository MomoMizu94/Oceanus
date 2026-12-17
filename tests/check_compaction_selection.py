"""Check which complete exchanges can become summary candidates"""

import copy
import json
import unittest

from agent_core.compaction import MAX_KEPT_SKILL_CHARS, group_tool_exchanges, select_compaction_messages
from agent_core.skills import previously_loaded_skills
from tests.check_compaction_groups import tool_request, tool_result


def load_call(call_id, skill_name):
    """ Return one load_skill call as the model makes it """
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "load_skill", "arguments": json.dumps({"name": skill_name})},
    }


def read_call(call_id):
    """ Return one read_file call """
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path":"demo.py"}'},
    }


def load_result(call_id, skill_name, status="success", body=""):
    """ Return the tool result of a load_skill call, as Oceanus saves it """
    content = f"Loaded skill {skill_name}. Tools it adds for the rest of this conversation: none.\n\n" \
              f"Instructions of {skill_name}{body}"
    if status != "success":
        content = f"Unknown skill {skill_name!r}"
    envelope = {"tool": "load_skill", "status": status, "content": content}
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(envelope)}


def four_recent_groups():
    """ Return four newer exchanges, which summarizing always keeps """
    messages = []
    for call_id in ("r1", "r2", "r3", "r4"):
        messages.extend([tool_request(call_id), tool_result(call_id)])
    return messages


class SkillLoadKeepingTests(unittest.TestCase):
    def test_an_old_skill_load_stays_and_the_next_task_finds_it(self):
        # The second summary in a 2026-12-16 JRPG run dropped two loaded skills' instructions
        load_request = {"role": "assistant", "content": "", "tool_calls": [load_call("s1", "unslop")]}
        messages = [
            {"role": "system", "content": "Rules"},
            {"role": "user", "content": "Rewrite the README"},
            load_request, load_result("s1", "unslop"),
            tool_request("a"), tool_result("a"),
        ] + four_recent_groups()
        selected = select_compaction_messages(messages)
        self.assertEqual(selected["skill_loads"], messages[2:4])
        self.assertEqual(selected["to_summarize"], messages[4:6])
        self.assertEqual(selected["to_keep"], messages[:2] + messages[6:])
        self.assertEqual(previously_loaded_skills(selected["skill_loads"]), ["unslop"])
        group_tool_exchanges(selected["skill_loads"])

    def test_a_load_made_with_other_calls_keeps_only_the_load(self):
        # Run A loaded two skills and read files in one reply
        request = {
            "role": "assistant", "content": "Let me load the skills and read the menu",
            "reasoning_content": "Thinking about the menu",
            "tool_calls": [read_call("a"), load_call("s1", "unslop"), read_call("b")],
        }
        messages = [
            {"role": "user", "content": "Add a menu"},
            request,
            tool_result("b", "Menu code " * 200), load_result("s1", "unslop"), tool_result("a"),
        ] + four_recent_groups()
        original = copy.deepcopy(messages)
        selected = select_compaction_messages(messages)

        kept_load = [
            {"role": "assistant", "content": "", "tool_calls": [load_call("s1", "unslop")]},
            load_result("s1", "unslop"),
        ]
        self.assertEqual(selected["skill_loads"], kept_load)
        self.assertEqual(selected["to_keep"], [messages[0]] + messages[5:])
        summarized_request = {
            "role": "assistant", "content": "Let me load the skills and read the menu",
            "reasoning_content": "Thinking about the menu",
            "tool_calls": [read_call("a"), read_call("b")],
        }
        self.assertEqual(
            selected["to_summarize"],
            [summarized_request, tool_result("b", "Menu code " * 200), tool_result("a")],
        )
        group_tool_exchanges(selected["skill_loads"])
        group_tool_exchanges(selected["to_summarize"])
        self.assertEqual(messages, original)

    def test_the_text_beside_a_lone_load_goes_to_the_summary(self):
        request = {"role": "assistant", "content": "Loading the skill", "tool_calls": [load_call("s1", "unslop")]}
        messages = [
            {"role": "user", "content": "Rewrite the README"},
            request, load_result("s1", "unslop"),
        ] + four_recent_groups()
        selected = select_compaction_messages(messages)
        self.assertEqual(selected["to_summarize"], [{"role": "assistant", "content": "Loading the skill"}])
        self.assertEqual(selected["skill_loads"], [
            {"role": "assistant", "content": "", "tool_calls": [load_call("s1", "unslop")]},
            load_result("s1", "unslop"),
        ])

    def test_a_failed_load_is_summarized(self):
        load_request = {"role": "assistant", "content": "", "tool_calls": [load_call("s1", "unknown")]}
        messages = [
            {"role": "user", "content": "Rewrite the README"},
            load_request, load_result("s1", "unknown", status="error"),
        ] + four_recent_groups()
        selected = select_compaction_messages(messages)
        self.assertEqual(selected["to_summarize"], messages[1:3])
        self.assertEqual(selected["skill_loads"], [])

    def test_a_skill_loaded_twice_keeps_only_its_newest_load(self):
        first = {"role": "assistant", "content": "", "tool_calls": [load_call("s1", "unslop")]}
        second = {"role": "assistant", "content": "", "tool_calls": [load_call("s2", "unslop")]}
        messages = [
            {"role": "user", "content": "Rewrite the README"},
            first, load_result("s1", "unslop"),
            second, load_result("s2", "unslop"),
        ] + four_recent_groups()
        selected = select_compaction_messages(messages)
        self.assertEqual(selected["to_summarize"], messages[1:3])
        self.assertEqual(selected["skill_loads"], messages[3:5])

    def test_a_reused_call_id_keeps_only_the_load(self):
        # Ids only need to be unique within one reply, and some models reuse "call_0"
        read_request = {"role": "assistant", "content": "reading", "tool_calls": [read_call("call_0")]}
        messages = [
            {"role": "user", "content": "Rewrite the README"},
            {"role": "assistant", "content": "", "tool_calls": [load_call("call_0", "unslop")]},
            load_result("call_0", "unslop"),
            read_request, tool_result("call_0", "Old README " * 400),
        ] + four_recent_groups()
        selected = select_compaction_messages(messages)
        self.assertEqual(selected["skill_loads"], messages[1:3])
        self.assertEqual(selected["to_summarize"], messages[3:5])

    def test_a_load_with_unreadable_arguments_is_summarized(self):
        for arguments in ('{"name": {"nested": 1}}', "not json", '["unslop"]', '{"name": ""}'):
            with self.subTest(arguments=arguments):
                call = load_call("s1", "unslop")
                call["function"]["arguments"] = arguments
                messages = [
                    {"role": "user", "content": "Rewrite the README"},
                    {"role": "assistant", "content": "", "tool_calls": [call]},
                    load_result("s1", "unslop"),
                ] + four_recent_groups()
                selected = select_compaction_messages(messages)
                self.assertEqual(selected["to_summarize"], messages[1:3])
                self.assertEqual(selected["skill_loads"], [])

    def test_loads_past_the_size_limit_are_summarized_oldest_first(self):
        # Each load is a bit under half the limit, so only the two newest fit
        body = "x" * (MAX_KEPT_SKILL_CHARS // 2 - 1000)
        messages = [{"role": "user", "content": "Build the game"}]
        for number, name in enumerate(("planning", "tdd", "debugging")):
            messages.append({"role": "assistant", "content": "", "tool_calls": [load_call(f"s{number}", name)]})
            messages.append(load_result(f"s{number}", name, body=body))
        messages += four_recent_groups()
        selected = select_compaction_messages(messages)
        self.assertEqual(selected["to_summarize"], messages[1:3])
        self.assertEqual(previously_loaded_skills(selected["skill_loads"]), ["tdd", "debugging"])

    def test_loads_can_be_summarized_like_any_other_exchange(self):
        load_request = {"role": "assistant", "content": "", "tool_calls": [load_call("s1", "unslop")]}
        messages = [
            {"role": "user", "content": "Rewrite the README"},
            load_request, load_result("s1", "unslop"),
        ] + four_recent_groups()
        selected = select_compaction_messages(messages, keep_skill_loads=False)
        self.assertEqual(selected["to_summarize"], messages[1:3])
        self.assertEqual(selected["skill_loads"], [])
        for value in (None, 1, "yes"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    select_compaction_messages(messages, keep_skill_loads=value)

    def test_a_kept_load_stays_through_a_second_summary(self):
        load_request = {"role": "assistant", "content": "", "tool_calls": [load_call("s1", "unslop")]}
        messages = [
            {"role": "user", "content": "Rewrite the README"},
            load_request, load_result("s1", "unslop"),
        ] + four_recent_groups()
        first_pass = select_compaction_messages(messages)
        # The compacted context puts kept loads first, then the summary, then the kept messages
        summary = {"role": "assistant", "content": "Summary of earlier conversation"}
        later = first_pass["skill_loads"] + [summary] + first_pass["to_keep"]
        for call_id in ("n1", "n2", "n3", "n4"):
            later.extend([tool_request(call_id), tool_result(call_id)])
        second_pass = select_compaction_messages(later)
        self.assertEqual(second_pass["skill_loads"], messages[1:3])
        self.assertEqual(previously_loaded_skills(second_pass["skill_loads"]), ["unslop"])


class CompactionSelectionTests(unittest.TestCase):
    def test_default_keeps_four_recent_groups_and_the_current_request(self):
        messages = [
            {"role": "system", "content": "Keep public APIs stable"},
            {"role": "user", "content": "Explain the code"},
            {"role": "assistant", "content": "Explanation"},
            {"role": "user", "content": "Now fix the bug"},
            tool_request("a"), tool_result("a"),
            tool_request("b"), tool_result("b"),
            {"role": "assistant", "content": "I will verify the change"},
            tool_request("c"), tool_result("c"),
        ]
        selected = select_compaction_messages(messages)
        self.assertEqual(selected["to_summarize"], messages[1:3])
        self.assertEqual(selected["to_keep"], [messages[0]] + messages[3:])

    def test_old_tool_work_in_the_current_task_can_be_summarized(self):
        messages = [
            {"role": "system", "content": "Follow workspace rules"},
            {"role": "user", "content": "Fix the parser without changing its API"},
            tool_request("a"), tool_result("a"),
            tool_request("b"), tool_result("b"),
            tool_request("c"), tool_result("c"),
        ]
        selected = select_compaction_messages(messages, keep_recent_groups=1)
        self.assertEqual(selected["to_summarize"], messages[2:6])
        self.assertEqual(selected["to_keep"], messages[:2] + messages[6:])
        group_tool_exchanges(selected["to_summarize"])
        group_tool_exchanges(selected["to_keep"])

    def test_one_recent_group_keeps_every_result_in_a_tool_batch(self):
        messages = [
            {"role": "user", "content": "Read the files"},
            {"role": "assistant", "content": "I will inspect them"},
            tool_request("a", "b", "c"),
            tool_result("c"), tool_result("a"), tool_result("b"),
        ]
        selected = select_compaction_messages(messages, keep_recent_groups=1)
        self.assertEqual(selected["to_summarize"], [messages[1]])
        self.assertEqual(selected["to_keep"], [messages[0]] + messages[2:])

    def test_system_instructions_stay_in_their_original_relative_order(self):
        messages = [
            {"role": "system", "content": "Initial instructions"},
            {"role": "user", "content": "Earlier task"},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "system", "content": "Additional instructions"},
            {"role": "user", "content": "Current task"},
        ]
        selected = select_compaction_messages(messages, keep_recent_groups=1)
        self.assertEqual(selected["to_summarize"], messages[1:3])
        self.assertEqual(selected["to_keep"], [messages[0], messages[3], messages[4]])

    def test_old_image_messages_are_summarized(self):
        # Kept old screenshots filled the room after every summary, and the model
        # took them for new requests, so they are summarized like other messages
        messages = [
            {"role": "user", "content": "Compare this screenshot later", "attachments": [
                {"id": "image-1.png", "media_type": "image/png", "width": 200},
            ]},
            {"role": "assistant", "content": "Screenshot noted"},
            {"role": "user", "content": "Now check the code"},
            {"role": "assistant", "content": "Checking"},
        ]
        selected = select_compaction_messages(messages, keep_recent_groups=1)
        self.assertEqual(selected["to_summarize"], messages[:2])
        self.assertEqual(selected["to_keep"], messages[2:])

    def test_images_in_the_current_request_are_kept(self):
        messages = [
            {"role": "user", "content": "Old task"},
            {"role": "assistant", "content": "Done"},
            {"role": "user", "content": "Fix what this shows", "attachments": [{"id": "image-2.png"}]},
            {"role": "assistant", "content": "Looking"},
            {"role": "assistant", "content": "Still looking"},
        ]
        selected = select_compaction_messages(messages, keep_recent_groups=1)
        self.assertIn(messages[2], selected["to_keep"])

    def test_an_image_stays_when_a_follow_up_is_sent_during_its_task(self):
        # A follow-up becomes the latest user message, but the task it joined
        # hasn't given a final reply yet, so the screenshot is still needed
        screenshot = {"role": "user", "content": "Fix the layout shown here", "attachments": [{"id": "image-3.png"}]}
        messages = [
            {"role": "user", "content": "Old task", "attachments": [{"id": "image-1.png"}]},
            {"role": "assistant", "content": "Done"},
            screenshot,
            tool_request("a"), tool_result("a"),
            tool_request("b"), tool_result("b"),
            {"role": "user", "content": "Also make the button blue"},
            tool_request("c"), tool_result("c"),
        ]
        selected = select_compaction_messages(messages, keep_recent_groups=1)
        self.assertIn(screenshot, selected["to_keep"])
        # The earlier task's image and the old tool work can still be summarized
        self.assertIn(messages[0], selected["to_summarize"])
        self.assertIn(messages[3], selected["to_summarize"])

    def test_empty_attachments_do_not_protect_an_old_user_message(self):
        messages = [
            {"role": "user", "content": "Old task", "attachments": []},
            {"role": "user", "content": "New task"},
        ]
        selected = select_compaction_messages(messages, keep_recent_groups=1)
        self.assertEqual(selected["to_summarize"], [messages[0]])
        self.assertEqual(selected["to_keep"], [messages[1]])

    def test_empty_and_short_histories_have_no_summary_candidates(self):
        cases = [[], [{"role": "user", "content": "Hello"}], [
            {"role": "system", "content": "Instructions"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]]
        for messages in cases:
            with self.subTest(messages=messages):
                selected = select_compaction_messages(messages)
                self.assertEqual(selected, {"to_summarize": [], "to_keep": messages, "skill_loads": []})

    def test_history_without_a_user_message_is_kept_intact(self):
        messages = [
            {"role": "system", "content": "Instructions"},
            tool_request("a"), tool_result("a"),
            {"role": "assistant", "content": "Done"},
        ]
        selected = select_compaction_messages(messages, keep_recent_groups=1)
        self.assertEqual(selected, {"to_summarize": [], "to_keep": messages, "skill_loads": []})

    def test_larger_retention_window_can_keep_the_whole_history(self):
        messages = [
            {"role": "user", "content": "Task"},
            tool_request("a"), tool_result("a"),
            {"role": "assistant", "content": "Done"},
        ]
        selected = select_compaction_messages(messages, keep_recent_groups=100)
        self.assertEqual(selected, {"to_summarize": [], "to_keep": messages, "skill_loads": []})

    def test_both_outputs_are_independent_copies_without_lost_messages(self):
        messages = [
            {"role": "user", "content": "Old task"},
            tool_request("a"), tool_result("a"),
            {"role": "user", "content": "Current task", "attachments": [
                {"id": "image-2.png", "width": 100},
            ]},
        ]
        original = copy.deepcopy(messages)
        selected = select_compaction_messages(messages, keep_recent_groups=1)
        self.assertEqual(selected["to_summarize"], original[:3])
        self.assertEqual(selected["to_keep"], original[3:])
        self.assertEqual(messages, original)
        selected["to_summarize"][1]["tool_calls"][0]["function"]["arguments"] = "{}"
        selected["to_keep"][0]["attachments"][0]["width"] = 999
        self.assertEqual(messages, original)

    def test_invalid_retention_counts_are_rejected(self):
        for count in (0, -1, True, False, 1.5, "4", None):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    select_compaction_messages([], keep_recent_groups=count)

    def test_broken_tool_history_is_rejected_even_when_everything_would_be_kept(self):
        messages = [{"role": "user", "content": "Task"}, tool_request("a")]
        original = copy.deepcopy(messages)
        with self.assertRaises(ValueError):
            select_compaction_messages(messages, keep_recent_groups=100)
        self.assertEqual(messages, original)


if __name__ == "__main__":
    unittest.main()
