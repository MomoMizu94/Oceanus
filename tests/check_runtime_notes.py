"""Where temporary turn-budget notes go in a request, and how they are removed. No model calls."""
from copy import deepcopy
import json
import unittest

from agent_core.turn_budget import (
    ANSWER_THEN_CONTINUE_NOTE, RUNTIME_NOTE_PREFIX, add_runtime_note, build_turn_budget_request,
    remove_runtime_notes,
)


def runtime_guidance(messages: list[dict]) -> str:
    """Return the temporary note in one request, or an empty string"""
    last = messages[-1]
    if last.get("role") == "user" and str(last.get("content") or "").startswith(RUNTIME_NOTE_PREFIX):
        return last["content"]
    for message in reversed(messages):
        if message.get("role") != "tool":
            break
        try:
            envelope = json.loads(message["content"])
        except json.JSONDecodeError:
            continue
        if isinstance(envelope, dict) and "runtime_note" in envelope:
            return envelope["runtime_note"]
    return ""


def envelope_message(call_id: str, content: str = "file text") -> dict:
    envelope = {"tool": "read_file", "status": "success", "content": content}
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(envelope, ensure_ascii=False)}


def shell_message(call_id: str, output: str = "Exit code: 0\nSTDOUT:\nok\nSTDERR:\n") -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": output}


def assistant_call(call_id: str) -> dict:
    return {"role": "assistant", "tool_calls": [{"id": call_id, "type": "function",
                                                  "function": {"name": "read_file", "arguments": "{}"}}]}


BASE = [
    {"role": "system", "content": "Built-in rules"},
    {"role": "user", "content": "Fix the parser"},
]


class AddRuntimeNoteTests(unittest.TestCase):
    def test_note_goes_into_newest_envelope_and_system_message_is_untouched(self):
        messages = BASE + [assistant_call("a"), envelope_message("a")]
        original = deepcopy(messages)
        request = add_runtime_note(messages, "Check the change now.")

        self.assertEqual(messages, original)
        self.assertEqual(request[0], original[0])
        self.assertEqual(len(request), len(original))
        envelope = json.loads(request[-1]["content"])
        self.assertEqual(envelope["runtime_note"], "Check the change now.")
        self.assertEqual(list(envelope)[:2], ["tool", "status"])

    def test_plain_shell_output_after_an_envelope_uses_the_envelope(self):
        messages = BASE + [assistant_call("a"), envelope_message("a"), shell_message("b")]
        request = add_runtime_note(messages, "Note")
        self.assertEqual(json.loads(request[-2]["content"])["runtime_note"], "Note")
        self.assertEqual(request[-1], messages[-1])

    def test_batch_with_only_plain_output_gets_a_trailing_user_note(self):
        messages = BASE + [assistant_call("a"), shell_message("a")]
        request = add_runtime_note(messages, "Note")
        self.assertEqual(request[:-1], messages)
        self.assertEqual(request[-1], {"role": "user", "content": RUNTIME_NOTE_PREFIX + "Note"})

    def test_envelopes_from_an_older_batch_are_not_used(self):
        messages = BASE + [assistant_call("a"), envelope_message("a"), assistant_call("b"), shell_message("b")]
        request = add_runtime_note(messages, "Note")
        self.assertEqual(request[:-1], messages)
        self.assertEqual(request[-1]["role"], "user")

    def test_request_without_tool_results_gets_a_trailing_user_note(self):
        request = add_runtime_note(BASE, "Note")
        self.assertEqual(request[:-1], BASE)
        self.assertEqual(runtime_guidance(request), RUNTIME_NOTE_PREFIX + "Note")

    def test_json_shell_output_is_not_mistaken_for_an_envelope(self):
        output = json.dumps({"status": "ok", "tool": "pytest"})
        messages = BASE + [assistant_call("a"), shell_message("a", output)]
        request = add_runtime_note(messages, "Note")
        self.assertEqual(request[-2]["content"], output)
        self.assertEqual(request[-1]["role"], "user")

    def test_turn_budget_uses_the_note_and_leaves_early_requests_alone(self):
        messages = BASE + [assistant_call("a"), envelope_message("a")]
        self.assertIs(build_turn_budget_request(messages, 1, 20), messages)
        request = build_turn_budget_request(messages, 15, 20)
        self.assertEqual(request[0], BASE[0])
        self.assertIn("5 turns remaining", runtime_guidance(request))

    def test_answer_then_continue_note_joins_other_reminders(self):
        messages = BASE + [{"role": "user", "content": "How long until you're done?"}]
        request = build_turn_budget_request(messages, 1, 20, answer_then_continue=True)
        self.assertEqual(runtime_guidance(request), RUNTIME_NOTE_PREFIX + ANSWER_THEN_CONTINUE_NOTE)
        # Near the turn limit, both reminders go into the same note
        request = build_turn_budget_request(messages, 16, 20, answer_then_continue=True)
        self.assertIn("4 turns remaining", runtime_guidance(request))
        self.assertIn(ANSWER_THEN_CONTINUE_NOTE, runtime_guidance(request))

    def test_answer_then_continue_note_is_left_out_of_the_last_turn(self):
        # The last turn can't run tools, so asking to keep working would contradict it
        messages = BASE + [{"role": "user", "content": "How long until you're done?"}]
        request = build_turn_budget_request(messages, 20, 20, answer_then_continue=True)
        self.assertNotIn(ANSWER_THEN_CONTINUE_NOTE, runtime_guidance(request))


class RemoveRuntimeNotesTests(unittest.TestCase):
    def test_removal_restores_the_original_messages_exactly(self):
        cases = [
            BASE + [assistant_call("a"), envelope_message("a", "text with ä and \"quotes\"")],
            BASE + [assistant_call("a"), envelope_message("a"), shell_message("b")],
            BASE + [assistant_call("a"), shell_message("a")],
            BASE,
        ]
        for messages in cases:
            with self.subTest(length=len(messages)):
                request = add_runtime_note(messages, "Note")
                remove_runtime_notes(request)
                self.assertEqual(request, messages)

    def test_removal_keeps_messages_without_notes(self):
        messages = BASE + [assistant_call("a"), envelope_message("a")]
        copy = deepcopy(messages)
        remove_runtime_notes(copy)
        self.assertEqual(copy, messages)


if __name__ == "__main__":
    unittest.main()
