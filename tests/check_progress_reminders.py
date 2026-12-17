"""Exercise progress reminders across complete tool batches."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from agent_core.loop import run_agent
from agent_core.turn_budget import PROGRESS_REMINDER
from tests.check_model_truncation import response, tool
from tests.check_runtime_notes import runtime_guidance


class ProgressReminderTests(unittest.TestCase):
    def run_script(self, batches, max_turns, callback):
        history = []
        snapshots = []
        replies = []
        for index, (content, count) in enumerate(batches):
            calls = []
            for number in range(count):
                calls.append(tool("read_file", '{"path":"demo.txt"}', f"call_{index}_{number}"))
            replies.append(response(content=content, calls=calls).choices[0].message)
        replies.append(response().choices[0].message)

        def model(messages, **kwargs):
            snapshots.append(deepcopy(messages))
            return replies[len(snapshots) - 1]

        with patch("agent_core.loop.call_model", side_effect=model):
            answer = run_agent("Check", system_prompt="Base", allowed_tools=set(),
                               conversation_history=history, max_turns=max_turns, on_progress=callback)
        self.assertEqual(answer, "Done.")
        self.assertEqual(history[0]["content"], "Base")
        # Reminders go near the end, so the system message never changes and the prompt cache holds
        for messages in snapshots:
            self.assertEqual(messages[0], {"role": "system", "content": "Base"})
        return [PROGRESS_REMINDER in runtime_guidance(messages) for messages in snapshots]

    def test_requests_update_after_three_silent_calls_and_resets_on_commentary(self):
        emitted = []
        batches = [(None, 2), (" ", 1), (None, 1), ("I found the missing file.", 1), (None, 1)]
        self.assertEqual(self.run_script(batches, 15, emitted.append),
                         [False, False, True, False, False, False])
        self.assertIn("Agent: I found the missing file.", emitted)
        summaries = [message for message in emitted if message.startswith("Progress:")]
        self.assertEqual(summaries, [
            "Progress: read_file: error, read_file: error, read_file: error. Next request: read_file."
        ])

    def test_model_commentary_replaces_fallback_and_a_long_batch_gets_updates(self):
        emitted = []
        self.run_script([(None, 4), (None, 2), ("Starting the next check.", 1)], 10, emitted.append)
        summaries = [message for message in emitted if message.startswith("Progress:")]
        self.assertEqual(len(summaries), 1)
        self.assertIn("Agent: Starting the next check.", emitted)

    def test_final_turn_and_runs_without_progress_listener_skip_reminders(self):
        self.assertEqual(self.run_script([(None, 3)], 2, print), [False, False])
        self.assertEqual(self.run_script([(None, 3)], 10, None), [False, False])

    def test_reminder_works_alongside_turn_budget(self):
        self.assertEqual(self.run_script([(None, 3)], 4, [].append), [False, True])

    def test_first_successful_write_prompts_one_early_check(self):
        for permitted in (set(), {"write_file"}):
            with self.subTest(permitted=permitted):
                history = []
                prompts = []
                def model(messages, **kwargs):
                    prompts.append(runtime_guidance(messages))
                    if len(prompts) <= 2:
                        call = tool(call_id=f"write_{len(prompts)}")
                        return response(content=None, calls=[call]).choices[0].message
                    return response().choices[0].message
                with patch("agent_core.loop.call_model", side_effect=model), patch(
                    "agent_core.loop.get_tool_function", return_value=lambda *args, **kwargs: "Wrote file"
                ):
                    run_agent("Update files", system_prompt="Base", allowed_tools=permitted,
                              conversation_history=history)
                marker = "exercise one changed path now"
                self.assertEqual([marker in prompt for prompt in prompts], [False, bool(permitted), False])
                self.assertNotIn(marker, str(history))


if __name__ == "__main__":
    unittest.main()
