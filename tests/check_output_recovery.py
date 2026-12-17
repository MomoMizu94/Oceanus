""" Check bounded recovery with provider responses and tools controlled by tests """

from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core import model_client
from agent_core.cli import main
from agent_core.loop import run_agent
from agent_core.memory.session import load_session_state, save_session
from agent_core.output_recovery import (
    RECOVERY_FINAL_GUIDANCE, RECOVERY_GUIDANCE, RECOVERY_STEP_GUIDANCE, build_recovery_request,
)
from tests.check_compaction_integration import history_fixture
from tests.check_model_truncation import response, tool, with_ollama_status


class OutputRecoveryTests(unittest.TestCase):
    def setUp(self):
        # Keep HOME, so model profiles come from the test's own home folder, not the real one
        environment = patch.dict(os.environ, {"HOME": os.environ["HOME"]}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.history = []
        self.active = []
        self.progress = []
        self.requests = []
        self.replies = [response("length", "Unfinished"), response(content="Recovered answer")]
        provider_patch = patch("agent_core.model_client.completion", side_effect=self.complete)
        self.provider = provider_patch.start()
        self.addCleanup(provider_patch.stop)

    def complete(self, **options):
        self.requests.append(deepcopy(options["messages"]))
        reply = self.replies.pop(0)
        # Ollama says "stop" for a finished tool call and "length" for a cut-off answer
        reason = reply.choices[0].finish_reason
        if reason == "tool_calls":
            reason = "stop"
        return with_ollama_status(reply, reason)

    def run_task(self, **options):
        arguments = {
            "conversation_history": self.history, "active_messages": self.active,
            "on_progress": self.progress.append, "allowed_tools": set(),
        }
        arguments.update(options)
        return run_agent("Fix the parser", **arguments)

    def assert_no_saved_guidance(self):
        for view in (self.history, self.active):
            self.assertNotIn(RECOVERY_GUIDANCE, str(view))
            self.assertNotIn(RECOVERY_STEP_GUIDANCE, str(view))
            self.assertNotIn(RECOVERY_FINAL_GUIDANCE, str(view))
            self.assertNotIn("Unfinished", str(view))

    def test_success_uses_temporary_guidance_and_preserves_both_histories(self):
        self.assertEqual(self.run_task(system_prompt="Keep the API"), "Recovered answer")
        self.assertEqual(self.provider.call_count, 2)
        self.assertEqual(self.requests[0][0]["content"], "Keep the API")
        self.assertEqual(self.requests[1][0]["content"], "Keep the API\n\n" + RECOVERY_GUIDANCE)
        self.assertEqual(self.requests[1][1:], self.requests[0][1:])
        self.assertEqual(self.history, self.active)
        self.assertEqual(self.history[-1]["content"], "Recovered answer")
        self.assert_no_saved_guidance()
        self.assertTrue(any("Retrying with guidance" in item for item in self.progress))
        self.assertIn("Output-limit recovery returned a complete response.", self.progress)

    def test_guidance_without_existing_instructions_is_not_saved(self):
        self.assertEqual(self.run_task(), "Recovered answer")
        self.assertEqual(self.requests[1][0], {"role": "system", "content": RECOVERY_GUIDANCE})
        self.assertEqual([item["role"] for item in self.history], ["user", "assistant"])
        self.assert_no_saved_guidance()

    def test_request_copy_preserves_nested_tool_fields_and_additional_instructions(self):
        messages = [
            {"role": "system", "content": "First rule"},
            {"role": "system", "content": "Second rule"},
            {"role": "assistant", "tool_calls": [tool()]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Completed"},
        ]
        original = deepcopy(messages)
        request = build_recovery_request(messages)
        self.assertEqual(request[1:], messages[1:])
        request[2]["tool_calls"][0]["function"]["arguments"] = "Changed"
        self.assertEqual(messages, original)

    def test_third_truncation_stops_after_two_retries(self):
        self.replies = [response("length"), response("length"), response("length")]
        answer = self.run_task()
        self.assertIn("already used", answer)
        self.assertEqual(self.provider.call_count, 3)
        self.assertEqual(self.history, [{"role": "user", "content": "Fix the parser"}])
        self.assertEqual(self.active, self.history)

    def test_no_retry_on_last_turn(self):
        answer = self.run_task(max_turns=1)
        self.assertIn("turn limit", answer)
        self.assertIn("output limit", answer)
        self.provider.assert_called_once()

    def test_queued_followup_skips_compaction_on_retry(self):
        queued = Event()
        def complete(**options):
            queued.set()
            return self.complete(**options)

        self.provider.side_effect = complete
        with patch("agent_core.loop.compact_before_request", return_value=None) as compact:
            self.assertIsNone(self.run_task(followups_waiting=queued.is_set))
        compact.assert_called_once()
        self.provider.assert_called_once()

    def test_followup_arriving_during_compaction_skips_model_call(self):
        queued = Event()
        def compact(*args, **kwargs):
            queued.set()
            return None

        with patch("agent_core.loop.compact_before_request", side_effect=compact):
            self.assertIsNone(self.run_task(followups_waiting=queued.is_set))
        self.provider.assert_not_called()

    def test_retry_uses_next_turn_and_cannot_execute_tools_on_final_turn(self):
        self.replies = [response("length"), response("tool_calls", None, [tool()])]
        with patch("agent_core.loop.get_tool_function") as lookup:
            answer = self.run_task(max_turns=2, allowed_tools={"write_file"})
        self.assertIn("Stopped after 2", answer)
        lookup.assert_not_called()
        self.assertEqual(len(self.history), 1)
        self.assertIn("This is model turn: 2/2", self.progress)
        self.assertNotIn("Output-limit recovery returned a complete response.", self.progress)

    def test_recovered_qwen_final_request_offers_only_text(self):
        answer = self.run_task(model=model_client.QWEN_Q4_MODEL, max_turns=2, allowed_tools={"write_file"})
        first, last = self.provider.call_args_list
        self.assertTrue(first.kwargs["tools"])
        self.assertIsNone(last.kwargs["tools"])
        self.assertEqual(self.requests[-1][-1], {"role": "user", "content": RECOVERY_FINAL_GUIDANCE})
        self.assertEqual(answer, "Recovered answer")
        self.assert_no_saved_guidance()

    def test_final_recovery_compaction_protects_actual_task_and_saves_no_runtime_message(self):
        self.history = history_fixture()
        self.active = deepcopy(self.history)
        with patch("agent_core.compaction_runtime.estimate_request_tokens", side_effect=[100, 80000]), patch(
            "agent_core.compaction_runtime.generate_compaction_summary", return_value="Earlier work."
        ):
            answer = self.run_task(model=model_client.QWEN_Q4_MODEL, max_turns=2)
        self.assertEqual(answer, "Recovered answer")
        self.assertIn({"role": "user", "content": "Fix the parser"}, self.active)
        self.assertTrue(any("Earlier work." in str(message) for message in self.active))
        self.assert_no_saved_guidance()

    def test_successful_tool_response_does_not_reset_recovery_allowance(self):
        self.replies = [
            response("length"), response("tool_calls", None, [tool()]), response("length"), response("length"),
        ]
        handler = Mock(return_value="Completed")
        with patch("agent_core.loop.get_tool_function", return_value=handler):
            answer = self.run_task(allowed_tools={"write_file"})
        self.assertIn("already used", answer)
        self.assertEqual(self.provider.call_count, 4)
        handler.assert_called_once()
        self.assertNotIn(RECOVERY_GUIDANCE, str(self.requests[2]))
        self.assertEqual(self.history[-1]["role"], "tool")
        self.assert_no_saved_guidance()

    def test_completed_tool_result_reaches_retry_without_reexecuting_it(self):
        self.replies = [response("tool_calls", None, [tool()]), response("length"), response()]
        handler = Mock(return_value="Completed edit")
        with patch("agent_core.loop.get_tool_function", return_value=handler):
            self.assertEqual(self.run_task(allowed_tools={"write_file"}), "Done.")
        handler.assert_called_once()
        self.assertEqual(self.requests[2][-1]["role"], "tool")
        self.assertIn("Completed edit", self.requests[2][-1]["content"])
        self.assertEqual(self.active, self.history)

    def test_retry_still_requires_shell_approval(self):
        self.replies = [response("length"), response("tool_calls", None, [tool("run_shell", '{"command":"printf hello"}')]), response()]
        approval = Mock(return_value=False)
        with patch("agent_core.tools.shell.capture_shell") as execute:
            self.assertEqual(self.run_task(allowed_tools={"run_shell"}, on_approval=approval, permission_mode="read-only"), "Done.")
        approval.assert_called_once()
        execute.assert_not_called()
        self.assertIn("denied", self.history[-2]["content"])

    def test_retry_cannot_expand_tool_allowlist(self):
        self.replies = [response("length"), response("tool_calls", None, [tool()]), response()]
        with patch("agent_core.loop.get_tool_function") as lookup:
            self.assertEqual(self.run_task(), "Done.")
        lookup.assert_not_called()
        self.assertIn("not allowed", self.history[-2]["content"])

    def test_context_and_other_model_errors_are_not_retried(self):
        for error in (model_client.ModelContextLimitError("Context full"),
                      model_client.RequestBudgetExceededError("Too large"),
                      model_client.ModelResponseError("Invalid response")):
            with self.subTest(error=error), patch("agent_core.loop.call_model", side_effect=error) as model:
                self.assertEqual(self.run_task(), str(error))
                model.assert_called_once()
        self.provider.assert_not_called()

    def test_cancellation_when_retry_is_announced_prevents_dispatch(self):
        cancelled = Event()

        def progress(message):
            if "Retrying with guidance" in message:
                cancelled.set()

        answer = self.run_task(on_progress=progress, should_cancel=cancelled.is_set)
        self.assertEqual(answer, "Task cancelled.")
        self.provider.assert_called_once()
        self.assert_no_saved_guidance()

    def test_reasoning_context_output_and_tools_stay_unchanged(self):
        self.assertEqual(self.run_task(model=model_client.QWEN_Q4_MODEL, reasoning="medium"), "Recovered answer")
        first, second = self.provider.call_args_list
        for key in ("model", "max_completion_tokens", "num_ctx", "think", "tools"):
            self.assertEqual(first.kwargs[key], second.kwargs[key])
        self.assertEqual(second.kwargs["think"], "medium")
        self.assertEqual(second.kwargs["max_completion_tokens"], 24576)

    def test_default_qwen_thinks_on_low_after_one_retry_turn(self):
        previous_reply = {
            "role": "assistant", "content": "I checked the level.",
            "reasoning_content": "Prior deliberation", "tool_calls": [tool()],
        }
        previous_result = {"role": "tool", "tool_call_id": "call_1", "content": "Confirmed"}
        self.history = [{"role": "user", "content": "First task"}, previous_reply, previous_result]
        self.active = deepcopy(self.history)
        self.replies = [response("length"), response("tool_calls", None, [tool(call_id="next")]), response()]
        with patch("agent_core.loop.get_tool_function", return_value=Mock(return_value="Wrote file")):
            answer = self.run_task(model=model_client.QWEN_Q4_MODEL, allowed_tools={"write_file"})
        self.assertEqual(answer, "Done.")
        # Only the retry turn runs without thinking. Later turns think on low.
        modes = [call.kwargs["think"] for call in self.provider.call_args_list]
        self.assertEqual(modes, ["medium", False, "low"])
        retry_reply = next(message for message in self.requests[1] if message.get("tool_calls"))
        self.assertEqual(retry_reply["content"], previous_reply["content"])
        self.assertEqual(retry_reply["tool_calls"], previous_reply["tool_calls"])
        self.assertNotIn("reasoning_content", retry_reply)
        self.assertIn(previous_result, self.requests[1])
        # After the retry there's no extra guidance. The earlier task's thinking stays out,
        # because Qwen's profile only sends thinking from the current task's newest replies.
        self.assertIn(retry_reply, self.requests[2])
        self.assertNotIn(RECOVERY_STEP_GUIDANCE, str(self.requests[2]))
        self.assertIn(previous_reply, self.history)
        self.assertIn(previous_reply, self.active)
        self.assertTrue(any("then set to low for the rest of this task." in message for message in self.progress))
        self.assertFalse(any("Turning off model thinking" in message for message in self.progress))
        self.assert_no_saved_guidance()
        self.replies = [response(content="Next task")]
        self.assertEqual(self.run_task(model=model_client.QWEN_Q4_MODEL), "Next task")
        self.assertEqual(self.provider.call_args.kwargs["think"], "medium")
        self.assertIn(retry_reply, self.requests[-1])
        self.assertNotIn(RECOVERY_STEP_GUIDANCE, str(self.requests[-1]))

    def test_a_second_cut_off_keeps_thinking_off_until_the_task_ends(self):
        self.replies = [
            response("length"), response("tool_calls", None, [tool(call_id="first")]),
            response("length"), response("tool_calls", None, [tool(call_id="second")]), response(),
        ]
        with patch("agent_core.loop.get_tool_function", return_value=Mock(return_value="Wrote file")):
            answer = self.run_task(model=model_client.QWEN_Q4_MODEL, allowed_tools={"write_file"})
        self.assertEqual(answer, "Done.")
        modes = [call.kwargs["think"] for call in self.provider.call_args_list]
        self.assertEqual(modes, ["medium", False, "low", False, False])
        # The turn after the second retry still gets the small-steps guidance
        self.assertIn(RECOVERY_STEP_GUIDANCE, self.requests[4][0]["content"])
        notices = [message for message in self.progress if message.startswith("Output limit reached.")]
        self.assertIn("then set to low for the rest of this task.", notices[0])
        self.assertIn("Turning off model thinking for the rest of this task.", notices[1])
        self.assert_no_saved_guidance()
        # The next task starts with thinking on again
        self.replies = [response(content="Next task")]
        self.assertEqual(self.run_task(model=model_client.QWEN_Q4_MODEL), "Next task")
        self.assertEqual(self.provider.call_args.kwargs["think"], "medium")

    def test_compaction_after_recovered_tool_call_keeps_summary_without_system_prompt(self):
        self.history = history_fixture()[1:]
        self.active = deepcopy(self.history)
        self.replies = [response("length"), response("tool_calls", None, [tool()]), response()]
        with patch("agent_core.compaction_runtime.estimate_request_tokens", side_effect=[100, 100, 80000]), patch(
            "agent_core.compaction_runtime.generate_compaction_summary", return_value="Keep parser tests."
        ):
            self.assertEqual(self.run_task(model=model_client.QWEN_Q4_MODEL), "Done.")
        self.assertEqual(self.active[0]["role"], "assistant")
        self.assertIn("Keep parser tests.", self.active[0]["content"])
        self.assert_no_saved_guidance()

    def test_other_model_retry_keeps_provider_reasoning_history(self):
        previous = {"role": "assistant", "content": "Ready", "reasoning_content": "Provider state"}
        self.history = [{"role": "user", "content": "Hello"}, previous]
        self.active = deepcopy(self.history)
        self.run_task(model="ollama_chat/another", reasoning=False)
        self.assertIn(previous, self.requests[1])
        self.assertIs(self.provider.call_args_list[1].kwargs["think"], False)

    def test_guidance_is_subject_to_character_budget(self):
        with patch.dict(os.environ, {"OCEANUS_MAX_REQUEST_CHARS": "200"}):
            answer = self.run_task()
        self.assertIn("request", answer.lower())
        self.provider.assert_called_once()
        self.assert_no_saved_guidance()

    def test_compaction_during_retry_keeps_summary_without_saving_guidance(self):
        for with_system in (True, False):
            with self.subTest(with_system=with_system):
                self.history = history_fixture()
                if not with_system:
                    self.history.pop(0)
                self.active = deepcopy(self.history)
                original = deepcopy(self.history)
                self.replies = [response("length"), response()]
                with patch("agent_core.compaction_runtime.estimate_request_tokens", side_effect=[100, 80000]), patch(
                    "agent_core.compaction_runtime.generate_compaction_summary", return_value="Parser defect found. Preserve tests.",
                ):
                    self.assertEqual(self.run_task(model=model_client.QWEN_Q4_MODEL), "Done.")
                self.assertEqual(self.history[:-2], original)
                self.assertLess(len(self.active), len(self.history))
                self.assert_no_saved_guidance()
                self.assertTrue(any("Parser defect found" in item.get("content", "") for item in self.active))

    def test_session_save_resume_has_no_temporary_guidance(self):
        self.run_task()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            save_session(path, self.history, active_messages=self.active)
            full, active, _ = load_session_state(path)
        self.assertEqual(full, self.history)
        self.assertEqual(active, self.active)
        self.assertNotIn(RECOVERY_GUIDANCE, str(active))
        self.replies = [response("length"), response()]
        self.assertEqual(self.run_task(conversation_history=full, active_messages=active), "Done.")

    def test_cli_reports_recovery_and_saves_only_complete_messages(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            output = StringIO()
            arguments = ["oceanus", "Explain", "--no-tools", "--save", str(path)]
            with patch("sys.argv", arguments), patch("agent_core.cli.build_system_prompt", return_value="Keep instructions"), redirect_stdout(output):
                main()
            full, active, _ = load_session_state(path)
        self.assertIn("Retrying with guidance", output.getvalue())
        self.assertIn("Recovered answer", output.getvalue())
        self.assertEqual(full, active)
        self.assertNotIn(RECOVERY_GUIDANCE, str(full))
        self.assertNotIn("Unfinished", str(full))

    def test_failed_compaction_during_retry_keeps_original_context(self):
        self.history = history_fixture()
        self.active = deepcopy(self.history)
        original = deepcopy(self.history)
        with patch("agent_core.compaction_runtime.estimate_request_tokens", side_effect=[100, 80000]), patch(
            "agent_core.compaction_runtime.generate_compaction_summary", side_effect=TimeoutError("Timed out"),
        ):
            answer = self.run_task(model=model_client.QWEN_Q4_MODEL)
        self.assertIn("automatic compaction", answer)
        self.provider.assert_called_once()
        self.assertEqual(self.history[:-1], original)
        self.assertEqual(self.active, self.history)
        self.assert_no_saved_guidance()

    def test_next_task_does_not_inherit_retry_guidance(self):
        self.run_task(system_prompt="Keep instructions")
        self.replies = [response()]
        self.assertEqual(self.run_task(system_prompt="Current instructions"), "Done.")
        self.assertEqual(self.requests[-1][0]["content"], "Current instructions")
        self.assertNotIn(RECOVERY_GUIDANCE, str(self.requests[-1]))


if __name__ == "__main__":
    unittest.main()
