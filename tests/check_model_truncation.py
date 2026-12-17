""" Reported truncation must never save or execute an incomplete reply """

# These tests fake the reply that model_client.completion() returns. No model server is involved.
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core import model_client
from agent_core.loop import run_agent
from agent_core.memory.session import load_session, save_session
from agent_core.openai_chat import parse_reply
from agent_core.chat_reply import OllamaStatus
from agent_core.server.api import ChatRequest, chat_completions


def response(reason="stop", content="Done.", calls=None):
    message = {"role": "assistant", "content": content}
    if calls is not None:
        message["tool_calls"] = calls
    # parse_reply turns an OpenAI-style dictionary into the reply object the clients return
    return parse_reply({"choices": [{
        "index": 0, "finish_reason": reason, "message": message,
    }]})


def with_ollama_status(reply, reason="stop", prompt_tokens=None, output_tokens=None):
    """ Give a fake reply the status the Ollama client would attach """
    # call_completion() refuses Ollama replies without a stop reason
    reply.ollama_status = OllamaStatus(stop_reason=reason, prompt_tokens=prompt_tokens, output_tokens=output_tokens)
    return reply


def tool(name="write_file", arguments='{"path":"demo.txt","content":"partial"}', call_id="call_1"):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments}}


class ModelTruncationTests(unittest.TestCase):
    def test_default_allows_thirty_model_turns_with_final_answer(self):
        replies = []
        for index in range(29):
            calls = [tool("read_file", '{"path":"demo.txt"}', f"call_{index}")]
            replies.append(response("tool_calls", None, calls))
        replies.append(response())
        progress = []
        with patch("agent_core.model_client.completion", side_effect=replies) as provider, patch(
            "agent_core.loop.get_tool_function", return_value=Mock(return_value="Text")
        ) as lookup:
            answer = run_agent("Read.", on_progress=progress.append)
        self.assertEqual(answer, "Done.")
        self.assertEqual(provider.call_count, 30)
        self.assertEqual(lookup.call_count, 29)
        self.assertIn("This is model turn: 30/30", progress)

    def test_default_stops_unfinished_task_at_thirty_without_executing_last_call(self):
        calls = [tool("read_file", '{"path":"demo.txt"}')]
        with patch("agent_core.model_client.completion", return_value=response("tool_calls", None, calls)) as provider, patch(
            "agent_core.loop.get_tool_function", return_value=Mock(return_value="Text")
        ) as lookup:
            answer = run_agent("Read.")
        self.assertIn("Stopped after 30", answer)
        self.assertEqual(provider.call_count, 30)
        self.assertEqual(lookup.call_count, 29)

    def test_client_raises_specific_error_for_reported_length(self):
        with patch("agent_core.model_client.completion", return_value=response("length")):
            with self.assertRaises(model_client.ModelOutputTruncatedError):
                model_client.call_model([])

    def test_complete_text_and_tool_messages_still_return_unchanged(self):
        for complete in (response(), response("tool_calls", None, [tool()])):
            with self.subTest(reason=complete.choices[0].finish_reason):
                with patch("agent_core.model_client.completion", return_value=complete):
                    self.assertIs(model_client.call_model([]), complete.choices[0].message)

    def test_truncated_text_is_not_saved_or_reported_as_the_answer(self):
        for content in ("Unfinished answer", "", None):
            with self.subTest(content=content):
                history = []
                with patch("agent_core.model_client.completion", return_value=response("length", content)) as provider:
                    answer = run_agent("Explain.", conversation_history=history)
                self.assertIn("output limit", answer)
                self.assertIn("OCEANUS_MAX_COMPLETION_TOKENS", answer)
                self.assertNotIn("Unfinished answer", answer)
                self.assertEqual(history, [{"role": "user", "content": "Explain."}])
                # The first request and its two retries
                self.assertEqual(provider.call_count, 3)

    def test_truncated_tool_batch_never_reaches_dispatch_or_approval(self):
        batches = [
            [tool(arguments='{"path":"demo.txt","content":"')],
            [tool()],  # Valid JSON does not make a truncated response safe.
            [tool("run_shell", '{"command":"printf hello"}'), tool(call_id="call_2")],
        ]
        for calls in batches:
            with self.subTest(calls=calls):
                history = []
                approval, raw, status = Mock(), Mock(), Mock()
                with patch("agent_core.model_client.completion", side_effect=[response("length", None, calls), response()]) as provider, patch(
                    "agent_core.loop.get_tool_function",
                    side_effect=AssertionError("A truncated tool request reached dispatch."),
                ) as lookup:
                    answer = run_agent(
                        "Edit.", conversation_history=history,
                        on_approval=approval, on_file_approval=approval,
                        on_tool_result=raw, on_tool_status=status,
                    )
                self.assertEqual(answer, "Done.")
                self.assertEqual(history, [{"role": "user", "content": "Edit."},
                                           {"role": "assistant", "content": "Done."}])
                self.assertEqual(provider.call_count, 2)
                for callback in (lookup, approval, raw, status):
                    callback.assert_not_called()

    def test_previous_results_survive_truncation_and_session_resume(self):
        history = []
        handler = Mock(return_value="File written successfully.")
        # A tool call, then a cut-off reply and two cut-off retries
        replies = [response("tool_calls", None, [tool()]), response("length", "Unfinished"),
                   response("length", "Still unfinished"), response("length", "Unfinished again")]
        with patch("agent_core.model_client.completion", side_effect=replies) as provider, patch(
            "agent_core.loop.get_tool_function", return_value=handler
        ):
            answer = run_agent("Edit.", conversation_history=history)
        self.assertIn("output limit", answer)
        self.assertEqual(provider.call_count, 4)
        handler.assert_called_once()
        self.assertEqual([message["role"] for message in history], ["user", "assistant", "tool"])
        self.assertEqual(history[1]["tool_calls"][0]["id"], history[2]["tool_call_id"])
        preserved = deepcopy(history)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            save_session(path, history)
            resumed = load_session(path)
        with patch("agent_core.model_client.completion", return_value=response()):
            self.assertEqual(run_agent("Continue.", conversation_history=resumed), "Done.")
        self.assertEqual(resumed[:len(preserved)], preserved)

    def test_cancellation_during_truncated_response_takes_precedence(self):
        stop = Event()
        history = []

        def complete(**kwargs):
            stop.set()
            return response("length", None, [tool()])

        with patch("agent_core.model_client.completion", side_effect=complete) as provider, patch(
            "agent_core.loop.get_tool_function"
        ) as lookup:
            answer = run_agent("Edit.", conversation_history=history, should_cancel=stop.is_set)
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(len(history), 1)
        lookup.assert_not_called()
        provider.assert_called_once()

    def test_truncation_on_last_turn_is_not_misreported_as_turn_limit(self):
        with patch("agent_core.model_client.completion", return_value=response("length", None, [tool()])):
            self.assertIn("output limit", run_agent("Edit.", max_turns=1))

    def test_unrelated_provider_errors_are_not_relabelled_as_truncation(self):
        with patch("agent_core.model_client.completion", side_effect=RuntimeError("Provider failed")):
            with self.assertRaisesRegex(RuntimeError, "Provider failed"):
                run_agent("Explain.")

    def test_http_endpoint_preserves_completion_reason_for_its_client(self):
        incomplete = response("length", "Unfinished")
        request = ChatRequest(model="test/model", messages=[{"role": "user", "content": "Explain."}])
        with patch("agent_core.model_client.completion", return_value=incomplete):
            result = chat_completions(request)
        self.assertEqual(result["choices"][0]["finish_reason"], "length")
        self.assertEqual(result["choices"][0]["message"]["content"], "Unfinished")


if __name__ == "__main__":
    unittest.main()
