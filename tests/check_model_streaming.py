""" Checks that streaming options travel from the loop to the model clients """

import unittest
from unittest.mock import patch

from agent_core import model_client
from agent_core.chat_reply import ChatResponse, Choice, OllamaStatus, ReplyMessage, ToolCall, ToolFunction
from agent_core.loop import run_agent
from agent_core.model_client import ModelOutputTruncatedError


def ollama_reply(content="Done."):
    """ A finished reply in the shape the Ollama client returns """
    status = OllamaStatus(stop_reason="stop", prompt_tokens=10, output_tokens=5)
    return ChatResponse(model="ollama_chat/qwen", choices=[Choice(message=ReplyMessage(content=content),
                                                                   finish_reason="stop")],
                        ollama_status=status)


class CallCompletionTests(unittest.TestCase):
    def setUp(self):
        self.provider = self.enterContext(patch("agent_core.model_client.completion", return_value=ollama_reply()))

    def test_plain_request_without_callbacks(self):
        model_client.call_completion([], model="ollama_chat/qwen")
        options = self.provider.call_args.kwargs
        self.assertFalse(options["stream"])
        self.assertNotIn("should_cancel", options)
        self.assertNotIn("on_delta", options)

    def test_callbacks_turn_streaming_on(self):
        def cancel_check():
            return False

        def show_piece(kind, text):
            pass

        for should_cancel, on_delta in ((cancel_check, None), (None, show_piece), (cancel_check, show_piece)):
            with self.subTest(should_cancel=should_cancel, on_delta=on_delta):
                model_client.call_completion([], model="ollama_chat/qwen",
                                             should_cancel=should_cancel, on_delta=on_delta)
                options = self.provider.call_args.kwargs
                self.assertTrue(options["stream"])
                self.assertIs(options["should_cancel"], should_cancel)
                self.assertIs(options["on_delta"], on_delta)

    def test_callbacks_that_are_not_functions_are_refused_before_sending(self):
        for name in ("should_cancel", "on_delta"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                model_client.call_completion([], model="ollama_chat/qwen", **{name: True})
        self.provider.assert_not_called()

    def test_call_model_passes_both_callbacks(self):
        def cancel_check():
            return False

        def show_piece(kind, text):
            pass

        model_client.call_model([], model="ollama_chat/qwen", should_cancel=cancel_check, on_delta=show_piece)
        options = self.provider.call_args.kwargs
        self.assertIs(options["should_cancel"], cancel_check)
        self.assertIs(options["on_delta"], show_piece)


class LoopStreamTests(unittest.TestCase):
    def setUp(self):
        self.events = []

    def record(self, event, text):
        self.events.append((event, text))

    def test_kept_reply_reports_start_pieces_and_end(self):
        def model_writes(messages, **options):
            options["on_delta"]("thinking", "Hmm.")
            options["on_delta"]("content", "Done.")
            return ReplyMessage(content="Done.")

        with patch("agent_core.loop.call_model", side_effect=model_writes):
            answer = run_agent("Say done.", on_model_stream=self.record)
        self.assertEqual(answer, "Done.")
        self.assertEqual(self.events, [("start", ""), ("thinking", "Hmm."), ("content", "Done."), ("end", "kept")])

    def test_each_model_turn_gets_its_own_start_and_end(self):
        tool_reply = ReplyMessage(content=None, tool_calls=[
            ToolCall(id="call_1", function=ToolFunction(name="list_files", arguments='{"path": "."}'))])
        replies = [tool_reply, ReplyMessage(content="Listed.")]
        with patch("agent_core.loop.call_model", side_effect=replies), \
                patch("agent_core.loop.get_tool_function", return_value=lambda **arguments: "a.txt"):
            run_agent("List files.", on_model_stream=self.record)
        self.assertEqual(self.events, [("start", ""), ("end", "kept"), ("start", ""), ("end", "kept")])

    def test_cut_off_or_cancelled_reply_is_reported_as_discarded(self):
        for error, answer_start in ((ModelOutputTruncatedError("Stopped: length"), "Stopped: length"),
                                    (InterruptedError("cancelled"), "Task cancelled.")):
            with self.subTest(error=type(error).__name__):
                self.events.clear()
                with patch("agent_core.loop.call_model", side_effect=error):
                    answer = run_agent("Do it.", max_turns=1, on_model_stream=self.record)
                self.assertTrue(answer.startswith(answer_start), answer)
                self.assertEqual(self.events, [("start", ""), ("end", "discarded")])

    def test_loop_hands_its_cancel_check_to_the_model_request(self):
        def cancel_check():
            return False

        with patch("agent_core.loop.call_model", return_value=ReplyMessage(content="Done.")) as model:
            run_agent("Do it.", should_cancel=cancel_check)
        options = model.call_args.kwargs
        self.assertIs(options["should_cancel"], cancel_check)
        # Without a screen to show pieces on, none are asked for
        self.assertIsNone(options.get("on_delta"))


if __name__ == "__main__":
    unittest.main()
