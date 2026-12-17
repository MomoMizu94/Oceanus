""" Checks for printing streamed replies in the command-line version """

import io
import os
import unittest
from unittest.mock import patch

from agent_core.chat_reply import ReplyMessage
from agent_core.cli_stream import CLEAR_LINE, StreamPrinter, tokens_label
from agent_core.streamed_reply import tokens_label as block_tokens_label


def play(printer, events):
    """ Send a list of (event, text) pairs to the printer """
    for event, text in events:
        printer.on_model_stream(event, text)


THINK_THEN_ANSWER = [("start", ""), ("thinking", "Let me "), ("thinking", "see."),
                     ("content", "Hello"), ("content", " there!"), ("end", "kept")]


class PrinterTests(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()

    def test_answer_prints_live_and_only_once(self):
        printer = StreamPrinter(self.output, show_counter=False)
        play(printer, THINK_THEN_ANSWER)
        printer.print_answer("Hello there!")
        # Without a terminal, thinking isn't shown
        self.assertEqual(self.output.getvalue(), "Agent: Hello there!\n")

    def test_counter_counts_up_and_ends_with_its_total(self):
        printer = StreamPrinter(self.output, show_counter=True)
        play(printer, THINK_THEN_ANSWER)
        self.assertEqual(self.output.getvalue(),
                         f"{CLEAR_LINE}Thinking… 1 token{CLEAR_LINE}Thinking… 2 tokens"
                         f"{CLEAR_LINE}Thought · 2 tokens\nAgent: Hello there!\n")

    def test_cancel_while_thinking_says_thinking_stopped(self):
        printer = StreamPrinter(self.output, show_counter=True)
        play(printer, [("start", ""), ("thinking", "Hmm"), ("end", "discarded")])
        printer.print_answer("Task cancelled.")
        self.assertTrue(self.output.getvalue().endswith(
            f"{CLEAR_LINE}Thinking stopped · 1 token\nAgent: Task cancelled.\n"))

    def test_discarded_text_is_marked_and_the_error_still_prints(self):
        printer = StreamPrinter(self.output, show_counter=False)
        play(printer, [("start", ""), ("content", "Half an ans"), ("end", "discarded")])
        printer.print_answer("Stopped: the model reported a length limit.")
        self.assertEqual(self.output.getvalue(),
                         "Agent: Half an ans\n(This reply didn't finish, so it was discarded.)\n"
                         "Agent: Stopped: the model reported a length limit.\n")

    def test_text_with_tool_calls_is_not_repeated_by_the_progress_line(self):
        printer = StreamPrinter(self.output, show_counter=False)
        play(printer, [("start", ""), ("content", "I'll read it."), ("end", "kept")])
        printer.report_progress("Agent: I'll read it.")
        printer.report_progress("Running tool: read_file")
        self.assertEqual(self.output.getvalue(), "Agent: I'll read it.\nRunning tool: read_file\n")

    def test_a_different_final_answer_still_prints(self):
        printer = StreamPrinter(self.output, show_counter=False)
        play(printer, [("start", ""), ("content", "Done."), ("end", "kept")])
        printer.print_answer("Conversation still unsaved.")
        self.assertIn("Agent: Conversation still unsaved.\n", self.output.getvalue())

    def test_same_text_is_skipped_only_once(self):
        printer = StreamPrinter(self.output, show_counter=False)
        play(printer, [("start", ""), ("content", "OK"), ("end", "kept")])
        printer.report_progress("Agent: OK")
        printer.print_answer("OK")
        self.assertEqual(self.output.getvalue(), "Agent: OK\nAgent: OK\n")

    def test_blank_text_prints_nothing(self):
        printer = StreamPrinter(self.output, show_counter=False)
        play(printer, [("start", ""), ("content", "\n\n"), ("end", "kept")])
        self.assertEqual(self.output.getvalue(), "")

    def test_leading_blank_lines_are_dropped(self):
        printer = StreamPrinter(self.output, show_counter=False)
        play(printer, [("start", ""), ("content", "\n\n"), ("content", "Hi"), ("content", "!"), ("end", "kept")])
        printer.print_answer("\n\nHi!")
        self.assertEqual(self.output.getvalue(), "Agent: Hi!\n")

    def test_counter_follows_the_terminal_by_default(self):
        terminal = io.StringIO()
        terminal.isatty = lambda: True
        with patch.dict(os.environ, {"TERM": "xterm-256color"}):
            self.assertTrue(StreamPrinter(terminal).show_counter)
            self.assertFalse(StreamPrinter(io.StringIO()).show_counter)
        # A terminal that can't move the cursor would show the raw escape codes
        with patch.dict(os.environ, {"TERM": "dumb"}):
            self.assertFalse(StreamPrinter(terminal).show_counter)

    def test_thinking_after_the_answer_started_leaves_the_answer_alone(self):
        printer = StreamPrinter(self.output, show_counter=True)
        play(printer, [("start", ""), ("content", "Here is"), ("thinking", "hmm"),
                       ("content", " the plan."), ("end", "kept")])
        # No counter is drawn over the answer's line, and the answer stays whole
        self.assertEqual(self.output.getvalue(), "Agent: Here is the plan.\n")
        self.assertEqual(printer.thinking_tokens, 1)

    def test_one_token_is_singular(self):
        for label in (tokens_label, block_tokens_label):
            with self.subTest(label=label.__module__):
                self.assertEqual(label(1), "1 token")
                self.assertEqual(label(2), "2 tokens")
                self.assertEqual(label(1234), "1,234 tokens")


class LoopToPrinterTests(unittest.TestCase):
    def test_real_loop_events_print_the_answer_once(self):
        output = io.StringIO()
        printer = StreamPrinter(output, show_counter=False)

        def model_writes(messages, **options):
            options["on_delta"]("thinking", "Hmm.")
            options["on_delta"]("content", "All done.")
            return ReplyMessage(content="All done.")

        from agent_core.loop import run_agent
        with patch("agent_core.loop.call_model", side_effect=model_writes):
            answer = run_agent("Finish.", on_progress=printer.report_progress,
                               on_model_stream=printer.on_model_stream)
        printer.print_answer(answer)
        self.assertEqual(output.getvalue().count("All done."), 1)
        self.assertTrue(output.getvalue().endswith("Agent: All done.\n"))


if __name__ == "__main__":
    unittest.main()
