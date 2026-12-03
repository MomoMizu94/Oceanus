""" Print the model's reply in the terminal while it's being written """

# The command-line version prints each reply as it arrives.
# Printed text can't be taken back, so the printer remembers the reply it printed.
# When the same text comes back later as a progress line or as the final answer, it isn't printed twice.
import os
import sys


# Moves the cursor to the start of the line and clears it, so the token counter can be redrawn
CLEAR_LINE = "\r\x1b[K"


def tokens_label(count: int) -> str:
    """ Return "1 token" or "N tokens" """
    if count == 1:
        return "1 token"
    return f"{count:,} tokens"


class StreamPrinter:
    """ Print thinking progress and answer text as the model writes them """

    def __init__(self, output=None, *, show_counter: bool | None = None) -> None:
        if output is None:
            output = sys.stdout
        self.output = output
        # The live counter rewrites its own line, which only works in a real terminal.
        # When the output goes to a file or another program, thinking isn't shown.
        # TERM=dumb marks a terminal that can't move the cursor, such as an Emacs shell.
        if show_counter is None:
            show_counter = output.isatty() and os.environ.get("TERM") != "dumb"
        self.show_counter = show_counter
        self.thinking_tokens = 0
        self.counter_shown = False
        # The text of the reply being written, and whether "Agent: " was printed for it
        self.reply_text = ""
        self.reply_started = False
        # The last whole reply that was printed while it streamed
        self.printed_reply: str | None = None

    def write(self, text: str) -> None:
        """ Write text and show it at once """
        self.output.write(text)
        self.output.flush()

    def on_model_stream(self, event: str, text: str) -> None:
        """ Follow one reply: "start", then "thinking" and "content" pieces, then "end" """
        if event == "start":
            self.thinking_tokens = 0
            self.reply_text = ""
            self.reply_started = False
            self.printed_reply = None
        elif event == "thinking":
            self.add_thinking()
        elif event == "content":
            self.add_content(text)
        elif event == "end":
            self.end_reply(kept=text == "kept")

    def add_thinking(self) -> None:
        """ Count one piece of thinking and redraw the counter """
        # Ollama sends about one token per piece, so counting pieces gives the token count
        self.thinking_tokens += 1
        # Once the answer is printing, redrawing the counter would wipe out the answer's line
        if self.reply_started or not self.show_counter:
            return
        self.write(f"{CLEAR_LINE}Thinking… {tokens_label(self.thinking_tokens)}")
        self.counter_shown = True

    def add_content(self, text: str) -> None:
        """ Print one piece of the answer """
        self.reply_text += text
        if self.reply_started:
            self.write(text)
            return
        # Leading spaces and newlines are held back, so a reply with no real text prints nothing
        if not self.reply_text.strip():
            return
        # The answer has started, so the thinking is complete
        self.close_counter("Thought")
        self.write("Agent: " + self.reply_text.lstrip())
        self.reply_started = True

    def end_reply(self, kept: bool) -> None:
        """ Finish the reply's lines """
        if kept:
            self.close_counter("Thought")
        else:
            self.close_counter("Thinking stopped")
        if not self.reply_started:
            return
        self.write("\n")
        if kept:
            self.printed_reply = self.reply_text
        else:
            # The loop explains why next, for example a cancel or the output limit
            self.write("(This reply didn't finish, so it was discarded.)\n")

    def close_counter(self, label: str) -> None:
        """ Replace the live counter with its final line """
        if not self.counter_shown:
            return
        self.write(f"{CLEAR_LINE}{label} · {tokens_label(self.thinking_tokens)}\n")
        self.counter_shown = False

    def was_printed(self, text: str) -> bool:
        """ Tell whether this text is the reply just printed, and forget it after one match """
        if self.printed_reply is None or text != self.printed_reply:
            return False
        self.printed_reply = None
        return True

    def report_progress(self, message: str) -> None:
        """ Print a progress line from the loop, unless it repeats the printed reply """
        # The loop reports the text that comes with tool calls as "Agent: <text>"
        if message.startswith("Agent: ") and self.was_printed(message.removeprefix("Agent: ")):
            return
        print(message, file=self.output, flush=True)

    def print_answer(self, answer: str | None) -> None:
        """ Print the task's final answer, unless it was already printed while it streamed """
        if answer is not None and self.was_printed(answer):
            return
        print("Agent:", answer, file=self.output, flush=True)
