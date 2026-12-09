""" The line above the prompt that says what the agent is doing right now """

# While a task runs, the line shows a small moving mark, the current step and the time so far.
# For example: "⠹ Reading notes.txt   12s   Esc cancels".
# When no task runs, it shows plain messages, such as a note that saving failed.
from time import monotonic

from textual.content import Content
from textual.timer import Timer
from textual.widgets import Static


# Braille dots that circle around one character cell
SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
FRAME_SECONDS = 0.1


def elapsed_label(seconds: float) -> str:
    """ Return a short time, such as "12s" or "3m 05s" """
    whole_seconds = int(seconds)
    if whole_seconds < 60:
        return f"{whole_seconds}s"
    minutes, rest = divmod(whole_seconds, 60)
    return f"{minutes}m {rest:02d}s"


class ActivityLine(Static):
    """ Show the current step, with a spinner and the time while a task runs """

    def __init__(self, **kwargs) -> None:
        super().__init__("", markup=False, **kwargs)
        self.message = ""
        self.started_at: float | None = None
        self.frame = 0
        self.timer: Timer | None = None

    def on_mount(self) -> None:
        self.timer = self.set_interval(FRAME_SECONDS, self.next_frame, pause=True)

    def start(self, message: str) -> None:
        """ Start timing a task and show its first step """
        self.started_at = monotonic()
        self.frame = 0
        if self.timer is not None:
            self.timer.resume()
        self.update(message)

    def stop(self, message: str = "") -> None:
        """ Stop timing and show a plain message, or nothing """
        self.started_at = None
        if self.timer is not None:
            self.timer.pause()
        self.update(message)

    def update(self, content="", *, layout: bool = True) -> None:
        """ Change the current step and redraw the line """
        # Other code calls this the same way as Static.update, so a step can change at any time
        self.message = str(content)
        self.redraw(layout=layout)

    def next_frame(self) -> None:
        self.frame += 1
        self.redraw(layout=False)

    def redraw(self, *, layout: bool = True) -> None:
        if self.started_at is None:
            super().update(self.message, layout=layout)
            return
        spinner = SPINNER_FRAMES[self.frame % len(SPINNER_FRAMES)]
        elapsed = elapsed_label(monotonic() - self.started_at)
        # Content() keeps square brackets in file names as plain text
        line = Content.assemble(
            Content.styled(spinner, "$text-accent"),
            " ",
            Content.styled(self.message, "$foreground"),
            # The time and the hint keep the line's own faded color
            f"   {elapsed}   Esc cancels",
        )
        super().update(line, layout=layout)
