"""Preview conversation messages without starting an agent or contacting a model"""

from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Static

from agent_core.conversation_message import ConversationMessage
from agent_core.wal_theme import load_wal_theme


class MessagePreview(App):
    TITLE = "Oceanus conversation preview"
    BINDINGS = [("q", "quit", "Quit")]

    CSS = """
    Screen {
        background: $background;
        color: $foreground;
    }

    #preview-bar {
        height: 3;
        padding: 1 3 0 3;
        border-bottom: solid $surface;
    }

    #preview-brand {
        width: auto;
        text-style: bold;
        color: $text-accent;
    }

    #preview-label {
        width: 1fr;
        text-align: right;
        color: $foreground-muted;
    }

    #conversation {
        height: 1fr;
        padding: 1 2;
        align-horizontal: center;
        scrollbar-background: $background;
        scrollbar-color: $foreground-muted;
        scrollbar-color-hover: $text-accent;
        scrollbar-color-active: $text-accent;
        scrollbar-size: 1 1;
    }

    #transcript {
        width: 1fr;
        max-width: 80;
        height: auto;
    }

    #preview-help {
        dock: bottom;
        height: 1;
        padding: 0 3;
        color: $foreground-muted;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        path = Path.home() / ".cache" / "wal" / "colors.json"
        wal_theme = load_wal_theme(path)
        if wal_theme is not None:
            self.register_theme(wal_theme)
            self.theme = wal_theme.name

    def compose(self) -> ComposeResult:
        with Horizontal(id="preview-bar"):
            yield Static("Oceanus", id="preview-brand", markup=False)
            yield Static("Design preview", id="preview-label", markup=False)

        with VerticalScroll(id="conversation"):
            with Vertical(id="transcript"):
                yield ConversationMessage(
                    "user",
                    "Make zero discounts disappear from invoice JSON. Keep the other fields.",
                    heading="› You",
                )
                yield ConversationMessage(
                    "assistant",
                    "I'll check the field definition and the official documentation, then add tests.",
                    heading="● Oceanus",
                )
                yield ConversationMessage(
                    "status", "billing/models.py", heading="Inspecting invoice serialization"
                )
                yield ConversationMessage(
                    "error",
                    "The release notes provided the needed API.",
                    heading="One documentation page could not be read",
                )
                yield ConversationMessage(
                    "tool",
                    "└ Field(exclude_if=...) is supported by the installed version.",
                    heading="Read official Pydantic documentation",
                )
                yield ConversationMessage(
                    "assistant",
                    "**Zero discounts** are now omitted from invoice JSON.\n"
                    "Positive discounts, other zero values, and None fields are retained.\n\n"
                    "Changed billing/models.py using the documented field option:\n"
                    "```python\nField(exclude_if=lambda value: value == 0)\n```",
                    heading="● Oceanus",
                )
                yield ConversationMessage(
                    "notice",
                    "20 tests passed. Original tests and runtime preserved.",
                    heading="Verification complete",
                )

        yield Static("q close   ↑↓ scroll", id="preview-help", markup=False)

    def on_mount(self) -> None:
        self.query_one("#conversation", VerticalScroll).focus()


if __name__ == "__main__":
    MessagePreview().run()
