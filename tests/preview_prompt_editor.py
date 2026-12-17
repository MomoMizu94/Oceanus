"""Try multiline editing locally without sending a prompt"""

from pathlib import Path

from textual.app import App, ComposeResult
from textual.widgets import Button, Footer, Static

from agent_core.prompt_editor import PromptEditor
from agent_core.wal_theme import load_wal_theme


class PromptPreview(App):
    TITLE = "Oceanus prompt editor preview"
    BINDINGS = [("ctrl+q", "quit", "Quit")]
    CSS = """
    Screen { padding: 1 2; }
    #help { height: auto; margin-bottom: 1; }
    PromptEditor { margin-bottom: 1; }
    """

    def __init__(self) -> None:
        super().__init__()
        path = Path.home() / ".cache" / "wal" / "colors.json"
        theme = load_wal_theme(path)
        if theme is not None:
            self.register_theme(theme)
            self.theme = theme.name

    def compose(self) -> ComposeResult:
        yield Static(
            "Local preview. Nothing is sent to a model.\n"
            "Enter: test send | Shift+Enter: new line | Tab: next control\n"
            "Paste a long prompt, scroll through it, and resize the terminal.",
            id="help",
            markup=False,
        )
        yield PromptEditor(id="prompt")
        yield Static("No prompt submitted", id="submission", markup=False)
        yield Button("Close preview", id="close")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(PromptEditor).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.exit()

    def on_prompt_editor_submitted(self, event: PromptEditor.Submitted) -> None:
        self.query_one("#submission", Static).update(
            f"Local submission received: {event.text!r}"
        )


if __name__ == "__main__":
    PromptPreview().run()
