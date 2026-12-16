""" The dialog that shows the model's question and collects the user's answer """
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Static

from agent_core.dialog_style import approval_dialog_css, button_label


class QuestionScreen(ModalScreen[str | None]):
    """ Ask the user the model's question, with suggested answers and a text field """

    # The dialog returns the answer's text, or None when the user skips the question.
    # Number keys pick a suggested answer. While the text field has the focus, they type instead.
    # Up and Down move between the suggested answers and the text field, and Enter picks.
    BINDINGS = [
        Binding("1", "choose(0)", show=False),
        Binding("2", "choose(1)", show=False),
        Binding("3", "choose(2)", show=False),
        Binding("4", "choose(3)", show=False),
        # The answers sit in a scrolling area that would use these keys to scroll.
        # Priority lets the dialog take them first.
        Binding("up", "move_focus(-1)", show=False, priority=True),
        Binding("down", "move_focus(1)", show=False, priority=True),
        Binding("escape", "skip", "Skip"),
    ]

    DEFAULT_CSS = """
    QuestionScreen {
        align: center middle;
    }

    #question-title {
        color: $text-accent;
        text-style: bold;
        margin-bottom: 1;
    }

    /* Suggested answers are stacked, one per line, because they can be long */
    #question-options {
        height: auto;
        margin-top: 1;
    }

    #question-options Button {
        width: 100%;
        height: 1;
        min-width: 0;
        border: none;
        padding: 0 1;
        margin-bottom: 1;
        text-align: left;
        content-align: left middle;
        background: $panel;
    }

    #question-options Button:hover {
        tint: $foreground 10%;
    }

    #question-options Button:focus {
        text-style: bold;
        background: $primary;
        color: $text;
    }

    #question-answer {
        margin-top: 1;
    }
    """ + approval_dialog_css("question")

    def __init__(self, question: str, options: list[str]) -> None:
        super().__init__()
        self.question = question
        # Only the first four fit the number keys
        self.options = list(options[:4])

    def compose(self) -> ComposeResult:
        with Vertical(id="question-dialog"):
            yield Static("Oceanus asks", id="question-title")
            with VerticalScroll(id="question-details"):
                # The model wrote this text, so brackets in it must stay text
                yield Static(self.question, id="question-text", markup=False)
                with Vertical(id="question-options"):
                    for index, option in enumerate(self.options):
                        label = button_label(option, str(index + 1))
                        yield Button(label, id=f"option-{index}", compact=True)
            yield Input(placeholder="Or type your own answer, then press Enter", id="question-answer")
            with Horizontal(id="question-buttons"):
                yield Button(button_label("Skip", "esc"), id="skip", compact=True)

    def on_mount(self) -> None:
        # The first suggestion is the model's recommendation, so it starts with the focus.
        # Without suggestions, the user types the answer.
        if self.options:
            self.query_one("#option-0", Button).focus()
        else:
            self.query_one("#question-answer", Input).focus()
        # Tell the user a question waits, in case they're in another window
        notify_if_away = getattr(self.app, "notify_if_away", None)
        if notify_if_away is not None:
            notify_if_away("Oceanus has a question", self.question)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if button_id == "skip":
            self.dismiss(None)
        elif button_id.startswith("option-"):
            index = int(button_id.removeprefix("option-"))
            self.dismiss(self.options[index])

    def on_input_submitted(self, event: Input.Submitted) -> None:
        # An empty field doesn't count as an answer
        answer = event.value.strip()
        if answer:
            self.dismiss(answer)

    def action_move_focus(self, step: int) -> None:
        """ Move the focus to the next or previous answer, going round at the ends """
        stops = []
        for index in range(len(self.options)):
            stops.append(self.query_one(f"#option-{index}", Button))
        stops.append(self.query_one("#question-answer", Input))
        if self.focused in stops:
            position = stops.index(self.focused)
            next_position = (position + step) % len(stops)
        elif step > 0:
            # The Skip button has the focus, so Down starts again from the top
            next_position = 0
        else:
            next_position = len(stops) - 1
        stops[next_position].focus()

    def action_choose(self, index: int) -> None:
        if index < len(self.options):
            self.dismiss(self.options[index])

    def action_skip(self) -> None:
        self.dismiss(None)
