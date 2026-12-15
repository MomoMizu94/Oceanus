from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Static

from agent_core.dialog_style import (
    ApprovalDialog,
    approval_buttons,
    approval_dialog_css,
)
from agent_core.shell_sandbox import SHELL_SANDBOX_NOTICE


class ShellApprovalScreen(ApprovalDialog):
    """Ask whether one shell command may run"""

    BINDINGS = [
        ("y, Y", "approve", "Approve"),
        ("n, N", "deny", "Deny"),
        ("escape", "deny", "Deny"),
    ]

    # Style
    DEFAULT_CSS = """
    ShellApprovalScreen {
        align: center middle;
    }
    #shell-command {
        padding: 0 1;
        background: $panel;
        text-style: bold;
    }

    .shell-note {
        color: $text-muted;
    }
    """ + approval_dialog_css("shell")

    def __init__(self, command: str, working_directory: str) -> None:
        """Approval screen initialization"""
        super().__init__()
        self.command = command
        self.working_directory = working_directory

    def compose(self) -> ComposeResult:
        with Vertical(id="shell-dialog"):
            yield Static("Allow this shell command?")
            with VerticalScroll(id="shell-details"):
                # The command comes first, because it's what the decision is about
                yield Static(self.command, id="shell-command", markup=False)
                yield Static(
                    f"Working folder: {self.working_directory}",
                    classes="shell-note",
                    markup=False,
                )
                yield Static(
                    SHELL_SANDBOX_NOTICE,
                    id="shell-limits",
                    classes="shell-note",
                    markup=False,
                )
            with Horizontal(id="shell-buttons"):
                yield from approval_buttons()

    def on_mount(self) -> None:
        self.query_one("#deny", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "approve")

    def action_approve(self) -> None:
        """On approval, dismiss dialog and return True"""
        self.dismiss(True)

    def action_deny(self) -> None:
        """On denial, dismiss dialog and return False"""
        self.dismiss(False)

