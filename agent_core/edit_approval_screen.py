from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content, Span
from textual.widgets import Button, Static

from agent_core.dialog_style import ApprovalDialog, approval_buttons, approval_dialog_css
from agent_core.edit_approval import escape_for_display


def format_edit_diff(diff: str) -> Content:
    """ Color the diff: red removed lines, green added lines, bold headers """
    description = escape_for_display(diff)
    spans = []
    offset = 0
    in_hunk = False
    for line in description.splitlines(keepends=True):
        style = None
        if line.startswith("@@"):
            in_hunk = True
            style = "bold $accent"
        elif not in_hunk and line.startswith(("--- ", "+++ ")):
            style = "bold $primary"
        elif line.startswith("+"):
            style = "$success"
        elif line.startswith("-"):
            style = "$error"
        if style:
            spans.append(Span(offset, offset + len(line.rstrip("\n")), style))
        offset += len(line)
    return Content(description, spans)


class EditApprovalScreen(ApprovalDialog):
    """ Review the complete diff for one edit """

    BINDINGS = [
        ("y, Y", "approve", "Approve"),
        ("n, N", "deny", "Deny"),
        ("escape", "deny", "Deny")
    ]

    # Style
    DEFAULT_CSS = """
    EditApprovalScreen {
        align: center middle;
    }
    .edit-note {
        color: $text-muted;
    }
    """ + approval_dialog_css("edit")

    def __init__(self, path:str , diff: str) -> None:
        """ Approval screen initialization """
        super().__init__()
        self.path = path
        self.diff = diff

    def compose(self) -> ComposeResult:
        with Vertical(id="edit-dialog"):
            # The path comes from the model, so it's escaped like the diff
            yield Static(f"Allow this edit to {escape_for_display(self.path)}?", markup=False)

            with VerticalScroll(id="edit-details"):
                yield Static(format_edit_diff(self.diff), id="edit-info", markup=False)
                yield Static(
                    "Backslashes and control characters show as escapes. Approving allows this edit only.",
                    classes="edit-note", markup=False,
                )

            with Horizontal(id="edit-buttons"):
                yield from approval_buttons()

    def on_mount(self) -> None:
        self.query_one("#deny", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "approve")

    def action_approve(self) -> None:
        """ On approval, dismiss dialog and return True """
        self.dismiss(True)

    def action_deny(self) -> None:
        """ On denial, dismiss dialog and return False """
        self.dismiss(False)
