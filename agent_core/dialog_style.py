""" The look shared by the approval dialogs: one frame, the details, then two small buttons """

# Each dialog names its parts with its own prefix, such as #shell-dialog and #shell-buttons.
# The dialog grows with its content, up to most of the screen, and the details scroll past that.
# The buttons are pinned to the dialog's bottom edge, so long details can't push them out of view.
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Button


def approval_dialog_css(prefix: str) -> str:
    """ Return the CSS for one approval dialog whose parts start with the prefix """
    return f"""
    #{prefix}-dialog {{
        width: 90%;
        max-width: 100;
        height: auto;
        max-height: 90%;
        border: round $primary;
        background: $surface;
        padding: 1 2;
    }}

    #{prefix}-details {{
        height: auto;
        max-height: 100%;
    }}

    #{prefix}-buttons {{
        dock: bottom;
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }}

    /* Each button is as wide as its label.
       An "inner" border is drawn with half-height blocks in the button's own color.
       So the button reaches half a row above and below its label.
       Textual removes the border of small buttons with !important, so these rules need it too. */
    #{prefix}-buttons Button {{
        width: auto;
        min-width: 0;
        height: 3;
        padding: 0 3;
        margin-left: 2;
        content-align: center middle;
        background: $panel;
        border: inner $panel !important;
    }}

    #{prefix}-buttons Button.-warning {{
        background: $warning;
        border: inner $warning !important;
    }}

    #{prefix}-buttons Button.-primary {{
        background: $primary;
        border: inner $primary !important;
    }}

    #{prefix}-buttons Button:hover {{
        tint: $foreground 10%;
    }}

    /* Textual's focus style reverses only the label, so the whole button is colored instead */
    #{prefix}-buttons Button:focus {{
        text-style: bold;
        background: $primary;
        border: inner $primary !important;
        color: $text;
    }}
    """


def button_label(text: str, key: str) -> Content:
    """ Return a button label with its keyboard key after it, such as "Approve  y" """
    return Content.assemble(text, Content.styled(f"  {key}", "dim"))


def approval_buttons(approve: str = "Approve", deny: str = "Deny") -> tuple[Button, Button]:
    """ Return the one-line Deny and Approve buttons, in the order they're shown """
    # Deny comes first and gets the focus, so Enter alone never approves anything
    deny_button = Button(button_label(deny, "n"), id="deny", compact=True)
    approve_button = Button(button_label(approve, "y"), id="approve", compact=True, variant="warning")
    return deny_button, approve_button


class ApprovalDialog(ModalScreen[bool]):
    """ A dialog that asks yes or no, with details the keyboard can scroll """

    # The buttons have the focus, and they don't use these keys.
    # So the keys can scroll the details, such as a long diff, without the mouse.
    BINDINGS = [
        Binding("up", "scroll_details('up')", "Scroll up", show=False),
        Binding("down", "scroll_details('down')", "Scroll down", show=False),
        Binding("pageup", "scroll_details('page_up')", "Page up", show=False),
        Binding("pagedown", "scroll_details('page_down')", "Page down", show=False),
        Binding("home", "scroll_details('home')", "Top", show=False),
        Binding("end", "scroll_details('end')", "Bottom", show=False),
    ]

    def on_mount(self) -> None:
        # Tell the user a decision waits, in case they're in another window.
        # Textual runs this as well as each dialog's own on_mount.
        notify_if_away = getattr(self.app, "notify_if_away", None)
        if notify_if_away is not None:
            notify_if_away("Oceanus needs your approval", "A dialog is waiting for your answer.")

    def action_scroll_details(self, direction: str) -> None:
        """ Scroll the dialog's details one line, one page, or to either end """
        details = self.query(VerticalScroll).first()
        if direction == "up":
            details.scroll_up(animate=False)
        elif direction == "down":
            details.scroll_down(animate=False)
        elif direction == "page_up":
            details.scroll_page_up(animate=False)
        elif direction == "page_down":
            details.scroll_page_down(animate=False)
        elif direction == "home":
            details.scroll_home(animate=False)
        else:
            details.scroll_end(animate=False)
