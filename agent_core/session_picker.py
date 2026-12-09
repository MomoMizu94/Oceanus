import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from textual import work
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static

from agent_core.list_rows import ONE_LINE_ROWS_CSS, list_row
from agent_core.memory.session import load_session_state
from agent_core.memory.session_delete import delete_session


# Wide enough for the longest time label, "Yesterday 18:12"
WHEN_WIDTH = 17


@dataclass
class SessionSummary:
    """ What a conversation's row shows: its first prompt, folder and size """
    modified: float
    title: str
    workspace: Path | None
    message_count: int


def read_session_summary(path: Path) -> SessionSummary:
    """ Read one saved conversation's first prompt, folder and number of messages """
    history, _, workspace = load_session_state(path)
    title = path.stem
    for message in history:
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            title = " ".join(message["content"].split()) or "Image attachment"
            break
    return SessionSummary(path.stat().st_mtime, title, workspace, len(history))


def when_label(modified: float, now: datetime) -> str:
    """ Show a save time the way people say it: Today 18:12, Mon 14:02 or Dec 01 """
    saved = datetime.fromtimestamp(modified)
    days_ago = (now.date() - saved.date()).days
    if days_ago == 0:
        return saved.strftime("Today %H:%M")
    if days_ago == 1:
        return saved.strftime("Yesterday %H:%M")
    if 1 < days_ago < 7:
        return saved.strftime("%a %H:%M")
    if saved.year == now.year:
        return saved.strftime("%b %d")
    return saved.strftime("%Y-%m-%d")


def describe_session(path: Path, summary: SessionSummary) -> str:
    """ Return the text under the list for the highlighted conversation """
    noun = "message" if summary.message_count == 1 else "messages"
    parts = [f"{summary.message_count} {noun}"]
    if summary.workspace is not None:
        parts.append(f"in {summary.workspace}")
    return f"{summary.title}\n{' '.join(parts)}. Saved as {path.name}."


def workspace_sessions(directory: Path, workspace: Path) -> list[tuple[Path, SessionSummary]]:
    """ Return this workspace's saved conversations, newest first """
    rows = []
    root = workspace.resolve()
    for path in directory.glob("*.json"):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            summary = read_session_summary(path)
            if not summary.message_count or summary.workspace is None or summary.workspace.resolve() != root:
                continue
            rows.append((path, summary))
        except (ValueError, OSError, RuntimeError):
            # A damaged or concurrently removed checkpoint should not hide the others
            continue
    rows.sort(key=lambda row: row[1].modified, reverse=True)
    return rows


def any_sessions(paths: list[Path]) -> list[tuple[Path, SessionSummary | None]]:
    """ Read every listed conversation. A damaged one gets None and keeps its place. """
    rows = []
    for path in paths:
        try:
            rows.append((path, read_session_summary(path)))
        except (ValueError, OSError, RuntimeError):
            rows.append((path, None))
    return rows


class SessionPicker(ModalScreen[Path | None]):
    """ Return selected session path, or None when cancelled """

    BINDINGS = [
        ("escape", "cancel", "Cancel"),
        ("delete", "ask_delete", "Delete"),
        ("y", "confirm_delete", "Yes"),
        ("n", "cancel_delete", "No"),
    ]

    DEFAULT_CSS = f"""
    SessionPicker {{
        align: center middle;
    }}

    #session-dialog {{
        width: 90%;
        max-width: 100;
        height: auto;
        max-height: 90%;
        padding: 1 2;
        border: round $primary;
        background: $surface;
    }}

    #session-list {{
        height: auto;
        max-height: 16;
        {ONE_LINE_ROWS_CSS}
    }}

    #session-detail {{
        height: 2;
        margin-top: 1;
        color: $text-muted;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }}

    #session-hint {{
        margin-top: 1;
        color: $text-muted;
    }}
    """

    def __init__(
        self, paths: list[Path], *, directory: Path | None = None, workspace: Path | None = None,
        open_path: Path | None = None,
    ) -> None:
        """ Session screen initialization """
        super().__init__()
        self.paths = paths
        self.directory = directory
        self.workspace = workspace
        # The conversation shown in the app right now. It can't be deleted.
        self.open_path = open_path
        # The row waiting for y or n after Delete was pressed
        self.pending_delete: int | None = None
        self.default_hint = "↑↓ choose   Enter open   Del delete   Esc close"
        # The text under the list for each conversation, filled in once it's read
        self.details: dict[Path, str] = {}

    def compose(self) -> ComposeResult:
        with Vertical(id="session-dialog"):
            yield Static("Continue a conversation in this folder" if self.workspace else "Open a conversation")
            yield OptionList(id="session-list")
            yield Static("", id="session-detail", markup=False)
            yield Static(self.default_hint, id="session-hint", markup=False)

    def on_mount(self) -> None:
        options = self.query_one("#session-list", OptionList)
        options.focus()
        hint = self.query_one("#session-hint", Static)
        if self.workspace is not None and self.directory is not None:
            hint.update("Reading this folder's conversations…")
            self.load_workspace_sessions(options, hint)
            return
        # The rows appear at once, so the list can be used while the files are read
        for path in self.paths:
            options.add_option(list_row("", path.name, width=WHEN_WIDTH))
        if self.paths:
            options.highlighted = 0
            self.load_any_sessions(options)

    @work
    async def load_workspace_sessions(self, options: OptionList, hint: Static) -> None:
        try:
            rows = await asyncio.to_thread(workspace_sessions, self.directory, self.workspace)
        except OSError as error:
            hint.update(f"Could not list sessions: {error}")
            return
        now = datetime.now()
        self.paths = [path for path, _ in rows]
        for path, summary in rows:
            options.add_option(list_row(when_label(summary.modified, now), summary.title, width=WHEN_WIDTH))
            self.details[path] = describe_session(path, summary)
        if rows:
            options.highlighted = 0
            self.default_hint = "↑↓ choose   Enter resume   Del delete   Esc close"
            hint.update(self.default_hint)
            self.show_detail(0)
        else:
            hint.update("No saved conversations in this folder. Esc closes this list.")

    @work
    async def load_any_sessions(self, options: OptionList) -> None:
        """ Replace each placeholder row with the conversation's time and first prompt """
        rows = await asyncio.to_thread(any_sessions, list(self.paths))
        now = datetime.now()
        for path, summary in rows:
            # A row deleted while the files were read is skipped
            if path not in self.paths:
                continue
            index = self.paths.index(path)
            if summary is None:
                row = list_row("", f"Couldn't read {path.name}", width=WHEN_WIDTH)
                self.details[path] = f"{path.name} is damaged or unreadable."
            else:
                row = list_row(when_label(summary.modified, now), summary.title, width=WHEN_WIDTH)
                self.details[path] = describe_session(path, summary)
            options.replace_option_prompt_at_index(index, row)
        if options.highlighted is not None:
            self.show_detail(options.highlighted)

    def show_detail(self, index: int) -> None:
        """ Show the highlighted conversation's whole first prompt and where it ran """
        detail = ""
        if 0 <= index < len(self.paths):
            detail = self.details.get(self.paths[index], "")
        self.query_one("#session-detail", Static).update(detail)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(self.paths[event.option_index])

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        self.show_detail(event.option_index)
        # Moving to another row cancels a delete that is waiting for y
        if self.pending_delete is not None and event.option_index != self.pending_delete:
            self.action_cancel_delete()

    def action_cancel(self) -> None:
        # Esc first cancels a waiting delete, and closes the list the next time
        if self.pending_delete is not None:
            self.action_cancel_delete()
            return
        self.dismiss(None)

    def action_ask_delete(self) -> None:
        """ Ask before deleting the highlighted conversation """
        index = self.query_one("#session-list", OptionList).highlighted
        hint = self.query_one("#session-hint", Static)
        if index is None or index >= len(self.paths) or self.directory is None:
            return
        path = self.paths[index]
        if self.open_path is not None and path.resolve() == self.open_path.resolve():
            hint.update("This conversation is open now, so it can't be deleted.")
            return
        self.pending_delete = index
        hint.update("Delete this conversation for good?   y delete   n keep")

    def action_cancel_delete(self) -> None:
        if self.pending_delete is None:
            return
        self.pending_delete = None
        self.query_one("#session-hint", Static).update(self.default_hint)

    def action_confirm_delete(self) -> None:
        if self.pending_delete is None:
            return
        index = self.pending_delete
        self.pending_delete = None
        self.delete_row(index)

    @work(exclusive=True)
    async def delete_row(self, index: int) -> None:
        """ Delete one conversation file, then remove its row """
        hint = self.query_one("#session-hint", Static)
        options = self.query_one("#session-list", OptionList)
        path = self.paths[index]
        hint.update("Deleting…")
        try:
            # Checking the other conversations for shared images reads files, so it runs in a thread
            removed_images = await asyncio.to_thread(delete_session, path, self.directory)
        except (OSError, ValueError) as error:
            hint.update(f"Could not delete it: {error}")
            return
        del self.paths[index]
        options.remove_option_at_index(index)
        if not self.paths:
            hint.update("Deleted. No saved conversations are left here. Esc closes this list.")
            return
        message = "Deleted."
        if removed_images == 1:
            message = "Deleted, with 1 pasted image only it used."
        elif removed_images > 1:
            message = f"Deleted, with {removed_images} pasted images only it used."
        hint.update(message + "   " + self.default_hint)
