import asyncio
from datetime import datetime
from pathlib import Path
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static

from agent_core.memory.session import load_session_state
from agent_core.memory.session_delete import delete_session


def workspace_sessions(directory: Path, workspace: Path) -> list[tuple[float, Path, str]]:
    rows = []
    root = workspace.resolve()
    for path in directory.glob("*.json"):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            history, _, folder = load_session_state(path)
            if not history or folder is None or folder.resolve() != root:
                continue
            title = path.stem
            for message in history:
                if message.get("role") == "user" and isinstance(message.get("content"), str):
                    title = " ".join(message["content"].split())[:90] or "Image attachment"
                    break
            rows.append((path.stat().st_mtime, path, title))
        except (ValueError, OSError, RuntimeError):
            # A damaged or concurrently removed checkpoint should not hide the others
            continue
    return sorted(rows, reverse=True)


class SessionPicker(ModalScreen[Path | None]):
    """ Return selected session path, or None when cancelled """

    BINDINGS = [
        ("escape", "cancel", "Cancel"),
        ("delete", "ask_delete", "Delete"),
        ("y", "confirm_delete", "Yes"),
        ("n", "cancel_delete", "No"),
    ]

    DEFAULT_CSS = """
    SessionPicker {
        align: center middle;
    }

    #session-dialog {
        width: 90%;
        max-width: 90;
        height: 70%;
        padding: 1 2;
        border: round $primary;
        background: $surface;
    }

    #session-list {
        height: 1fr;
    }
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
        self.default_hint = "↑↓ select   Enter open   Del delete   Esc close"

    def compose(self) -> ComposeResult:
        with Vertical(id="session-dialog"):
            yield Static("Continue in this workspace" if self.workspace else "Open session, newest first")
            yield OptionList(
                *(Text(path.name) for path in self.paths),
                id="session-list"
            )
            yield Static(self.default_hint, id="session-hint", markup=False)

    def on_mount(self) -> None:
        options = self.query_one("#session-list", OptionList)
        options.focus()
        if self.workspace is not None and self.directory is not None:
            hint = self.query_one("#session-hint", Static)
            hint.update("Reading workspace conversations…")
            self.load_workspace_sessions(options, hint)
        elif self.paths:
            options.highlighted = 0

    @work
    async def load_workspace_sessions(self, options: OptionList, hint: Static) -> None:
        try:
            rows = await asyncio.to_thread(workspace_sessions, self.directory, self.workspace)
        except OSError as error:
            hint.update(f"Could not list sessions: {error}")
            return
        self.paths = [path for _, path, _ in rows]
        for modified, _, title in rows:
            date = datetime.fromtimestamp(modified).strftime("%Y-%m-%d %H:%M")
            options.add_option(Text(f"{date}   {title}"))
        if rows:
            options.highlighted = 0
            self.default_hint = "↑↓ select   Enter resume   Del delete   Esc close"
            hint.update(self.default_hint)
        else:
            hint.update("No saved conversations in this workspace. Esc closes this list.")

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(self.paths[event.option_index])

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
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
