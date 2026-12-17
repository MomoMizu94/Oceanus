"""Headless checks for the external-file dialog. No model or file operations.

An optional source path lets us check a proposed implementation before the user
adds it to agent_core. Without a path, test the application's actual module.
"""
import asyncio
import importlib
import importlib.util
import sys

from textual.app import App
from textual.widgets import Button, Static


if len(sys.argv) > 1:
    spec = importlib.util.spec_from_file_location("proposed_file_approval_screen", sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
else:
    module = importlib.import_module("agent_core.file_approval_screen")
FileApprovalScreen = module.FileApprovalScreen


class DialogApp(App):
    def __init__(self, operation, path):
        super().__init__()
        self.operation = operation
        self.path = path
        self.decisions = []

    def on_mount(self):
        self.push_screen(FileApprovalScreen(self.operation, self.path), self.decisions.append)


async def check_choice(operation, key=None, button=None):
    # Brackets in filenames must stay visible instead of becoming Rich markup.
    path = "/tmp/[bold]notes[/bold].txt"
    app = DialogApp(operation, path)
    async with app.run_test(size=(100, 35)) as pilot:
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, FileApprovalScreen)
        assert app.focused is screen.query_one("#deny", Button)
        info = screen.query_one("#file-info", Static)
        assert path in str(info.content)
        assert operation in str(info.content)
        # Textual renders the literal bracket characters when markup is disabled.
        assert "[bold]notes[/bold].txt" in app.export_screenshot()
        # Check the warning's meaning without requiring one exact sentence.
        # Exclude operation/path text so a filename cannot satisfy this check.
        warnings = [
            str(widget.content).casefold()
            for widget in screen.query("#file-details Static")
            if widget is not info
        ]
        has_write_warning = any(
            all(word in warning for word in ("create", "file", "overwrite", "contents"))
            for warning in warnings
        )
        assert has_write_warning == (operation == "write")
        if button:
            assert await pilot.click(f"#{button}")
        else:
            await pilot.press(key)
        await pilot.pause()
        approved = button == "approve" or key in ("y", "Y")
        assert app.decisions == [approved], app.decisions
        assert len(app.screen_stack) == 1


async def main():
    for operation in ("read", "write"):
        for key in ("y", "Y", "n", "N", "escape", "enter"):
            await check_choice(operation, key=key)
        for button in ("approve", "deny"):
            await check_choice(operation, button=button)
    try:
        FileApprovalScreen("delete", "/tmp/note.txt")
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown operations must not show an approval dialog")
    print("File-approval dialog checks passed: 16 choices and unknown-operation rejection.")


asyncio.run(main())
