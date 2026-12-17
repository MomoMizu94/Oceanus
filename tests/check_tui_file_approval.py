"""TUI file approval with real temporary files and mocked model responses.

Optionally pass a proposed tui.py path. No live model or shell calls are made.
"""
import asyncio
from contextlib import chdir
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

if len(sys.argv) > 1:
    spec = importlib.util.spec_from_file_location("agent_core.tui", sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

from agent_core.tui import OceanusApp
from agent_core.file_approval_screen import FileApprovalScreen
from agent_core.prompt_editor import PromptEditor
from textual.widgets import Select


def tool_request(tool, path, call_id):
    arguments = {"path": str(path)}
    if tool == "write_file":
        arguments["content"] = "Changed by the test."
    function = {"name": tool, "arguments": json.dumps(arguments)}
    request = Mock(content=None, tool_calls=[SimpleNamespace(
        id=call_id, function=SimpleNamespace(**function)
    )])
    request.model_dump.return_value = {"role": "assistant", "tool_calls": [
        {"id": call_id, "type": "function", "function": function}
    ]}
    return request


def final_reply():
    reply = Mock(content="Finished.", tool_calls=[])
    reply.model_dump.return_value = {"role": "assistant", "content": "Finished."}
    return reply


async def until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


async def check_operations(tool, choices, internal=False):
    with TemporaryDirectory(prefix="oceanus-tui-file-") as directory:
        base = Path(directory).resolve()
        workspace = base / "workspace"
        workspace.mkdir()
        target = (workspace if internal else base) / "note.txt"
        target.write_text("Original fixture contents.", encoding="utf-8")
        read_text, write_text, original_open = Path.read_text, Path.write_text, Path.open
        accesses = []

        def observe_open(path, *args, **kwargs):
            mode = kwargs.get("mode", args[0] if args else "r")
            if path == target and "r" in mode:
                accesses.append("read")
            return original_open(path, *args, **kwargs)

        def observe_write(path, *args, **kwargs):
            if path == target:
                accesses.append("write")
            return write_text(path, *args, **kwargs)

        with chdir(workspace), patch("agent_core.loop.call_model") as model, patch(
            "agent_core.tools.shell.capture_shell"
        ) as shell, patch.object(Path, "open", observe_open), patch.object(
            Path, "write_text", observe_write
        ), patch("agent_core.tui.list_ollama_models", return_value=["qwen2.5:7b"]):
            app = OceanusApp()
            async with app.run_test(size=(100, 35)) as pilot:
                for index, key in enumerate(choices):
                    accesses.clear()
                    call_id = f"file_{index}"
                    if tool == "write_file":
                        # write_file only creates new files, so each write starts without the target
                        target.unlink(missing_ok=True)
                    model.reset_mock()
                    model.side_effect = [tool_request(tool, target, call_id), final_reply()]
                    app.query_one("#task-input", PromptEditor).text = "Test this file operation."
                    await pilot.press("enter")
                    await until(lambda: isinstance(app.screen, FileApprovalScreen) or not app.busy)
                    if internal:
                        assert not isinstance(app.screen, FileApprovalScreen)
                    else:
                        assert isinstance(app.screen, FileApprovalScreen), "File approval callback is not connected"
                        assert app.screen.operation == ("read" if tool == "read_file" else "write")
                        assert app.screen.path == str(target)
                        assert accesses == [], "File accessed before approval"
                        assert app.focused.screen is app.screen
                        assert app.screen_stack[0].query_one("#model-select", Select).disabled
                        await pilot.press(key)
                    await until(lambda: not app.busy)
                    permitted = internal or key == "y"
                    assert not app.cancel_event.is_set()
                    assert model.call_count == 2
                    result_message = next(m for m in app.conversation_history
                                          if m.get("role") == "tool" and m["tool_call_id"] == call_id)
                    result = json.loads(result_message["content"])
                    if permitted:
                        assert result["status"] == "success"
                        assert accesses == ["read" if tool == "read_file" else "write"]
                        if tool == "read_file":
                            assert json.loads(result["content"])["content"] == "Original fixture contents."
                    else:
                        assert accesses == [], "Denied operation touched the file"
                        assert result["status"] == "error" and result["error_type"] == "PermissionError"
                        assert "Original fixture contents." not in result_message["content"]
                    if tool == "write_file" and not permitted:
                        # A denied write leaves the new file uncreated
                        assert not target.exists()
                    else:
                        expected = "Changed by the test." if tool == "write_file" else "Original fixture contents."
                        assert read_text(target) == expected
                    assert len(app.screen_stack) == 1
                    assert not app.query_one("#task-input", PromptEditor).disabled
                    assert not app.query_one("#model-select", Select).disabled
                shell.assert_not_called()
    print(f"{tool}: choices={choices}, internal={internal}: passed")


async def check_cancel_guards():
    app = OceanusApp()
    app.cancel_event.set()
    with patch.object(app, "push_screen_wait", new_callable=AsyncMock) as show:
        assert await app.show_file_approval("read", "/tmp/note.txt") is False
        show.assert_not_called()
    app.cancel_event.clear()

    async def approve_then_cancel(*args):
        app.cancel_event.set()
        return True

    with patch.object(app, "push_screen_wait", side_effect=approve_then_cancel):
        assert await app.show_file_approval("write", "/tmp/note.txt") is False
    print("Cancellation before dialog and before approval return: passed")


async def main():
    for tool in ("read_file", "write_file"):
        for key in ("y", "escape", "n"):
            await check_operations(tool, [key])
        await check_operations(tool, [None], internal=True)
    await check_operations("read_file", ["escape", "y", "escape"])
    await check_cancel_guards()
    print("TUI file-approval checks passed.")


asyncio.run(main())
