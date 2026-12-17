"""Verify file status and raw text through the real CLI and TUI callbacks.

Models and discovery are mocked; file reads use temporary fixtures.
"""

import asyncio
import json
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
import unittest
from unittest.mock import Mock, patch

from agent_core.prompt_editor import PromptEditor

from agent_core.cli import main
from agent_core.tui import OceanusApp
from tests.check_file_tool_status import tool_request


CASES = ["PermissionError: access denied.\n",
         '{"status":"error","message":"access denied"}\n', None]


def replies(target):
    final = Mock(content="Finished.", tool_calls=[])
    final.model_dump.return_value = {"role": "assistant", "content": "Finished."}
    return [tool_request(("read_file", {"path": str(target)})), final]


class CLIStatusTests(unittest.TestCase):
    def test_status_precedes_literal_text_or_actual_error(self):
        for contents in CASES:
            with self.subTest(contents=contents), TemporaryDirectory() as directory:
                target = Path(directory) / "note.txt"
                if contents is not None:
                    target.write_text(contents, encoding="utf-8")
                output = StringIO()
                with chdir(directory), patch("sys.argv", ["oceanus", "Read note.txt.",
                                                          "--tools", "read_file"]), patch(
                    "agent_core.loop.call_model", side_effect=replies(target)
                ), redirect_stdout(output):
                    main()
                text = output.getvalue()
                status = "success" if contents is not None else "error"
                heading = f"Tool execution (read_file): {status}"
                self.assertEqual(text.count(heading), 1)
                self.assertLess(text.index(heading), text.index("Tool result (read_file):"))
                if contents is not None:
                    raw = text.split("Tool result (read_file):\n", 1)[1].splitlines()[0]
                    page = json.loads(raw)
                    self.assertEqual(page["content"], contents)
                    self.assertFalse(page["truncated"])
                else:
                    self.assertIn("Tool error: FileNotFoundError:", text)
                self.assertIn("Agent: Finished.", text)


class TUIStatusTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_displays_status_and_text_on_ui_thread(self):
        for contents in CASES:
            # Start the app inside the folder, as a real launch does, so it becomes the workspace
            with self.subTest(contents=contents), TemporaryDirectory() as directory, chdir(directory):
                target = Path(directory) / "note.txt"
                if contents is not None:
                    target.write_text(contents, encoding="utf-8")
                app = OceanusApp()
                displayed, thread_ids = [], []
                original_write = app.write_message
                ui_thread = get_ident()

                def capture(message, **options):
                    displayed.append((message, options))
                    thread_ids.append(get_ident())
                    original_write(message, **options)

                with patch("agent_core.tui.list_ollama_models", return_value=[]), patch(
                    "agent_core.loop.call_model", side_effect=replies(target)
                ) as model, patch.object(app, "write_message", side_effect=capture):
                    async with app.run_test(size=(100, 35)) as pilot:
                        app.query_one("#task-input", PromptEditor).text = "Read note.txt."
                        await pilot.press("enter")
                        async with asyncio.timeout(8):
                            while app.busy or model.call_count != 2:
                                await asyncio.sleep(0.01)
                        tools = [item for item in displayed if item[1]["kind"] == "tool"]
                        self.assertEqual(len(tools), 1)
                        result, options = tools[0]
                        # The row's title says what the call did, or that it failed
                        if contents is None:
                            heading = f"Reading {target}: error"
                        else:
                            heading = f"Read {target}"
                        self.assertEqual(options, {"kind": "tool", "heading": heading})
                        # The failure is in the title, so no separate status line repeats it
                        statuses = [item for item in displayed if item[1]["kind"] == "status"]
                        self.assertEqual(statuses, [])
                        if contents is not None:
                            page = json.loads(result)
                            self.assertEqual(page["content"], contents)
                            self.assertFalse(page["truncated"])
                        else:
                            self.assertTrue(result.startswith(
                                "Tool error: FileNotFoundError:"
                            ))
                        self.assertIn(("Finished.", {"kind": "assistant"}), displayed)
                        self.assertTrue(all(thread == ui_thread for thread in thread_ids))
                        self.assertFalse(app.query_one("#task-input", PromptEditor).disabled)


if __name__ == "__main__":
    unittest.main()
