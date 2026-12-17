import asyncio
from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

from agent_core.file_approval_screen import FileApprovalScreen
from agent_core.prompt_editor import PromptEditor
from agent_core.tools import reports
from agent_core.tui import OceanusApp
from tests.check_report_export import PDF
from tests.check_canvas_document import example
from tests.check_tool_allowlist import request, final_reply


async def until(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


def setUpModule():
    # These checks cover approval dialogs for tools that skills normally switch on,
    # so start the TUI with every tool available, as before skills existed
    from agent_core.tools.registry import TOOL_REGISTRY
    patcher = patch("agent_core.tui.CORE_TOOLS", frozenset(TOOL_REGISTRY))
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class ReportTUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.home = self.base / "home"
        self.home.mkdir()
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(chdir(self.root))
        (self.root / "report.md").write_text("# Report\n\nFindings")
        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        self.enterContext(patch("agent_core.tui.build_system_prompt", return_value="Test instructions"))
        self.enterContext(patch("agent_core.tui.prepare_skill_prompt", return_value=("Test instructions", [])))
        self.enterContext(patch("agent_core.loop.compact_before_request", return_value=None))
        self.model = self.enterContext(patch("agent_core.loop.call_model"))
        self.render = self.enterContext(patch.object(reports, "render_report_pdf_in_worker", return_value=PDF))

    def prepare_request(self, destination):
        arguments = {"source_path": "report.md", "path": str(destination), "title": "Report"}
        self.model.side_effect = [request("export_pdf", arguments=json.dumps(arguments)), final_reply()]

    async def test_existing_file_dialog_denies_and_approves_pdf_export(self):
        app = OceanusApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await until(lambda: not app.query_one("#task-input", PromptEditor).disabled)
            for decision in ["escape", "y"]:
                destination = self.base / f"outside-{decision}.pdf"
                self.prepare_request(destination)
                self.render.reset_mock()
                app.query_one("#task-input", PromptEditor).text = "Export report"
                await pilot.press("enter")
                await until(lambda: isinstance(app.screen, FileApprovalScreen))
                self.assertEqual(app.screen.operation, "write")
                self.assertEqual(app.screen.path, str(destination))
                self.render.assert_not_called()
                await pilot.press(decision)
                await until(lambda: not app.busy)
                await app.workers.wait_for_complete()
                tool_messages = [message for message in app.conversation_history if message["role"] == "tool"]
                result = json.loads(tool_messages[-1]["content"])
                self.assertEqual(result["status"], "success" if decision == "y" else "error")
                self.assertEqual(destination.exists(), decision == "y")
                if decision == "y":
                    self.assertEqual(destination.read_bytes(), PDF)
                else:
                    self.render.assert_not_called()
            await pilot.pause()

    async def test_escape_cancels_export_and_next_task_still_works(self):
        started = Event()

        def wait_for_cancel(markdown, *, title, should_cancel):
            started.set()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if should_cancel():
                    raise InterruptedError("PDF rendering cancelled.")
                time.sleep(0.01)
            raise TimeoutError("Test did not cancel the renderer")

        self.render.side_effect = wait_for_cancel
        destination = self.root / "report.pdf"
        self.prepare_request(destination)
        app = OceanusApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await until(lambda: not app.query_one("#task-input", PromptEditor).disabled)
            app.query_one("#task-input", PromptEditor).text = "Export report"
            await pilot.press("enter")
            await until(started.is_set)
            await pilot.press("escape")
            await until(lambda: not app.busy)
            await app.workers.wait_for_complete()
            self.assertFalse(destination.exists())
            result = json.loads(app.conversation_history[-1]["content"])
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["error_type"], "InterruptedError")
            self.model.assert_called_once()
            self.model.reset_mock()
            self.model.side_effect = [final_reply()]
            app.query_one("#task-input", PromptEditor).text = "Reply without tools"
            await pilot.press("enter")
            await until(lambda: not app.busy)
            await app.workers.wait_for_complete()
            self.assertEqual(app.conversation_history[-1]["content"], "Done.")
            self.model.assert_called_once()
            await pilot.pause()

    async def test_canvas_uses_existing_dialog_for_denial_and_approval(self):
        (self.root / "map.json").write_text(json.dumps(example()))
        app = OceanusApp()
        async with app.run_test(size=(100, 40)) as pilot:
            await until(lambda: not app.query_one("#task-input", PromptEditor).disabled)
            for decision in ["escape", "n", "y"]:
                destination = self.base / f"outside-{decision}.canvas"
                arguments = {"source_path": "map.json", "path": str(destination)}
                self.model.side_effect = [request("export_canvas", arguments=json.dumps(arguments)), final_reply()]
                app.query_one("#task-input", PromptEditor).text = "Export map"
                await pilot.press("enter")
                await until(lambda: isinstance(app.screen, FileApprovalScreen))
                self.assertEqual(app.screen.path, str(destination))
                await pilot.press(decision)
                await until(lambda: not app.busy)
                await app.workers.wait_for_complete()
                messages = [message for message in app.conversation_history if message["role"] == "tool"]
                result = json.loads(messages[-1]["content"])
                self.assertEqual(result["status"], "success" if decision == "y" else "error")
                self.assertEqual(destination.exists(), decision == "y")
                if decision == "y":
                    self.assertEqual(json.loads(destination.read_bytes()), example())
            await pilot.pause()


if __name__ == "__main__":
    unittest.main()
