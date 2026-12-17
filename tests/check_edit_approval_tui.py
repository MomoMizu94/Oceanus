"""TUI approval callbacks and writer cancellation, without registry/loop wiring."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from agent_core.prompt_editor import PromptEditor
from textual.widgets import Select

from agent_core.edit_approval_screen import EditApprovalScreen
from agent_core.tools.edits import apply_edit, prepare_edit
from agent_core.tui import OceanusApp


class EditApprovalTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_callback_cancellation_and_strict_decisions(self):
        app = OceanusApp()
        app.cancel_event.set()
        with patch.object(app, "push_screen_wait", new_callable=AsyncMock) as show:
            self.assertFalse(await app.show_edit_approval("demo.py", "-old\n+new\n"))
            show.assert_not_called()
        app.cancel_event.clear()
        for decision, expected in ((True, True), (False, False), (None, False), (1, False)):
            with self.subTest(decision=decision):
                with patch.object(app, "push_screen_wait", new_callable=AsyncMock, return_value=decision):
                    self.assertIs(await app.show_edit_approval("demo.py", "-old\n+new\n"), expected)

        async def approve_then_cancel(screen):
            app.cancel_event.set()
            return True

        with patch.object(app, "push_screen_wait", side_effect=approve_then_cancel):
            self.assertFalse(await app.show_edit_approval("demo.py", "-old\n+new\n"))

    async def test_worker_dialog_approval_denial_and_recovery(self):
        async def until(predicate):
            async with asyncio.timeout(10):
                while not predicate():
                    await asyncio.sleep(0.01)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "demo.py"
            original = b"return a - b\n"
            outcomes = []

            # Adapter for this step only. Production loop wiring comes later.
            def fake_agent(task, **kwargs):
                proposal = prepare_edit(str(target), "a - b", "a + b", workspace_root=root)
                try:
                    answer = apply_edit(proposal, workspace_root=root,
                                        on_edit_approval=app.request_edit_approval,
                                        should_cancel=kwargs["should_cancel"])
                except PermissionError:
                    answer = "cancelled" if kwargs["should_cancel"]() else "denied"
                outcomes.append(answer)
                return answer

            with patch("agent_core.tui.list_ollama_models", return_value=[]), patch(
                "agent_core.tui.run_agent", side_effect=fake_agent
            ):
                app = OceanusApp()
                async with app.run_test(size=(100, 35)) as pilot:
                    await until(lambda: not app.query_one("#task-input", PromptEditor).disabled)
                    for key in ("y", "escape", "n", "y"):
                        with self.subTest(key=key):
                            target.write_bytes(original)
                            task_input = app.query_one("#task-input", PromptEditor)
                            task_input.text = "Edit the file."
                            await pilot.press("enter")
                            await until(lambda: isinstance(app.screen, EditApprovalScreen) or not app.busy)
                            self.assertIsInstance(app.screen, EditApprovalScreen)
                            self.assertEqual(target.read_bytes(), original)
                            self.assertTrue(app.query_one("#model-select", Select).disabled)
                            await pilot.press(key)
                            await until(lambda: not app.busy)
                            self.assertEqual(len(app.screen_stack), 1)
                            self.assertFalse(task_input.disabled)
                            self.assertFalse(app.query_one("#model-select", Select).disabled)
                            expected = b"return a + b\n" if key == "y" else original
                            self.assertEqual(target.read_bytes(), expected)
                            self.assertEqual(list(root.glob(".oceanus-edit-*")), [])
                    self.assertEqual(outcomes, [f"Edited {target}.", "denied", "denied", f"Edited {target}."])


if __name__ == "__main__":
    unittest.main()
