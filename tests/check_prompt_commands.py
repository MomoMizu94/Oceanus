"""Exercise the terminal command field with temporary private session storage."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from textual.widgets import OptionList, Select

from agent_core.memory.session import load_session, save_session
from agent_core.prompt_editor import PromptEditor
from agent_core.session_picker import SessionPicker
from agent_core.skill_picker import SkillPicker
from agent_core.slash_commands import CommandMenu
from agent_core.tui import OceanusApp


class PromptCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.project = self.root / "project"
        self.project.mkdir()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.project)
        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        self.model = self.enterContext(patch("agent_core.tui.run_agent"))
        self.app = OceanusApp()
        self.directory = self.root / "private"
        self.directory.mkdir()
        self.app.session_path = self.directory / "active.json"

    async def submit(self, pilot, command):
        editor = self.app.query_one(PromptEditor)
        editor.focus()
        editor.load_text(command)
        await pilot.press("enter")
        await pilot.pause()

    async def test_filter_navigate_and_run_settings_without_sending(self):
        async with self.app.run_test(size=(64, 22)) as pilot:
            await pilot.press("slash", "t")
            menu = self.app.query_one(CommandMenu)
            self.assertTrue(menu.display)
            self.assertEqual(menu.selection_name(), "turns")
            await pilot.press("down")
            self.assertEqual(menu.selection_name(), "thinking")
            await pilot.press("up", "tab")
            self.assertEqual(self.app.query_one(PromptEditor).text, "/turns")
            await pilot.press("enter")
            selector = self.app.query_one("#turn-select", Select)
            self.assertTrue(selector.expanded)
            await pilot.press("down", "enter")
            self.assertEqual(selector.value, 50)
            self.assertIs(self.app.focused, self.app.query_one(PromptEditor))
            self.assertFalse(menu.display)
            await self.submit(pilot, "/nonexistent")
            self.assertEqual(self.app.query_one(PromptEditor).text, "/nonexistent")
            self.model.assert_not_called()

    async def test_only_complete_standalone_commands_are_highlighted(self):
        async with self.app.run_test() as pilot:
            editor = self.app.query_one(PromptEditor)
            await pilot.press("slash", "m", "o")
            self.assertEqual(editor.get_line(0).spans, [])
            await pilot.press("tab")
            line = editor.get_line(0)
            self.assertEqual(line.plain, "/model")
            self.assertEqual([(span.start, span.end) for span in line.spans], [(0, 6)])
            self.assertTrue(line.spans[0].style.bold)
            self.assertIsNotNone(line.spans[0].style.color)
            colored_text = "".join(
                segment.text for segment in editor.render_line(0)
                if segment.style and segment.style.bold and segment.style.color == line.spans[0].style.color
            )
            self.assertEqual(colored_text.strip(), "/model")
            for text in ("/model extra", "/model/file", "Use /model", "/quit"):
                editor.load_text(text)
                await pilot.pause()
                self.assertEqual(editor.get_line(0).spans, [])
            editor.load_text("\n  /theme  ")
            await pilot.pause()
            self.assertEqual(editor.get_line(1).spans[0].start, 2)
            self.model.assert_not_called()

    async def test_continue_lists_only_current_workspace_and_keeps_current_session(self):
        history = [{"role": "user", "content": "Earlier local task"}]
        saved = self.directory / "old.json"
        save_session(saved, history, workspace=self.project, active_messages=history)
        save_session(self.directory / "foreign.json", history, workspace=self.root)
        save_session(self.directory / "legacy.json", history)
        (self.directory / "broken.json").write_text("{")
        current = [{"role": "user", "content": "Recent task"}]
        self.app.conversation_history = current
        async with self.app.run_test() as pilot:
            await self.submit(pilot, "/continue")
            picker = self.app.screen
            self.assertIsInstance(picker, SessionPicker)
            await self.app.workers.wait_for_complete()
            self.assertEqual(picker.paths, [saved])
            self.assertIn("Earlier local task", str(picker.query_one(OptionList).get_option_at_index(0).prompt))
            await pilot.press("enter")
            self.assertEqual(self.app.session_path, saved)
            self.assertEqual(self.app.conversation_history, history)
            self.assertEqual(load_session(self.directory / "active.json"), current)
            self.assertEqual(self.app.workspace, self.project)
            self.model.assert_not_called()

    async def test_removed_shortcuts_are_absent_and_cannot_run(self):
        async with self.app.run_test() as pilot:
            await pilot.press("slash")
            menu = self.app.query_one(CommandMenu)
            listed = {menu.get_option_at_index(i).id for i in range(menu.option_count)}
            self.assertTrue({"model", "permissions", "theme"} <= listed)
            for name in ("maximize", "screenshot", "paste"):
                self.assertNotIn(name, listed)
                with patch.object(self.app, "notify") as notice:
                    await self.submit(pilot, "/" + name)
                    self.assertIn("Unknown command", notice.call_args.args[0])
            self.model.assert_not_called()

    async def test_switch_preserves_another_terminals_newer_checkpoint(self):
        outgoing = self.app.session_path
        original = [{"role": "user", "content": "From the first terminal"}]
        candidate = self.directory / "other.json"
        save_session(outgoing, original, workspace=self.project)
        save_session(candidate, original, workspace=self.project)
        async with self.app.run_test() as pilot:
            self.app.restore_session(outgoing)
            await self.submit(pilot, "/continue")
            await self.app.workers.wait_for_complete()
            picker = self.app.screen
            picker.query_one(OptionList).highlighted = picker.paths.index(candidate)
            newer = original + [{"role": "assistant", "content": "Reply from the second terminal"}]
            save_session(outgoing, newer, workspace=self.project, active_messages=newer[1:])
            expected = outgoing.read_bytes()
            await pilot.press("enter")
            self.assertEqual(self.app.session_path, candidate)
            self.assertEqual(outgoing.read_bytes(), expected)
            self.assertEqual(set(self.directory.glob("*.json")), {outgoing, candidate})

    async def test_switch_saves_divergent_local_work_separately(self):
        outgoing = self.app.session_path
        local = [{"role": "user", "content": "Local work"}]
        remote = [{"role": "user", "content": "Other terminal"}]
        candidate = self.directory / "other.json"
        save_session(outgoing, remote, workspace=self.project)
        save_session(candidate, remote, workspace=self.project)
        self.app.conversation_history = local
        async with self.app.run_test():
            self.app.restore_session(candidate)
            self.assertEqual(self.app.session_path, candidate)
            self.assertEqual(load_session(outgoing), remote)
            copy, = self.directory.glob("session-*.json")
            self.assertEqual(load_session(copy), local)

    async def test_command_menu_reserves_editor_space_in_short_terminal(self):
        async with self.app.run_test(size=(80, 24)) as pilot:
            await pilot.press("slash")
            await pilot.resize_terminal(33, 12)
            await pilot.pause()
            editor = self.app.query_one(PromptEditor)
            menu = self.app.query_one(CommandMenu)
            self.assertIs(self.app.focused, editor)
            self.assertGreater(menu.region.height, 0)
            self.assertLessEqual(menu.region.bottom, editor.region.y)
            self.assertLessEqual(editor.region.bottom, self.app.screen.size.height)
            await pilot.press("down", "tab")
            self.assertEqual(editor.text, "/model")

    async def test_command_arguments_stay_in_editor_idle_and_busy(self):
        async with self.app.run_test() as pilot:
            editor = self.app.query_one(PromptEditor)
            for busy, text in [(False, "/model gpt-4.1"), (True, "/cancel please"),
                               (True, "/theme\nlight")]:
                self.app.busy = busy
                with patch.object(self.app, "notify") as notice:
                    await self.submit(pilot, text)
                    self.assertIn("on its own", notice.call_args.args[0])
                self.assertEqual(editor.text, text)
                self.assertFalse(self.app.cancel_event.is_set())
                self.assertFalse(self.app.pending_messages)
                self.model.assert_not_called()
            await self.submit(pilot, "/tmp/project contains my files")
            self.assertEqual(self.app.pending_messages[0]["content"], "/tmp/project contains my files")

    async def test_commands_while_busy_and_skills_picker(self):
        async with self.app.run_test() as pilot:
            await self.submit(pilot, "/skills")
            self.assertIsInstance(self.app.screen, SkillPicker)
            await pilot.press("escape")
            self.app.busy = True
            await self.submit(pilot, "/continue")
            self.assertEqual(len(self.app.screen_stack), 1)
            await self.submit(pilot, "/cancel")
            self.assertTrue(self.app.cancel_event.is_set())
            self.assertFalse(self.app.pending_messages)
            self.model.assert_not_called()
            self.app.busy = False
            await self.submit(pilot, "/exit")
            self.assertFalse(self.app.is_running)

    async def test_continue_handles_changed_workspace_and_save_failure_without_losing_history(self):
        history = [{"role": "user", "content": "Unsaved local conversation"}]
        saved = self.directory / "candidate.json"
        self.app.conversation_history = history.copy()
        async with self.app.run_test() as pilot:
            await self.submit(pilot, "/continue")
            await self.app.workers.wait_for_complete()
            self.assertEqual(self.app.screen.paths, [])
            await pilot.press("escape")
            save_session(saved, history, workspace=self.project)
            await self.submit(pilot, "/continue")
            await self.app.workers.wait_for_complete()
            save_session(saved, history, workspace=self.root)
            await pilot.press("enter")
            self.assertEqual(self.app.session_path.name, "active.json")
            self.assertEqual(self.app.workspace, self.project)
            save_session(saved, history, workspace=self.project)
            await self.submit(pilot, "/continue")
            await self.app.workers.wait_for_complete()
            with patch("agent_core.tui.save_session", side_effect=OSError("disk full")):
                await pilot.press("enter")
            self.assertEqual(self.app.conversation_history, history)
            self.assertEqual(self.app.session_path.name, "active.json")
            self.model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
