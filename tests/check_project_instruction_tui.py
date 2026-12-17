""" Check project instruction refresh through the real TUI worker """
from copy import deepcopy
from unittest.mock import patch
import os
import unittest

from agent_core.instructions import MAX_INSTRUCTION_BYTES, build_system_prompt
from agent_core.memory.session import load_session_state, save_session
from agent_core.permissions import PermissionMode, permission_instructions
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp
from tests import check_instruction_tui
from tests.skill_catalog import built_in_catalog


def setUpModule():
    # Keep the user's installed skills out of the expected prompt; only built-in skills are listed
    patcher = patch.dict(os.environ, {"OCEANUS_SKILL_DIRS": ""})
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class ProjectInstructionTUITests(check_instruction_tui.InstructionTUITests):
    def setUp(self):
        super().setUp()
        # The parent setUp creates this folder and makes it the working directory
        self.project = self.home / "project"
        self.project_file = self.project / "AGENTS.md"

    async def test_project_refresh_failure_and_removal_preserve_both_histories(self):
        app = OceanusApp()
        with patch("agent_core.loop.call_model", side_effect=self.model) as model, \
                patch.object(app, "write_message", wraps=app.write_message) as display:
            async with app.run_test(size=(100, 35)) as pilot:
                await check_instruction_tui.until(
                    lambda: not app.query_one(PromptEditor).disabled)
                for rule in ["FIRST_PROJECT_RULE", "SECOND_PROJECT_RULE"]:
                    self.project_file.write_text(rule)
                    await self.submit(app, pilot)
                    # The TUI adds the permission-mode text after the project instructions
                    expected = (
                        build_system_prompt(app.coding_prompt, workspace=self.project)
                        + built_in_catalog() + permission_instructions(PermissionMode.ASK)
                    )
                    self.assertEqual(self.seen[-1][0]["content"], expected)
                    self.assertEqual(app.conversation_history[0], app.active_messages[0])
                    self.assertEqual(app.conversation_history[0]["content"], expected)

                previous_full = deepcopy(app.conversation_history)
                previous_active = deepcopy(app.active_messages)
                saved_bytes = app.session_path.read_bytes()
                calls = model.call_count
                for data in [b"bad\xff", b"bad\x00", b"x" * (MAX_INSTRUCTION_BYTES + 1)]:
                    with self.subTest(size=len(data)):
                        self.project_file.write_bytes(data)
                        display.reset_mock()
                        await self.submit(app, pilot)
                        self.assertEqual(model.call_count, calls)
                        self.assertEqual(app.conversation_history, previous_full)
                        self.assertEqual(app.active_messages, previous_active)
                        self.assertEqual(app.session_path.read_bytes(), saved_bytes)
                        errors = []
                        for call in display.call_args_list:
                            if call.kwargs.get("kind") == "error":
                                errors.append(call.args[0])
                        self.assertEqual(len(errors), 1)
                        self.assertIn(str(self.project_file), errors[0])

                self.project_file.write_text("RECOVERED_PROJECT_RULE")
                await self.submit(app, pilot)
                self.assertIn("RECOVERED_PROJECT_RULE", self.seen[-1][0]["content"])
                self.project_file.unlink()
                await self.submit(app, pilot)
                prompt_without_project = app.coding_prompt + built_in_catalog() + permission_instructions(PermissionMode.ASK)
                self.assertEqual(self.seen[-1][0]["content"], prompt_without_project)
                full, active, _ = load_session_state(app.session_path)
                self.assertEqual(full[0], active[0])
                self.assertEqual(full[0]["content"], prompt_without_project)

    async def test_resume_uses_saved_workspace_and_replaces_compacted_system_prompt(self):
        other = self.home / "other project"
        other.mkdir()
        self.project_file.write_text("WRONG_PROJECT_RULE")
        (other / "AGENTS.md").write_text("CURRENT_PROJECT_RULE")
        full = [
            {"role": "system", "content": "OLD_PROJECT_RULE"},
            {"role": "user", "content": "Earlier request"},
            {"role": "assistant", "content": "Earlier reply"},
        ]
        active = [deepcopy(full[0]), {"role": "assistant", "content": "SUMMARY"}]
        session = self.home / "resume.json"
        save_session(session, full, workspace=other, active_messages=active)
        original_bytes = session.read_bytes()
        # Oceanus opens only conversations from the folder it runs in
        os.chdir(other)
        app = OceanusApp()
        with patch("agent_core.loop.call_model", side_effect=self.model) as model:
            async with app.run_test(size=(100, 35)) as pilot:
                await check_instruction_tui.until(
                    lambda: not app.query_one(PromptEditor).disabled)
                app.restore_session(session)
                self.assertEqual(app.workspace, other)
                self.assertEqual(app.conversation_history, full)
                self.assertEqual(session.read_bytes(), original_bytes)
                model.assert_not_called()
                await self.submit(app, pilot)
                expected = (
                    build_system_prompt(app.coding_prompt, workspace=other)
                    + built_in_catalog() + permission_instructions(PermissionMode.ASK)
                )
                self.assertEqual(self.seen[-1][0]["content"], expected)
                self.assertNotIn("WRONG_PROJECT_RULE", expected)
                self.assertNotIn("OLD_PROJECT_RULE", expected)
                self.assertEqual(self.seen[-1][1:-1], active[1:])
                saved_full, saved_active, _ = load_session_state(session)
                self.assertEqual(saved_full[0], saved_active[0])
                self.assertEqual(saved_full[0]["content"], expected)
                self.assertEqual(saved_full[1:-2], full[1:])


if __name__ == "__main__":
    unittest.main()
