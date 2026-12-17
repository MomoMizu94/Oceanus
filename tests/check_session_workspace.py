"""Check workspace-bound sessions without calling a model or running tools"""

import asyncio
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from textual.widgets import Static

from agent_core import cli
from agent_core.memory.session import load_session, load_session_with_workspace, save_session
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp


class SessionWorkspaceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.original = Path.cwd()
        self.addCleanup(os.chdir, self.original)
        self.project = self.root / "Project with spaces"
        self.project.mkdir()
        self.session = self.root / "session.json"
        self.messages = [{"role": "user", "content": "Read the project"}]

    def test_both_formats_load_without_changing_cwd(self):
        save_session(self.session, self.messages)
        self.assertEqual(load_session_with_workspace(self.session), (self.messages, None))
        save_session(self.session, self.messages, workspace=self.project)
        self.assertEqual(load_session_with_workspace(self.session), (self.messages, self.project))
        self.assertEqual(load_session(self.session), self.messages)
        self.assertEqual(Path.cwd(), self.original)

    def test_invalid_metadata_is_rejected(self):
        for document in (
            {"version": 2, "workspace": str(self.project), "messages": []},
            {"version": 1, "workspace": "relative", "messages": []},
            {"version": 1, "workspace": None, "messages": []},
            {"version": 1, "workspace": str(self.project), "messages": [1]},
        ):
            self.session.write_text(json.dumps(document))
            with self.assertRaises(ValueError):
                load_session_with_workspace(self.session)

    def test_failed_save_preserves_previous_session(self):
        save_session(self.session, self.messages)
        original = self.session.read_bytes()
        with patch("agent_core.memory.session.Path.replace", side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                save_session(self.session, [], workspace=self.project)
        self.assertEqual(self.session.read_bytes(), original)
        self.assertEqual(list(self.root.glob(".session-*")), [])

    def run_cli(self, arguments, result="Done"):
        with patch("sys.argv", ["oceanus", *arguments]), \
             patch("agent_core.cli.run_agent", return_value=result) as agent, \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.main()
            return agent

    def test_cli_resumes_saved_workspace_and_keeps_save_path_relative_to_invocation(self):
        save_session(self.session, self.messages, workspace=self.project)
        os.chdir(self.root)
        agent = self.run_cli(["Continue", "--resume", "session.json", "--save", "next.json", "--no-tools"])
        self.assertEqual(Path.cwd(), self.project)
        self.assertEqual(agent.call_args.kwargs["checkpoint_path"], self.root / "next.json")

    def test_cli_requires_explicit_workspace_for_legacy_session(self):
        save_session(self.session, self.messages)
        with self.assertRaises(SystemExit) as error:
            self.run_cli(["Continue", "--resume", str(self.session)])
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(Path.cwd(), self.original)
        self.run_cli(["Continue", "--resume", str(self.session), "--workspace", str(self.project)])
        self.assertEqual(Path.cwd(), self.project)

    def test_cli_rejects_conflicting_or_missing_saved_workspace(self):
        save_session(self.session, self.messages, workspace=self.project)
        with self.assertRaises(SystemExit):
            self.run_cli(["Continue", "--resume", str(self.session), "--workspace", str(self.root)])
        self.assertEqual(Path.cwd(), self.original)
        save_session(self.session, self.messages, workspace=self.root / "missing")
        with self.assertRaises(SystemExit):
            self.run_cli(["Continue", "--resume", str(self.session)])
        self.assertEqual(Path.cwd(), self.original)


class WorkspaceTUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.original = Path.cwd()
        self.addCleanup(os.chdir, self.original)
        self.project = self.root / "Project"
        self.project.mkdir()
        self.other_project = self.root / "Other"
        self.other_project.mkdir()
        # The app works in the folder it starts in
        os.chdir(self.project)
        self.session = self.root / "session.json"
        self.messages = [{"role": "user", "content": "Read this project"}]
        discovery = patch("agent_core.tui.list_ollama_models", return_value=[])
        discovery.start()
        self.addCleanup(discovery.stop)

    async def ready(self, app):
        for _ in range(200):
            if not app.query_one(PromptEditor).disabled:
                return
            await asyncio.sleep(0.01)
        self.fail("TUI did not become ready")

    async def test_resume_opens_this_folders_conversation_and_uses_its_checkpoint(self):
        save_session(self.session, self.messages, workspace=self.project)
        app = OceanusApp()
        async with app.run_test() as pilot:
            await self.ready(app)
            app.restore_session(self.session)
            await pilot.pause()
            self.assertEqual(Path.cwd(), self.project)
            self.assertEqual(app.workspace, self.project)
            self.assertEqual(app.conversation_history, self.messages)
            self.assertIn(str(self.project), str(app.query_one("#workspace-path", Static).content))
            self.assertIn(str(self.session), str(app.query_one("#workspace-path", Static).tooltip))
            self.assertEqual(load_session_with_workspace(self.session), (self.messages, self.project))
            with patch("agent_core.tui.run_agent", return_value="Done") as agent:
                await pilot.click("#task-input")
                app.query_one(PromptEditor).load_text("Continue")
                await pilot.press("enter")
                for _ in range(200):
                    if agent.called and not app.busy:
                        break
                    await asyncio.sleep(0.01)
                agent.assert_called_once()

    async def test_conversations_from_other_folders_are_refused(self):
        app = OceanusApp()
        async with app.run_test() as pilot:
            await self.ready(app)
            # A conversation from another folder, one whose folder is gone, and one saved without a folder
            for workspace in (self.other_project, self.root / "missing", None):
                with self.subTest(workspace=workspace):
                    save_session(self.session, self.messages, workspace=workspace)
                    with patch.object(app, "notify") as notify:
                        app.restore_session(self.session)
                    await pilot.pause()
                    self.assertIn("different workspace", notify.call_args.args[0])
                    self.assertIs(app.screen, app.screen_stack[0])
                    self.assertEqual(app.conversation_history, [])
                    self.assertEqual(Path.cwd(), self.project)
                    self.assertEqual(app.workspace, self.project)

    async def test_busy_task_does_not_switch_conversation(self):
        save_session(self.session, self.messages, workspace=self.project)
        app = OceanusApp()
        async with app.run_test() as pilot:
            await self.ready(app)
            app.busy = True
            app.restore_session(self.session)
            self.assertEqual(app.conversation_history, [])
            app.busy = False


if __name__ == "__main__":
    unittest.main()
