""" CLI and TUI permission controls without live model or network calls """
import asyncio
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from agent_core.cli import main
from agent_core.permission_selector import PermissionSelector
from agent_core.permissions import PermissionMode, permission_instructions
from agent_core.prompt_editor import PromptEditor
from agent_core.memory.session import save_session
from agent_core.tui import OceanusApp


async def until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


class PermissionCLITests(unittest.TestCase):
    def test_modes_are_explicit_cli_settings_not_resumed_settings(self):
        with TemporaryDirectory() as directory, chdir(directory), patch.object(Path, "home", return_value=Path(directory)), patch("agent_core.cli.build_system_prompt", return_value="Base"), patch("agent_core.cli.prepare_skill_prompt", return_value=("Base", [])):
            for mode in (None, "ask", "auto", "full", "read-only"):
                argv = ["oceanus", "Hello", "--save", str(Path(directory) / "session.json")]
                if mode is not None:
                    argv.extend(["--permission-mode", mode])
                with patch("sys.argv", argv), patch("agent_core.cli.run_agent", return_value="Done") as run, redirect_stdout(StringIO()):
                    main()
                self.assertEqual(run.call_args.kwargs["permission_mode"], mode or "ask")
                self.assertIn("Current runtime permission mode", run.call_args.kwargs["system_prompt"])

    def test_resume_uses_current_flag_and_replaces_saved_permission_guidance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "workspace"
            root.mkdir()
            home = Path(directory) / "home"
            home.mkdir()
            session = Path(directory) / "saved.json"
            old_prompt = "Base" + permission_instructions(PermissionMode.FULL)
            save_session(session, [{"role": "system", "content": old_prompt}], workspace=root)
            argv = ["oceanus", "Continue", "--resume", str(session)]
            with chdir(root), patch.object(Path, "home", return_value=home), patch(
                "agent_core.cli.build_system_prompt", return_value="Current"
            ), patch("agent_core.cli.prepare_skill_prompt", return_value=("Current", [])), patch(
                "sys.argv", argv
            ), patch("agent_core.cli.run_agent", return_value="Done") as run, redirect_stdout(StringIO()):
                main()
            self.assertEqual(run.call_args.kwargs["permission_mode"], PermissionMode.ASK)
            current_prompt = run.call_args.kwargs["system_prompt"]
            self.assertIn("Ask for approval", current_prompt)
            self.assertNotIn("Full Access", current_prompt)

    def test_invalid_mode_is_rejected_before_running(self):
        with patch("sys.argv", ["oceanus", "Hello", "--permission-mode", "unknown"]), patch("agent_core.cli.run_agent") as run, redirect_stdout(StringIO()), patch("sys.stderr", StringIO()):
            with self.assertRaises(SystemExit):
                main()
        run.assert_not_called()


class PermissionTUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "workspace"
        self.root.mkdir()
        home = Path(temporary.name) / "home"
        home.mkdir()
        self.enterContext(chdir(self.root))
        self.enterContext(patch.object(Path, "home", return_value=home))
        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        self.enterContext(patch("agent_core.tui.build_system_prompt", return_value="Base"))
        self.enterContext(patch("agent_core.tui.prepare_skill_prompt", return_value=("Base", [])))

    async def test_submitted_mode_is_fixed_until_task_finishes(self):
        entered = Event()
        release = Event()
        self.addCleanup(release.set)
        calls = []
        def run(*args, **kwargs):
            calls.append(kwargs)
            entered.set()
            if not release.wait(8):
                raise TimeoutError("Test did not release worker")
            return "Done"
        with patch("agent_core.tui.run_agent", side_effect=run):
            app = OceanusApp()
            async with app.run_test(size=(100, 38)) as pilot:
                editor = app.query_one(PromptEditor)
                selector = app.query_one(PermissionSelector)
                await until(lambda: not editor.disabled)
                self.assertEqual(selector.mode, PermissionMode.ASK)
                selector.value = "auto"
                await pilot.pause()
                editor.text = "Hello"
                editor.focus()
                await pilot.press("enter")
                await until(entered.is_set)
                self.assertTrue(selector.disabled)
                selector.value = "full"
                await pilot.pause()
                self.assertEqual(selector.mode, PermissionMode.AUTO)
                self.assertEqual(selector.value, "auto")
                self.assertEqual(calls[0]["permission_mode"], PermissionMode.AUTO)
                self.assertIn("Approve for me", calls[0]["system_prompt"])
                release.set()
                await until(lambda: not app.busy)
                self.assertFalse(selector.disabled)
                self.assertEqual(selector.mode, PermissionMode.AUTO)

    async def test_opening_session_resets_permissions(self):
        app = OceanusApp()
        async with app.run_test(size=(100, 38)) as pilot:
            await until(lambda: not app.query_one(PromptEditor).disabled)
            selector = app.query_one(PermissionSelector)
            selector.value = "full"
            await pilot.pause()
            history = [{"role": "user", "content": "Old task"}]
            app.apply_session(self.root / "session.json", history, self.root)
            await pilot.pause()
            self.assertEqual(selector.mode, PermissionMode.ASK)
            self.assertFalse(selector.disabled)


if __name__ == "__main__":
    unittest.main()
