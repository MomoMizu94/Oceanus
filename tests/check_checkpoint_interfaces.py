""" Exercise autosave and recovery through CLI and TUI entry points """

import asyncio
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core import cli
from agent_core.chat_reply import ModelConnectionError
from agent_core.memory.recovery import (
    INTERRUPTED_TOOL_RESULT, RECOVERY_NOTICE, load_recovery_session,
    new_session_path, has_interrupted_tools, CheckpointError, save_recovery_checkpoint,
)
from agent_core.memory.session import load_session_state, save_session
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp
from tests.check_model_truncation import response, tool


class RecoveryLoadingTests(unittest.TestCase):
    def test_load_rejects_orphan_results_without_rewriting_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            save_session(path, [{"role": "tool", "tool_call_id": "orphan", "content": "Text"}])
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                load_recovery_session(path)
            self.assertEqual(path.read_bytes(), before)

    def test_load_repairs_both_views_without_rewriting_or_changing_workspace(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            original_cwd = Path.cwd()
            history = [
                {"role": "user", "content": "Earlier task"},
                {"role": "assistant", "tool_calls": [tool()]},
            ]
            active = [{"role": "assistant", "content": "Earlier summary"}, history[-1]]
            save_session(path, history, active_messages=active, workspace=original_cwd)
            before = path.read_bytes()
            full, restored, workspace = load_recovery_session(path)
            self.assertEqual(full[:-1], history)
            self.assertEqual(restored[:-1], active)
            self.assertEqual(full[-1]["content"], INTERRUPTED_TOOL_RESULT)
            self.assertEqual(restored[-1], full[-1])
            self.assertEqual(workspace, original_cwd)
            self.assertEqual(Path.cwd(), original_cwd)
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(has_interrupted_tools(full))
            self.assertFalse(has_interrupted_tools([{"role": "user", "content": INTERRUPTED_TOOL_RESULT}]))

    def test_new_paths_are_unique_and_do_not_create_files(self):
        with TemporaryDirectory() as directory, patch.object(Path, "home", return_value=Path(directory)):
            first = new_session_path()
            second = new_session_path()
            self.assertNotEqual(first, second)
            self.assertEqual(first.parent, Path(directory) / ".local/share/oceanus/sessions")
            self.assertFalse(first.parent.exists())


class CheckpointCLITests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.original = Path.cwd()
        self.addCleanup(os.chdir, self.original)
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch("agent_core.cli.build_system_prompt", return_value="Current instructions"))
        self.enterContext(patch("agent_core.loop.compact_before_request", return_value=None))
        self.model = self.enterContext(patch("agent_core.loop.call_model", return_value=response().choices[0].message))

    def run_cli(self, *options):
        output = StringIO()
        with patch("sys.argv", ["oceanus", "Continue", "--no-tools", *options]), redirect_stdout(output):
            cli.main()
        return output.getvalue()

    def test_fresh_task_autosaves_without_save_flag(self):
        output = self.run_cli()
        paths = list((self.root / ".local/share/oceanus/sessions").glob("session-*.json"))
        self.assertEqual(len(paths), 1)
        full, active, workspace = load_session_state(paths[0])
        self.assertEqual(full, active)
        self.assertEqual(full[-1]["content"], "Done.")
        self.assertEqual(workspace, self.original)
        self.assertIn(str(paths[0]), output)

    def run_cli_until_it_exits(self, *options):
        """ Run the CLI when it's expected to stop early, and return the exit code and error text """
        errors = StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as stopped:
            self.run_cli(*options)
        return stopped.exception.code, errors.getvalue()

    def test_unreachable_model_prints_a_short_error_and_how_to_resume(self):
        self.model.side_effect = ModelConnectionError("Could not reach Ollama at http://localhost:11434")
        session = self.root / "stopped.json"
        code, errors = self.run_cli_until_it_exits("--save", str(session))
        self.assertEqual(code, 1)
        self.assertIn("Error: Could not reach Ollama at http://localhost:11434", errors)
        self.assertIn(f"Saved progress: {session}", errors)
        self.assertNotIn("Traceback", errors)
        # The task was saved before the model was called, so it can be resumed
        full, _, _ = load_session_state(session)
        self.assertEqual(full[-1]["content"], "Continue")

    def test_ctrl_c_stops_with_exit_code_130(self):
        self.model.side_effect = KeyboardInterrupt
        session = self.root / "stopped.json"
        code, errors = self.run_cli_until_it_exits("--save", str(session))
        self.assertEqual(code, 130)
        self.assertIn("Stopped.", errors)
        self.assertIn(f"Saved progress: {session}", errors)

    def test_no_resume_hint_when_nothing_was_saved(self):
        session = self.root / "never-written.json"
        with patch("agent_core.cli.run_agent", side_effect=KeyboardInterrupt):
            code, errors = self.run_cli_until_it_exits("--save", str(session))
        self.assertEqual(code, 130)
        self.assertNotIn("Saved progress", errors)

    def test_resume_updates_original_and_explicit_save_forks_it(self):
        source = self.root / "old.json"
        old = [{"role": "user", "content": "Old task"}]
        save_session(source, old, workspace=self.original)
        self.run_cli("--resume", str(source))
        self.assertEqual(load_session_state(source)[0][-1]["content"], "Done.")
        before = source.read_bytes()
        target = self.root / "nested" / "new.json"
        self.run_cli("--resume", str(source), "--save", str(target))
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(load_session_state(target)[0][-1]["content"], "Done.")

    def test_relative_save_path_is_resolved_before_workspace_switch(self):
        project = self.root / "project"
        project.mkdir()
        os.chdir(self.root)
        self.run_cli("--workspace", str(project), "--save", "sessions/new.json")
        path = self.root / "sessions/new.json"
        self.assertEqual(load_session_state(path)[2], project)
        self.assertFalse((project / "sessions").exists())

    def test_resume_reports_unknown_outcomes_without_replaying_old_tools(self):
        path = self.root / "partial.json"
        save_session(path, [{"role": "assistant", "tool_calls": [tool()]}], workspace=self.original)
        with patch("agent_core.loop.get_tool_function") as dispatch:
            output = self.run_cli("--resume", str(path))
        dispatch.assert_not_called()
        self.assertIn(RECOVERY_NOTICE, output)
        self.assertTrue(has_interrupted_tools(load_session_state(path)[0]))

    def test_save_failure_stops_before_model_and_keeps_previous_file(self):
        path = self.root / "session.json"
        save_session(path, [{"role": "user", "content": "Earlier"}], workspace=self.original)
        before = path.read_bytes()
        with patch("agent_core.memory.session.Path.replace", side_effect=OSError("Disk unavailable")) as replace:
            output = self.run_cli("--resume", str(path), "--save", str(path))
        self.assertIn("Disk unavailable", output)
        self.assertNotIn("Session saved", output)
        self.assertEqual(path.read_bytes(), before)
        replace.assert_called_once()
        self.model.assert_not_called()


async def wait_until(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


class CheckpointTUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.original = Path.cwd()
        self.addCleanup(os.chdir, self.original)
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        self.enterContext(patch("agent_core.tui.build_system_prompt", return_value="Current instructions"))
        self.enterContext(patch("agent_core.loop.compact_before_request", return_value=None))
        self.model = self.enterContext(patch("agent_core.loop.call_model", return_value=response().choices[0].message))

    async def submit(self, app, pilot):
        editor = app.query_one(PromptEditor)
        editor.load_text("Continue")
        editor.focus()
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        self.assertFalse(app.busy)

    async def test_autosave_and_reopen_without_manual_save_or_automatic_dispatch(self):
        app = OceanusApp()
        async with app.run_test() as pilot:
            await wait_until(lambda: not app.query_one(PromptEditor).disabled)
            await self.submit(app, pilot)
            full, active, _ = load_session_state(app.session_path)
            self.assertEqual(full, app.conversation_history)
            self.assertEqual(active, app.active_messages)
        self.model.reset_mock()
        restored = OceanusApp()
        async with restored.run_test() as pilot:
            await wait_until(lambda: not restored.query_one(PromptEditor).disabled)
            restored.restore_session(app.session_path)
            await pilot.pause()
            self.model.assert_not_called()
            self.assertEqual(restored.conversation_history, full)
            await self.submit(restored, pilot)
            self.assertEqual(load_session_state(app.session_path)[0], restored.conversation_history)

    async def test_checkpoint_exists_while_worker_waits_and_manual_save_cannot_overwrite_it(self):
        started = Event()
        release = Event()

        def model(*args, **kwargs):
            started.set()
            if not release.wait(10):
                raise TimeoutError("Test did not release the model")
            return response().choices[0].message

        self.model.side_effect = model
        app = OceanusApp()
        async with app.run_test() as pilot:
            await wait_until(lambda: not app.query_one(PromptEditor).disabled)
            editor = app.query_one(PromptEditor)
            editor.load_text("Remember the submitted task")
            editor.focus()
            try:
                await pilot.press("enter")
                await wait_until(started.is_set)
                self.assertTrue(app.busy)
                saved = load_session_state(app.session_path)[0]
                self.assertEqual(saved[-1]["content"], "Remember the submitted task")
                before = app.session_path.read_bytes()
                await pilot.press("ctrl+s")
                self.assertEqual(app.session_path.read_bytes(), before)
            finally:
                release.set()
            await app.workers.wait_for_complete()

    async def test_unexpected_tool_failure_keeps_unknown_outcome_and_reopening_runs_nothing(self):
        app = OceanusApp()
        self.model.return_value = response("tool_calls", None, [tool()]).choices[0].message
        handler = Mock(side_effect=RuntimeError("Tool disconnected after acting"))
        with patch("agent_core.loop.get_tool_function", return_value=handler):
            async with app.run_test() as pilot:
                await wait_until(lambda: not app.query_one(PromptEditor).disabled)
                await self.submit(app, pilot)
                self.assertTrue(has_interrupted_tools(app.conversation_history))
                self.assertTrue(has_interrupted_tools(load_session_state(app.session_path)[0]))
        handler.assert_called_once()
        self.model.reset_mock()
        restored = OceanusApp()
        with patch("agent_core.loop.get_tool_function") as dispatch, patch.object(restored, "write_message", wraps=restored.write_message) as display:
            async with restored.run_test() as pilot:
                await wait_until(lambda: not restored.query_one(PromptEditor).disabled)
                restored.restore_session(app.session_path)
                await pilot.pause()
                self.model.assert_not_called()
                dispatch.assert_not_called()
                self.assertIn(RECOVERY_NOTICE, [call.args[0] for call in display.call_args_list])

    async def test_checkpoint_failure_is_visible_and_releases_input(self):
        app = OceanusApp()
        with patch("agent_core.memory.session.Path.replace", side_effect=OSError("Disk unavailable")), patch.object(app, "write_message", wraps=app.write_message) as display:
            async with app.run_test() as pilot:
                await wait_until(lambda: not app.query_one(PromptEditor).disabled)
                await self.submit(app, pilot)
                self.model.assert_not_called()
                self.assertFalse(app.query_one(PromptEditor).disabled)
                self.assertTrue(any("Disk unavailable" in call.args[0] for call in display.call_args_list))

    async def test_exit_retries_a_failed_save_and_stays_open_until_it_succeeds(self):
        app = OceanusApp()
        async with app.run_test() as pilot:
            await wait_until(lambda: not app.query_one(PromptEditor).disabled)
            with patch("agent_core.loop.save_recovery_checkpoint", side_effect=CheckpointError("Disk full")):
                await self.submit(app, pilot)
            self.assertIn("save", app.command_descriptions())
            with patch("agent_core.tui.save_session", side_effect=OSError("Still full")):
                await pilot.press("slash", "e", "x", "i", "t", "enter")
                self.assertTrue(app.is_running)
                self.assertTrue(app.checkpoint_failed.is_set())
            await pilot.press("slash", "e", "x", "i", "t", "enter")
            self.assertFalse(app.is_running)
        full, active, _ = load_recovery_session(app.session_path)
        self.assertEqual(full, app.conversation_history)
        self.assertEqual(active, app.active_messages)
        self.model.assert_not_called()

    async def test_save_retry_preserves_tool_result_and_other_terminal_history(self):
        app = OceanusApp()
        original_path = app.session_path
        self.model.return_value = response("tool_calls", None, [tool()]).choices[0].message

        def save_until_tool_returns(path, history, **kwargs):
            if history[-1]["role"] == "tool":
                raise CheckpointError("Disk full after execution")
            save_recovery_checkpoint(path, history, **kwargs)

        with patch("agent_core.loop.get_tool_function", return_value=Mock(return_value="File written")) as dispatch:
            async with app.run_test() as pilot:
                await wait_until(lambda: not app.query_one(PromptEditor).disabled)
                with patch("agent_core.loop.save_recovery_checkpoint", side_effect=save_until_tool_returns):
                    await self.submit(app, pilot)
                self.assertIn("File written", app.conversation_history[-1]["content"])
                other_history = [{"role": "user", "content": "Another terminal's message"}]
                save_session(original_path, other_history, workspace=app.workspace)
                await pilot.press("slash", "s", "a", "v", "e", "enter")
                self.assertTrue(app.is_running)
                self.assertNotIn("save", app.command_descriptions())
                self.assertNotEqual(app.session_path, original_path)
                self.assertEqual(load_session_state(original_path)[0], other_history)
                full, active, _ = load_recovery_session(app.session_path)
                self.assertEqual(full, app.conversation_history)
                self.assertEqual(active, app.active_messages)
                self.model.assert_called_once()
                dispatch.return_value.assert_called_once()


if __name__ == "__main__":
    unittest.main()
