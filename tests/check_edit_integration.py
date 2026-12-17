"""Registered edit requests through the real loop/CLI/TUI; models are mocked."""
import asyncio
from contextlib import chdir, redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core.cli import main
from agent_core.loop import run_agent
from agent_core.memory.session import load_session, save_session
from agent_core.tools.edits import edit_file
from agent_core.tools.registry import TOOL_REGISTRY, get_tool_schemas
from tests.check_tool_allowlist import request, final_reply


def edit_request(path, **extra):
    return request("edit_file", arguments=json.dumps({
        "path": str(path), "old_text": "a - b", "new_text": "a + b", **extra,
    }))


class EditIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.target = self.root / "demo.py"
        self.raw = b"# preserve this\nreturn a - b\n"
        self.target.write_bytes(self.raw)

    def run_edit(self, path=None, extra=None, history=None, replies=None, **options):
        history = [] if history is None else history
        status = Mock()
        output = Mock()
        with chdir(self.root), patch("agent_core.loop.call_model", side_effect=replies or [
            edit_request(path or self.target, **(extra or {})), final_reply(),
        ]) as model:
            answer = run_agent("Fix subtraction.", conversation_history=history,
                               on_tool_status=status, on_tool_result=output, permission_mode="read-only", **options)
        results = [json.loads(message["content"]) for message in history if message["role"] == "tool"]
        return answer, results, history, status, output, model.call_count

    def test_schema_exposes_only_model_arguments(self):
        schema = get_tool_schemas({"edit_file"})[0]["function"]
        self.assertEqual(schema["name"], "edit_file")
        self.assertTrue(schema["strict"])
        self.assertEqual(set(schema["parameters"]["properties"]), {"path", "old_text", "new_text"})
        self.assertEqual(set(schema["parameters"]["required"]), {"path", "old_text", "new_text"})
        self.assertFalse(schema["parameters"]["additionalProperties"])
        self.assertIs(TOOL_REGISTRY["edit_file"]["handler"], edit_file)

    def test_approved_edit_has_structured_success_and_matching_history(self):
        approval = Mock(return_value=True)
        _, results, history, status, output, calls = self.run_edit(on_edit_approval=approval)
        self.assertEqual(results[-1], {"tool": "edit_file", "status": "success",
                                     "content": f"Edited {self.target}."})
        self.assertEqual(history[-2]["tool_call_id"], history[-3]["tool_calls"][0]["id"])
        approval.assert_called_once()
        self.assertEqual(approval.call_args.args[0], str(self.target))
        self.assertIn("-return a - b\n+return a + b\n", approval.call_args.args[1])
        status.assert_called_once_with("edit_file", "success")
        output.assert_called_once_with("edit_file", f"Edited {self.target}.")
        self.assertEqual(self.target.read_bytes(), self.raw.replace(b"a - b", b"a + b"))
        self.assertEqual(calls, 2)

    def test_missing_denied_or_truthy_approval_never_writes(self):
        for approval in (None, Mock(return_value=False), Mock(return_value=1)):
            with self.subTest(approval=approval):
                result = self.run_edit(on_edit_approval=approval)[1][-1]
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["error_type"], "PermissionError")
                self.assertEqual(self.target.read_bytes(), self.raw)

    def test_disallowed_edit_does_not_read_or_prompt(self):
        approval = Mock(return_value=True)
        with patch("agent_core.tools.edits.prepare_edit") as prepare:
            result = self.run_edit(allowed_tools={"read_file"}, on_edit_approval=approval)[1][-1]
            prepare.assert_not_called()
        approval.assert_not_called()
        self.assertEqual(result["error_type"], "PermissionError")

    def test_model_cannot_supply_runtime_or_internal_arguments(self):
        for key, value in (("workspace_root", str(self.base)), ("on_edit_approval", True),
                           ("on_file_approval", True), ("should_cancel", False),
                           ("proposal", {}), ("original_sha256", "forged")):
            with self.subTest(key=key), patch("agent_core.tools.edits.prepare_edit") as prepare:
                approval = Mock(return_value=True)
                result = self.run_edit(extra={key: value}, on_edit_approval=approval)[1][-1]
                self.assertEqual(result["error_type"], "TypeError")
                prepare.assert_not_called()
                approval.assert_not_called()
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_external_read_and_write_each_prompt_once_per_call(self):
        external = self.base / "outside.py"
        external.write_bytes(self.raw)
        for decision in (False, True):
            with self.subTest(write_approved=decision):
                file_approval = Mock(side_effect=lambda operation, path: operation == "read" or decision)
                result = self.run_edit(path=external, on_file_approval=file_approval,
                                       on_edit_approval=Mock(return_value=True))[1][-1]
                self.assertEqual(file_approval.call_args_list[0].args, ("read", str(external)))
                self.assertEqual(file_approval.call_args_list[1].args, ("write", str(external)))
                self.assertEqual(file_approval.call_count, 2)
                self.assertEqual(result["status"], "success" if decision else "error")
        self.assertEqual(external.read_bytes(), self.raw.replace(b"a - b", b"a + b"))

    def test_denied_external_read_never_prompts_for_diff(self):
        external = self.base / "outside.py"
        external.write_bytes(self.raw)
        review = Mock(return_value=True)
        result = self.run_edit(path=external, on_file_approval=Mock(return_value=False),
                               on_edit_approval=review)[1][-1]
        self.assertEqual(result["error_type"], "PermissionError")
        review.assert_not_called()
        self.assertEqual(external.read_bytes(), self.raw)

    def test_missing_or_invalid_match_reports_actual_failure(self):
        for extra, error in (({"path": str(self.root / "missing.py")}, "FileNotFoundError"),
                             ({"old_text": "missing"}, "ValueError"),
                             ({"old_text": ""}, "ValueError"),
                             ({"new_text": "a - b"}, "ValueError")):
            with self.subTest(extra=extra):
                approval = Mock(return_value=True)
                result = self.run_edit(path=extra.get("path"),
                                       extra={key: value for key, value in extra.items() if key != "path"},
                                       on_edit_approval=approval)[1][-1]
                self.assertEqual(result["error_type"], error)
                approval.assert_not_called()
                self.assertEqual(self.target.read_bytes(), self.raw)

    def test_cancel_after_approval_preserves_request_result_pair(self):
        stop = Event()

        def approve(path, diff):
            stop.set()
            return True

        answer, results, history, _, _, calls = self.run_edit(on_edit_approval=approve, should_cancel=stop.is_set)
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(results[-1]["error_type"], "PermissionError")
        self.assertEqual(history[-1]["tool_call_id"], history[-2]["tool_calls"][0]["id"])
        self.assertEqual(calls, 1)
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_cancel_during_save_is_forwarded_to_writer(self):
        stop = Event()
        real_fsync = os.fsync

        def save_then_cancel(fd):
            real_fsync(fd)
            stop.set()

        with patch("agent_core.tools.edits.os.fsync", side_effect=save_then_cancel):
            answer, results, *_ = self.run_edit(on_edit_approval=Mock(return_value=True), should_cancel=stop.is_set)
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(results[-1]["status"], "error")
        self.assertEqual(self.target.read_bytes(), self.raw)
        self.assertEqual(list(self.root.glob(".oceanus-edit-*")), [])

    def test_completed_edit_stays_successful_and_next_call_is_skipped_on_cancel(self):
        stop = Event()
        real_replace = os.replace

        def commit_then_cancel(source, target):
            real_replace(source, target)
            stop.set()

        reply = request("edit_file", "edit_file", arguments=json.dumps({
            "path": str(self.target), "old_text": "a - b", "new_text": "a + b",
        }))
        approval = Mock(return_value=True)
        with patch("agent_core.tools.edits.os.replace", side_effect=commit_then_cancel):
            answer, results, history, _, _, calls = self.run_edit(replies=[reply],
                on_edit_approval=approval, should_cancel=stop.is_set)
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual([r["status"] for r in results], ["success", "skipped"])
        self.assertEqual([m["tool_call_id"] for m in history if m["role"] == "tool"], ["call_0", "call_1"])
        self.assertEqual(calls, 1)
        approval.assert_called_once()
        self.assertEqual(self.target.read_bytes(), self.raw.replace(b"a - b", b"a + b"))

    def test_resumed_history_does_not_reuse_approval_or_denial(self):
        session = self.base / "session.json"
        _, _, history, *_ = self.run_edit(on_edit_approval=Mock(return_value=False))
        save_session(session, history)
        approval = Mock(return_value=True)
        _, results, history, *_ = self.run_edit(history=load_session(session), on_edit_approval=approval)
        approval.assert_called_once()
        self.assertEqual(results[-1]["status"], "success")
        save_session(session, history)
        self.target.write_bytes(self.raw)
        approval = Mock(return_value=False)
        result = self.run_edit(history=load_session(session), on_edit_approval=approval)[1][-1]
        approval.assert_called_once()
        self.assertEqual(result["status"], "error")
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_cli_selection_approval_and_saved_history(self):
        session = self.base / "cli-session.json"
        for index, answer in enumerate(("n", "y")):
            output = io.StringIO()
            argv = ["oceanus", "Fix the file.", "--permission-mode", "read-only", "--tools", "edit_file", "--save", str(session)]
            if index:
                argv += ["--resume", str(session)]
            with chdir(self.root), patch("sys.argv", argv), patch(
                "agent_core.loop.call_model", side_effect=[edit_request(self.target), final_reply()]
            ), patch("builtins.input", return_value=answer) as prompt, redirect_stdout(output):
                main()
            prompt.assert_called_once()
            self.assertIn("-return a - b", output.getvalue())
            result = json.loads([m for m in load_session(session) if m["role"] == "tool"][-1]["content"])
            self.assertEqual(result["status"], "success" if answer == "y" else "error")
        self.assertEqual(self.target.read_bytes(), self.raw.replace(b"a - b", b"a + b"))

    def test_direct_wrapper_pre_cancelled_or_without_review_does_not_prepare(self):
        for options in ({}, {"should_cancel": lambda: True, "on_edit_approval": Mock(return_value=True)}):
            with self.subTest(options=options), patch("agent_core.tools.edits.prepare_edit") as prepare:
                with self.assertRaises(PermissionError):
                    edit_file(str(self.target), "a - b", "a + b", workspace_root=self.root, **options)
                prepare.assert_not_called()


class EditDispatchTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_real_dispatch_approval_denial_and_recovery(self):
        from agent_core.tui import OceanusApp
        from agent_core.edit_approval_screen import EditApprovalScreen
        from agent_core.prompt_editor import PromptEditor

        async def until(predicate):
            async with asyncio.timeout(10):
                while not predicate():
                    await asyncio.sleep(0.01)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "demo.py"
            original = b"return a - b\n"
            with chdir(root), patch("agent_core.tui.list_ollama_models", return_value=[]), patch(
                "agent_core.loop.call_model"
            ) as model:
                app = OceanusApp()
                async with app.run_test(size=(100, 35)) as pilot:
                    await until(lambda: not app.query_one("#task-input", PromptEditor).disabled)
                    app.query_one("#permission-select").value = "read-only"
                    for key in ("y", "escape", "n", "y"):
                        with self.subTest(key=key):
                            target.write_bytes(original)
                            model.reset_mock()
                            model.side_effect = [edit_request(target), final_reply()]
                            start = len(app.conversation_history)
                            app.query_one("#task-input", PromptEditor).text = "Fix the file."
                            await pilot.press("enter")
                            await until(lambda: isinstance(app.screen, EditApprovalScreen) or not app.busy)
                            self.assertIsInstance(app.screen, EditApprovalScreen)
                            self.assertEqual(target.read_bytes(), original)
                            await pilot.press(key)
                            await until(lambda: not app.busy)
                            result = json.loads(next(m["content"] for m in app.conversation_history[start:]
                                                     if m["role"] == "tool"))
                            self.assertEqual(result["status"], "success" if key == "y" else "error")
                            self.assertEqual(target.read_bytes(), b"return a + b\n" if key == "y" else original)
                            self.assertEqual(model.call_count, 2)
                            self.assertEqual(len(app.screen_stack), 1)


if __name__ == "__main__":
    unittest.main()
