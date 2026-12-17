"""Exercise the evaluation launcher without model or network requests"""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from textual.widgets import Select

from agent_core import model_client, tui
from agent_core.openai_chat import parse_reply
from agent_core.memory.session import load_session
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp
from tests.check_model_truncation import with_ollama_status
from tests.eval_tui_metrics import MetricsRecorder, capture_metrics, main


MODEL = "ollama_chat/example"


class MetricsLauncherTests(unittest.TestCase):
    def test_cli_turn_limit_reaches_agent_and_is_recorded(self):
        for extra, expected in (([], 10), (["--max-turns", "20"], 20)):
            with self.subTest(limit=expected), TemporaryDirectory() as temporary:
                root = Path(temporary)
                workspace = root / "workspace"
                workspace.mkdir()
                output = root / "metrics.json"
                arguments = ["eval", "--workspace", str(workspace),
                             "--output", str(output), "--model", MODEL, *extra]
                history = []

                def submit_task():
                    return tui.run_agent("Test task", model=MODEL,
                                         conversation_history=history)

                original_agent = tui.run_agent
                with patch.object(tui, "run_agent", return_value="Done") as agent:
                    with patch.object(tui, "OceanusApp") as app_class:
                        app = app_class.return_value
                        app.session_path = root / "session.json"
                        app.run.side_effect = submit_task
                        with patch("sys.argv", arguments), patch("builtins.print"):
                            main()
                    self.assertIs(tui.run_agent, agent)
                    agent.assert_called_once_with(
                        "Test task", model=MODEL, conversation_history=history,
                        max_turns=expected,
                    )
                self.assertIs(tui.run_agent, original_agent)
                report = json.loads(output.read_text())
                self.assertEqual(report["max_turns"], expected)
                self.assertEqual(report["tasks"][0]["max_turns"], expected)

    def test_invalid_turn_limit_is_rejected_before_starting_ui(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "metrics.json"
            for value in ("0", "-1", "1.5", "bad"):
                with self.subTest(value=value):
                    arguments = ["eval", "--workspace", str(root),
                                 "--output", str(output), "--max-turns", value]
                    with patch("sys.argv", arguments), patch("sys.stderr"):
                        with patch.object(tui, "OceanusApp") as app_class:
                            with self.assertRaises(SystemExit) as caught:
                                main()
                            app_class.assert_not_called()
                    self.assertEqual(caught.exception.code, 2)
                    self.assertFalse(output.exists())

    def test_main_restores_directory_and_functions_after_ui_failure(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "workspace"
            workspace.mkdir()
            output = root / "metrics.json"
            original_directory = Path.cwd()
            original_completion = model_client.completion
            arguments = ["eval", "--workspace", str(workspace), "--output", str(output)]
            with patch("sys.argv", arguments):
                with patch("agent_core.tui.OceanusApp") as app_class:
                    app = app_class.return_value
                    app.session_path = root / "session.json"
                    app.run.side_effect = RuntimeError("UI failed")
                    with self.assertRaises(RuntimeError):
                        main()
            self.assertEqual(Path.cwd(), original_directory)
            self.assertIs(model_client.completion, original_completion)
            report = json.loads(output.read_text())
            self.assertFalse(report["session_saved"])
            self.assertEqual(report["requests"], [])

    def test_report_inside_workspace_and_cloud_model_are_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "workspace"
            workspace.mkdir()
            cases = [
                ["--output", str(workspace / "metrics.json")],
                ["--output", str(root / "metrics.json"), "--model", "openai/example"],
            ]
            for extra in cases:
                with self.subTest(extra=extra):
                    arguments = ["eval", "--workspace", str(workspace), *extra]
                    with patch("sys.argv", arguments), patch("sys.stderr"):
                        with self.assertRaises(SystemExit) as caught:
                            main()
                    self.assertEqual(caught.exception.code, 2)
            self.assertFalse((root / "metrics.json").exists())
            self.assertFalse((workspace / "metrics.json").exists())


class MetricsTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_real_worker_records_two_tasks_separately_from_session(self):
        def complete(**kwargs):
            # parse_reply turns an OpenAI-style dictionary into the reply object the clients return
            return with_ollama_status(parse_reply({
                "model": "example",
                "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Done"},
                }],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            }))

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            recorder = MetricsRecorder(root / "metrics.json", MODEL)
            with patch("agent_core.tui.list_ollama_models", return_value=["example"]):
                with patch("agent_core.tui.build_system_prompt", return_value="Test instructions"):
                    with patch.object(model_client, "completion", side_effect=complete):
                        with capture_metrics(recorder):
                            app = OceanusApp()
                            app.session_path = root / "session.json"
                            async with app.run_test(size=(90, 30)) as pilot:
                                entry = app.query_one("#task-input", PromptEditor)
                                async with asyncio.timeout(5):
                                    while entry.disabled:
                                        await asyncio.sleep(0.01)
                                app.query_one("#model-select", Select).value = MODEL
                                await pilot.pause()
                                for task in ("First task", "Second task"):
                                    entry.text = task
                                    entry.focus()
                                    await pilot.press("enter")
                                    await app.workers.wait_for_complete()
                                    await pilot.pause()

            report = json.loads((root / "metrics.json").read_text())
            session = load_session(root / "session.json")
            self.assertEqual(len(report["tasks"]), 2)
            self.assertEqual([r["task_number"] for r in report["requests"]], [1, 2])
            self.assertEqual([r["input_tokens"] for r in report["requests"]], [20, 20])
            self.assertTrue(all(r["request_seconds"] >= 0 for r in report["requests"]))
            self.assertEqual([m["content"] for m in session if m["role"] == "user"],
                             ["First task", "Second task"])
            self.assertNotIn("request_seconds", json.dumps(session))
            self.assertNotIn("First task", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
