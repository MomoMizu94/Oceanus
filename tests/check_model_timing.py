"""Check the test-only recorder using mocked model requests"""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core import model_client, tui
from tests.check_model_truncation import with_ollama_status
from tests.eval_tui_metrics import MetricsRecorder, capture_metrics


MODEL = "ollama_chat/example"


def make_response(reason="stop"):
    message = SimpleNamespace(content="Private answer", tool_calls=None)
    return SimpleNamespace(
        model="example",
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5, total_tokens=25),
        choices=[SimpleNamespace(message=message, finish_reason=reason)],
    )


class ModelTimingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "metrics.json"
        self.recorder = MetricsRecorder(self.output, MODEL)
        self.response = make_response()
        provider = patch("agent_core.model_client.completion", side_effect=self.complete)
        self.provider = provider.start()
        self.addCleanup(provider.stop)
        clock = patch("tests.eval_tui_metrics.perf_counter", side_effect=[10.0, 11.25])
        self.clock = clock.start()
        self.addCleanup(clock.stop)

    def complete(self, **kwargs):
        return with_ollama_status(self.response)

    def test_response_and_options_are_preserved_and_report_has_usage(self):
        with capture_metrics(self.recorder):
            result = model_client.call_completion([], model=MODEL)
        self.assertIs(result, self.response)
        self.assertEqual(self.provider.call_count, 1)
        self.assertEqual(self.provider.call_args.kwargs["model"], MODEL)
        record = json.loads(self.output.read_text())["requests"][0]
        self.assertEqual(record["request_seconds"], 1.25)
        self.assertEqual(record["input_tokens"], 20)
        self.assertEqual(record["output_tokens"], 5)
        self.assertEqual(record["total_tokens"], 25)
        self.assertTrue(record["response_received"])
        self.assertIsNone(record["request_error_type"])
        self.assertNotIn("Private answer", self.output.read_text())

    def test_provider_failure_preserves_exception_and_unknown_usage(self):
        error = OSError("private provider details")
        self.provider.side_effect = error
        with capture_metrics(self.recorder):
            with self.assertRaises(OSError) as caught:
                model_client.call_completion([], model=MODEL)
        self.assertIs(caught.exception, error)
        record = self.recorder.report["requests"][0]
        self.assertEqual(record["request_error_type"], "OSError")
        self.assertFalse(record["response_received"])
        self.assertIsNone(record["input_tokens"])
        self.assertNotIn("private provider details", self.output.read_text())

    def test_preflight_failures_do_not_start_timer(self):
        for setting, value in (("OCEANUS_MAX_COMPLETION_TOKENS", "bad"),
                               ("OCEANUS_MAX_REQUEST_CHARS", "1")):
            with self.subTest(setting=setting):
                with patch.dict(os.environ, {setting: value}):
                    with capture_metrics(self.recorder):
                        with self.assertRaises((ValueError, model_client.RequestBudgetExceededError)):
                            model_client.call_completion([], model=MODEL)
        self.provider.assert_not_called()
        self.clock.assert_not_called()
        self.assertEqual(self.recorder.report["requests"], [])

    def test_timer_excludes_preparation_and_report_write(self):
        original_prepare = model_client.prepare_model_messages
        original_save = self.recorder.save

        def prepare(*args, **kwargs):
            self.clock.assert_not_called()
            return original_prepare(*args, **kwargs)

        def save():
            self.assertEqual(self.clock.call_count, 2)
            original_save()

        with patch.object(model_client, "prepare_model_messages", side_effect=prepare):
            with patch.object(self.recorder, "save", side_effect=save):
                with capture_metrics(self.recorder):
                    model_client.call_completion([], model=MODEL)

    def test_native_truncation_still_blocks_message(self):
        def complete(**kwargs):
            return with_ollama_status(self.response, "length")

        self.provider.side_effect = complete
        with capture_metrics(self.recorder):
            with self.assertRaises(model_client.ModelOutputTruncatedError):
                model_client.call_model([], model=MODEL)
        self.assertEqual(self.recorder.report["requests"][0]["output_tokens"], 5)

    def test_missing_native_status_still_blocks_message(self):
        self.provider.side_effect = None
        self.provider.return_value = self.response
        with capture_metrics(self.recorder):
            with self.assertRaises(model_client.ModelResponseError):
                model_client.call_model([], model=MODEL)
        self.assertTrue(self.recorder.report["requests"][0]["response_received"])

    def test_wrong_model_is_blocked_before_provider(self):
        for model in ("openai/example", "ollama_chat/other"):
            with self.subTest(model=model):
                with capture_metrics(self.recorder):
                    with self.assertRaises(ValueError):
                        model_client.call_completion([], model=model)
        self.provider.assert_not_called()
        self.clock.assert_not_called()

    def test_functions_restore_after_exception(self):
        original_agent = tui.run_agent
        with self.assertRaises(RuntimeError):
            with capture_metrics(self.recorder):
                self.assertIsNot(model_client.completion, self.provider)
                raise RuntimeError("stop")
        self.assertIs(model_client.completion, self.provider)
        self.assertIs(tui.run_agent, original_agent)

    def test_report_write_failure_cannot_replace_provider_exception(self):
        error = TimeoutError("provider timed out")
        self.provider.side_effect = error
        with patch("tests.eval_tui_metrics.NamedTemporaryFile", side_effect=OSError("private path")):
            with self.assertLogs("tests.eval_tui_metrics", level="WARNING") as logs:
                with capture_metrics(self.recorder):
                    with self.assertRaises(TimeoutError) as caught:
                        model_client.call_completion([], model=MODEL)
        self.assertIs(caught.exception, error)
        self.assertTrue(self.recorder.write_failed)
        self.assertNotIn("private path", str(logs.output))
        self.assertEqual(len(self.recorder.report["requests"]), 1)

    def test_existing_report_is_not_overwritten(self):
        before = self.output.read_bytes()
        with self.assertRaises(FileExistsError):
            MetricsRecorder(self.output, MODEL)
        self.assertEqual(self.output.read_bytes(), before)

    def test_tasks_are_grouped_without_copying_prompts(self):
        self.clock.side_effect = [10, 11, 12, 20, 30, 31, 32, 40]

        def run(task, **kwargs):
            return model_client.call_model([], model=kwargs["model"]).content

        with patch.object(tui, "run_agent", side_effect=run):
            with capture_metrics(self.recorder):
                for task in ("private first prompt", "private second prompt"):
                    self.assertEqual(tui.run_agent(task, model=MODEL), "Private answer")
        report = json.loads(self.output.read_text())
        self.assertEqual([item["task_number"] for item in report["requests"]], [1, 2])
        self.assertEqual(report["tasks"][0]["task_seconds_including_approvals"], 10)
        self.assertEqual(report["requests"][0]["request_seconds"], 1)
        self.assertEqual(report["tasks"][1]["request_start"], 1)
        self.assertEqual(report["tasks"][1]["request_end"], 2)
        self.assertNotIn("private first prompt", self.output.read_text())


if __name__ == "__main__":
    unittest.main()
