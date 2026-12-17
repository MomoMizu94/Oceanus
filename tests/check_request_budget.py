"""Input-size budget checks. Providers are mocked; session files are temporary."""
from contextlib import chdir, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from agent_core import model_client
from agent_core.cli import main
from agent_core.loop import run_agent
from agent_core.memory.session import load_session, save_session
from agent_core.server.api import app
from agent_core.tools.registry import get_tool_schemas
from tests.check_model_truncation import response, tool


SETTING = "OCEANUS_MAX_REQUEST_CHARS"


def input_size(messages, tools=None):
    return len(json.dumps({"messages": messages, "tools": tools or None},
                          ensure_ascii=False, separators=(",", ":")))


class RequestBudgetTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(SETTING, None)
        os.environ.pop("OCEANUS_MAX_COMPLETION_TOKENS", None)
        provider = patch("agent_core.model_client.completion", return_value=response())
        self.provider = provider.start()
        self.addCleanup(provider.stop)

    def test_generous_default_is_512000_characters(self):
        self.assertEqual(model_client.get_max_request_chars(), 512_000)
        messages = [{"role": "user", "content": "x" * 400_000}]
        model_client.call_completion(messages, use_tools=False)
        self.provider.assert_called_once()
        with self.assertRaises(model_client.RequestBudgetExceededError):
            model_client.call_completion([{"role": "user", "content": "x" * 512_000}], use_tools=False)
        self.provider.assert_called_once()

    def test_invalid_limits_prevent_provider_call(self):
        for value in ("", " ", "0", "-1", "1.5", "many", "True"):
            with self.subTest(value=value):
                os.environ[SETTING] = value
                with self.assertRaisesRegex(ValueError, SETTING):
                    model_client.call_completion([], use_tools=False)
        self.provider.assert_not_called()

    def test_setting_is_read_for_every_request(self):
        messages = [{"role": "user", "content": "Hello"}]
        size = input_size(messages)
        for limit in (size, size - 1, size + 1):
            os.environ[SETTING] = f" {limit} "
            if limit < size:
                with self.assertRaises(model_client.RequestBudgetExceededError):
                    model_client.call_completion(messages, use_tools=False)
            else:
                model_client.call_completion(messages, use_tools=False)
        self.assertEqual(self.provider.call_count, 2)

    def test_boundary_counts_json_escaping_and_unicode_characters(self):
        messages = [{"role": "user", "content": 'α🙂\n"quote"\\path'}]
        size = input_size(messages)
        os.environ[SETTING] = str(size)
        model_client.call_completion(messages, use_tools=False)
        os.environ[SETTING] = str(size - 1)
        with self.assertRaises(model_client.RequestBudgetExceededError):
            model_client.call_completion(messages, use_tools=False)
        self.provider.assert_called_once()

    def test_selected_tool_definitions_count_toward_budget(self):
        messages = [{"role": "user", "content": "Read a file"}]
        schemas = get_tool_schemas({"read_file"})
        size = input_size(messages, schemas)
        os.environ[SETTING] = str(size)
        model_client.call_completion(messages, allowed_tools={"read_file"})
        self.assertEqual(self.provider.call_args.kwargs["tools"], schemas)
        os.environ[SETTING] = str(size - 1)
        with self.assertRaises(model_client.RequestBudgetExceededError):
            model_client.call_completion(messages, allowed_tools={"read_file"})
        self.provider.assert_called_once()

    def test_disabling_tools_excludes_their_schemas_from_budget(self):
        messages = [{"role": "user", "content": "Hello"}]
        os.environ[SETTING] = str(input_size(messages))
        for options in ({"use_tools": False}, {"allowed_tools": set()}):
            model_client.call_completion(messages, **options)
            self.assertIsNone(self.provider.call_args.kwargs["tools"])
        with self.assertRaises(model_client.RequestBudgetExceededError):
            model_client.call_completion(messages)
        self.assertEqual(self.provider.call_count, 2)

    def test_tool_arguments_ids_and_results_are_included_without_modifying_history(self):
        messages = [
            {"role": "system", "content": "Instructions"},
            {"role": "assistant", "tool_calls": [tool(arguments='{"content":"' + "x" * 1000 + '"}')]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Result"},
        ]
        before = deepcopy(messages)
        size = input_size(messages)
        os.environ[SETTING] = str(size)
        model_client.call_completion(messages, use_tools=False)
        os.environ[SETTING] = str(size - 1)
        with self.assertRaises(model_client.RequestBudgetExceededError):
            model_client.call_completion(messages, use_tools=False)
        self.assertEqual(messages, before)
        sent = self.provider.call_args.kwargs["messages"]
        self.assertEqual(sent, messages)
        self.assertIsNot(sent, messages)

    def test_oversized_local_request_stops_before_provider(self):
        os.environ[SETTING] = "1"
        with self.assertRaises(model_client.RequestBudgetExceededError):
            model_client.call_completion([], model="ollama_chat/qwen2.5:7b")
        self.provider.assert_not_called()

    def test_agent_stops_before_model_dispatch_and_approval(self):
        os.environ[SETTING] = "1"
        history = []
        approval = Mock()
        with patch("agent_core.loop.get_tool_function") as lookup:
            answer = run_agent("Do work", system_prompt="Instructions", conversation_history=history,
                               on_approval=approval, on_file_approval=approval)
        self.assertIn(SETTING, answer)
        self.assertIn("History was not trimmed", answer)
        self.assertEqual(history, [{"role": "system", "content": "Instructions"},
                                   {"role": "user", "content": "Do work"}])
        self.provider.assert_not_called()
        lookup.assert_not_called()
        approval.assert_not_called()

    def test_growth_after_tool_result_stops_next_request_and_preserves_pair(self):
        task = "Read"
        os.environ[SETTING] = str(input_size([{"role": "user", "content": task}], get_tool_schemas({"read_file"})) + 100)
        self.provider.return_value = response("tool_calls", None, [tool("read_file", '{"path":"demo.txt"}')])
        history = []
        with patch("agent_core.loop.get_tool_function", return_value=Mock(return_value="x" * 2000)) as lookup:
            answer = run_agent(task, conversation_history=history, allowed_tools={"read_file"})
        self.provider.assert_called_once()
        lookup.assert_called_once()
        self.assertIn("Earlier tool actions", answer)
        self.assertEqual([message["role"] for message in history], ["user", "assistant", "tool"])
        self.assertEqual(history[1]["tool_calls"][0]["id"], history[2]["tool_call_id"])
        preserved = deepcopy(history)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            save_session(path, history)
            resumed = load_session(path)
        self.provider.reset_mock()
        answer = run_agent("Continue", conversation_history=resumed, allowed_tools={"read_file"})
        self.assertIn(SETTING, answer)
        self.provider.assert_not_called()
        self.assertEqual(resumed[:len(preserved)], preserved)

    def test_output_token_limit_remains_separate(self):
        os.environ[SETTING] = "512000"
        os.environ["OCEANUS_MAX_COMPLETION_TOKENS"] = "8192"
        model_client.call_completion([], use_tools=False)
        self.assertEqual(self.provider.call_args.kwargs["max_completion_tokens"], 8192)

    def test_error_gives_counts_without_echoing_message_contents(self):
        messages = [{"role": "user", "content": "PRIVATE-TEST-MARKER"}]
        os.environ[SETTING] = "1"
        with self.assertRaises(model_client.RequestBudgetExceededError) as caught:
            model_client.call_completion(messages, use_tools=False)
        text = str(caught.exception)
        self.assertIn(f"{input_size(messages):,}", text)
        self.assertIn("OCEANUS_MAX_REQUEST_CHARS=1", text)
        self.assertNotIn("PRIVATE-TEST-MARKER", text)

    def test_http_returns_structured_413_without_provider_call(self):
        os.environ[SETTING] = "1"
        with TestClient(app) as client:
            result = client.post("/v1/chat/completions", json={
                "model": "test/model", "messages": [{"role": "user", "content": "Hello"}],
            })
        self.assertEqual(result.status_code, 413)
        error = result.json()["error"]
        self.assertEqual(error["code"], "request_budget_exceeded")
        self.assertEqual(error["type"], "invalid_request_error")
        self.provider.assert_not_called()

    def test_cli_reports_budget_and_saves_untrimmed_history(self):
        os.environ[SETTING] = "1"
        with TemporaryDirectory() as directory:
            session = Path(directory) / "session.json"
            output = StringIO()
            with chdir(directory), patch("sys.argv", ["oceanus", "Keep this task", "--save", str(session)]), redirect_stdout(output):
                main()
            history = load_session(session)
        self.assertIn(SETTING, output.getvalue())
        self.assertEqual(history[-1], {"role": "user", "content": "Keep this task"})
        self.provider.assert_not_called()


if __name__ == "__main__":
    unittest.main()
