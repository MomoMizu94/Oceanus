"""Web search dispatch, permissions, and cancellation with mocked models."""
import json
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core.loop import run_agent
from agent_core.tools.registry import get_tool_function, get_tool_schemas
from agent_core.tools.web import web_search
from tests.check_tool_allowlist import request, final_reply


class WebIntegrationTests(unittest.TestCase):
    def setUp(self):
        # No live request is possible in these tests.
        transport = patch("agent_core.tools.web._request_tavily_search")
        self.transport = transport.start()
        self.addCleanup(transport.stop)
        self.transport.return_value = {"results": [], "truncated": False}

    def run_search(self, arguments=None, history=None, **options):
        if arguments is None:
            arguments = {"query": "Python docs"}
        if history is None:
            history = []
        status = Mock()
        reply = request("web_search", arguments=json.dumps(arguments))
        with patch("agent_core.loop.call_model", side_effect=[reply, final_reply()]) as model:
            answer = run_agent("Search documentation.", conversation_history=history,
                               on_tool_status=status, **options)
        messages = [item for item in history if item["role"] == "tool"]
        self.assertEqual(messages[-1]["tool_call_id"], "call_0")
        result = json.loads(messages[-1]["content"])
        self.assertEqual(result["tool"], "web_search")
        status.assert_called_once_with("web_search", result["status"])
        return answer, result, model

    def test_schema_exposes_only_the_query(self):
        self.assertIs(get_tool_function("web_search"), web_search)
        schemas = get_tool_schemas({"web_search"})
        self.assertEqual(len(schemas), 1)
        definition = schemas[0]["function"]
        self.assertTrue(definition["strict"])
        parameters = definition["parameters"]
        self.assertEqual(set(parameters["properties"]), {"query"})
        self.assertEqual(parameters["required"], ["query"])
        self.assertFalse(parameters["additionalProperties"])
        self.assertEqual(parameters["properties"]["query"]["maxLength"], 1000)

    def test_success_dispatches_exact_query_and_reports_status(self):
        query = "  Python käyttö  "
        approval = Mock(return_value=True)
        answer, result, model = self.run_search(
            {"query": query}, on_web_approval=approval, allowed_tools={"web_search"})
        self.assertEqual(answer, "Done.")
        self.assertEqual(result["status"], "success")
        payload = json.loads(result["content"])
        self.assertEqual(payload["query"], query)
        approval.assert_called_once_with(query)
        self.transport.assert_called_once_with(query)
        self.assertEqual(model.call_count, 2)
        for call in model.call_args_list:
            self.assertEqual(call.kwargs["allowed_tools"], frozenset({"web_search"}))

    def test_missing_denied_and_nonboolean_approval_never_request(self):
        for decision in (None, False, 1, "yes"):
            with self.subTest(decision=decision):
                handler = None if decision is None else Mock(return_value=decision)
                _, result, _ = self.run_search(on_web_approval=handler)
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["error_type"], "PermissionError")
        self.transport.assert_not_called()

    def test_other_tool_approvals_do_not_authorize_web_search(self):
        approval = Mock(return_value=True)
        _, result, _ = self.run_search(on_approval=approval, on_file_approval=approval,
                                      on_search_approval=approval,
                                      on_discovery_approval=approval)
        self.assertEqual(result["error_type"], "PermissionError")
        approval.assert_not_called()
        self.transport.assert_not_called()

    def test_disallowed_search_cannot_prompt_or_request(self):
        approval = Mock(return_value=True)
        _, result, _ = self.run_search(allowed_tools=set(), on_web_approval=approval)
        self.assertEqual(result["error_type"], "PermissionError")
        approval.assert_not_called()
        self.transport.assert_not_called()

    def test_model_cannot_supply_callbacks_credentials_or_destinations(self):
        for name, value in (("on_web_approval", True), ("api_key", "fake-key"),
                            ("url", "https://example.org/"), ("search_depth", "advanced")):
            with self.subTest(name=name):
                approval = Mock(return_value=True)
                _, result, _ = self.run_search(
                    {"query": "Python docs", name: value}, on_web_approval=approval)
                self.assertEqual(result["error_type"], "TypeError")
                approval.assert_not_called()
        self.transport.assert_not_called()

    def test_invalid_query_never_prompts(self):
        approval = Mock(return_value=True)
        _, result, _ = self.run_search({"query": ""}, on_web_approval=approval)
        self.assertEqual(result["error_type"], "ValueError")
        approval.assert_not_called()
        self.transport.assert_not_called()

    def test_cancellation_during_approval_prevents_request(self):
        stop = Event()

        def approve(query):
            stop.set()
            return True

        answer, result, model = self.run_search(on_web_approval=approve,
                                               should_cancel=stop.is_set)
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(result["error_type"], "PermissionError")
        self.transport.assert_not_called()
        model.assert_called_once()

    def test_cancellation_before_dialog_prevents_prompt(self):
        stop = Event()
        approval = Mock(return_value=True)

        def progress(message):
            if message == "Running tool: web_search":
                stop.set()

        answer, _, _ = self.run_search(on_progress=progress,
                                      on_web_approval=approval, should_cancel=stop.is_set)
        self.assertEqual(answer, "Task cancelled.")
        approval.assert_not_called()
        self.transport.assert_not_called()

    def test_cancellation_after_first_request_preserves_ids_and_skips_second(self):
        stop = Event()
        history = []
        approval = Mock(return_value=True)

        def fetch(query):
            stop.set()
            return {"results": [], "truncated": False}

        self.transport.side_effect = fetch
        reply = request("web_search", "web_search", arguments='{"query":"Python docs"}')
        with patch("agent_core.loop.call_model", return_value=reply) as model:
            answer = run_agent("Search.", conversation_history=history,
                               on_web_approval=approval, should_cancel=stop.is_set)
        self.assertEqual(answer, "Task cancelled.")
        messages = [item for item in history if item["role"] == "tool"]
        self.assertEqual([item["tool_call_id"] for item in messages], ["call_0", "call_1"])
        self.assertEqual([json.loads(item["content"])["status"] for item in messages],
                         ["success", "skipped"])
        self.transport.assert_called_once()
        approval.assert_called_once()
        model.assert_called_once()

    def test_resumed_history_needs_fresh_approval_after_success_or_denial(self):
        history = []
        for decision in (True, False, True):
            approval = Mock(return_value=decision)
            _, result, _ = self.run_search(history=history, on_web_approval=approval)
            self.assertEqual(result["status"], "success" if decision else "error")
            approval.assert_called_once_with("Python docs")
            history = json.loads(json.dumps(history))
        self.assertEqual(self.transport.call_count, 2)

    def test_request_failure_is_recorded_without_retry(self):
        self.transport.side_effect = TimeoutError("Tavily request timed out.")
        _, result, model = self.run_search(on_web_approval=Mock(return_value=True))
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_type"], "TimeoutError")
        self.transport.assert_called_once()
        self.assertEqual(model.call_count, 2)


if __name__ == "__main__":
    unittest.main()
