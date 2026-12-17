"""Tool selection through the registry, model client, and loop. No live calls."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core.loop import run_agent
from agent_core.model_client import call_completion, call_model
from agent_core.server.api import ChatRequest, chat_completions
from agent_core.tools.registry import TOOL_REGISTRY, get_tool_schemas
from tests.check_tool_allowlist import final_reply, request


def schema_names(schemas):
    return [schema["function"]["name"] for schema in schemas]


def completion_reply(message):
    reason = "tool_calls" if message.tool_calls else "stop"
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=reason)])


class ToolSchemaTests(unittest.TestCase):
    def test_registry_default_returns_all_schemas(self):
        self.assertEqual(schema_names(get_tool_schemas()), list(TOOL_REGISTRY))

    def test_registry_filters_in_registry_order_without_changing_definitions(self):
        allowed = frozenset({"run_shell", "read_file"})
        schemas = get_tool_schemas(allowed)
        self.assertEqual(schema_names(schemas), ["read_file", "run_shell"])
        self.assertEqual(schemas, [TOOL_REGISTRY[name]["schema"] for name in schema_names(schemas)])
        self.assertEqual(schema_names(get_tool_schemas()), list(TOOL_REGISTRY))

    def test_registry_empty_set_returns_no_schemas(self):
        self.assertEqual(get_tool_schemas(set()), [])

    def test_unknown_selection_fails_before_provider_call(self):
        with patch("agent_core.model_client.completion") as provider:
            with self.assertRaisesRegex(ValueError, "unknown_tool"):
                call_completion([], allowed_tools={"read_file", "unknown_tool"})
        provider.assert_not_called()

    def test_completion_default_preserves_all_tools(self):
        with patch("agent_core.model_client.completion") as provider:
            response = call_completion([])
        self.assertIs(response, provider.return_value)
        self.assertEqual(provider.call_args.kwargs["model"], "openai/gpt-4.1")
        self.assertEqual(schema_names(provider.call_args.kwargs["tools"]), list(TOOL_REGISTRY))

    def test_completion_filters_tools_and_preserves_request_options(self):
        history = [{"role": "user", "content": "Read the file."}]
        with patch("agent_core.model_client.completion") as provider:
            call_completion(history, model="test/model", allowed_tools={"read_file"})
        kwargs = provider.call_args.kwargs
        self.assertEqual(schema_names(kwargs["tools"]), ["read_file"])
        self.assertEqual(kwargs["messages"], history)
        self.assertIsNot(kwargs["messages"], history)
        self.assertEqual(kwargs["model"], "test/model")
        self.assertFalse(kwargs["stream"])

    def test_empty_selection_sends_none(self):
        with patch("agent_core.model_client.completion") as provider:
            call_completion([], allowed_tools=set())
        self.assertIsNone(provider.call_args.kwargs["tools"])

    def test_tools_disabled_overrides_selection(self):
        with patch("agent_core.model_client.completion") as provider:
            call_completion([], use_tools=False, allowed_tools={"read_file"})
        self.assertIsNone(provider.call_args.kwargs["tools"])

    def test_call_model_forwards_selection_and_extracts_message(self):
        message = final_reply()
        with patch("agent_core.model_client.completion", return_value=completion_reply(message)) as provider:
            reply = call_model([], allowed_tools=frozenset({"read_file"}))
        self.assertIs(reply, message)
        self.assertEqual(schema_names(provider.call_args.kwargs["tools"]), ["read_file"])

    def test_loop_uses_same_permissions_for_schemas_and_execution_every_turn(self):
        allowed = {"read_file"}
        history = []
        replies = [
            completion_reply(request("write_file", "read_file")),
            completion_reply(final_reply()),
        ]
        handler = Mock(return_value="Example contents")
        with patch("agent_core.model_client.completion", side_effect=replies) as provider, patch(
            "agent_core.loop.get_tool_function", return_value=handler
        ) as lookup:
            answer = run_agent(
                "Test permissions.",
                allowed_tools=allowed,
                conversation_history=history,
                # Mutating the caller's set must not change this run's permissions.
                on_progress=lambda message: allowed.add("write_file"),
            )
        self.assertEqual(answer, "Done.")
        self.assertEqual(provider.call_count, 2)
        for call in provider.call_args_list:
            self.assertEqual(schema_names(call.kwargs["tools"]), ["read_file"])
        lookup.assert_called_once_with("read_file")
        handler.assert_called_once()
        results = [m for m in history if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in results], ["call_0", "call_1"])
        self.assertEqual(json.loads(results[0]["content"])["error_type"], "PermissionError")
        self.assertEqual(json.loads(results[1]["content"])["status"], "success")

    def test_loop_empty_selection_sends_no_tools_and_rejects_requested_tool(self):
        replies = [completion_reply(request("read_file")), completion_reply(final_reply())]
        history = []
        with patch("agent_core.model_client.completion", side_effect=replies) as provider, patch(
            "agent_core.loop.get_tool_function"
        ) as lookup:
            run_agent("Answer without tools.", allowed_tools=set(), conversation_history=history)
        self.assertEqual(provider.call_count, 2)
        self.assertTrue(all(call.kwargs["tools"] is None for call in provider.call_args_list))
        lookup.assert_not_called()
        self.assertEqual(json.loads(history[-2]["content"])["error_type"], "PermissionError")

    def test_http_endpoint_keeps_tools_disabled(self):
        response = Mock()
        response.model_dump.return_value = {"choices": []}
        request_data = ChatRequest(
            model="test/model", messages=[{"role": "user", "content": "Hello."}]
        )
        with patch("agent_core.model_client.completion", return_value=response) as provider:
            self.assertEqual(chat_completions(request_data), {"choices": []})
        provider.assert_called_once()
        self.assertIsNone(provider.call_args.kwargs["tools"])


if __name__ == "__main__":
    unittest.main()
