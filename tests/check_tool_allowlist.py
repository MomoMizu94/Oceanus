"""Execution-time tool permissions. Model replies are mocked; no live requests."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core.loop import run_agent
from agent_core.turn_budget import remove_runtime_notes


# The loop checks arguments against each tool's schema, so placeholder calls need valid ones
PLACEHOLDER_ARGUMENTS = {
    "read_file": '{"path": "demo.txt"}',
    "write_file": '{"path": "demo.txt", "content": "Example"}',
    "run_shell": '{"command": "pwd"}',
}


def request(*names, arguments=None):
    calls = []
    for index, name in enumerate(names):
        if arguments is None:
            call_arguments = PLACEHOLDER_ARGUMENTS.get(name, "{}")
        else:
            call_arguments = arguments
        calls.append({
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": name, "arguments": call_arguments},
        })
    reply = Mock(
        content=None,
        tool_calls=[
            SimpleNamespace(
                id=call["id"], function=SimpleNamespace(**call["function"])
            )
            for call in calls
        ],
    )
    reply.model_dump.return_value = {"role": "assistant", "tool_calls": calls}
    return reply


def final_reply():
    reply = Mock(content="Done.", tool_calls=[])
    reply.model_dump.return_value = {"role": "assistant", "content": "Done."}
    return reply


class ToolAllowlistTests(unittest.TestCase):
    def run_requests(self, reply, **options):
        history = []
        results = []
        seen_by_model = []
        responses = iter([reply, final_reply()])

        def model(messages, **kwargs):
            # Copy now: the loop later appends to the same history list.
            seen_by_model.append(json.loads(json.dumps(messages)))
            return next(responses)

        handler = Mock(return_value="Example result")
        with patch("agent_core.loop.call_model", side_effect=model), patch(
            "agent_core.loop.get_tool_function", return_value=handler
        ) as lookup:
            answer = run_agent(
                "Test the requested tools.",
                conversation_history=history,
                on_tool_result=lambda name, result: results.append((name, result)),
                **options,
            )
        self.assertEqual(answer, "Done.")
        self.assertEqual(len(seen_by_model), 2)
        tool_messages = [m for m in history if m["role"] == "tool"]
        self.assertEqual(
            [message["tool_call_id"] for message in tool_messages],
            [call.id for call in reply.tool_calls],
        )
        # Apart from a temporary turn-budget note, the model sees the recorded results unchanged
        second_request = seen_by_model[1]
        remove_runtime_notes(second_request)
        self.assertEqual(
            [m for m in second_request if m["role"] == "tool"], tool_messages
        )
        return tool_messages, results, lookup, handler

    def assert_denied(self, message, name):
        if name in {"read_file", "write_file"}:
            result = json.loads(message["content"])
            self.assertEqual(result["tool"], name)
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["error_type"], "PermissionError")
            self.assertIn(name, result["message"])
        else:
            self.assertIn("PermissionError", message["content"])
            self.assertIn(name, message["content"])

    def test_default_keeps_registered_tools_available(self):
        names = ("read_file", "write_file", "run_shell")
        messages, _, lookup, handler = self.run_requests(request(*names))
        self.assertEqual([call.args[0] for call in lookup.call_args_list], list(names))
        self.assertEqual(handler.call_count, 3)
        self.assertEqual(json.loads(messages[0]["content"])["status"], "success")
        self.assertEqual(messages[2]["content"], "Example result")

    def test_allowed_read_executes_with_its_arguments(self):
        messages, _, lookup, handler = self.run_requests(
            request("read_file", arguments='{"path": "demo.txt"}'),
            allowed_tools={"read_file"},
        )
        lookup.assert_called_once_with("read_file")
        handler.assert_called_once()
        self.assertEqual(handler.call_args.kwargs["path"], "demo.txt")
        self.assertEqual(json.loads(messages[0]["content"])["status"], "success")

    def test_blocked_tools_never_reach_lookup_or_approval(self):
        for name in ("write_file", "run_shell"):
            with self.subTest(tool=name):
                approval = Mock(return_value=True)
                messages, results, lookup, handler = self.run_requests(
                    request(name),
                    allowed_tools={"read_file"},
                    on_approval=approval,
                    on_file_approval=approval,
                )
                lookup.assert_not_called()
                handler.assert_not_called()
                approval.assert_not_called()
                self.assert_denied(messages[0], name)
                self.assertIn("PermissionError", results[0][1])

    def test_empty_set_blocks_every_tool(self):
        names = ("read_file", "write_file", "run_shell")
        messages, _, lookup, handler = self.run_requests(
            request(*names), allowed_tools=set()
        )
        lookup.assert_not_called()
        handler.assert_not_called()
        for message, name in zip(messages, names):
            self.assert_denied(message, name)

    def test_denied_call_does_not_prevent_later_allowed_call(self):
        messages, _, lookup, handler = self.run_requests(
            request("write_file", "read_file"), allowed_tools={"read_file"}
        )
        self.assertEqual([m["tool_call_id"] for m in messages], ["call_0", "call_1"])
        self.assert_denied(messages[0], "write_file")
        self.assertEqual(json.loads(messages[1]["content"])["status"], "success")
        lookup.assert_called_once_with("read_file")
        handler.assert_called_once()

    def test_unknown_model_request_is_rejected(self):
        messages, _, lookup, handler = self.run_requests(request("unknown_tool"))
        lookup.assert_not_called()
        handler.assert_not_called()
        self.assert_denied(messages[0], "unknown_tool")

    def test_unknown_configured_tool_fails_before_model_or_history_changes(self):
        history = []
        with patch("agent_core.loop.call_model") as model:
            with self.assertRaisesRegex(ValueError, "unknown_tool"):
                run_agent(
                    "Test configuration.",
                    allowed_tools={"read_file", "unknown_tool"},
                    conversation_history=history,
                )
        model.assert_not_called()
        self.assertEqual(history, [])

    def test_permission_is_checked_before_decoding_arguments(self):
        messages, _, lookup, _ = self.run_requests(
            request("write_file", arguments="not valid JSON"),
            allowed_tools={"read_file"},
        )
        lookup.assert_not_called()
        self.assert_denied(messages[0], "write_file")

    def test_permissions_are_copied_at_start_of_run(self):
        allowed = {"read_file"}
        messages, _, lookup, _ = self.run_requests(
            request("write_file"),
            allowed_tools=allowed,
            on_progress=lambda message: allowed.add("write_file"),
        )
        self.assertIn("write_file", allowed)
        lookup.assert_not_called()
        self.assert_denied(messages[0], "write_file")

    def test_allowed_tool_reports_running_once(self):
        progress = []
        self.run_requests(
            request("read_file"),
            allowed_tools={"read_file"},
            on_progress=progress.append,
        )
        self.assertEqual(progress.count("Running tool: read_file"), 1)

    def test_blocked_tool_is_not_reported_as_running(self):
        progress = []
        self.run_requests(
            request("write_file"),
            allowed_tools={"read_file"},
            on_progress=progress.append,
        )
        self.assertNotIn("Running tool: write_file", progress)

    def test_read_only_allowed_shell_still_requires_user_approval(self):
        history = []
        approval = Mock(return_value=False)
        replies = [request("run_shell", arguments='{"command": "printf hello"}'), final_reply()]
        with patch("agent_core.loop.call_model", side_effect=replies), patch(
            "agent_core.tools.shell.capture_shell"
        ) as process:
            run_agent(
                "Try the shell command.", permission_mode="read-only",
                allowed_tools={"run_shell"},
                on_approval=approval,
                conversation_history=history,
            )
        approval.assert_called_once()
        process.assert_not_called()
        self.assertIn("Command denied by the user", history[-2]["content"])


if __name__ == "__main__":
    unittest.main()
