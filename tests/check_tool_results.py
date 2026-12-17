from types import SimpleNamespace
from unittest.mock import Mock, patch
import json

from agent_core.loop import run_agent


function = {
    "name": "read_file",
    "arguments": '{"path": "example.txt"}',
}

tool_call = SimpleNamespace(
    id="call_1",
    function=SimpleNamespace(**function),
)

request = Mock(content=None, tool_calls=[tool_call])
request.model_dump.return_value = {
    "role": "assistant",
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "function": function,
        }
    ],
}

reply = Mock(content="Done.", tool_calls=[])
reply.model_dump.return_value = {
    "role": "assistant",
    "content": "Done.",
}

results = []

def capture_result(name: str, result: str) -> None:
    results.append((name, result))

handler = Mock(return_value="Example contents")
history = []

with patch(
    "agent_core.loop.call_model",
    side_effect=[request, reply, request, reply],
), patch(
    "agent_core.loop.get_tool_function",
    return_value=handler,
):
    answer = run_agent(
        "Read the file.",
        conversation_history=history,
        on_tool_result=capture_result,
    )

    assert answer == "Done."
    assert results == [("read_file", "Example contents")]

    assert history[-2]["role"] == "tool"
    assert history[-2]["tool_call_id"] == "call_1"
    assert json.loads(history[-2]["content"]) == {
        "tool": "read_file",
        "status": "success",
        "content": "Example contents",
    }

    handler.side_effect = FileNotFoundError("Missing file")

    error_history = []
    run_agent(
        "Read a missing file.",
        conversation_history=error_history,
        on_tool_result=capture_result,
    )

    assert json.loads(error_history[-2]["content"]) == {
        "tool": "read_file",
        "status": "error",
        "error_type": "FileNotFoundError",
        "message": "Missing file",
    }

    assert results[-1] == (
        "read_file",
        "Tool error: FileNotFoundError: Missing file",
    )

# A denied shell command must remain a plain-text result.
shell_function = {
    "name": "run_shell",
    "arguments": json.dumps({"command": "printf hello"}),
}

shell_request = Mock(
    content=None,
    tool_calls=[
        SimpleNamespace(
            id="shell_1",
            function=SimpleNamespace(**shell_function),
        )
    ],
)
shell_request.model_dump.return_value = {
    "role": "assistant",
    "tool_calls": [
        {
            "id": "shell_1",
            "type": "function",
            "function": shell_function,
        }
    ],
}

denial = "Command denied by the user. Nothing was executed."
shell_history = []
shell_results = []
approval = Mock(return_value=False)

with patch(
    "agent_core.loop.call_model",
    side_effect=[shell_request, reply],
), patch("agent_core.tools.shell.capture_shell") as process:
    # Read Only still asks before shell commands; Ask mode approves sandboxed ones itself
    run_agent(
        "Run printf hello.",
        conversation_history=shell_history,
        permission_mode="read-only",
        on_approval=approval,
        on_tool_result=lambda name, result: shell_results.append(
            (name, result)
        ),
    )

    approval.assert_called_once()
    process.assert_not_called()

assert shell_history[-2] == {
    "role": "tool",
    "tool_call_id": "shell_1",
    "content": denial,
}
assert shell_results == [("run_shell", denial)]

print("Tool-result checks passed.")