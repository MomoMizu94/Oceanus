from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json

from agent_core.loop import run_agent


def make_reply(tool_ids=()):
    calls = [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path":"demo.txt"}'},
        }
        for call_id in tool_ids
    ]
    reply = Mock(
        content=None if calls else "Done.",
        tool_calls=[
            SimpleNamespace(
                id=call["id"], function=SimpleNamespace(**call["function"])
            )
            for call in calls
        ],
    )
    message = {"role": "assistant", "content": reply.content}
    if calls:
        message["tool_calls"] = calls
    reply.model_dump.return_value = message
    return reply


stop = Event()

# Cancellation before the first request must avoid calling the model.
stop.set()
with patch("agent_core.loop.call_model") as model:
    assert run_agent("Stop now.", should_cancel=stop.is_set) == "Task cancelled."
    model.assert_not_called()

# Cancellation during a model request must discard its returned tool requests.
stop.clear()
history = []

def cancel_during_model(*args, **kwargs):
    stop.set()
    return make_reply(("call_1",))

with patch("agent_core.loop.call_model", side_effect=cancel_during_model), patch(
    "agent_core.loop.get_tool_function"
) as lookup:
    assert run_agent(
        "Read a file.", conversation_history=history, should_cancel=stop.is_set
    ) == "Task cancelled."
    lookup.assert_not_called()
    assert [message["role"] for message in history] == ["user"]

# Stop during a tool. Keep its result and skip all remaining tools.
for tool_ids in [("call_1",), ("call_1", "call_2", "call_3")]:
    stop.clear()
    history = []
    results = []

    def cancel_during_tool(**kwargs):
        stop.set()
        return "File contents"

    handler = Mock(side_effect=cancel_during_tool)
    with patch("agent_core.loop.call_model", return_value=make_reply(tool_ids)) as model, patch(
        "agent_core.loop.get_tool_function", return_value=handler
    ):
        answer = run_agent(
            "Read files.",
            conversation_history=history,
            should_cancel=stop.is_set,
            on_tool_result=lambda name, result: results.append(result),
        )
        assert answer == "Task cancelled."
        model.assert_called_once()
        handler.assert_called_once()

    tool_results = [message for message in history if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in tool_results] == list(tool_ids)
    payloads = [json.loads(message["content"]) for message in tool_results]

    assert payloads[0] == {
        "tool": "read_file",
        "status": "success",
        "content": "File contents",
    }

    skipped = "Tool skipped: task cancelled before execution."
    assert payloads[1:] == [
        {"tool": "read_file", "status": "skipped", "message": skipped}
        for _ in tool_ids[1:]
    ]

    assert results == ["File contents"] + [skipped] * (len(tool_ids) - 1)

    # A later run can use the preserved history normally.
    saved_history = history.copy()
    stop.clear()
    with patch("agent_core.loop.call_model", return_value=make_reply()):
        assert run_agent(
            "Continue.", conversation_history=history, should_cancel=stop.is_set
        ) == "Done."
    assert history[:len(saved_history)] == saved_history

print("Cancellation checks passed.")
