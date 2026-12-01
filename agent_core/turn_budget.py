"""Add progress and turn-budget reminders to the current model request."""

from copy import deepcopy
import json


# Marks a trailing user message that Oceanus wrote, not the user
RUNTIME_NOTE_PREFIX = "Oceanus runtime note, not written by the user: "

PROGRESS_REMINDER = (
    "If you need more tools, include a brief progress update in the assistant text "
    "alongside your next tool calls. Tell the user one concrete finding or obstacle "
    "and what you are checking next. If the task is finished, give the final answer."
)


def build_turn_budget_request(
    messages: list[dict], turn: int, max_turns: int, *, progress_due: bool = False,
    first_edit_done: bool = False,
) -> list[dict]:
    tool_turns_left = max_turns - turn
    guidance = ""
    if tool_turns_left == 0:
        guidance = (
            f"Oceanus runtime turn budget: model turn {turn}/{max_turns}. "
            "There are 0 turns remaining that can execute tools. Give the user your final answer now. "
            "Describe the deliverable, how to use it, and any missing or unverified work. "
            "Do not propose a next tool action or promise another check."
        )
    elif tool_turns_left <= 5:
        guidance = (
            f"Oceanus runtime turn budget: model turn {turn}/{max_turns}. "
            f"There are {tool_turns_left} turns remaining that can execute tool requests, "
            "including this turn when that count is positive. Multiple tools may share a turn. "
            "The final model turn can only return text; its tool requests will not execute. "
            "Prioritize the user's remaining deliverable using verified results already obtained. "
            "Avoid repeating successful checks or expanding optional analysis. "
            "For a coding feature, check how the user will reach it. If a new module already runs "
            "on its own, use the next tool calls to wire it into the project's existing launcher, "
            "menu, or public interface where applicable. Exercise that path before polishing mechanics. "
            "For reports, write the verified source and perform the requested export before tools run out. "
            "State unresolved questions as limitations instead of inventing certainty. "
            "If completion is blocked, report the exact blocker and work still missing. "
            "All permission, validation, and verification rules still apply."
        )
    if progress_due and tool_turns_left > 0:
        guidance = (guidance + "\n\n" + PROGRESS_REMINDER).strip()
    if first_edit_done and tool_turns_left > 0:
        reminder = (
            "If the edit changes runnable behavior and you haven't checked it yet, "
            "exercise one changed path now, before updating documentation or repeating "
            "the change elsewhere. Use the smallest check that asserts the expected outcome."
        )
        guidance = (guidance + "\n\n" + reminder).strip()
    if not guidance:
        return messages
    return add_runtime_note(messages, guidance)


def _tool_envelope(message: dict) -> dict | None:
    """Return the parsed {"tool", "status", ...} result the loop wrote, or None"""
    if message.get('role') != 'tool' or not isinstance(message.get('content'), str):
        return None
    try:
        envelope = json.loads(message['content'])
    except json.JSONDecodeError:
        return None
    # The loop always writes "tool" then "status" first; plain run_shell text never parses like this
    if not isinstance(envelope, dict) or list(envelope)[:2] != ['tool', 'status']:
        return None
    return envelope


def add_runtime_note(messages: list[dict], note: str) -> list[dict]:
    """Return a request copy with temporary guidance near its end.

    Ollama reuses its prompt cache only up to the first changed token, and
    the system message comes before the whole conversation. So the note goes
    into the newest tool result's status envelope, as a runtime_note field.
    If the newest tool batch has no envelope, for example only plain
    run_shell output, the note becomes a trailing user message instead.
    """
    request = deepcopy(messages)

    # The newest tool batch is the run of tool messages at the end of the request
    index = len(request) - 1
    while index >= 0 and request[index].get('role') == 'tool':
        envelope = _tool_envelope(request[index])
        if envelope is not None:
            envelope['runtime_note'] = note
            request[index]['content'] = json.dumps(envelope, ensure_ascii=False)
            return request
        index -= 1

    request.append({'role': 'user', 'content': RUNTIME_NOTE_PREFIX + note})
    return request


def remove_runtime_notes(messages: list[dict]) -> None:
    """Take temporary notes out of a request copy before it is saved"""
    while messages:
        last = messages[-1]
        is_note = last.get('role') == 'user' and str(last.get('content') or '').startswith(RUNTIME_NOTE_PREFIX)
        if not is_note:
            break
        messages.pop()

    for message in messages:
        envelope = _tool_envelope(message)
        if envelope is not None and 'runtime_note' in envelope:
            del envelope['runtime_note']
            message['content'] = json.dumps(envelope, ensure_ascii=False)
