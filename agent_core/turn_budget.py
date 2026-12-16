"""Add progress and turn-budget reminders to the current model request."""

from copy import deepcopy
import json


# Oceanus puts this in front of a reminder it sends as a user message, so the model
# knows the reminder didn't come from the user
RUNTIME_NOTE_PREFIX = "Oceanus runtime note, not written by the user: "

PROGRESS_REMINDER = (
    "If you need more tools, include a brief progress update in the assistant text "
    "alongside your next tool calls. Tell the user one concrete finding or obstacle "
    "and what you are checking next. If the task is finished, give the final answer."
)

# The app stops a task between tool calls when the user sends a message, then starts
# again with that message. Without this note, Qwen treated a quick question such as
# "How long until you're done?" as the whole request and ended the work after answering.
ANSWER_THEN_CONTINUE_NOTE = (
    "The user sent their latest message while you were still working on their earlier "
    "request, and that work isn't finished. If the message is a question or a comment, "
    "answer it in a sentence or two and keep working on the earlier request in the same "
    "reply, with tool calls. If it changes the plan or asks you to stop, follow it instead."
)


def build_turn_budget_request(
    messages: list[dict], turn: int, max_turns: int, *, progress_due: bool = False,
    first_edit_done: bool = False, answer_then_continue: bool = False,
) -> list[dict]:
    # answer_then_continue is True until the model first replies to a message
    # the user sent while a task was still running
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
    if answer_then_continue and tool_turns_left > 0:
        guidance = (guidance + "\n\n" + ANSWER_THEN_CONTINUE_NOTE).strip()
    if not guidance:
        return messages
    return add_runtime_note(messages, guidance)


def _tool_envelope(message: dict) -> dict | None:
    """ Read a tool result as JSON, or return None if it isn't one """
    if message.get('role') != 'tool' or not isinstance(message.get('content'), str):
        return None
    try:
        envelope = json.loads(message['content'])
    except json.JSONDecodeError:
        return None
    # Most tool results are JSON that starts with "tool" and "status".
    # run_shell returns plain text instead, so it never matches this check.
    if not isinstance(envelope, dict) or list(envelope)[:2] != ['tool', 'status']:
        return None
    return envelope


def add_runtime_note(messages: list[dict], note: str) -> list[dict]:
    """ Add a temporary reminder near the end of a copy of the request """
    # Ollama remembers the start of the previous request and only reprocesses what changed.
    # A reminder near the end keeps that saved start valid. One in the system message
    # would force Ollama to reprocess the whole conversation.
    # The reminder goes into the newest JSON tool result, as a "runtime_note" field.
    # If the newest results are all plain text, such as run_shell output, it becomes
    # a short user message at the end instead.
    request = deepcopy(messages)

    # Look only at the tool results at the end of the request, which belong to the model's last turn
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
    """ Remove temporary reminders before a request copy is saved """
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
