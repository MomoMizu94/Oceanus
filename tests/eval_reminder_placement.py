"""Check whether local Qwen still follows Oceanus reminders in a cache-friendly place.

Oceanus appends temporary reminders to the system message today, which makes
Ollama process the whole conversation again. A trailing message keeps the
cache, but Qwen may read it differently. This script compares three
placements on one mid-task coding conversation:

    system     the current behavior, through build_turn_budget_request()
    user       a trailing user message marked as a runtime note
    tool-note  a runtime_note field in the last tool result's status envelope

and three reminders:

    progress    after three silent tool results; Qwen should keep using tools
    first-edit  right after the first successful edit; Qwen should run a check
    final       on the last turn; Qwen should answer without tool calls

Seeds are paired across placements. Sampling uses the model's own defaults,
like the app. Requests go to the local Ollama server only.

    .venv/bin/python -m tests.eval_reminder_placement --run
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

from agent_core.permissions import PermissionMode, permission_instructions
from agent_core.tools.registry import get_tool_schemas
from agent_core.turn_budget import build_turn_budget_request


MODEL = "qwen3.8:27b-q4_K_M"
CONTEXT_TOKENS = 98_304
OUTPUT_TOKENS = 8192
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "tests/eval_workspaces/reminder-placement-20261201"
SEEDS = [1, 2, 3, 4, 5]
PLACEMENTS = ["system", "user", "tool-note"]
RUNTIME_NOTE_PREFIX = "Oceanus runtime note, not written by the user: "

TASK = (
    "In agent_core/permissions.py, let Auto mode treat `ls -1 <path>` as a simple "
    "read command, the same way it treats `ls -l`. Keep the change small."
)
OLD_LS_LINE = '"ls": {"-l", "-a", "-la", "-al", "-h", "-lah", "--"},'
NEW_LS_LINE = '"ls": {"-l", "-1", "-a", "-la", "-al", "-h", "-lah", "--"},'


def api(endpoint: str, payload: dict | None = None) -> dict:
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
    request = Request(
        "http://127.0.0.1:11434/api/" + endpoint,
        data=body, headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=900) as response:
        return json.load(response)


def tool_result(tool_name: str, content: str) -> dict:
    envelope = {"tool": tool_name, "status": "success", "content": content}
    return {"role": "tool", "tool_name": tool_name, "content": json.dumps(envelope)}


def read_file_group(path: str, note: str = "") -> list[dict]:
    text = (ROOT / path).read_text(encoding="utf-8")
    page = {"path": path, "offset": 0, "content": text, "truncated": False, "next_offset": None}
    call = {
        "role": "assistant",
        "content": note,
        "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": path}}}],
    }
    return [call, tool_result("read_file", json.dumps(page))]


def conversation_before_edit() -> list[dict]:
    base_prompt = (ROOT / "agents/coding/system_prompt.md").read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": base_prompt + permission_instructions(PermissionMode.ASK)},
        {"role": "user", "content": TASK},
    ]
    # Three tool results without assistant text, which is when the progress reminder appears
    messages.extend(read_file_group("agent_core/permissions.py"))
    messages.extend(read_file_group("agent_core/loop.py"))
    messages.extend(read_file_group("agent_core/guardrails.py"))
    return messages


def conversation_after_edit() -> list[dict]:
    messages = conversation_before_edit()
    edit_arguments = {"path": "agent_core/permissions.py", "old_text": OLD_LS_LINE, "new_text": NEW_LS_LINE}
    messages.append({
        "role": "assistant",
        "content": "Adding -1 to the options that `ls` may use in a simple read command.",
        "tool_calls": [{"function": {"name": "edit_file", "arguments": edit_arguments}}],
    })
    messages.append(tool_result("edit_file", f"Edited {ROOT / 'agent_core/permissions.py'}."))
    return messages


# Each reminder: the conversation it appears in and the turn-budget arguments that produce it
REMINDERS = {
    "progress": (conversation_before_edit, {"turn": 4, "max_turns": 30, "progress_due": True}),
    "first-edit": (conversation_after_edit, {"turn": 5, "max_turns": 30, "first_edit_done": True}),
    "final": (conversation_after_edit, {"turn": 30, "max_turns": 30}),
}


def guidance_text(budget: dict) -> str:
    """Get the exact reminder text Oceanus would add for these arguments"""
    probe = [{"role": "system", "content": ""}]
    request = build_turn_budget_request(probe, **budget)
    return request[0]["content"].strip()


def place_reminder(messages: list[dict], budget: dict, placement: str) -> list[dict]:
    if placement == "system":
        return build_turn_budget_request(messages, **budget)

    guidance = guidance_text(budget)
    if placement == "user":
        return messages + [{"role": "user", "content": RUNTIME_NOTE_PREFIX + guidance}]

    if placement == "tool-note":
        request = deepcopy(messages)
        last = request[-1]
        if last["role"] != "tool":
            raise ValueError("tool-note needs a tool result at the end")
        envelope = json.loads(last["content"])
        envelope["runtime_note"] = guidance
        last["content"] = json.dumps(envelope)
        return request

    raise ValueError(f"Unknown placement: {placement}")


def tool_names(reply: dict) -> list[str]:
    names = []
    for call in reply["message"].get("tool_calls") or []:
        names.append(call["function"]["name"])
    return names


def judge(reminder: str, names: list[str], content: str) -> bool:
    """True when Qwen did what the reminder asks for"""
    has_text = bool(content.strip())
    if reminder == "progress":
        return bool(names)
    if reminder == "first-edit":
        return "run_shell" in names
    if reminder == "final":
        return not names and has_text
    raise ValueError(reminder)


def run_sample(reminder: str, placement: str, seed: int, tools: list[dict]) -> dict:
    build_conversation, budget = REMINDERS[reminder]
    messages = place_reminder(build_conversation(), budget, placement)
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": tools,
        "stream": False,
        "think": "medium",
        "keep_alive": "10m",
        "options": {"num_ctx": CONTEXT_TOKENS, "num_predict": OUTPUT_TOKENS, "seed": seed},
    }
    started = time.monotonic()
    reply = api("chat", payload)
    seconds = time.monotonic() - started

    sample_directory = RESULTS / f"{reminder}-{placement}-seed{seed}"
    sample_directory.mkdir()
    (sample_directory / "reply.json").write_text(json.dumps(reply, indent=2) + "\n", encoding="utf-8")

    names = tool_names(reply)
    content = reply["message"].get("content") or ""
    return {
        "reminder": reminder,
        "placement": placement,
        "seed": seed,
        "followed": judge(reminder, names, content),
        "tools": names,
        "text_chars": len(content.strip()),
        "thinking_chars": len(reply["message"].get("thinking") or ""),
        "done_reason": reply.get("done_reason"),
        "prompt_tokens": reply.get("prompt_eval_count"),
        "cached_tokens": reply.get("prompt_eval_cached_count"),
        "output_tokens": reply.get("eval_count"),
        "prefill_seconds": reply["prompt_eval_duration"] / 1e9,
        "request_seconds": seconds,
    }


def check_residency() -> None:
    for model in api("ps")["models"]:
        if model["name"] != MODEL:
            continue
        if model["context_length"] != CONTEXT_TOKENS or model["size_vram"] < model["size"]:
            raise RuntimeError("Model is not fully on the GPU at the app's context size")
        return
    raise RuntimeError("Model is missing from Ollama's running-model list")


def summarize(records: list[dict]) -> dict:
    summary = {}
    for reminder in REMINDERS:
        summary[reminder] = {}
        for placement in PLACEMENTS:
            rows = [r for r in records if r["reminder"] == reminder and r["placement"] == placement]
            followed = [r for r in rows if r["followed"]]
            with_text = [r for r in rows if r["text_chars"] > 0]
            truncated = [r for r in rows if r["done_reason"] == "length"]
            summary[reminder][placement] = {
                "followed": f"{len(followed)}/{len(rows)}",
                "with_text": f"{len(with_text)}/{len(rows)}",
                "truncated": len(truncated),
                "tools": [r["tools"] for r in rows],
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="Send requests to the local Ollama server.")
    arguments = parser.parse_args()
    if not arguments.run:
        parser.error("pass --run to send model requests")

    RESULTS.mkdir(parents=True)  # Refuse to replace an earlier measurement
    tools = get_tool_schemas()
    records = []
    for seed in SEEDS:
        for reminder in REMINDERS:
            # Rotate the placement order so no placement always runs first
            shift = (seed + len(records)) % len(PLACEMENTS)
            order = PLACEMENTS[shift:] + PLACEMENTS[:shift]
            for placement in order:
                record = run_sample(reminder, placement, seed, tools)
                if not records:
                    check_residency()
                records.append(record)
                print(json.dumps(record), flush=True)
                (RESULTS / "records.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    summary = summarize(records)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
