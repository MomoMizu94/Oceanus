"""Measure how reminder placement affects Ollama's prompt cache for local Qwen.

Oceanus adds short reminders to some requests. Today it appends them to the
system message. This script compares that with sending the reminder as a
trailing message. Each sequence simulates four model turns on the same long
conversation:

    T0  warm-up: the conversation so far
    T1  a normal turn: one more tool result
    T2  a reminder turn: one more tool result plus the progress reminder
    T3  the next normal turn: one more tool result, no reminder

Each request generates one token, so the timing is almost all prompt
processing. The script alternates the two placements and saves every reply.
It sends requests to the local Ollama server only.

    .venv/bin/python -m tests.eval_prompt_cache --run
"""
import argparse
import json
from pathlib import Path
import statistics
import uuid
import time
from urllib.request import Request, urlopen

from agent_core.permissions import PermissionMode, permission_instructions
from agent_core.tools.registry import get_tool_schemas
from agent_core.turn_budget import PROGRESS_REMINDER, build_turn_budget_request


MODEL = "qwen3.8:27b-q4_K_M"
CONTEXT_TOKENS = 98_304
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "tests/eval_workspaces/prompt-cache-20261201"
ROUNDS = 3

# Real source files stand in for read_file results; the last three become T1-T3
HISTORY_FILES = [
    "agent_core/loop.py",
    "agent_core/model_client.py",
    "agent_core/compaction.py",
    "agent_core/shell_sandbox.py",
    "agent_core/tools/edits.py",
    "agent_core/tools/fetch.py",
    "agent_core/skills.py",
]
NEXT_TURN_FILES = [
    "agent_core/permissions.py",
    "agent_core/guardrails.py",
    "agent_core/turn_budget.py",
]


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


def read_file_group(path: str) -> list[dict]:
    """One assistant tool call and its result, in Ollama's native chat format"""
    text = (ROOT / path).read_text(encoding="utf-8")
    page = {"path": path, "offset": 0, "content": text, "truncated": False, "next_offset": None}
    result = {"tool": "read_file", "status": "success", "content": json.dumps(page)}
    call = {
        "role": "assistant",
        "content": f"Reading {path} to follow the call path.",
        "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": path}}}],
    }
    reply = {"role": "tool", "tool_name": "read_file", "content": json.dumps(result)}
    return [call, reply]


def build_base_conversation() -> list[dict]:
    base_prompt = (ROOT / "agents/coding/system_prompt.md").read_text(encoding="utf-8")
    system_text = base_prompt + permission_instructions(PermissionMode.ASK)
    task = (
        "Trace how a tool call flows from the model reply to the approval prompt, "
        "then add a short comment where the permission mode is checked."
    )
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": task},
    ]
    for path in HISTORY_FILES:
        messages.extend(read_file_group(path))
    return messages


def add_reminder(messages: list[dict], placement: str) -> list[dict]:
    if placement == "system":
        # Oceanus's current behavior, through the real helper
        return build_turn_budget_request(messages, turn=4, max_turns=30, progress_due=True)
    if placement == "trailing":
        return messages + [{"role": "system", "content": PROGRESS_REMINDER}]
    raise ValueError(f"Unknown placement: {placement}")


def send(messages: list[dict], tools: list[dict]) -> dict:
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": tools,
        "stream": False,
        "think": "medium",
        "keep_alive": "10m",
        "options": {"num_ctx": CONTEXT_TOKENS, "num_predict": 1, "temperature": 0},
    }
    started = time.monotonic()
    reply = api("chat", payload)
    reply["request_seconds"] = time.monotonic() - started
    return reply


def summarize(reply: dict) -> dict:
    return {
        "prompt_tokens": reply.get("prompt_eval_count"),
        "cached_tokens": reply.get("prompt_eval_cached_count"),
        "prefill_seconds": reply["prompt_eval_duration"] / 1e9,
        "load_seconds": reply["load_duration"] / 1e9,
        "request_seconds": reply["request_seconds"],
    }


def check_residency() -> None:
    """Stop if Ollama offloaded part of the model to the CPU or changed the context"""
    for model in api("ps")["models"]:
        if model["name"] != MODEL:
            continue
        if model["context_length"] != CONTEXT_TOKENS:
            raise RuntimeError(f"Ollama used context {model['context_length']}, not {CONTEXT_TOKENS}")
        if model["size_vram"] < model["size"]:
            raise RuntimeError(
                f"CPU offload: {model['size_vram']:,} of {model['size']:,} bytes on the GPU. "
                "Free more GPU memory before measuring."
            )
        print(json.dumps({"residency": "full GPU", "size_bytes": model["size"]}), flush=True)
        return
    raise RuntimeError("Model is missing from Ollama's running-model list")


def run_sequence(placement: str, round_number: int, tools: list[dict]) -> dict:
    conversation = build_base_conversation()
    turns = {}

    turns["T0"] = summarize(send(conversation, tools))

    conversation = conversation + read_file_group(NEXT_TURN_FILES[0])
    turns["T1"] = summarize(send(conversation, tools))

    conversation = conversation + read_file_group(NEXT_TURN_FILES[1])
    turns["T2"] = summarize(send(add_reminder(conversation, placement), tools))

    conversation = conversation + read_file_group(NEXT_TURN_FILES[2])
    turns["T3"] = summarize(send(conversation, tools))

    record = {"placement": placement, "round": round_number, "turns": turns}
    print(json.dumps(record), flush=True)
    return record


def report(records: list[dict]) -> dict:
    summary = {}
    for placement in ("system", "trailing"):
        rows = [record for record in records if record["placement"] == placement]
        summary[placement] = {}
        for turn in ("T1", "T2", "T3"):
            prefill = [row["turns"][turn]["prefill_seconds"] for row in rows]
            cached = [row["turns"][turn]["cached_tokens"] for row in rows]
            prompt = [row["turns"][turn]["prompt_tokens"] for row in rows]
            summary[placement][turn] = {
                "median_prefill_seconds": statistics.median(prefill),
                "prefill_seconds": prefill,
                "cached_tokens": cached,
                "prompt_tokens": prompt,
            }
    return summary


def add_placed_reminder(messages: list[dict], placement: str) -> list[dict]:
    if placement == "trailing-user":
        return messages + [{"role": "user", "content": PROGRESS_REMINDER}]
    if placement == "trailing-system":
        return add_reminder(messages, "trailing")
    return add_reminder(messages, placement)


def probe_placements() -> None:
    """Find where each reminder placement first differs from the plain request.

    A new random ID at the very start of the system prompt makes every probe
    start with a cold cache. The plain request fills the cache, and the cached
    token count of the reminder request then shows the first differing token.
    """
    directory = RESULTS.parent / "prompt-cache-placement-20261201"
    directory.mkdir(parents=True)  # Refuse to replace an earlier measurement
    tools = get_tool_schemas()
    records = []
    for placement in ("system", "trailing-system", "trailing-user"):
        conversation = build_base_conversation()[:2 + 2 * 3]
        run_id = uuid.uuid4().hex
        conversation[0] = {"role": "system", "content": f"Run {run_id}\n" + conversation[0]["content"]}
        plain = summarize(send(conversation, tools))
        with_reminder = summarize(send(add_placed_reminder(conversation, placement), tools))
        record = {"placement": placement, "plain": plain, "with_reminder": with_reminder}
        records.append(record)
        print(json.dumps(record), flush=True)
        (directory / "records.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="Send requests to the local Ollama server.")
    parser.add_argument("--probe", action="store_true", help="Only find where each placement changes the prompt.")
    arguments = parser.parse_args()
    if not arguments.run:
        parser.error("pass --run to send model requests")
    if arguments.probe:
        probe_placements()
        return

    RESULTS.mkdir(parents=True)  # Refuse to replace an earlier measurement
    tools = get_tool_schemas()

    # Load the model once, then make sure it runs fully on the GPU at the app's context size
    warmup = summarize(send(build_base_conversation(), tools))
    print(json.dumps({"warmup": warmup}), flush=True)
    check_residency()

    records = []
    for round_number in range(1, ROUNDS + 1):
        # Alternate which placement goes first, so warm-up effects don't favor one side
        order = ("system", "trailing") if round_number % 2 else ("trailing", "system")
        for placement in order:
            records.append(run_sequence(placement, round_number, tools))
            # Save after every sequence so a failure keeps the finished ones
            (RESULTS / "records.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    summary = report(records)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
