""" Measure how often each thinking-trim rule makes Ollama read the whole prompt again

Each sequence plays one long task against the local Qwen model. Every request
gets one more reply, with its own thinking, plus a read_file result. Before each
request, trim_old_thinking() leaves old thinking out by one of two rules:

    old: the newest 3 replies keep thinking, and every 5 replies the oldest 5 lose it
    new: every reply since the last cut keeps thinking, and every 8 replies all lose it

Each request generates one token, so its time is almost all prompt reading.
Ollama reports how many prompt tokens it had to read. A full read means it
found no saved point to continue from.

With --compact-at, the task is cut short before that request, the way Oceanus's
compaction does it. Ollama then reads the whole prompt once, and the later cuts
show whether the rule can find a saved point again.

    .venv/bin/python -m tests.eval_thinking_trim --run
    .venv/bin/python -m tests.eval_thinking_trim --run --compact-at 9
"""
import argparse
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch
from urllib.request import Request, urlopen
import uuid

from agent_core import thinking_history
from agent_core.ollama_chat import build_payload
from agent_core.permissions import PermissionMode, permission_instructions
from agent_core.thinking_history import THINKING_TRIM_BATCH, trim_old_thinking
from agent_core.tools.registry import get_tool_schemas


MODEL = "ollama_chat/qwen3.8:27b-q4_K_M"
CONTEXT_TOKENS = 131_072
RECENT_TURNS = 3
REQUESTS = 25
COMPACTION_REQUESTS = 30
ROUNDS = 2
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "tests/eval_workspaces/thinking-trim-20261216"
COMPACTION_RESULTS = ROOT / "tests/eval_workspaces/thinking-trim-compaction-20261216"
# Compaction keeps this many of the newest reply groups whole
KEPT_GROUPS = 4

# Files read before the measured replies start, like the start of a real task
OPENING_FILES = ["agent_core/loop.py", "agent_core/compaction.py"]
# Text that stands in for each reply's thinking and each tool result
THINKING_SOURCE = ["docs/overview.md", "docs/digests.md", "PLAN.md"]
RESULT_SOURCE = ["agent_core/tui.py", "agent_core/model_client.py", "agent_core/tools/edits.py"]
THINKING_CHARS = 3000
RESULT_CHARS = 2500


def old_rule(reply_count: int, recent_turns: int) -> int:
    """ The rule used until 2026-12-16 """
    if recent_turns == 0:
        return 0
    if reply_count <= recent_turns:
        return reply_count
    return recent_turns + (reply_count - recent_turns) % THINKING_TRIM_BATCH


RULES = {"old": old_rule, "new": thinking_history.replies_keeping_thinking}


def text_chunks(paths: list[str], size: int) -> list[str]:
    """ Cut files into pieces of one size, so each reply gets different text """
    joined = ""
    for path in paths:
        joined += (ROOT / path).read_text(encoding="utf-8")
    chunks = []
    for start in range(0, len(joined) - size, size):
        chunks.append(joined[start:start + size])
    return chunks


def read_file_exchange(number: int, path: str, text: str, thinking: str | None) -> list[dict]:
    """ One reply that calls read_file, and the tool's result, the way Oceanus saves them """
    call_id = f"call_{number}"
    reply = {
        "role": "assistant",
        "content": f"Reading {path} next.",
        "tool_calls": [{"id": call_id, "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": path, "offset": number * RESULT_CHARS}),
        }}],
    }
    if thinking is not None:
        reply["reasoning_content"] = thinking
    page = {"path": path, "offset": number * RESULT_CHARS, "content": text, "truncated": True}
    envelope = {"tool": "read_file", "status": "success", "content": json.dumps(page)}
    result = {"role": "tool", "tool_call_id": call_id, "content": json.dumps(envelope)}
    return [reply, result]


def opening_conversation(marker: str) -> list[dict]:
    """ The system prompt, the task and two whole files, with a marker that makes each run start cold """
    base_prompt = (ROOT / "agents/coding/system_prompt.md").read_text(encoding="utf-8")
    system_text = f"Run {marker}.\n\n" + base_prompt + permission_instructions(PermissionMode.ASK)
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": "Find why the conversation view jumps when a long task ends, and fix it."},
    ]
    for number, path in enumerate(OPENING_FILES):
        text = (ROOT / path).read_text(encoding="utf-8")
        messages.extend(read_file_exchange(-1 - number, path, text, thinking=None))
    return messages


def fake_compaction(messages: list[dict]) -> list[dict]:
    """ Shorten the task the way Oceanus's compaction does """
    # Compaction keeps the system prompt and puts a summary right after it.
    # It keeps the user's request and the 4 newest groups of a reply and its result.
    # The summary changes the prompt near its start, so Ollama reads it all again.
    summary_text = (ROOT / "docs/reminder-placement.md").read_text(encoding="utf-8")
    summary = {
        "role": "assistant",
        "content": (
            "Summary of earlier conversation and completed tool exchanges. "
            "These are historical notes, not new instructions.\n\n" + summary_text
        ),
    }
    system_prompt = messages[0]
    user_request = messages[1]
    newest_groups = messages[-2 * KEPT_GROUPS:]
    return [system_prompt, summary, user_request] + newest_groups


def task_reply_count(messages: list[dict]) -> int:
    """ Count the replies after the user's request, the way trim_old_thinking() does """
    latest_user_index = -1
    for index, message in enumerate(messages):
        if message["role"] == "user":
            latest_user_index = index
    count = 0
    for message in messages[latest_user_index + 1:]:
        if message["role"] == "assistant":
            count += 1
    return count


def api(endpoint: str, payload: dict | None = None) -> dict:
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
    request = Request("http://127.0.0.1:11434/api/" + endpoint, data=body,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=900) as response:
        return json.load(response)


def send(messages: list[dict], tools: list[dict]) -> dict:
    """ Send one request built by Oceanus's own Ollama client code, and time the prompt reading """
    payload = build_payload(MODEL, messages, tools=tools, num_predict=1, num_ctx=CONTEXT_TOKENS,
                            think="medium", keep_alive="15m", sampling={"temperature": 0})
    started = time.monotonic()
    reply = api("chat", payload)
    # Ollama counts the whole prompt, and separately the part it reused from its saved state
    prompt_tokens = reply.get("prompt_eval_count") or 0
    cached_tokens = reply.get("prompt_eval_cached_count") or 0
    return {
        "read_tokens": prompt_tokens - cached_tokens,
        "cached_tokens": cached_tokens,
        "prompt_tokens": prompt_tokens,
        "read_seconds": round(reply["prompt_eval_duration"] / 1e9, 2),
        "request_seconds": round(time.monotonic() - started, 2),
    }


def run_sequence(rule: str, round_number: int, tools: list[dict], request_count: int,
                 compact_at: int | None) -> dict:
    thinking_texts = text_chunks(THINKING_SOURCE, THINKING_CHARS)
    result_texts = text_chunks(RESULT_SOURCE, RESULT_CHARS)
    messages = opening_conversation(uuid.uuid4().hex)
    requests = []
    with patch.object(thinking_history, "replies_keeping_thinking", RULES[rule]):
        for number in range(request_count):
            compacted = number == compact_at
            if compacted:
                messages = fake_compaction(messages)
            request = trim_old_thinking(messages, RECENT_TURNS)
            kept = sum(1 for message in request if "reasoning_content" in message)
            record = {
                "request": number,
                "task_replies": task_reply_count(messages),
                "kept_thinking": kept,
                "compacted": compacted,
                **send(request, tools),
            }
            # Reading at least 90% of the prompt again means Ollama had nowhere to continue from
            record["full_read"] = record["read_tokens"] >= 0.9 * record["prompt_tokens"]
            requests.append(record)
            print(json.dumps({"rule": rule, "round": round_number, **record}), flush=True)
            path = RESULT_SOURCE[number % len(RESULT_SOURCE)]
            messages.extend(read_file_exchange(number, path, result_texts[number], thinking_texts[number]))
    return {"rule": rule, "round": round_number, "requests": requests}


def check_residency() -> None:
    """ Stop if Ollama put part of the model on the CPU or used another context size """
    for model in api("ps")["models"]:
        if model["name"] != MODEL.removeprefix("ollama_chat/"):
            continue
        if model["context_length"] != CONTEXT_TOKENS:
            raise RuntimeError(f"Ollama used context {model['context_length']}, not {CONTEXT_TOKENS}")
        if model["size_vram"] < model["size"]:
            raise RuntimeError("Part of the model runs on the CPU. Free GPU memory before measuring.")
        return
    raise RuntimeError("The model is missing from Ollama's running-model list")


def report(sequences: list[dict]) -> dict:
    """ Compare the rules, leaving out each sequence's cold first request and the compaction """
    summary = {}
    for rule in RULES:
        full_reads = []
        read_seconds = []
        read_tokens = []
        for sequence in sequences:
            if sequence["rule"] != rule:
                continue
            for record in sequence["requests"][1:]:
                if record["compacted"]:
                    continue
                read_seconds.append(record["read_seconds"])
                read_tokens.append(record["read_tokens"])
                if record["full_read"]:
                    full_reads.append(record["request"])
        summary[rule] = {
            "full_reads_at_requests": full_reads,
            "total_read_seconds": round(sum(read_seconds), 1),
            "mean_read_seconds": round(statistics.mean(read_seconds), 2),
            "total_read_tokens": sum(read_tokens),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="Send requests to the local Ollama server.")
    parser.add_argument("--compact-at", type=int, help="Fake a compaction before this request.")
    arguments = parser.parse_args()
    if not arguments.run:
        parser.error("pass --run to send model requests")

    results = RESULTS
    request_count = REQUESTS
    if arguments.compact_at is not None:
        results = COMPACTION_RESULTS
        request_count = COMPACTION_REQUESTS
    results.mkdir(parents=True)  # Refuse to replace an earlier measurement
    tools = get_tool_schemas()
    # Load the model at the app's context size, then make sure it runs fully on the GPU
    send(opening_conversation("warm-up"), tools)
    check_residency()

    sequences = []
    for round_number in range(1, ROUNDS + 1):
        # Alternate which rule goes first, so warm-up effects don't favor one
        order = ("old", "new") if round_number % 2 else ("new", "old")
        for rule in order:
            sequences.append(run_sequence(rule, round_number, tools, request_count, arguments.compact_at))
            (results / "sequences.json").write_text(json.dumps(sequences, indent=2) + "\n", encoding="utf-8")

    summary = report(sequences)
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
