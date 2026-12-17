""" Measure when the explore tool saves time with local Qwen """

# Each run answers one question about a fixed copy of agent_core, in one of two ways:
#   direct   the main task reads and searches by itself
#   explore  the main task also has explore and is asked to use it
# Every run starts after an earlier exchange of about 30,000 tokens, like a conversation
# that has already read some files. After explore, Ollama has to read that whole
# conversation again, because the helper's own prompt replaced it in the cache.
# The script records each model request: who sent it, the tokens Ollama read and wrote,
# and how long it took. It sends requests to the local Ollama server only.
#
#     HOME=<scratch home> .venv/bin/python -m tests.eval_explore_tradeoff --run
#     HOME=<scratch home> .venv/bin/python -m tests.eval_explore_tradeoff --run --only clearing:explore
import argparse
from copy import deepcopy
from importlib.resources import files
import json
from pathlib import Path
import shutil
import time

from agent_core import ollama_chat
import agent_core.loop as loop_module
from agent_core.compaction import estimate_request_tokens
from agent_core.instructions import build_system_prompt
from agent_core.permissions import PermissionMode, permission_instructions
from agent_core.tools.explore import EXPLORE_TOOLS, load_explore_prompt
from agent_core.tools.registry import get_tool_schemas


MODEL = "ollama_chat/qwen3.8:27b-q4_K_M"
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "tests/eval_workspaces/explore-20261203"
WORKSPACE = RESULTS / "workspace"
ROUNDS = 2
MAX_TURNS = 20

# The earlier exchange reads these files, which the questions don't need
EARLIER_FILES = [
    "agent_core/tui.py",
    "agent_core/tools/fetch.py",
    "agent_core/shell_sandbox.py",
]

# Each question lists words that a right answer contains
QUESTIONS = {
    "clearing": {
        "question": (
            "Which tool results does Oceanus clear from an old context to make room, "
            "and how long must a result be before it is cleared?"
        ),
        "expected": ["read_file", "list_directory", "search_files", "find_files", "1,000|1000"],
    },
    "approval": {
        "question": (
            "When the model calls edit_file in Ask mode, which functions does the approval "
            "go through between the tool and the on_edit_approval callback? Name them in order."
        ),
        "expected": ["request_edit_approval", "decide", "automatically_approve"],
    },
    "profiles": {
        "question": (
            "Which settings does a model profile hold, and which file holds Qwen's tested values?"
        ),
        "expected": [
            "context_tokens", "output_tokens", "default_reasoning", "image_token_reserve",
            "careful_output_recovery", "model_profiles.py",
        ],
    },
}
EXPLORE_REQUEST = " Use the explore tool for the searching and reading."

# Filled in while a run is going
requests: list[dict] = []
current_sender = ["main"]


def prepare_workspace() -> None:
    """ Copy agent_core once, so every run reads the same files """
    if WORKSPACE.exists():
        return
    WORKSPACE.mkdir(parents=True)
    shutil.copytree(ROOT / "agent_core", WORKSPACE / "agent_core",
                    ignore=shutil.ignore_patterns("__pycache__"))


def earlier_exchange() -> list[dict]:
    """ Return an earlier task that read three large files """
    messages = [{"role": "user", "content": "Read the terminal app, the page fetcher and the shell sandbox, then summarize each in one line."}]
    calls = []
    results = []
    for number, path in enumerate(EARLIER_FILES):
        call_id = f"earlier_{number}"
        calls.append({"id": call_id, "type": "function",
                      "function": {"name": "read_file", "arguments": json.dumps({"path": path})}})
        text = (WORKSPACE / path).read_text(encoding="utf-8")
        content = json.dumps({"tool": "read_file", "status": "success", "content": text}, ensure_ascii=False)
        results.append({"role": "tool", "tool_call_id": call_id, "content": content})
    messages.append({"role": "assistant", "content": None, "tool_calls": calls})
    messages.extend(results)
    messages.append({"role": "assistant", "content": (
        "tui.py is the terminal app. fetch.py fetches and cleans web pages. "
        "shell_sandbox.py runs shell commands inside Bubblewrap."
    )})
    return messages


def recording_read_status(original):
    """ Wrap Ollama's status reader so it also records counts and timings """
    def read_status(data):
        requests.append({
            "sender": current_sender[0],
            "prompt_tokens": data.get("prompt_eval_count"),
            "prompt_seconds": (data.get("prompt_eval_duration") or 0) / 1e9,
            "output_tokens": data.get("eval_count"),
            "output_seconds": (data.get("eval_duration") or 0) / 1e9,
            "load_seconds": (data.get("load_duration") or 0) / 1e9,
        })
        return original(data)
    return read_status


def tagging_call_model(original):
    """ Wrap call_model so each request knows whether the helper sent it """
    explore_prompt = load_explore_prompt()

    def call_model(messages, **options):
        if messages and messages[0].get("content") == explore_prompt:
            current_sender[0] = "explorer"
        else:
            current_sender[0] = "main"
        started = time.monotonic()
        try:
            return original(messages, **options)
        finally:
            if requests:
                requests[-1]["wall_seconds"] = round(time.monotonic() - started, 2)
    return call_model


def score(answer: str, expected: list[str]) -> list[str]:
    """ Return the expected words the answer is missing """
    missing = []
    for word in expected:
        choices = word.split("|")
        if not any(choice in answer for choice in choices):
            missing.append(word)
    return missing


def run_once(name: str, arm: str, round_number: int, system_prompt: str) -> dict:
    """ Run one question in one arm and return what happened """
    question = QUESTIONS[name]
    task = question["question"]
    tools = set(EXPLORE_TOOLS)
    if arm == "explore":
        tools.add("explore")
        task += EXPLORE_REQUEST
    history = [{"role": "system", "content": system_prompt}, *earlier_exchange()]
    active = deepcopy(history)
    start_tokens = estimate_request_tokens(active, get_tool_schemas(tools), model=MODEL)

    requests.clear()
    progress = []
    started = time.monotonic()
    answer = loop_module.run_agent(
        task, max_turns=MAX_TURNS, system_prompt=system_prompt, model=MODEL,
        conversation_history=history, active_messages=active, allowed_tools=tools,
        permission_mode=PermissionMode.READ_ONLY, workspace=WORKSPACE,
        on_progress=progress.append,
    )
    seconds = round(time.monotonic() - started, 1)
    end_tokens = estimate_request_tokens(active, get_tool_schemas(tools), model=MODEL)
    missing = score(answer or "", question["expected"])
    return {
        "question": name, "arm": arm, "round": round_number, "seconds": seconds,
        "context_growth_tokens": end_tokens - start_tokens,
        "missing": missing, "passed": not missing, "answer": answer,
        "requests": deepcopy(requests), "progress": progress,
    }


def summarize(results: list[dict]) -> None:
    """ Print one line per run and the totals per arm """
    for result in results:
        main = [r for r in result["requests"] if r["sender"] == "main"]
        helper = [r for r in result["requests"] if r["sender"] == "explorer"]
        main_prompt = sum(r["prompt_tokens"] or 0 for r in main)
        main_prompt_seconds = sum(r["prompt_seconds"] for r in main)
        print(
            f"{result['question']:9} {result['arm']:8} r{result['round']} "
            f"{result['seconds']:7.1f}s  main {len(main):2} req, read {main_prompt:6} tok "
            f"in {main_prompt_seconds:5.1f}s  helper {len(helper):2} req  "
            f"growth {result['context_growth_tokens']:6}  "
            f"{'PASS' if result['passed'] else 'missing ' + ', '.join(result['missing'])}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Send requests to the local Ollama server")
    parser.add_argument("--only", help="Run one question and arm, such as clearing:explore")
    parser.add_argument("--summary", action="store_true", help="Print the saved results")
    arguments = parser.parse_args()
    results_file = RESULTS / "results.json"

    if arguments.summary:
        summarize(json.loads(results_file.read_text()))
        return
    if not arguments.run:
        parser.error("Pass --run to send requests to Ollama, or --summary to read saved results")

    prepare_workspace()
    base_prompt = files("agents.coding").joinpath("system_prompt.md").read_text(encoding="utf-8")
    system_prompt = build_system_prompt(base_prompt, workspace=WORKSPACE)
    system_prompt += permission_instructions(PermissionMode.READ_ONLY)

    ollama_chat.read_status = recording_read_status(ollama_chat.read_status)
    loop_module.call_model = tagging_call_model(loop_module.call_model)

    plan = []
    for round_number in range(1, ROUNDS + 1):
        for name in QUESTIONS:
            # Alternate which arm goes first, so a warm cache doesn't favor one arm
            arms = ["direct", "explore"] if round_number % 2 else ["explore", "direct"]
            for arm in arms:
                plan.append((name, arm, round_number))
    if arguments.only:
        name, arm = arguments.only.split(":")
        plan = [(name, arm, 1)]
        results_file = RESULTS / f"only-{name}-{arm}.json"

    results = []
    for name, arm, round_number in plan:
        result = run_once(name, arm, round_number, system_prompt)
        results.append(result)
        RESULTS.mkdir(parents=True, exist_ok=True)
        results_file.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        summarize([result])


if __name__ == "__main__":
    main()
