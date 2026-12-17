""" Compare sampling settings using fresh copies of the same coding fixture """

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
from unittest.mock import patch

from tests.eval_context_comparison import api, gpu_snapshot, sample_gpu
from tests.eval_test_runner_trial import save
from tests.eval_tui_metrics import MetricsRecorder
from tests.prepare_large_edit_task import TASK, fixture_files, write_fixture, verify_workspace


ROOT = Path(__file__).resolve().parents[1]
MODEL = "ollama_chat/qwen3.8:27b-q4_K_M"
BATCH = ROOT / "tests/eval_workspaces/q4-temperature-20261111"
TOP_P_BATCH = ROOT / "tests/eval_workspaces/q4-top-p-20261111"
SAMPLING = {"top_k": 20, "top_p": 0.95, "min_p": 0,
            "repeat_penalty": 1, "presence_penalty": 0}


def check_payload(payload, temperature, seed, output_tokens=16_384, *, top_p=None):
    expected = {**SAMPLING, "temperature": temperature, "seed": seed,
                "num_ctx": 98_304, "num_predict": output_tokens}
    if top_p is not None:
        expected["top_p"] = top_p
    if payload.get("model") != MODEL.removeprefix("ollama_chat/"):
        raise ValueError("Unexpected model in the outgoing request")
    if payload.get("think") != "medium":
        raise ValueError("The comparison requires medium thinking")
    effective = {**SAMPLING, **payload.get("options", {})}
    for name, value in expected.items():
        if effective.get(name) != value:
            raise ValueError(f"Unexpected outgoing setting: {name}")


def run_trial(pair, temperature, *, top_p=None, batch=BATCH, case=None, stream=False):
    from agent_core import model_client
    from agent_core.instructions import build_system_prompt
    from agent_core.loop import run_agent
    from agent_core.memory.session import save_session
    from agent_core import ollama_chat

    label = f"temperature-{temperature:.1f}"
    if top_p is not None:
        label = f"top-p-{top_p:.2f}"
    name = f"pair-{pair}-{label}"
    task = TASK
    baseline = fixture_files()
    verify = verify_workspace
    if case is not None:
        name = case["name"]
        task = case["task"]
        baseline = case["files"]
        verify = case["verify"]
    directory = batch / name
    directory.mkdir()
    seed = 4100 + pair
    workspace = directory / "workspace"
    installed = api("show", {"model": MODEL.removeprefix("ollama_chat/")})
    parameters = {}
    for line in installed["parameters"].splitlines():
        key, value = line.split(None, 1)
        parameters[key] = float(value)
    if parameters != {**SAMPLING, "temperature": 1}:
        raise ValueError("Installed sampling defaults changed; stop the comparison")
    save(directory / "model.json", installed)
    write_fixture(workspace, baseline)
    save(directory / "baseline.json", baseline)
    (directory / "task.txt").write_text(task + "\n")
    system = build_system_prompt((ROOT / "agents/coding/system_prompt.md").read_text())
    # Mirror the app: list loadable skills and start with the core tools
    from agent_core.skills import add_skill_catalog
    from agent_core.tools.registry import CORE_TOOLS
    system, skill_loader, _ = add_skill_catalog(system, task, core_tools=CORE_TOOLS)
    (directory / "system_prompt.txt").write_text(system)
    save(directory / "configuration.json", {
        "model": MODEL, "temperature": temperature, "top_p": top_p, "seed": seed,
        "sampling": SAMPLING, "context": 98_304, "output": 16_384,
        "reasoning": "medium", "max_turns": 20,
        "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
    })
    # Warm the model before timing; Ollama may retain other prompt caches
    warmup = api("chat", {
        "model": MODEL.removeprefix("ollama_chat/"), "stream": False,
        "think": False, "keep_alive": "15m",
        "messages": [{"role": "user", "content": f"Warmup {pair} {label}. Say ready."}],
        "options": {"num_ctx": 98_304, "num_predict": 1},
    })
    save(directory / "warmup.json", warmup)
    before = {"ps": api("ps"), "gpu": gpu_snapshot()}
    save(directory / "before.json", before)
    loaded = before["ps"]["models"]
    if len(loaded) != 1 or loaded[0].get("context_length") != 98_304:
        raise ValueError("Expected only Qwen loaded with a 96K context")
    if loaded[0].get("size_vram", 0) < loaded[0].get("size", 1):
        raise ValueError("The model is not fully resident on the GPU")
    recorder = MetricsRecorder(directory / "metrics.json", MODEL, max_turns=20)
    history, active, approvals, progress, native = [], [], [], [], []
    if case is not None and case.get("history") is not None:
        history = case["history"](system, task)
        active = deepcopy(history)
        save(directory / "initial-history.json", history)
    samples, sample_errors = [], []
    stop = threading.Event()
    monitor = threading.Thread(target=sample_gpu, args=(stop, samples, sample_errors))
    original_completion = model_client.completion
    original_post = ollama_chat.post_chat
    original_stream = ollama_chat.open_chat_stream
    expected_output_tokens = 16_384
    # How many replies the loop kept or threw away, and how many pieces streamed
    stream_events = {"kept": 0, "discarded": 0, "thinking": 0, "content": 0}

    def save_request(payload):
        """ Check and save one outgoing request, and return its number """
        check_payload(payload, temperature, seed, expected_output_tokens, top_p=top_p)
        number = len(native) + 1
        save(directory / f"request-{number}.json", payload)
        return number

    def save_native(number, reply):
        """ Save Ollama's own counts for one finished request """
        record = {}
        for key in ("done_reason", "prompt_eval_count", "prompt_eval_cached_count", "eval_count",
                    "load_duration", "total_duration", "prompt_eval_duration", "eval_duration"):
            record[key] = reply.get(key)
        native.append(record)
        save(directory / "native-metrics.json", native)
        print(json.dumps({"request_complete": number, "pair": pair,
                          "temperature": temperature, "top_p": top_p, **record}), flush=True)

    def post(base_url, payload, timeout_seconds):
        # Every plain Ollama chat request passes here, so record it and its native metrics
        number = save_request(payload)
        raw_text = original_post(base_url, payload, timeout_seconds)
        save_native(number, json.loads(raw_text))
        return raw_text

    def stream_post(base_url, payload, timeout_seconds, should_cancel=None):
        # Every streamed request passes here instead. Compaction always streams.
        number = save_request(payload)
        last_line = {}
        for line in original_stream(base_url, payload, timeout_seconds, should_cancel):
            chunk = json.loads(line)
            # Only the last line has the stop reason and Ollama's counts
            if chunk.get("done") is True:
                last_line = chunk
            yield line
        save_native(number, last_line)

    def follow_stream(event, text):
        if event == "end":
            stream_events[text] += 1
        elif event in ("thinking", "content"):
            stream_events[event] += 1

    def complete(*args, **options):
        nonlocal expected_output_tokens
        expected_output_tokens = options["max_completion_tokens"]
        if expected_output_tokens not in (4096, 16_384):
            raise ValueError("Unexpected task or compaction output limit")
        options.update(temperature=temperature, seed=seed, keep_alive="15m")
        if top_p is not None:
            options["top_p"] = top_p
        return recorder.measure_completion(original_completion, *args, **options)

    def decide(kind, detail):
        print(json.dumps({"approval": kind, **detail}), flush=True)
        approved = input("Approve this fixture operation? [y/N] ").strip().lower() == "y"
        approvals.append({"kind": kind, **detail, "approved": approved})
        save(directory / "approvals.json", approvals)
        return approved

    def approve_edit(path, diff):
        return decide("edit", {"path": path, "diff": diff})

    def approve_shell(command, cwd):
        return decide("shell", {"command": command, "cwd": cwd})

    def report(message):
        progress.append(message)
        save(directory / "progress.json", progress)
        print(message, flush=True)

    def tool_result(name, result):
        save(directory / "history.json", history)
        print(json.dumps({"tool": name, "result": str(result)[:1200]}), flush=True)

    previous = Path.cwd()
    monitor.start()
    try:
        os.chdir(workspace)
        stream_options = {}
        if stream:
            # The same options the terminal app gives the loop
            stream_options = {"should_cancel": lambda: False, "on_model_stream": follow_stream}
        with patch.object(model_client, "completion", complete), patch.object(ollama_chat, "post_chat", post), \
                patch.object(ollama_chat, "open_chat_stream", stream_post), patch.dict(
            os.environ, {"OCEANUS_OLLAMA_NUM_CTX": "98304", "OCEANUS_MAX_COMPLETION_TOKENS": "16384",
                         "OCEANUS_MAX_REQUEST_CHARS": "512000"},
        ):
            answer = recorder.measure_task(
                run_agent, task, model=MODEL, reasoning="medium", system_prompt=system,
                conversation_history=history, active_messages=active,
                on_progress=report, on_edit_approval=approve_edit, on_approval=approve_shell,
                on_tool_result=tool_result, skill_loader=skill_loader, **stream_options,
            )
        save(directory / "answer.json", {"answer": answer})
        if stream:
            save(directory / "stream-events.json", stream_events)
    finally:
        os.chdir(previous)
        stop.set()
        monitor.join(timeout=12)
        save(directory / "gpu-samples.json", {"samples": samples, "errors": sample_errors})
        save_session(directory / "session.json", history, active_messages=active, workspace=workspace)
        recorder.save()
    save(directory / "after.json", {"ps": api("ps"), "gpu": gpu_snapshot()})
    print(json.dumps({"review_workspace": str(workspace), "answer": answer}), flush=True)
    # Inspect generated code before running the independent checker on the host
    if input("Run independent verification after reviewing the fixture? [y/N] ").strip().lower() != "y":
        raise SystemExit("Verification deferred; result files are preserved")
    review = verify(workspace, baseline)
    save(directory / "review.json", review)
    print(json.dumps({"finished": directory.name, "passed": review["passed"],
                      "requests": len(native), "request_seconds": sum(row["request_seconds"] for row in recorder.report["requests"])}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=int, choices=range(1, 6))
    parser.add_argument("--parameter", choices=("temperature", "top_p"), default="temperature")
    arguments = parser.parse_args()
    batch = BATCH
    values = [1.0, 0.6]
    if arguments.parameter == "top_p":
        batch = TOP_P_BATCH
        values = [0.95, 0.80]
    batch.mkdir(exist_ok=True)
    metadata = batch / "model.json"
    if not metadata.exists():
        save(metadata, api("show", {"model": MODEL.removeprefix("ollama_chat/")}))
        save(batch / "tags.json", api("tags"))
        save(batch / "revision.json", {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()})
    pairs = [arguments.pair] if arguments.pair else range(1, 6)
    for pair in pairs:
        ordered_values = values if pair % 2 else list(reversed(values))
        for value in ordered_values:
            print(json.dumps({"starting_pair": pair, arguments.parameter: value}), flush=True)
            if arguments.parameter == "top_p":
                run_trial(pair, 1.0, top_p=value, batch=batch)
            else:
                run_trial(pair, value, batch=batch)


if __name__ == "__main__":
    main()
