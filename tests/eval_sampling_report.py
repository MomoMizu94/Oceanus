""" Summarize saved sampling trials without making model requests """

import argparse
import json
from collections import Counter
from statistics import mean, median

from tests.eval_sampling_trial import BATCH, TOP_P_BATCH, SAMPLING, check_payload
from tests.eval_test_runner_trial import save


def read(directory, name):
    return json.loads((directory / name).read_text())


def review_run(directory):
    config = read(directory, "configuration.json")
    metrics = read(directory, "metrics.json")
    native = read(directory, "native-metrics.json")
    review = read(directory, "review.json")
    progress = read(directory, "progress.json")
    session = read(directory, "session.json")
    gpu = read(directory, "gpu-samples.json")
    approvals = read(directory, "approvals.json")
    calls = Counter()
    call_names = {}
    errors = []
    shells = []
    for message in session["messages"]:
        for call in message.get("tool_calls", []):
            name = call["function"]["name"]
            calls[name] += 1
            call_names[call["id"]] = name
        if message["role"] != "tool":
            continue
        # Shell results use plain text; other tools use a JSON status envelope
        if call_names[message["tool_call_id"]] == "run_shell":
            shells.append(message["content"])
        else:
            result = json.loads(message["content"])
            if result["status"] != "success":
                errors.append(result)
    for number, request in enumerate(metrics["requests"], 1):
        payload = read(directory, f"request-{number}.json")
        check_payload(payload, config["temperature"], config["seed"],
                      request["max_completion_tokens"], top_p=config.get("top_p"))
        assert request["request_error_type"] is None
    assert len(native) == len(metrics["requests"])
    assert not metrics["measurement_write_failed"]
    assert config["sampling"] == SAMPLING
    for state in ("before", "after"):
        models = read(directory, f"{state}.json")["ps"]["models"]
        assert len(models) == 1
        assert models[0]["context_length"] == 98304
        assert models[0]["size_vram"] >= models[0]["size"]
    successful_tests = 0
    for result in shells:
        if "Exit code: 0" in result and "Ran 8 tests" in result and "OK" in result:
            successful_tests += 1
        elif not result.startswith("Exit code: 0\n"):
            errors.append({"tool": "run_shell", "content": result})
    cases = None
    if review["independent_checks"]["returncode"] == 0:
        cases = json.loads(review["independent_checks"]["stdout"])["verified_cases"]
    notes = []
    if directory.name == "pair-1-temperature-1.0":
        notes.append("Final answer incorrectly says the whole 60–119-second window was mislabeled; the original integer-boundary bug affected only 60. Code and reported test outcome are correct.")
    if (directory / "manual-review.json").exists():
        notes.extend(read(directory, "manual-review.json")["notes"])
    return {
        "run": directory.name, "pair": int(directory.name.split("-")[1]),
        "temperature": config["temperature"], "seed": config["seed"],
        "top_p": config.get("top_p") if config.get("top_p") is not None else 0.95,
        "passed": review["passed"], "independent_cases": cases,
        "successful_visible_test_runs": successful_tests,
        "approval_count": len(approvals),
        "denied_approvals": sum(not approval["approved"] for approval in approvals),
        "turns": sum(line.startswith("This is model turn:") for line in progress),
        "requests": len(native),
        "request_seconds": sum(row["request_seconds"] for row in metrics["requests"]),
        "generation_seconds": sum(row["eval_duration"] for row in native) / 1e9,
        "prefill_seconds": sum(row["prompt_eval_duration"] for row in native) / 1e9,
        "load_seconds": sum(row["load_duration"] for row in native) / 1e9,
        "input_tokens": sum(row["prompt_eval_count"] for row in native),
        "generated_tokens": sum(row["eval_count"] for row in native),
        "initial_cached_tokens": native[0]["prompt_eval_cached_count"],
        "length_replies": sum(row["done_reason"] == "length" for row in native),
        "compaction_calls": sum(row["max_completion_tokens"] == 4096 for row in metrics["requests"]),
        "tool_errors": errors, "tool_calls": dict(calls),
        "gpu_peak_mib": max(row["used_mib"] for row in gpu["samples"]),
        "gpu_sample_errors": gpu["errors"], "fully_on_gpu_before_and_after": True,
        "task_prompt_hash": metrics["tasks"][0]["prompt_sha256"],
        "system_prompt_hash": config["prompt_sha256"],
        "model_digest": models[0]["digest"], "review_notes": notes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameter", choices=("temperature", "top_p"), default="temperature")
    arguments = parser.parse_args()
    parameter = arguments.parameter
    batch = BATCH
    baseline_value, candidate_value = 1.0, 0.6
    if parameter == "top_p":
        batch = TOP_P_BATCH
        baseline_value, candidate_value = 0.95, 0.80
    runs = []
    for directory in sorted(batch.glob("pair-*")):
        runs.append(review_run(directory))
    assert len(runs) == 10
    for key in ("task_prompt_hash", "system_prompt_hash", "model_digest"):
        assert len({run[key] for run in runs}) == 1, key
    conditions = {}
    for value in (baseline_value, candidate_value):
        group = [run for run in runs if run[parameter] == value]
        assert len(group) == 5
        condition = {"passed": sum(run["passed"] for run in group), "runs": 5}
        for key in ("request_seconds", "generation_seconds", "prefill_seconds", "turns", "generated_tokens", "input_tokens"):
            values = [run[key] for run in group]
            condition[key] = {"mean": mean(values), "median": median(values), "min": min(values), "max": max(values)}
        condition["length_replies"] = sum(run["length_replies"] for run in group)
        condition["tool_errors"] = sum(len(run["tool_errors"]) for run in group)
        conditions[str(value)] = condition
    pairs = []
    for pair in range(1, 6):
        group = {run[parameter]: run for run in runs if run["pair"] == pair}
        pairs.append({
            "pair": pair,
            "candidate_minus_baseline_request_seconds": group[candidate_value]["request_seconds"] - group[baseline_value]["request_seconds"],
            "candidate_minus_baseline_generation_seconds": group[candidate_value]["generation_seconds"] - group[baseline_value]["generation_seconds"],
        })
    fixed_sampling = {**SAMPLING, "temperature": 1.0}
    fixed_sampling.pop(parameter)
    report = {
        "model": "ollama_chat/qwen3.8:27b-q4_K_M", "reasoning": "medium", "context": 98304,
        "output_limit": 16384, "max_turns": 20, "parameter": parameter,
        "fixed_sampling": fixed_sampling,
        "method": [
            "Five fresh identical fixture copies per setting; paired seeds 4101–4105, alternating which setting goes first.",
            "Real Oceanus loop, approvals, sandbox, Oceanus's Ollama client, and Ollama. Codex reviewed edits and shell commands; no coaching or repairs.",
            "Warmup before each trial excluded from measurements. Model loading was negligible during measured requests.",
            "Warmups do not clear all Ollama prompt caches. Each run records its initial cache reuse; generation time is reported separately.",
            "Request seconds sum all completion request times per task, excluding tool execution, approvals, warmups, and independent verification.",
            "Code reviewed before independent host execution; eight visible tests plus 7344 independent cases and unrelated-file preservation checks.",
            "One known simple repair fixture, five seeds per condition. This does not measure general coding quality or difficult-task recovery.",
        ],
        "conditions": conditions, "paired_differences": pairs, "runs": runs,
        "recommendation": "Review correctness, reporting, and timing variation before selecting a default.",
        "product_defaults_changed": False,
    }
    # Keep the reviewed conclusion separate from calculated measurements
    if (batch / "evaluation-review.json").exists():
        evaluation_review = read(batch, "evaluation-review.json")
        report["recommendation"] = evaluation_review["recommendation"]
        report["method"].extend(evaluation_review.get("method_notes", []))
    save(batch / "summary.json", report)
    print(json.dumps(conditions, indent=2))
    print("Peak GPU memory (MiB):", max(run["gpu_peak_mib"] for run in runs))


if __name__ == "__main__":
    main()
