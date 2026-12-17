""" Summarize the final coding checks without running models or fixture code """

import json
import re

from agent_core.memory.session import load_session_state
from tests.eval_final_validation import BATCH, cases
from tests.eval_sampling_trial import check_payload
from tests.eval_test_runner_trial import save


def read(directory, name):
    return json.loads((directory / name).read_text())


def review_record(directory):
    review = read(directory, "review.json")
    metrics = read(directory, "metrics.json")
    native = read(directory, "native-metrics.json")
    configuration = read(directory, "configuration.json")
    progress = read(directory, "progress.json")
    assert len(metrics["requests"]) == len(native)
    for number, request in enumerate(metrics["requests"], 1):
        payload = read(directory, f"request-{number}.json")
        check_payload(payload, 1.0, configuration["seed"],
                      request["max_completion_tokens"], top_p=0.95)
    test_output = review["tests"]["stdout"] + review["tests"]["stderr"]
    test_count = int(re.search(r"Ran (\d+) tests?", test_output).group(1))
    independent = json.loads(review["independent_checks"]["stdout"])
    session = read(directory, "session.json")
    messages, active, workspace = load_session_state(directory / "session.json")
    assert messages == session["messages"]
    assert active == session["active_messages"]
    assert str(workspace) == str(directory / "workspace")
    gpu = read(directory, "gpu-samples.json")
    return {
        "passed": review["passed"],
        "tests": test_count,
        "independent_cases": independent["verified_cases"],
        "model_turns": sum(line.startswith("This is model turn:") for line in progress),
        "model_requests": len(native),
        "summed_request_seconds": sum(row["request_seconds"] for row in metrics["requests"]),
        "compaction_calls": sum(row["max_completion_tokens"] == 4096 for row in metrics["requests"]),
        "length_stops": sum(row["done_reason"] == "length" for row in native),
        "peak_sampled_gpu_mib": max(row["used_mib"] for row in gpu["samples"]),
        "gpu_sampling_errors": gpu["errors"],
        "session_reload_verified": True,
        "configuration": configuration,
    }


def audit_compaction():
    directory = BATCH / "csv-after-compaction"
    initial = read(directory, "initial-history.json")
    saved = read(directory, "session.json")
    full = saved["messages"]
    active = saved["active_messages"]
    assert full[:len(initial)] == initial
    prefix = "Summary of earlier conversation and completed tool exchanges."
    summaries = []
    for message in active:
        content = message.get("content")
        if isinstance(content, str) and content.startswith(prefix):
            summaries.append(content)
    assert len(summaries) == 1
    assert initial[4] in full and initial[4] not in active
    first = read(directory, "request-1.json")
    assert not first.get("tools")
    assert first["options"]["num_predict"] == 4096
    answer = read(directory, "answer.json")["answer"]
    assert "3.11" in answer and "notes.txt" in answer and "CSV" in answer
    return {
        "original_history_preserved": True,
        "summary_in_active_context_only": summaries[0] not in [row.get("content") for row in full],
        "full_messages": len(full),
        "active_messages": len(active),
        "full_characters": len(json.dumps(full)),
        "active_characters": len(json.dumps(active)),
        "summary_call_had_no_tools": True,
        "final_answer_recalls_version_and_protected_files": True,
    }


def main():
    records = {}
    for case in cases():
        records[case["name"]] = review_record(BATCH / case["name"])
    report = {
        "passed": all(record["passed"] for record in records.values()),
        "cases": records,
        "compaction": audit_compaction(),
        "manual_review": read(BATCH, "manual-review.json"),
        "limitations": [
            "One supervised run per task; not a statistical reliability estimate",
            "Long history was synthetic; detailed requirements were only in older messages",
            "No length stop occurred, so live output recovery was not exercised",
            "Warmup excluded from timing; approval wait time excluded from summed request time",
        ],
    }
    save(BATCH / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
