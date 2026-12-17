"""Compare Qwen thinking levels on retrieval and short code tracing problems"""

import inspect
import json
import random
from statistics import mean, median

from tests.eval_context_comparison import (
    MODEL, ROOT, api, fixture, gpu_snapshot, run, save,
)


BATCH = ROOT / "tests/eval_workspaces/q4-thinking-64k-20261104"
LEVELS = [False, "low", "medium", "xhigh"]


def apply_transfers(starting_balances, events):
    balances = starting_balances.copy()
    seen = set()
    applied = []
    rejected = []
    for event_id, source, destination, amount in events:
        if event_id in seen:
            rejected.append(event_id)
            continue
        if source not in balances or destination not in balances:
            rejected.append(event_id)
            continue
        if source == destination or amount <= 0 or balances[source] < amount:
            rejected.append(event_id)
            continue
        balances[source] -= amount
        balances[destination] += amount
        seen.add(event_id)
        applied.append(event_id)
    return {"balances": balances, "applied": applied, "rejected": rejected}


def trace_fixture(seed):
    generator = random.Random(seed)
    balances = {"alba": generator.randint(100, 150),
                "birch": generator.randint(60, 90),
                "cedar": generator.randint(30, 60)}
    first = generator.randint(25, 40)
    retry = generator.randint(60, 90)
    funding = generator.randint(30, 45)
    events = [
        ["A", "alba", "birch", first],
        ["B", "cedar", "alba", retry],
        ["C", "birch", "cedar", funding],
        ["B", "cedar", "alba", retry],
        ["A", "birch", "alba", 5],
        ["D", "missing", "alba", 10],
        ["E", "alba", "cedar", 0],
        ["F", "alba", "alba", 10],
        ["G", "birch", "alba", generator.randint(15, 25)],
        ["H", "cedar", "birch", generator.randint(10, 15)],
        ["D", "alba", "birch", 10],
        ["I", "birch", "cedar", balances["birch"]],
        ["G", "birch", "cedar", 5],
        ["J", "cedar", "alba", -5],
    ]
    prompt = f"Python tracing case {seed}. Work out the exact return value.\n"
    prompt += "```python\n" + inspect.getsource(apply_transfers) + "```\n"
    prompt += "starting_balances = " + repr(balances) + "\n"
    prompt += "events = " + repr(events) + "\n"
    prompt += ("Return only the result of apply_transfers(starting_balances, events) "
               "as JSON. Preserve the order of both lists. You have no execution tools.")
    expected = apply_transfers(balances, events)
    return prompt, expected


def summarize():
    report = {"model": MODEL, "context": 65536, "groups": {}}
    for level in LEVELS:
        label = "off" if level is False else level
        for task in ("retrieval", "trace"):
            records = []
            for number in range(1, 6):
                path = BATCH / f"{task}-{label}-{number}" / "review.json"
                records.append(json.loads(path.read_text()))
            times = [record["request_seconds"] for record in records]
            report["groups"][f"{task}-{label}"] = {
                "passed": sum(record["passed"] for record in records),
                "count": len(records),
                "mean_seconds": mean(times), "median_seconds": median(times),
                "min_seconds": min(times), "max_seconds": max(times),
                "mean_generation_seconds": mean(record["decode_seconds"] for record in records),
                "median_generation_seconds": median(record["decode_seconds"] for record in records),
                "mean_prefill_seconds": mean(record["prefill_seconds"] for record in records),
                "cached_tokens_per_run": [record["cached_tokens"] for record in records],
                "mean_output_tokens": mean(record["output_tokens"] for record in records),
                "output_limit_hits": sum(record["done_reason"] == "length" for record in records),
                "runs": records,
            }
    report["limitations"] = [
        "Five seeded variants per task and level; synthetic tasks, not agent coding evaluations",
        "The same 4096 output allowance applies to every level; truncations count as failures",
        "Thinking settings can change rendered prompt tokens despite identical message text",
        "Output tokens include thinking; character counts are not token counts",
        "Ollama reused prompt caches unevenly; compare generation time, not total request latency, across levels",
    ]
    save(BATCH / "summary.json", report)
    for group, values in report["groups"].items():
        print(group, {key: value for key, value in values.items() if key != "runs"})


def main():
    BATCH.mkdir()  # Keep earlier experiments intact if this command is repeated
    before = api("ps")
    if before["models"]:
        raise RuntimeError("Ollama is already in use; inspect before benchmarking")
    show = api("show", {"model": MODEL})
    if show["thinking"]["values"] != LEVELS:
        raise RuntimeError("Supported thinking levels changed")
    save(BATCH / "metadata.json", {
        "version": api("version"), "show": show, "before": before,
        "tags": api("tags"), "gpu": gpu_snapshot(),
        "design": {"context": 65536, "seeds": list(range(100, 105)),
                   "levels": LEVELS, "retrieval_rows": 900,
                   "order": "Rotate level order each round, alternate retrieval and trace",
                   "output_cap": 4096, "warmup_excluded": True,
                   "sources": ["https://docs.ollama.com/api/chat"]},
    })
    try:
        run("warmup", 65536, 20, 90, thinking="medium", batch=BATCH)
        for number, seed in enumerate(range(100, 105), 1):
            offset = (number - 1) % len(LEVELS)
            order = LEVELS[offset:] + LEVELS[:offset]
            for level in order:
                label = "off" if level is False else level
                run(f"retrieval-{label}-{number}", 65536, 900, seed,
                    thinking=level, batch=BATCH, case=fixture(900, seed))
                run(f"trace-{label}-{number}", 65536, 0, seed,
                    thinking=level, batch=BATCH, case=trace_fixture(seed))
        summarize()
    finally:
        # The model was initially unloaded, so release this experiment's memory
        reply = api("generate", {"model": MODEL, "keep_alive": 0})
        save(BATCH / "cleanup.json", {"unload_reply": reply, "ps": api("ps")})


if __name__ == "__main__":
    main()
