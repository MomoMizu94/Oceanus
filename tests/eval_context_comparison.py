"""Measure local Qwen context capacity without changing Oceanus settings"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import threading
import time
from urllib.request import Request, urlopen


MODEL = "qwen3.8:27b-q4_K_M"
ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "tests/eval_workspaces/q4-context-20261104"
SYSTEM = "Read the supplied records carefully. Answer using only those records."


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def api(endpoint, payload=None):
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
    request = Request(
        "http://127.0.0.1:11434/api/" + endpoint,
        data=body, headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        return json.load(response)


def gpu_snapshot():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    total, used, utilization = map(int, result.stdout.strip().split(","))
    return {"time": time.time(), "total_mib": total,
            "used_mib": used, "utilization_percent": utilization}


def sample_gpu(stop, samples, errors):
    while not stop.is_set():
        try:
            samples.append(gpu_snapshot())
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            errors.append(str(error))
        stop.wait(1)


def fixture(row_count, seed):
    generator = random.Random(seed)
    positions = [row_count // 20, row_count // 3,
                 row_count * 2 // 3, row_count * 19 // 20]
    targets = {}
    rows = []
    for index in range(row_count):
        timeout = generator.randint(10, 99)
        retries = generator.randint(1, 9)
        marker = generator.choice(["amber", "birch", "cedar", "dawn", "elm"])
        marker += "-" + str(generator.randint(1000, 9999))
        name = f"module_{index:05d}"
        rows.append(f"{name}: timeout={timeout}; retries={retries}; marker={marker}")
        if index in positions:
            targets[name] = {"timeout": timeout, "marker": marker}
    expected = {"markers": {}, "timeout_sum": 0}
    for name, record in targets.items():
        expected["markers"][name] = record["marker"]
        expected["timeout_sum"] += record["timeout"]
    # Vary the first text too, so different trials cannot reuse a long prefix
    prompt = f"Record set {seed}. Every line describes a different module.\n"
    prompt += "\n".join(rows)
    prompt += "\n\nFor these modules: " + ", ".join(targets) + ".\n"
    prompt += ('Return only a JSON object with "markers" mapping each requested '
               'module to its marker, and "timeout_sum" containing the sum of '
               'their timeouts. Do not include any other modules.\n')
    return prompt, expected


def score(content, expected):
    candidate = content.strip()
    if candidate.startswith("```json\n") and candidate.endswith("```"):
        candidate = candidate[8:-3].strip()
    elif candidate.startswith("```\n") and candidate.endswith("```"):
        candidate = candidate[4:-3].strip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return {"passed": False, "parse_error": True}
    return {"passed": parsed == expected, "parsed": parsed}


def run(name, context, rows, seed, *, thinking=None, batch=BATCH, case=None):
    batch.mkdir(exist_ok=True)
    directory = batch / name
    directory.mkdir()  # Refuse to replace an earlier measurement
    if case is None:
        prompt, expected = fixture(rows, seed)
    else:
        prompt, expected = case
    options = {"num_ctx": context, "num_predict": 4096, "seed": seed,
               "temperature": 1, "top_k": 20, "top_p": 0.95,
               "min_p": 0, "repeat_penalty": 1, "presence_penalty": 0}
    payload = {"model": MODEL, "stream": False, "keep_alive": "10m",
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": prompt}],
               "options": options}
    if thinking is not None:
        payload["think"] = thinking
    save(directory / "request.json", payload)
    save(directory / "expected.json", expected)
    save(directory / "before.json", {"ps": api("ps"), "gpu": gpu_snapshot()})
    samples = []
    errors = []
    stop = threading.Event()
    monitor = threading.Thread(target=sample_gpu, args=(stop, samples, errors))
    monitor.start()
    started = time.monotonic()
    try:
        reply = api("chat", payload)
        seconds = time.monotonic() - started
        save(directory / "reply.json", reply)
    finally:
        stop.set()
        monitor.join(timeout=12)
        save(directory / "gpu-samples.json", {"samples": samples, "errors": errors})
    after = {"ps": api("ps"), "gpu": gpu_snapshot()}
    save(directory / "after.json", after)
    review = score(reply["message"]["content"], expected)
    prompt_tokens = reply["prompt_eval_count"]
    output_tokens = reply["eval_count"]
    review.update({
        "name": name, "context": context, "rows": rows, "seed": seed,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "request_seconds": seconds,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": reply.get("prompt_eval_cached_count"),
        "output_tokens": output_tokens,
        "load_seconds": reply["load_duration"] / 1e9,
        "prefill_seconds": reply["prompt_eval_duration"] / 1e9,
        "decode_seconds": reply["eval_duration"] / 1e9,
        "done_reason": reply.get("done_reason"),
        "thinking": thinking,
        "thinking_characters": len(reply["message"].get("thinking", "")),
        "sampled_peak_gpu_mib": max(sample["used_mib"] for sample in samples),
        "full_output_budget_fits": prompt_tokens + 4096 <= context,
    })
    # Only compare inputs that leave room for the unchanged output allowance
    review["passed"] = (review["passed"] and review["full_output_budget_fits"]
                        and reply.get("done_reason") == "stop")
    save(directory / "review.json", review)
    print(json.dumps(review), flush=True)
    for model in after["ps"]["models"]:
        if model["name"] == MODEL:
            if model["context_length"] != context:
                raise RuntimeError("Ollama did not use the requested context")
            if model["size_vram"] < model["size"]:
                raise RuntimeError("CPU offload detected; inspect before continuing")
            break
    else:
        raise RuntimeError("Model is missing from the residency snapshot")
    return review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--context", type=int, choices=[32768, 65536], required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    if not 20 <= args.rows <= 2000:
        parser.error("Use between 20 and 2000 rows")
    if Path(args.name).name != args.name:
        parser.error("The trial name must be a single directory name")
    BATCH.mkdir(exist_ok=True)
    if not (BATCH / "metadata.json").exists():
        save(BATCH / "metadata.json", {
            "version": api("version"), "show": api("show", {"model": MODEL}),
            "tags": api("tags"), "before": api("ps"), "gpu": gpu_snapshot(),
            "scope": "Synthetic retrieval and runtime capacity, not coding-task quality",
            "thinking": "model default; unchanged in both conditions",
            "sources": ["https://docs.ollama.com/api/chat",
                        "https://docs.ollama.com/context-length"],
        })
    run(args.name, args.context, args.rows, args.seed)


if __name__ == "__main__":
    main()
