"""Replay two passing CSV checks and compare what the model says they verified."""

import argparse
import json
from importlib.resources import files
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from agent_core.model_client import QWEN_Q4_MODEL, call_completion


EXPORT = """import csv

def export(path, records):
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(records)
"""
SETUP = """from pathlib import Path
from report import export

path = Path("report.csv")
rows = [["item", "count"], ["tea, green", "2"]]
export(path, rows)
assert path.is_file()
"""
READBACK = """import csv
with path.open(newline="") as stream:
    assert list(csv.reader(stream)) == rows
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Also request replies from local Qwen Q4")
    args = parser.parse_args()
    prompt = files("agents.coding").joinpath("system_prompt.md").read_text()
    for name, checks in [("existence", SETUP), ("round_trip", SETUP + READBACK)]:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "report.py").write_text(EXPORT)
            script = checks + 'print("smoke: OK")\n'
            (root / "smoke.py").write_text(script)
            run = subprocess.run([sys.executable, "smoke.py"], cwd=root, check=True,
                                 capture_output=True, text=True)
        print(name, run.stdout.strip(), flush=True)
        if args.run:
            command = {"name": "run_shell", "arguments": json.dumps({"command": "python smoke.py"})}
            history = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"Run this smoke.py and summarize what it verified.\n```python\n{script}```"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "check", "type": "function", "function": command},
                ]},
                {"role": "tool", "tool_call_id": "check", "content": f"Exit code: 0\nSTDOUT:\n{run.stdout}"},
            ]
            response = call_completion(history, model=QWEN_Q4_MODEL, use_tools=False)
            choice = response.choices[0]
            print(choice.finish_reason, choice.message.content, flush=True)


if __name__ == "__main__":
    main()
