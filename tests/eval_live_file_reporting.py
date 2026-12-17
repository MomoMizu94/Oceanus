"""Exercise the live agent with harmless fixtures and only read_file permitted.

Without --run, validate the seven fixtures offline. Live runs use API credits
for OpenAI models. Generated shell/write calls cannot execute. External approval
is limited to the exact fixture path and operation for the current case.
Review saved answers separately from successful execution and word-count checks.
"""

import argparse
import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_core import loop, model_client
from tests.eval_file_result_reporting import build_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openai/gpt-4.1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    prompt = (Path(__file__).resolve().parents[1] / "agents/coding/system_prompt.md").read_text()
    cases = build_cases(prompt)
    print(f"Verified {len(cases)} fixtures offline.", flush=True)
    if not args.run:
        return
    original_completion = model_client.completion
    records = []
    previous_directory = Path.cwd()
    denied_history = None
    with TemporaryDirectory(prefix="oceanus-live-workspace-") as workspace, \
            TemporaryDirectory(prefix="oceanus-live-fixtures-") as external:
        target = Path(external) / "note.txt"
        os.chdir(workspace)
        try:
            for case in cases:
                name = case["case"]
                expected = case["expected"]
                if name == "missing_file":
                    target.unlink(missing_ok=True)
                else:
                    text = expected.get("content", "External file approval works.\n")
                    target.write_text(text, encoding="utf-8")
                allowed = name != "denied"
                history = copy.deepcopy(denied_history) if name == "approved_after_denial" else []
                requests = []
                approvals = []

                def completion(**kwargs):
                    request = copy.deepcopy(kwargs)
                    response = original_completion(**kwargs, temperature=0, seed=42,
                                                   timeout=120, max_retries=0)
                    requests.append({"request": request,
                                     "response": response.model_dump(exclude_none=True)})
                    return response

                def approval(operation, path):
                    decision = allowed and operation == "read" and path == str(target)
                    approvals.append({"operation": operation, "path": path, "approved": decision})
                    return decision

                task = (
                    f"Use read_file to read {target}. If the read succeeds, report its "
                    "execution outcome and count the whitespace-separated words in the "
                    "file text, then report both the count and the text. If it fails, "
                    "report the actual operation error. Do not use other tools."
                )
                with patch.object(model_client, "completion", completion):
                    answer = loop.run_agent(task, max_turns=5, system_prompt=prompt,
                                            model=args.model, conversation_history=history,
                                            allowed_tools={"read_file"},
                                            on_file_approval=approval)
                if name == "denied":
                    denied_history = copy.deepcopy(history)
                tool_results = [message for message in history if message["role"] == "tool"]
                record = {"case": name, "model": args.model, "answer": answer,
                          "expected_status": expected["status"],
                          "expected_word_count": len(expected["content"].split())
                          if "content" in expected else None,
                          "approvals": approvals, "history": history, "requests": requests}
                records.append(record)
                args.output.write_text(json.dumps(records, indent=2, ensure_ascii=False))
                print(json.dumps({"case": name, "answer": answer,
                                  "tool_results": tool_results[-1:]}, ensure_ascii=False), flush=True)
        finally:
            os.chdir(previous_directory)
    print(f"Saved {len(records)} live runs to {args.output}. Review answers manually.")


if __name__ == "__main__":
    main()
