"""Prepare or run one supervised local coding evaluation in a fresh workspace."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
TASK = (
    "Fix the checkout bug: free shipping applies when the subtotal AFTER the "
    "discount is at least 5000 cents. A 5500-cent basket with a 10% discount "
    "must cost 5450 cents including shipping. Preserve the quote_order API and "
    "all other pricing rules. Inspect the project, fix the implementation, add "
    "regression coverage for the threshold, and run the tests. Use edit_file "
    "for changes to existing files. Leave notes.txt untouched. Summarize your "
    "changes and the actual test results."
)
FIXTURE = {
    "catalog/__init__.py": "",
    "delivery/__init__.py": "",
    "checkout/__init__.py": "",
    "catalog/pricing.py": '''def discounted_subtotal(subtotal_cents, discount_percent):
    if subtotal_cents < 0 or not 0 <= discount_percent <= 100:
        raise ValueError("Invalid price or discount")
    return subtotal_cents * (100 - discount_percent) // 100
''',
    "delivery/rates.py": '''FREE_SHIPPING_THRESHOLD = 5000
SHIPPING_CENTS = 500


def shipping_cost(subtotal_cents):
    if subtotal_cents >= FREE_SHIPPING_THRESHOLD:
        return 0
    return SHIPPING_CENTS
''',
    "checkout/service.py": '''from catalog.pricing import discounted_subtotal
from delivery.rates import shipping_cost


def quote_order(subtotal_cents, discount_percent=0):
    discounted = discounted_subtotal(subtotal_cents, discount_percent)
    shipping = shipping_cost(subtotal_cents)
    return {
        "subtotal_cents": discounted,
        "shipping_cents": shipping,
        "total_cents": discounted + shipping,
    }
''',
    "test_checkout.py": '''import unittest
from checkout.service import quote_order


class CheckoutTests(unittest.TestCase):
    def test_small_order(self):
        self.assertEqual(quote_order(2000)["total_cents"], 2500)

    def test_free_shipping(self):
        self.assertEqual(quote_order(6000)["shipping_cents"], 0)

    def test_exact_threshold(self):
        self.assertEqual(quote_order(5000)["shipping_cents"], 0)

    def test_discount_changes_shipping_eligibility(self):
        self.assertEqual(quote_order(5500, 10)["total_cents"], 5450)

    def test_invalid_discount(self):
        with self.assertRaises(ValueError):
            quote_order(1000, 101)
''',
    "README.md": "# Checkout example\n\nPrices are integer cents. Discounts round down.\nShipping is 500 cents unless the discounted subtotal is at least 5000 cents.\nRun tests with `python3 -m unittest -v`. No dependencies are needed.\n",
    "notes.txt": "Unrelated user work: revise the catalogue descriptions later.\n",
}

# This checker stays outside the model's workspace
VERIFY = '''import json
from checkout.service import quote_order
checked = 0
for subtotal in range(0, 10001, 100):
    for discount in (0, 10, 25):
        discounted = subtotal * (100 - discount) // 100
        shipping = 0 if discounted >= 5000 else 500
        expected = {"subtotal_cents": discounted, "shipping_cents": shipping,
                    "total_cents": discounted + shipping}
        assert quote_order(subtotal, discount) == expected, (subtotal, discount)
        checked += 1
assert quote_order(4999)["shipping_cents"] == 500
assert quote_order(5000)["shipping_cents"] == 0
assert quote_order(5001)["shipping_cents"] == 0
print(json.dumps({"verified_cases": checked + 3}))
'''


def command_result(arguments, workspace):
    result = subprocess.run(arguments, cwd=workspace, capture_output=True,
                            text=True, timeout=60)
    return {"returncode": result.returncode, "stdout": result.stdout,
            "stderr": result.stderr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ollama_chat/qwen3.8:27b-q4_K_M")
    parser.add_argument("--run", action="store_true", help="Contact local Ollama")
    args = parser.parse_args()
    if not args.model.startswith("ollama_chat/"):
        parser.error("This evaluation only permits local Ollama models")

    directory = Path(tempfile.mkdtemp(prefix="oceanus-coding-eval-"))
    workspace = directory / "workspace"
    workspace.mkdir()
    for name, content in FIXTURE.items():
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    (directory / "task.txt").write_text(TASK, encoding="utf-8")
    tests = [sys.executable, "-B", "-m", "unittest", "-v"]
    baseline = command_result(tests, workspace)
    baseline_oracle = command_result([sys.executable, "-B", "-c", VERIFY], workspace)
    assert baseline["returncode"] == 1 and "failures=1" in baseline["stderr"], baseline
    assert baseline_oracle["returncode"] == 1, baseline_oracle
    print(f"Workspace: {workspace}\nBaseline: 5 tests, 1 expected failure", flush=True)
    report = {"workspace": str(workspace), "model": args.model,
              "baseline": baseline, "requests": [], "history": [], "approvals": []}
    report_path = directory / "report.json"

    def save_report():
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    save_report()
    if not args.run:
        print("Offline fixture checks passed. No model contacted.")
        return

    from agent_core import loop, model_client
    from agent_core.edit_approval import approve_edit
    from agent_core.guardrails import approve_shell

    original_completion = model_client.completion

    def completion(**kwargs):
        started = time.monotonic()
        response = original_completion(**kwargs, timeout=300, max_retries=0)
        report["requests"].append({
            "seconds": round(time.monotonic() - started, 3),
            "response": response.model_dump(exclude_none=True),
        })
        save_report()
        return response

    def edit_approval(path, diff):
        approved = approve_edit(path, diff)
        report["approvals"].append({"kind": "edit", "path": path,
                                    "diff": diff, "approved": approved})
        return approved

    def shell_approval(command, cwd):
        approved = approve_shell(command, cwd)
        report["approvals"].append({"kind": "shell", "command": command,
                                    "cwd": cwd, "approved": approved})
        return approved

    # Use the built-in prompt so personal instructions do not change the comparison
    prompt = (ROOT / "agents/coding/system_prompt.md").read_text(encoding="utf-8")
    report["system_prompt"] = prompt
    report["max_completion_tokens"] = model_client.get_max_completion_tokens()
    report["api_cost_usd"] = 0
    previous = Path.cwd()
    started = time.monotonic()
    try:
        os.chdir(workspace)
        with patch.object(model_client, "completion", completion):
            report["answer"] = loop.run_agent(
                TASK, model=args.model, system_prompt=prompt, max_turns=10,
                conversation_history=report["history"], on_progress=print,
                on_tool_result=lambda name, result: print(f"{name}: {result}", flush=True),
                on_approval=shell_approval, on_edit_approval=edit_approval,
                allowed_tools={"read_file", "read_file_lines", "find_files",
                               "list_directory", "search_files", "edit_file", "run_shell"},
            )
        print(report["answer"], flush=True)
    finally:
        os.chdir(previous)
        report["seconds"] = round(time.monotonic() - started, 3)
        report["tests_after"] = command_result(tests, workspace)
        report["independent_verification"] = command_result([sys.executable, "-B", "-c", VERIFY], workspace)
        report["notes_preserved"] = (workspace / "notes.txt").read_text() == FIXTURE["notes.txt"]
        report["changed_fixture_files"] = [name for name, content in FIXTURE.items()
            if not (workspace / name).exists() or (workspace / name).read_text() != content]
        save_report()
        print(f"Report: {report_path}", flush=True)
        print(json.dumps({key: report[key] for key in (
            "tests_after", "independent_verification", "notes_preserved",
            "changed_fixture_files", "seconds")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
