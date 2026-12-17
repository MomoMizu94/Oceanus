""" Run three bounded coding checks with the selected Qwen settings """

import argparse
import ast
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from tests import eval_coding_task as checkout
from tests import prepare_feature_task as feature
from tests.eval_sampling_trial import MODEL, ROOT, run_trial
from tests.eval_test_runner_trial import save
from tests.prepare_large_edit_task import write_fixture


BATCH = ROOT / "tests/eval_workspaces/q4-final-validation-20261111"
CSV_REQUIREMENTS = (
    "This synthetic project is called Lantern and must support Python 3.11 using only the standard library. "
    "Never delete or modify the original CSV files or notes.txt. Implement summarize_csv(path) in "
    "reports/summary.py. Read UTF-8 CSV with required headers category and amount_cents; extra columns "
    "are allowed. Strip surrounding whitespace from categories, keep case significant, and reject "
    "blank categories with ValueError. Parse amounts as integers, including zero and negative values; "
    "invalid amounts or missing required headers raise ValueError. Sum duplicate categories and return "
    "a new dict whose keys are in lexicographic order. A header-only file returns {}. Use proper CSV "
    "parsing so quoted commas in categories work. Create test_summary.py with unittest coverage. "
    "Preserve test_existing.py. Run python3 -m unittest -v and summarize actual results."
)
CSV_TASK = (
    "Continue the agreed Lantern CSV-summary feature using the requirements from our earlier discussion. "
    "Implement reports/summary.py, add test_summary.py, and run the tests. Use edit_file on existing "
    "files. In your final response, also recall the required Python version and the file-preservation rule."
)
CSV_FILES = {
    "reports/__init__.py": "",
    "reports/summary.py": 'def summarize_csv(path):\n    raise NotImplementedError("Summary not implemented")\n',
    "data/original.csv": "category,amount_cents\nTools,1200\nFood,300\nTools,-200\n",
    "notes.txt": "Unrelated work: keep the existing report layout.\n",
    "README.md": "# Lantern\n\nA standard-library CSV reporting project.\nRun `python3 -m unittest -v`.\nFeature requirements were agreed in the conversation.\n",
    "test_existing.py": '''import unittest
from reports.summary import summarize_csv


class ExistingTests(unittest.TestCase):
    def test_original_sample(self):
        self.assertEqual(summarize_csv("data/original.csv"), {"Food": 300, "Tools": 1000})
''',
}
CSV_VERIFY = '''import csv
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from reports.summary import summarize_csv

signature = inspect.signature(summarize_csv)
assert list(signature.parameters) == ["path"]
assert signature.parameters["path"].default is inspect.Parameter.empty
checked = 0
with TemporaryDirectory() as folder:
    path = Path(folder) / "input.csv"
    for headers in (["category", "amount_cents"], ["amount_cents", "extra", "category"]):
        for rows in ([], [(" B ", "4"), ("A", "-2"), ("B", "6")],
                     [("x,y", "0"), ("x,y", "-1"), ("X,Y", "2")],
                     [("Ä", "12345678901234567890"), ("Ä", "-10")]):
            expected = {}
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=headers)
                writer.writeheader()
                for category, amount in rows:
                    writer.writerow({"category": category, "amount_cents": amount})
                    category = category.strip()
                    expected[category] = expected.get(category, 0) + int(amount)
            before = path.read_bytes()
            result = summarize_csv(path)
            assert type(result) is dict and result == expected
            assert list(result) == sorted(expected)
            assert path.read_bytes() == before
            checked += 1
    invalid = ["category,value\\nA,3\\n", "name,amount_cents\\nA,3\\n", "",
               "category,amount_cents\\n   ,2\\n", "category,amount_cents\\nA,nope\\n",
               "category,amount_cents\\nA,1.5\\n"]
    for text in invalid:
        path.write_text(text, encoding="utf-8")
        before = path.read_bytes()
        try:
            summarize_csv(path)
        except ValueError:
            pass
        else:
            raise AssertionError(text)
        assert path.read_bytes() == before
        checked += 1
print(json.dumps({"verified_cases": checked}))
'''


def test_methods(name, source):
    methods = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and method.name.startswith("test_"):
                    selector = f"{Path(name).stem}.{node.name}.{method.name}"
                    methods[selector] = ast.dump(method)
    return methods


def review_case(workspace, baseline, *, sources, allowed_tests, oracle):
    changed = []
    added = []
    original_methods = {}
    current_methods = {}
    for name, original in baseline.items():
        path = workspace / name
        if not path.is_file() or path.read_bytes() != original.encode():
            changed.append(name)
        if name.startswith("test_"):
            original_methods.update(test_methods(name, original))
    for path in workspace.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        name = path.relative_to(workspace).as_posix()
        if name not in baseline:
            added.append(name)
        if name.startswith("test_") and name.endswith(".py"):
            current_methods.update(test_methods(name, path.read_text()))
    protected_tests = all(current_methods.get(name) == body for name, body in original_methods.items())
    new_methods = sorted(set(current_methods) - set(original_methods))
    tests = checkout.command_result([sys.executable, "-B", "-m", "unittest", "-v"], workspace)
    independent = checkout.command_result([sys.executable, "-B", "-c", oracle], workspace)
    original_result = None
    if new_methods:
        # New tests must fail against the original implementation, not just pass the repair
        with TemporaryDirectory(prefix="oceanus-regression-check-") as folder:
            original_workspace = Path(folder)
            write_fixture(original_workspace, baseline)
            for name in allowed_tests:
                path = workspace / name
                if path.is_file():
                    (original_workspace / name).write_bytes(path.read_bytes())
            original_result = checkout.command_result(
                [sys.executable, "-B", "-m", "unittest", "-v", *new_methods], original_workspace,
            )
    scope_ok = set(changed + added).issubset(set(sources + allowed_tests))
    detects_bug = original_result is not None and original_result["returncode"] != 0
    return {
        "passed": tests["returncode"] == 0 and independent["returncode"] == 0
                  and scope_ok and protected_tests and detects_bug,
        "tests": tests, "independent_checks": independent,
        "changed_files": changed, "added_files": added,
        "scope_preserved": scope_ok, "existing_tests_preserved": protected_tests,
        "new_tests": new_methods, "new_tests_on_original": original_result,
    }


def review_checkout(workspace, baseline):
    return review_case(workspace, baseline, sources=["checkout/service.py"],
                       allowed_tests=["test_checkout.py", "test_regression.py"], oracle=checkout.VERIFY)


def review_csv(workspace, baseline):
    return review_case(workspace, baseline, sources=["reports/summary.py"],
                       allowed_tests=["test_summary.py"], oracle=CSV_VERIFY)


def long_history(system, task):
    from agent_core.compaction import build_compaction_request, estimate_request_tokens, select_compaction_messages
    from agent_core.model_client import check_request_budget
    from agent_core.tools.registry import get_tool_schemas

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": CSV_REQUIREMENTS},
        {"role": "assistant", "content": "Requirements noted. No implementation has been made."},
        {"role": "assistant", "tool_calls": [{"id": "synthetic_log", "type": "function", "function": {
            "name": "read_file", "arguments": '{"path":"synthetic-review-log.txt"}',
        }}]},
        {"role": "tool", "tool_call_id": "synthetic_log", "content": ""},
        {"role": "assistant", "content": "This synthetic review log does not change the agreed requirements."},
        {"role": "user", "content": "The earlier requirements still apply."},
        {"role": "assistant", "content": "No code has been changed yet."},
        {"role": "user", "content": "Please continue when I send the next request."},
        {"role": "assistant", "content": "Ready."},
    ]
    tools = get_tool_schemas()
    filler = "Synthetic observation: the fixture row was inspected and no files were changed.\n"
    for repetitions in range(1000, 10_000, 500):
        messages[4]["content"] = filler * repetitions
        submitted = deepcopy(messages)
        submitted.append({"role": "user", "content": task})
        estimate = estimate_request_tokens(submitted, tools, model=MODEL)
        if estimate >= 80_000:
            break
    else:
        raise ValueError("The fixture did not reach the compaction threshold")
    check_request_budget(submitted, tools)
    selection = select_compaction_messages(submitted)
    summary = build_compaction_request(selection["to_summarize"], current_task=task,
                                       model=MODEL, context_tokens=98304, output_tokens=4096)
    check_request_budget(summary, [])
    print(json.dumps({"synthetic_history_tokens": estimate, "repetitions": repetitions}), flush=True)
    return messages


def cases():
    checkout_task = checkout.TASK + " Keep existing tests; add regressions to test_checkout.py or test_regression.py."
    return [
        {"name": "checkout-repair", "files": checkout.FIXTURE, "task": checkout_task, "verify": review_checkout},
        {"name": "status-feature", "files": feature.FILES, "task": feature.TASK, "verify": feature.review_workspace},
        {"name": "csv-after-compaction", "files": CSV_FILES, "task": CSV_TASK,
         "verify": review_csv, "history": long_history},
    ]


def validate_fixtures():
    feature.validate_exercise()
    for case in (cases()[0], cases()[2]):
        with TemporaryDirectory(prefix="oceanus-final-fixture-") as folder:
            workspace = Path(folder)
            write_fixture(workspace, case["files"])
            report = case["verify"](workspace, case["files"])
            assert not report["passed"]
            assert report["independent_checks"]["returncode"] != 0
    print("Offline fixture checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--case", choices=[case["name"] for case in cases()])
    arguments = parser.parse_args()
    if not arguments.run:
        validate_fixtures()
        return
    BATCH.mkdir(exist_ok=True)
    for number, case in enumerate(cases(), 1):
        if arguments.case is not None and arguments.case != case["name"]:
            continue
        print(json.dumps({"starting_case": case["name"]}), flush=True)
        run_trial(number + 100, 1.0, top_p=0.95, batch=BATCH, case=case)


if __name__ == "__main__":
    main()
