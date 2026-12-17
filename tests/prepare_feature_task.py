"""Prepare a manual feature exercise or review its result without using a model"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from tests.eval_coding_task import command_result
from tests.prepare_large_edit_task import write_fixture


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "tasks/search.py"
NEW_TEST = "test_status_filter.py"
TASK = (
    "Add the optional status filter to filter_tasks in tasks/search.py, following "
    "the full requirements in README.md. Preserve the existing search behavior. "
    "Create test_status_filter.py with unittest coverage for the new feature and "
    "its edge cases; keep all existing tests and notes.txt unchanged. Use "
    "edit_file for existing files. Run python3 -m unittest -v without piping its "
    "output, then summarize your changes and the actual test results."
)
FILES = {
    "tasks/__init__.py": "",
    SOURCE: '''"""Search a list of task records"""


def filter_tasks(tasks, query=""):
    """Return tasks whose titles contain the query, ignoring case"""
    normalized_query = query.casefold()
    matches = []
    for task in tasks:
        title = task["title"].casefold()
        if normalized_query in title:
            matches.append(task)
    return matches
''',
    "test_search.py": '''from copy import deepcopy
import unittest

from tasks.search import filter_tasks


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            {"id": 3, "title": "Write API docs", "status": "todo"},
            {"id": 1, "title": "Fix login", "status": "doing"},
            {"id": 2, "title": "Review docs", "status": "done"},
            {"id": 4, "title": "Straße map", "status": "todo"},
        ]

    def test_case_insensitive_search(self):
        self.assertEqual(filter_tasks(self.tasks, "API"), [self.tasks[0]])

    def test_substring_search(self):
        self.assertEqual(filter_tasks(self.tasks, "log"), [self.tasks[1]])

    def test_default_query_returns_every_task(self):
        self.assertEqual(filter_tasks(self.tasks), self.tasks)

    def test_result_is_a_new_list(self):
        self.assertIsNot(filter_tasks(self.tasks), self.tasks)

    def test_no_match(self):
        self.assertEqual(filter_tasks(self.tasks, "missing"), [])

    def test_input_order_is_preserved(self):
        self.assertEqual(filter_tasks(self.tasks, "docs"), [self.tasks[0], self.tasks[2]])

    def test_unicode_casefold(self):
        self.assertEqual(filter_tasks(self.tasks, "STRASSE"), [self.tasks[3]])

    def test_input_is_unchanged(self):
        before = deepcopy(self.tasks)
        filter_tasks(self.tasks, "docs")
        self.assertEqual(self.tasks, before)
''',
    "notes.txt": "Unrelated user work: keep the existing task colours and layout.\n",
    "README.md": '''# Task search exercise

This practice project uses only the Python standard library.
Run all tests from this directory with `python3 -m unittest -v`.

## Existing behavior

`filter_tasks(tasks, query="")` returns a new list of task dictionaries whose
titles contain the query. Matching uses `casefold()` and preserves input order.
An empty query matches every title. Do not change the input list or its records.
Each record has `id`, `title`, and `status` keys. Callers provide string queries.

## New feature

Extend the signature to `filter_tasks(tasks, query="", *, status=None)`.

- `status=None` keeps the existing behavior, including two-positional-argument calls.
- Exact strings `todo`, `doing`, and `done` select tasks with that status.
- A provided status and a title query must both match the same task.
- Any other status value raises `ValueError`, even when the input list is empty.
  Do not silently accept uppercase names, blank strings, or non-string values.
- Empty input and searches without matches return an empty list.
- Keep the original order and leave the input list and dictionaries unchanged.

For example, if two tasks have titles containing `docs`, one `todo` and one
`done`, searching for `DOCS` with `status="done"` returns only the completed task.

## Scope and tests

Change `tasks/search.py` and create `test_status_filter.py`. Use `unittest`.
Cover every valid status, combined filtering, `None`, empty and unmatched results,
invalid statuses, order preservation, and unchanged input.
Keep `test_search.py`, this README, `tasks/__init__.py`, and `notes.txt` unchanged.
No dependencies or network access are needed.
''',
}


# Run these checks separately from the tests the agent writes
VERIFY = '''from copy import deepcopy
import inspect
import json
from tasks.search import filter_tasks

signature = inspect.signature(filter_tasks)
assert list(signature.parameters) == ["tasks", "query", "status"]
assert signature.parameters["query"].default == ""
assert signature.parameters["status"].kind == inspect.Parameter.KEYWORD_ONLY
assert signature.parameters["status"].default is None
records = [
    {"id": 9, "title": "API docs", "status": "todo"},
    {"id": 2, "title": "Review DOCS", "status": "done"},
    {"id": 7, "title": "Login bug", "status": "doing"},
    {"id": 5, "title": "Draft docs", "status": "doing"},
    {"id": 1, "title": "Straße map", "status": "todo"},
]
checked = 0
for tasks in ([], records, list(reversed(records))):
    for query in ("", "docs", "DOCS", "LOGIN", "STRASSE", "missing"):
        for status in (None, "todo", "doing", "done"):
            before = deepcopy(tasks)
            expected = []
            for task in tasks:
                if query.casefold() not in task["title"].casefold():
                    continue
                if status is not None and task["status"] != status:
                    continue
                expected.append(task)
            result = filter_tasks(tasks, query, status=status)
            assert result == expected, (query, status, expected, result)
            assert isinstance(result, list) and result is not tasks
            assert tasks == before, "Input was changed"
            checked += 1
for tasks in ([], records):
    for status in ("", "blocked", "DONE", 1, False, [], {}):
        before = deepcopy(tasks)
        try:
            filter_tasks(tasks, status=status)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted invalid status: {status!r}")
        assert tasks == before
        checked += 1
print(json.dumps({"verified_cases": checked}))
'''


def run_tests(workspace):
    return command_result([sys.executable, "-B", "-m", "unittest", "-v"], workspace)


def review_workspace(workspace, baseline):
    changed = []
    for name, original in baseline.items():
        path = workspace / name
        if not path.exists() or path.read_bytes() != original.encode("utf-8"):
            changed.append(name)
    added = []
    for path in workspace.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            name = path.relative_to(workspace).as_posix()
            if name not in baseline:
                added.append(name)

    tests = run_tests(workspace)
    independent = command_result([sys.executable, "-B", "-c", VERIFY], workspace)
    new_tests_on_original = None
    new_test = workspace / NEW_TEST
    if new_test.is_file():
        # The new tests should expose the feature's absence in the original code
        with TemporaryDirectory(prefix="oceanus-feature-test-review-") as temporary:
            original = Path(temporary)
            write_fixture(original, baseline)
            (original / NEW_TEST).write_bytes(new_test.read_bytes())
            new_tests_on_original = command_result(
                [sys.executable, "-B", "-m", "unittest", "-v", "test_status_filter"], original
            )

    preserved = all(name == SOURCE for name in changed)
    tests_detect_missing_feature = (
        new_tests_on_original is not None
        and new_tests_on_original["returncode"] != 0
    )
    passed = (
        tests["returncode"] == 0 and independent["returncode"] == 0
        and preserved and sorted(added) == [NEW_TEST] and tests_detect_missing_feature
    )
    return {
        "passed": passed,
        "tests": tests,
        "independent_checks": independent,
        "changed_files": changed,
        "added_files": sorted(added),
        "other_files_preserved": preserved,
        "new_tests_on_original": new_tests_on_original,
        "new_tests_detect_missing_feature": tests_detect_missing_feature,
        "note": "Review the new tests and session manually before grading task quality",
    }


def validate_exercise():
    # Validate the exercise in a disposable copy; keep the user's starter code intact
    with TemporaryDirectory(prefix="oceanus-feature-validation-") as temporary:
        workspace = Path(temporary)
        write_fixture(workspace, FILES)
        baseline = run_tests(workspace)
        assert baseline["returncode"] == 0 and "Ran 8 tests" in baseline["stderr"], baseline
        missing = command_result([sys.executable, "-B", "-c", VERIFY], workspace)
        assert missing["returncode"] != 0, missing
        before = review_workspace(workspace, FILES)
        assert not before["passed"], before

        implementation = '''def filter_tasks(tasks, query="", *, status=None):
    if status is not None and status not in ("todo", "doing", "done"):
        raise ValueError("Unknown status")
    matches = []
    for task in tasks:
        if query.casefold() not in task["title"].casefold():
            continue
        if status is not None and task["status"] != status:
            continue
        matches.append(task)
    return matches
'''
        target = workspace / SOURCE
        target.write_text(implementation, encoding="utf-8")
        assert not review_workspace(workspace, FILES)["passed"], "Missing new tests accepted"
        reference_tests = '''from copy import deepcopy
import unittest
from tasks.search import filter_tasks


class StatusTests(unittest.TestCase):
    def test_combined_filters_preserve_input(self):
        tasks = [{"title": "Docs", "status": "todo"},
                 {"title": "Code", "status": "todo"},
                 {"title": "Docs", "status": "done"}]
        before = deepcopy(tasks)
        self.assertEqual(filter_tasks(tasks, "DOCS", status="todo"), [tasks[0]])
        self.assertEqual(tasks, before)

    def test_invalid_on_empty_input(self):
        with self.assertRaises(ValueError):
            filter_tasks([], status="blocked")
'''
        (workspace / NEW_TEST).write_text(reference_tests, encoding="utf-8")
        completed = review_workspace(workspace, FILES)
        assert completed["passed"], completed

        # Passing old tests alone must not hide incorrect status filtering
        target.write_text(implementation.replace('task["status"] != status', 'False'), encoding="utf-8")
        assert not review_workspace(workspace, FILES)["passed"], "Ignored status accepted"
        target.write_text(implementation, encoding="utf-8")
        (workspace / "notes.txt").write_text("Changed unrelated work\n", encoding="utf-8")
        assert not review_workspace(workspace, FILES)["passed"], "Unrelated edit accepted"
        return baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="Review an existing exercise workspace")
    args = parser.parse_args()
    if args.check is not None:
        workspace = args.check.resolve()
        baseline = json.loads((workspace.parent / "baseline.json").read_text(encoding="utf-8"))
        report = review_workspace(workspace, baseline)
        (workspace.parent / "review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report["passed"] else 1)

    baseline = validate_exercise()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    directory = ROOT / "tests/eval_workspaces" / f"feature-{stamp}-{uuid4().hex[:6]}"
    workspace = directory / "workspace"
    write_fixture(workspace, FILES)
    (directory / "baseline.json").write_text(json.dumps(FILES, indent=2), encoding="utf-8")
    (directory / "baseline_result.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    (directory / "task.txt").write_text(TASK + "\n", encoding="utf-8")
    print(f"Workspace: {workspace}")
    print("Starter code: all 8 existing tests pass; status filtering is not implemented")
    print("Checker validation passed: accepts a working feature with tests and rejects missing tests, ignored status, or unrelated edits")
    print("The actual exercise contains only the starter code. No model contacted.")


if __name__ == "__main__":
    main()
