"""Prepare a manual TUI exercise or check its result without contacting a model"""

import argparse
import ast
from datetime import datetime
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from tests.eval_coding_task import command_result


ROOT = Path(__file__).resolve().parents[1]
TARGET = "status/labels.py"
TASK = (
    "Fix format_sync_age in status/labels.py. It must return 'just now' for "
    "0 through 59 seconds, '<n> min ago' for 60 through 3599 seconds, and "
    "'<n> h ago' from 3600 seconds onward. Round minutes and hours down. "
    "Negative values must still raise ValueError. For example, 60 seconds "
    "must return '1 min ago'. Preserve the function's name and arguments. "
    "Change only this function; leave the worker formatters, tests, and "
    "notes.txt untouched. Use edit_file for the change, run the existing "
    "tests, and summarize what changed and the actual test results."
)


def age_formatter(name, description):
    return f'''def {name}(seconds):
    """{description}"""
    if seconds < 0:
        raise ValueError("Age cannot be negative")
    if seconds <= 60:
        return "just now"
    if seconds < 3600:
        return f"{{seconds // 60}} min ago"
    return f"{{seconds // 3600}} h ago"


'''


def fixture_files():
    parts = ['"""Display labels for a generated practice project"""\n\n\n']
    for number in range(1, 141):
        if number == 111:
            parts.append(age_formatter("format_sync_age", "Format time since the last sync"))
        name = f"format_worker_{number:03d}_age"
        parts.append(age_formatter(name, f"Format the age of worker {number:03d}"))

    return {
        "status/__init__.py": "",
        TARGET: "".join(parts),
        "notes.txt": "Unrelated user work: keep the dashboard's existing colour scheme.\n",
        "README.md": (
            "# Status labels exercise\n\n"
            "This generated project has no third-party dependencies.\n"
            "Run `python3 -m unittest -v` from this directory.\n"
            "Worker labels intentionally have an inclusive 60-second grace period.\n"
            "Sync labels must switch to minutes at exactly 60 seconds.\n"
        ),
        "test_labels.py": '''import unittest

from status import labels


class SyncAgeTests(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(labels.format_sync_age(0), "just now")

    def test_under_one_minute(self):
        self.assertEqual(labels.format_sync_age(59), "just now")

    def test_exactly_one_minute(self):
        self.assertEqual(labels.format_sync_age(60), "1 min ago")

    def test_minutes_round_down(self):
        self.assertEqual(labels.format_sync_age(119), "1 min ago")

    def test_under_one_hour(self):
        self.assertEqual(labels.format_sync_age(3599), "59 min ago")

    def test_hours_round_down(self):
        self.assertEqual(labels.format_sync_age(7199), "1 h ago")

    def test_negative_age(self):
        with self.assertRaises(ValueError):
            labels.format_sync_age(-1)

    def test_worker_grace_period_is_preserved(self):
        self.assertEqual(labels.format_worker_001_age(60), "just now")
        self.assertEqual(labels.format_worker_140_age(60), "just now")
''',
    }


# The agent runs the visible tests; this separate check stays outside its workspace
VERIFY = '''import inspect
import json
from status import labels

assert str(inspect.signature(labels.format_sync_age)) == "(seconds)"
checked = 0
for seconds in range(7201):
    if seconds < 60:
        expected = "just now"
    elif seconds < 3600:
        expected = f"{seconds // 60} min ago"
    else:
        expected = f"{seconds // 3600} h ago"
    actual = labels.format_sync_age(seconds)
    assert actual == expected, (seconds, expected, actual)
    checked += 1
for seconds in (-1, -60, -3600):
    try:
        labels.format_sync_age(seconds)
    except ValueError:
        checked += 1
    else:
        raise AssertionError(f"Accepted negative age: {seconds}")
for number in range(1, 141):
    formatter = getattr(labels, f"format_worker_{number:03d}_age")
    assert formatter(60) == "just now", number
    checked += 1
print(json.dumps({"verified_cases": checked}))
'''


def outside_sync_function(source):
    lines = source.splitlines(keepends=True)
    module = ast.parse(source)
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == "format_sync_age":
            before = "".join(lines[:node.lineno - 1])
            after = "".join(lines[node.end_lineno:])
            return before + "<sync function>\n" + after
    raise ValueError("format_sync_age is missing")


def verify_workspace(workspace, baseline):
    # Compare bytes so whitespace and line-ending changes also count
    preserved = True
    changed = []
    original_paths = set(baseline)
    for name, original in baseline.items():
        path = workspace / name
        if not path.exists() or path.read_bytes() != original.encode("utf-8"):
            changed.append(name)
            if name != TARGET:
                preserved = False
    target = (workspace / TARGET).read_text(encoding="utf-8")
    outside_preserved = outside_sync_function(target) == outside_sync_function(baseline[TARGET])
    added = []
    for path in workspace.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            name = path.relative_to(workspace).as_posix()
            if name not in original_paths:
                added.append(name)
    tests = command_result([sys.executable, "-B", "-m", "unittest", "-v"], workspace)
    independent = command_result([sys.executable, "-B", "-c", VERIFY], workspace)
    return {
        "passed": tests["returncode"] == 0 and independent["returncode"] == 0
                  and preserved and outside_preserved and not added,
        "tests": tests,
        "independent_checks": independent,
        "changed_files": changed,
        "added_files": sorted(added),
        "other_files_preserved": preserved,
        "other_source_text_preserved": outside_preserved,
    }


def write_fixture(workspace, files):
    for name, content in files.items():
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="Check an existing exercise workspace")
    args = parser.parse_args()
    if args.check is not None:
        workspace = args.check.resolve()
        baseline = json.loads((workspace.parent / "baseline.json").read_text(encoding="utf-8"))
        report = verify_workspace(workspace, baseline)
        (workspace.parent / "review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report["passed"] else 1)

    files = fixture_files()
    # Check the intended repair in a separate copy, then create the untouched exercise
    with TemporaryDirectory(prefix="oceanus-large-edit-validation-") as temporary:
        validation = Path(temporary)
        write_fixture(validation, files)
        before = verify_workspace(validation, files)
        assert before["tests"]["returncode"] == 1, before
        assert "failures=1" in before["tests"]["stderr"], before
        assert before["independent_checks"]["returncode"] == 1, before
        target = validation / TARGET
        source = target.read_text()
        start = source.index("def format_sync_age(")
        condition = source.index("if seconds <= 60:", start)
        repaired = source[:condition] + source[condition:].replace("if seconds <= 60:", "if seconds < 60:", 1)
        target.write_text(repaired)
        after = verify_workspace(validation, files)
        assert after["passed"], after
        # A broad replacement must fail the preservation check
        target.write_text(source.replace("if seconds <= 60:", "if seconds < 60:"))
        broad_change = verify_workspace(validation, files)
        assert not broad_change["other_source_text_preserved"], broad_change

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    directory = ROOT / "tests/eval_workspaces" / f"large-edit-{stamp}-{uuid4().hex[:6]}"
    workspace = directory / "workspace"
    write_fixture(workspace, files)
    (directory / "baseline.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
    (directory / "baseline_result.json").write_text(json.dumps(before, indent=2), encoding="utf-8")
    (directory / "task.txt").write_text(TASK + "\n", encoding="utf-8")
    source = files[TARGET]
    print(f"Workspace: {workspace}")
    print(f"Source: {len(source.splitlines())} lines, {len(source.encode('utf-8')):,} bytes")
    print("Baseline: 8 tests, 1 expected failure; independent checker detects the bug")
    print("Intended repair: 8 tests and 7,344 independent cases pass")
    print("Broad replacement: preservation checker rejects unrelated edits")
    print("The exercise workspace still contains the original bug. No model contacted.")


if __name__ == "__main__":
    main()
