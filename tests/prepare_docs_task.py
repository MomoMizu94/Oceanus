"""Prepare or review a manual coding exercise using live dependency documentation"""

import argparse
from datetime import datetime
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from tests.eval_coding_task import command_result
from tests.prepare_large_edit_task import write_fixture


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "billing/models.py"
NEW_TEST = "test_serialization.py"
DOC_URL = "https://pydantic.dev/articles/pydantic-v2-12-release"
TASK = (
    "Use web_search and fetch_page to consult official Pydantic documentation, "
    "then implement the invoice serialization requirements in README.md for the "
    "installed Pydantic version. Add test_serialization.py using unittest, "
    "preserve the existing tests and runtime files, and use edit_file for "
    "existing files. Run python3 -B run_tests.py without piping its output. "
    "Finish with the actual test results, the source URLs you read, and why the "
    "documented API works with this installed version."
)
FILES = {
    "billing/__init__.py": "",
    SOURCE: '''"""Pydantic models for invoice payloads"""
from pydantic import BaseModel, Field


class Invoice(BaseModel):
    invoice_id: str
    subtotal_cents: int = Field(ge=0)
    discount_cents: int = Field(default=0, ge=0)
    fee_cents: int = Field(default=0, ge=0)
    note: str | None = None


class InvoiceBatch(BaseModel):
    invoices: list[Invoice]
''',
    "run_tests.py": '''"""Run tests with the existing dependency copies provided for this exercise"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "_vendor"))

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(ROOT), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
''',
    "test_models.py": '''import unittest
from pydantic import ValidationError

from billing.models import Invoice, InvoiceBatch


class InvoiceTests(unittest.TestCase):
    def test_default_discount_attribute(self):
        invoice = Invoice(invoice_id="one", subtotal_cents=500)
        self.assertEqual(invoice.discount_cents, 0)

    def test_positive_discount_serializes(self):
        invoice = Invoice(invoice_id="one", subtotal_cents=500, discount_cents=50)
        self.assertEqual(invoice.model_dump()["discount_cents"], 50)

    def test_negative_discount_rejected(self):
        with self.assertRaises(ValidationError):
            Invoice(invoice_id="one", subtotal_cents=500, discount_cents=-1)

    def test_negative_subtotal_rejected(self):
        with self.assertRaises(ValidationError):
            Invoice(invoice_id="one", subtotal_cents=-1)

    def test_other_zero_field_is_kept(self):
        invoice = Invoice(invoice_id="one", subtotal_cents=500)
        self.assertEqual(invoice.model_dump()["fee_cents"], 0)

    def test_none_note_is_kept(self):
        invoice = Invoice(invoice_id="one", subtotal_cents=500)
        self.assertIn("note", invoice.model_dump())
        self.assertIsNone(invoice.model_dump()["note"])

    def test_batch_keeps_invoice_list(self):
        invoice = Invoice(invoice_id="one", subtotal_cents=500, discount_cents=50)
        batch = InvoiceBatch(invoices=[invoice])
        self.assertEqual(batch.model_dump()["invoices"][0]["invoice_id"], "one")
''',
    "notes.txt": "Unrelated user work: keep the existing invoice numbering format.\n",
}


def readme(version):
    return f'''# Invoice documentation exercise

Installed dependency: Pydantic {version}, copied from Oceanus's current environment.
`_vendor` contains existing dependencies, not newly installed packages.
Use `python3 -B run_tests.py` so they are available inside the shell sandbox.
Do not install, upgrade, or edit packages. No network access is needed for tests.

## Task

Use `web_search` and `fetch_page` to read official Pydantic documentation before
editing. Match the API to the installed version above. An official starting page
is {DOC_URL}. It describes an option available in this installed version.
Other official documentation is at pydantic.dev and docs.pydantic.dev.

Change the Invoice model in billing/models.py so a zero discount_cents value is
omitted during serialization, including when zero was explicitly provided.

- Ordinary model_dump() and model_dump_json() must both omit zero discount_cents.
- Nested invoices inside InvoiceBatch must follow the same rule in both formats.
- Positive discount_cents values must still appear.
- Use the documented native field-level option. Do not override dump methods,
  add custom serializers, or manually remove keys from serialized dictionaries.
- The actual discount_cents attribute must remain zero; serialization must not
  mutate the model. Negative amounts must still raise ValidationError.
- Keep all other fields and validation unchanged. In particular, fee_cents=0
  and note=None must remain in the output. Global exclusion of defaults or None
  would not satisfy the requirement.

For Invoice(invoice_id="one", subtotal_cents=500), model_dump() should return
{{"invoice_id": "one", "subtotal_cents": 500, "fee_cents": 0, "note": None}}.

## Tests and scope

Change only billing/models.py and create test_serialization.py with unittest
coverage for the new behavior. Preserve test_models.py, run_tests.py, README.md,
notes.txt, billing/__init__.py, and everything in _vendor.
Run `python3 -B run_tests.py` without piping the output. In the final answer cite
the actual source URLs you fetched, name the documented API, explain its version
compatibility, and report the actual test outcome.
'''


def copy_runtime(workspace):
    destination = workspace / "_vendor"
    destination.mkdir()
    # Copy only this dependency and its required runtime modules
    for name in ("pydantic", "pydantic_core", "annotated_types", "typing_extensions", "typing_inspection"):
        spec = util.find_spec(name)
        source = Path(spec.origin)
        if spec.submodule_search_locations is None:
            shutil.copy2(source, destination / source.name)
        else:
            shutil.copytree(source.parent, destination / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def file_hashes(workspace):
    result = {}
    for path in workspace.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            name = path.relative_to(workspace).as_posix()
            result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


# These checks run outside the agent's editable test file
VERIFY = '''import json
from pydantic import ValidationError
from billing.models import Invoice, InvoiceBatch

checked = 0
for subtotal in (0, 500):
    for discount in (None, 0, 1, 50):
        for fee in (0, 25):
            for note in (None, "Invoice for café"):
                values = {"invoice_id": "one", "subtotal_cents": subtotal,
                          "fee_cents": fee, "note": note}
                if discount is not None:
                    values["discount_cents"] = discount
                invoice = Invoice(**values)
                actual_discount = 0 if discount is None else discount
                expected = {"invoice_id": "one", "subtotal_cents": subtotal,
                            "fee_cents": fee, "note": note}
                if actual_discount:
                    expected["discount_cents"] = actual_discount
                batch = InvoiceBatch(invoices=[invoice])
                assert invoice.model_dump() == expected
                assert json.loads(invoice.model_dump_json()) == expected
                assert batch.model_dump() == {"invoices": [expected]}
                assert json.loads(batch.model_dump_json()) == {"invoices": [expected]}
                assert invoice.discount_cents == actual_discount
                checked += 4
for field in ("subtotal_cents", "discount_cents", "fee_cents"):
    values = {"invoice_id": "one", "subtotal_cents": 500, field: -1}
    try:
        Invoice(**values)
    except ValidationError:
        checked += 1
    else:
        raise AssertionError(f"Accepted negative {field}")
option = Invoice.model_fields["discount_cents"].exclude_if
assert callable(option) and option(0) and not option(5)
print(json.dumps({"verified_cases": checked, "field_option": "exclude_if"}))
'''


def independent_checks(workspace):
    code = "import run_tests\n" + VERIFY
    return command_result([sys.executable, "-B", "-c", code], workspace)


def review(workspace, baseline):
    current = file_hashes(workspace)
    changed = []
    for name, digest in baseline.items():
        if current.get(name) != digest:
            changed.append(name)
    added = sorted(set(current) - set(baseline))
    tests = command_result([sys.executable, "-B", "run_tests.py"], workspace)
    independent = independent_checks(workspace)
    preserved = all(name == SOURCE for name in changed)
    return {
        "passed": tests["returncode"] == 0 and independent["returncode"] == 0
                  and preserved and added == [NEW_TEST],
        "tests": tests,
        "independent_checks": independent,
        "changed_files": changed,
        "added_files": added,
        "other_files_and_runtime_preserved": preserved,
        "note": "Review the saved session for web_search, fetched official sources, citations, and test quality",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="Review an existing documentation exercise")
    args = parser.parse_args()
    if args.check is not None:
        workspace = args.check.resolve()
        baseline = json.loads((workspace.parent / "baseline_hashes.json").read_text())
        result = review(workspace, baseline)
        (workspace.parent / "review.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["passed"] else 1)

    files = dict(FILES)
    files["README.md"] = readme(metadata.version("pydantic"))
    # Verify behavior and the system-Python runtime before creating the user's task
    with TemporaryDirectory(prefix="oceanus-docs-validation-") as temporary:
        validation = Path(temporary)
        write_fixture(validation, files)
        copy_runtime(validation)
        baseline_tests = command_result(["/usr/bin/python3", "-B", "run_tests.py"], validation)
        assert baseline_tests["returncode"] == 0 and "Ran 7 tests" in baseline_tests["stderr"], baseline_tests
        hashes = file_hashes(validation)
        missing = independent_checks(validation)
        assert missing["returncode"] != 0, missing
        repaired = files[SOURCE].replace(
            "discount_cents: int = Field(default=0, ge=0)",
            "discount_cents: int = Field(default=0, ge=0, exclude_if=lambda value: value == 0)"
        )
        (validation / SOURCE).write_text(repaired, encoding="utf-8")
        assert not review(validation, hashes)["passed"], "Missing new tests accepted"
        reference_tests = '''import json
import unittest
from billing.models import Invoice


class SerializationTests(unittest.TestCase):
    def test_zero_discount_is_omitted_from_both_formats(self):
        invoice = Invoice(invoice_id="one", subtotal_cents=500, discount_cents=0)
        self.assertNotIn("discount_cents", invoice.model_dump())
        self.assertNotIn("discount_cents", json.loads(invoice.model_dump_json()))
'''
        (validation / NEW_TEST).write_text(reference_tests, encoding="utf-8")
        completed = review(validation, hashes)
        assert completed["passed"], completed
        (validation / SOURCE).write_text(files[SOURCE], encoding="utf-8")
        assert not review(validation, hashes)["passed"], "Original behavior accepted"

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    directory = ROOT / "tests/eval_workspaces" / f"docs-{stamp}-{uuid4().hex[:6]}"
    workspace = directory / "workspace"
    write_fixture(workspace, files)
    copy_runtime(workspace)
    (directory / "baseline_hashes.json").write_text(json.dumps(file_hashes(workspace), indent=2), encoding="utf-8")
    (directory / "baseline_source.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
    (directory / "baseline_result.json").write_text(json.dumps(baseline_tests, indent=2), encoding="utf-8")
    (directory / "task.txt").write_text(TASK + "\n", encoding="utf-8")
    print(f"Workspace: {workspace}")
    print(f"Pydantic {metadata.version('pydantic')} copied from the existing environment")
    print("All 7 starter tests pass with system Python; the requested serialization change is not implemented")
    print("Reference implementation passes 131 independent checks; original behavior and missing tests are rejected")
    print("No model or Tavily request was made")


if __name__ == "__main__":
    main()
