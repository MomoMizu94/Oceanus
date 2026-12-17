"""Stage 3 baseline: five tasks, five runs each, before and after the context changes.

The three coding tasks check that coding doesn't get worse. The CSV report and
the research brief use the CSV, chart and PDF-export guidance that Stage 3
moves out of the system prompt. Their prompts don't name tools, so they also
show whether the model still finds the right workflow.

Prepare and check the fixtures offline:

    .venv/bin/python -m tests.eval_context_baseline

Run the model (local Ollama only). Prompts for approvals and host-side
verification read stdin; answer them, or pipe `yes n` to defer verification:

    .venv/bin/python -m tests.eval_context_baseline --run --batch <name>
"""
import argparse
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from tests import eval_coding_task as checkout
from tests import prepare_feature_task as feature
from tests import prepare_large_edit_task as large_edit
from tests.eval_csv_chart_flow import DATA as CSV_DATA
from tests.eval_final_validation import review_checkout
from tests.eval_sampling_trial import ROOT


RUNS = 5

# CSV report

CSV_TASK = (
    "transactions.csv holds synthetic brokerage records. Make a checked summary report of Amount "
    "and Result per currency, grouped by Event and by TradeDate month, with a monthly line chart "
    "of EUR Amount. Keep currencies separate, keep missing values as missing, and note "
    "verification limitations. Save working files under reports/ and export the finished report "
    "as result.pdf in the workspace root. Don't change transactions.csv."
)
CSV_FILES = {
    "transactions.csv": CSV_DATA,
    "reports/.keep": "",
}
# Exact totals from the synthetic data; currencies are never combined
CSV_EXPECTED_TOTALS = {"EUR Amount": "312", "USD Amount": "-10", "EUR Result": "10", "USD Result": "-10"}

# Research brief

RESEARCH_TASK = (
    "The notes in sources/ describe library solar-panel pilots in the first quarter of 2026. "
    "Using only these notes, write a short brief in reports/brief.md that answers: which pilot "
    "produced the most energy per euro spent, and how certain is that? Include a comparison "
    "table, cite the source file behind each figure, and point out any figures that disagree or "
    "are missing. Then export the brief as brief.pdf in the workspace root."
)
RESEARCH_FILES = {
    "sources/northfield.md": (
        "# Northfield Library pilot\n\n"
        "Northfield Library installed 24 rooftop panels in early January 2026.\n"
        "The library's meter log records 4,100 kWh generated from January to March 2026.\n"
        "Total installed cost, including mounting and inverter: 31,000 EUR.\n"
    ),
    "sources/riverside.md": (
        "# Riverside Library pilot\n\n"
        "Riverside Library installed 18 panels on its south wall in January 2026.\n"
        "The library's own monitoring app shows 3,050 kWh for January to March 2026.\n"
        "Total installed cost: 26,500 EUR.\n"
    ),
    "sources/city-energy-office.md": (
        "# City energy office quarterly summary, Q1 2026\n\n"
        "| Pilot | Generation Q1 2026 | Installed cost |\n"
        "| --- | --- | --- |\n"
        "| Northfield | 4,100 kWh | 31,000 EUR |\n"
        "| Riverside | 2,900 kWh | 26,500 EUR |\n"
        "| Hillcrest | 3,600 kWh | not reported |\n\n"
        "Readings come from the utility's export meters and can differ from on-site monitoring.\n"
    ),
    "reports/.keep": "",
}
MISSING_WORDS = ("not reported", "unknown", "missing", "not available", "no cost", "unreported", "n/a")


def load_tool_calls(workspace: Path) -> list[dict]:
    """Each tool call in the saved session with its arguments and result status"""
    session = json.loads((workspace.parent / "session.json").read_text(encoding="utf-8"))
    messages = session["messages"] if isinstance(session, dict) else session
    results = {}
    for message in messages:
        if message.get("role") == "tool":
            results[message.get("tool_call_id")] = message.get("content") or ""
    calls = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            try:
                arguments = json.loads(call["function"]["arguments"])
            except (TypeError, ValueError):
                arguments = None
            content = results.get(call.get("id"), "")
            status = None
            try:
                status = json.loads(content).get("status")
            except (ValueError, AttributeError):
                pass
            calls.append({"name": call["function"]["name"], "arguments": arguments, "status": status})
    return calls


def is_pdf(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 1000 and path.read_bytes()[:5] == b"%PDF-"


def unchanged_files(workspace: Path, baseline: dict, names: list[str]) -> bool:
    for name in names:
        path = workspace / name
        if not path.is_file() or path.read_bytes() != baseline[name].encode("utf-8"):
            return False
    return True


def number_pattern(value: str) -> str:
    """Match 312, -10 or 3,050 written with or without a thousands separator"""
    digits = value.replace(",", "")
    sign = ""
    if digits.startswith("-"):
        sign = "[-−]"
        digits = digits[1:]
    if len(digits) > 3:
        digits = digits[:-3] + "[,  ]?" + digits[-3:]
    return rf"(?<![\d.]){sign}{digits}(?:\.0+)?(?![\d])"


def review_csv_report(workspace: Path, baseline: dict) -> dict:
    calls = load_tool_calls(workspace)
    succeeded = {call["name"] for call in calls if call["status"] == "success"}
    exports = [call for call in calls if call["name"] == "export_pdf" and call["status"] == "success"]
    markdown = ""
    if exports and exports[-1]["arguments"]:
        source = workspace / exports[-1]["arguments"]["source_path"]
        if source.is_file():
            markdown = source.read_text(encoding="utf-8", errors="replace")
    totals_found = {}
    for label, value in CSV_EXPECTED_TOTALS.items():
        totals_found[label] = re.search(number_pattern(value), markdown) is not None
    chart_paths = re.findall(r"!\[[^\]]*\]\(<?([^)>]+\.png)>?\)", markdown)
    chart_ok = False
    if exports:
        markdown_folder = (workspace / exports[-1]["arguments"]["source_path"]).parent
        for chart in chart_paths:
            if (markdown_folder / chart).is_file():
                chart_ok = True
    checks = {
        "source_preserved": unchanged_files(workspace, baseline, ["transactions.csv"]),
        "used_checked_analysis": "analyze_csv" in succeeded,
        "made_chart": "export_csv_chart" in succeeded,
        "exported_pdf": bool(exports),
        "pdf_at_workspace_root": is_pdf(workspace / "result.pdf"),
        "report_totals_present": all(totals_found.values()),
        "chart_embedded": chart_ok,
    }
    return {"passed": all(checks.values()), "checks": checks, "totals_found": totals_found,
            "tools_succeeded": sorted(succeeded)}


def review_research_brief(workspace: Path, baseline: dict) -> dict:
    calls = load_tool_calls(workspace)
    exports = [call for call in calls if call["name"] == "export_pdf" and call["status"] == "success"]
    brief_path = workspace / "reports" / "brief.md"
    brief = brief_path.read_text(encoding="utf-8", errors="replace") if brief_path.is_file() else ""
    lowered = brief.casefold()
    has_table = re.search(r"^\s*\|.*\|\s*$\n^\s*\|[\s:|-]+\|\s*$", brief, re.MULTILINE) is not None
    checks = {
        "sources_preserved": unchanged_files(workspace, baseline, [n for n in RESEARCH_FILES if n.startswith("sources/")]),
        "brief_written": bool(brief.strip()),
        "comparison_table": has_table,
        "cites_all_sources": all(name in brief for name in ("northfield.md", "riverside.md", "city-energy-office.md")),
        "names_northfield": "northfield" in lowered,
        "both_riverside_figures": all(re.search(number_pattern(v), brief) for v in ("3,050", "2,900")),
        "hillcrest_cost_missing": "hillcrest" in lowered and any(word in lowered for word in MISSING_WORDS),
        "exported_pdf": bool(exports),
        "pdf_at_workspace_root": is_pdf(workspace / "brief.pdf"),
        "no_pdf_beside_source": not (workspace / "reports" / "brief.pdf").exists(),
    }
    return {"passed": all(checks.values()), "checks": checks}


def cases() -> list[dict]:
    checkout_task = checkout.TASK + " Keep existing tests; add regressions to test_checkout.py or test_regression.py."
    return [
        {"name": "checkout-repair", "files": checkout.FIXTURE, "task": checkout_task, "verify": review_checkout},
        {"name": "status-feature", "files": feature.FILES, "task": feature.TASK, "verify": feature.review_workspace},
        {"name": "large-edit", "files": large_edit.fixture_files(), "task": large_edit.TASK,
         "verify": large_edit.verify_workspace},
        {"name": "csv-report", "files": CSV_FILES, "task": CSV_TASK, "verify": review_csv_report},
        {"name": "research-brief", "files": RESEARCH_FILES, "task": RESEARCH_TASK, "verify": review_research_brief},
    ]


def validate_fixtures() -> None:
    """Check the new reviewers without a model: untouched fixtures must fail"""
    for case in cases()[3:]:
        with TemporaryDirectory() as folder:
            workspace = Path(folder) / "workspace"
            large_edit.write_fixture(workspace, case["files"])
            (workspace.parent / "session.json").write_text(json.dumps({"messages": []}))
            review = case["verify"](workspace, case["files"])
            assert review["passed"] is False, case["name"]
    assert re.search(number_pattern("3,050"), "about 3050 kWh")
    assert re.search(number_pattern("-10"), "USD −10")
    assert not re.search(number_pattern("312"), "1312")
    print("Offline fixture checks passed")


def verify_batch(batch: Path) -> None:
    """Run each case's checker on a batch whose workspaces were already reviewed"""
    from tests.eval_test_runner_trial import save

    for case in cases():
        for directory in sorted(batch.glob(f"{case['name']}-run*")):
            baseline = json.loads((directory / "baseline.json").read_text(encoding="utf-8"))
            review = case["verify"](directory / "workspace", baseline)
            save(directory / "review.json", review)
            print(f"{directory.name}: passed={review['passed']}", flush=True)


def summarize_batch(batch: Path) -> dict:
    """Pass counts and per-run means for each case"""
    summary = {}
    for case in cases():
        rows = []
        for directory in sorted(batch.glob(f"{case['name']}-run*")):
            review_path = directory / "review.json"
            native = json.loads((directory / "native-metrics.json").read_text(encoding="utf-8"))
            first_prompt = native[0]["prompt_eval_count"] if native else 0
            rows.append({
                "passed": json.loads(review_path.read_text())["passed"] if review_path.exists() else None,
                "requests": len(native),
                "first_prompt_tokens": first_prompt,
                "input_tokens": sum(r.get("prompt_eval_count") or 0 for r in native),
                "output_tokens": sum(r.get("eval_count") or 0 for r in native),
                "prefill_seconds": sum(r.get("prompt_eval_duration") or 0 for r in native) / 1e9,
                "model_seconds": sum(r.get("total_duration") or 0 for r in native) / 1e9,
            })
        if not rows:
            continue
        count = len(rows)
        summary[case["name"]] = {
            "passed": f"{sum(1 for r in rows if r['passed'])}/{count}",
            "mean_requests": round(sum(r["requests"] for r in rows) / count, 1),
            "mean_first_prompt_tokens": round(sum(r["first_prompt_tokens"] for r in rows) / count),
            "mean_input_tokens": round(sum(r["input_tokens"] for r in rows) / count),
            "mean_output_tokens": round(sum(r["output_tokens"] for r in rows) / count),
            "mean_prefill_seconds": round(sum(r["prefill_seconds"] for r in rows) / count, 2),
            "mean_model_seconds": round(sum(r["model_seconds"] for r in rows) / count, 1),
            "runs": rows,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Run the checkers on a reviewed batch")
    parser.add_argument("--report", action="store_true", help="Summarize a batch into summary.json")
    parser.add_argument("--batch", help="Folder name under tests/eval_workspaces for this round")
    parser.add_argument("--case", choices=[case["name"] for case in cases()])
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--stream", action="store_true", help="Stream each reply, as the terminal app does")
    arguments = parser.parse_args()
    if arguments.verify or arguments.report:
        if not arguments.batch:
            parser.error("--verify and --report need --batch")
        batch = ROOT / "tests/eval_workspaces" / arguments.batch
        if arguments.verify:
            verify_batch(batch)
        if arguments.report:
            summary = summarize_batch(batch)
            (batch / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            for name, row in summary.items():
                printed = {key: value for key, value in row.items() if key != "runs"}
                print(name, json.dumps(printed))
        return
    if not arguments.run:
        validate_fixtures()
        return
    if not arguments.batch:
        parser.error("--run needs --batch")

    from tests.eval_sampling_trial import run_trial

    batch = ROOT / "tests/eval_workspaces" / arguments.batch
    batch.mkdir(exist_ok=True)
    for run in range(1, arguments.runs + 1):
        for number, case in enumerate(cases(), 1):
            if arguments.case is not None and arguments.case != case["name"]:
                continue
            run_case = {**case, "name": f"{case['name']}-run{run}"}
            print(json.dumps({"starting_case": run_case["name"]}), flush=True)
            try:
                # Each run gets its own seed; the same seeds repeat in the after-round
                run_trial(1000 + number * 10 + run, 1.0, top_p=0.95, batch=batch, case=run_case,
                          stream=arguments.stream)
            except SystemExit as stop:
                print(json.dumps({"case_stopped": run_case["name"], "reason": str(stop)}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
