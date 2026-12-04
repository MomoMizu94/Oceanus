""" The explore tool, which hands a question about the workspace to a read-only helper """

from collections.abc import Callable
from importlib.resources import files


# The helper can only read, list and search, and it can't start another helper
EXPLORE_TOOLS = frozenset({
    "read_file", "read_file_lines", "list_directory", "search_files", "find_files",
})
# A short budget keeps the detour cheap. The last turns remind the helper to answer.
EXPLORE_MAX_TURNS = 12
# The report goes into the main conversation, so it stays short
MAX_EXPLORE_REPORT_CHARS = 6000


def load_explore_prompt() -> str:
    """ Return the helper's built-in instructions """
    return files("agents.coding").joinpath("explore_prompt.md").read_text(encoding="utf-8")


def explore(question: str, *, run_explorer: Callable[[str], str] | None = None) -> str:
    """ Answer a question about the workspace with a separate read-only task """
    # run_explorer comes from the task loop. It runs the helper and returns its report.
    if run_explorer is None:
        raise ValueError("Exploring isn't available in this run")
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")

    report = run_explorer(question)
    if len(report) > MAX_EXPLORE_REPORT_CHARS:
        report = (
            report[:MAX_EXPLORE_REPORT_CHARS]
            + f"\n[The report was cut at {MAX_EXPLORE_REPORT_CHARS:,} characters.]"
        )
    return report
