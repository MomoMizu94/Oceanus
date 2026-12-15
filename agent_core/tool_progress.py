from pathlib import Path

from agent_core.edit_approval import escape_for_display


def describe_tool_outcome(tool_name: str, arguments, outcome: dict | None) -> str:
    """Summarize recorded results without echoing commands, queries, or file contents."""
    if outcome is None:
        return f"{tool_name} returned a result"
    status = outcome["status"]
    if status != "success":
        return f"{tool_name}: {status}"
    if isinstance(arguments, dict):
        path = arguments.get("path")
        if isinstance(path, str) and path:
            filename = Path(path).name[:80]
            if tool_name in ("read_file", "read_file_lines"):
                return f"read {filename!r}"
            return f"{tool_name} succeeded for {filename!r}"
    return f"{tool_name} succeeded"



# How each tool reads while it runs and after it finished, such as "Reading notes.txt" and "Read notes.txt"
TOOL_VERBS = {
    "read_file": ("Reading", "Read"),
    "read_file_lines": ("Reading", "Read"),
    "read_pdf": ("Reading", "Read"),
    "write_file": ("Writing", "Wrote"),
    "edit_file": ("Editing", "Edited"),
    "list_directory": ("Listing", "Listed"),
    "find_files": ("Finding files in", "Found files in"),
    "search_files": ("Searching for", "Searched for"),
    "run_shell": ("Running", "Ran"),
    "web_search": ("Searching the web for", "Searched the web for"),
    "search_reddit": ("Searching Reddit for", "Searched Reddit for"),
    "fetch_page": ("Fetching", "Fetched"),
    "render_page": ("Rendering", "Rendered"),
    "fetch_pdf": ("Fetching", "Fetched"),
    "generate_image": ("Drawing", "Drew"),
    "load_skill": ("Loading the skill", "Loaded the skill"),
    "explore": ("Exploring", "Explored"),
    "ask_user": ("Asking you:", "Asked you:"),
    "profile_csv": ("Profiling", "Profiled"),
    "analyze_csv": ("Analyzing", "Analyzed"),
    "lookup_csv_records": ("Looking up rows in", "Looked up rows in"),
    "export_csv_chart": ("Saving a chart to", "Saved a chart to"),
    "export_csv_report": ("Saving a report to", "Saved a report to"),
    "export_pdf": ("Saving a PDF to", "Saved a PDF to"),
    "export_canvas": ("Saving", "Saved"),
}
# The argument that names what a tool works on, in the order they're tried
TARGET_ARGUMENTS = ("path", "command", "url", "query", "name", "question", "prompt")
# A search is better described by what it looks for than by the folder it looks in
TARGET_FIRST = {"search_files": "query", "search_reddit": "query"}
MAX_TARGET_CHARS = 60


def tool_target(tool_name: str, arguments) -> str:
    """ Return what a tool call works on, such as a file name or a command, on one short line """
    if not isinstance(arguments, dict):
        return ""
    keys = TARGET_ARGUMENTS
    if tool_name in TARGET_FIRST:
        keys = (TARGET_FIRST[tool_name], *TARGET_ARGUMENTS)
    target = ""
    for key in keys:
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            target = value
            break
    # A command can span lines. Only its first line is shown.
    lines = target.strip().splitlines()
    first_line = ""
    if lines:
        first_line = " ".join(lines[0].split())
    if len(lines) > 1:
        first_line += " …"
    if len(first_line) > MAX_TARGET_CHARS:
        first_line = first_line[:MAX_TARGET_CHARS - 1] + "…"
    if tool_name == "read_file_lines" and first_line:
        start = arguments.get("start_line")
        end = arguments.get("end_line")
        if isinstance(start, int) and isinstance(end, int):
            first_line += f", lines {start}–{end}"
    # A long file is read in parts, so later parts say where they start
    if tool_name in ("read_file", "read_pdf") and first_line:
        page = arguments.get("page")
        offset = arguments.get("offset")
        if type(page) is int and page > 0:
            first_line += f", page {page}"
        if type(offset) is int and offset > 0:
            first_line += f", from character {offset:,}"
    # The model chose these words, so control characters are shown as escapes
    return escape_for_display(first_line)


def describe_tool_call(tool_name: str, arguments, *, finished: bool = False) -> str:
    """ Say what a tool call does in plain words, such as "Reading notes.txt" """
    # With finished=True it says what the call did instead, such as "Read notes.txt"
    verbs = TOOL_VERBS.get(tool_name)
    target = tool_target(tool_name, arguments)
    if verbs is None or not target:
        if finished:
            return tool_name
        return f"Running {tool_name}"
    doing, done = verbs
    if finished:
        return f"{done} {target}"
    return f"{doing} {target}"
