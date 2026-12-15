""" Values that Oceanus gives to tools, apart from what the model sends """
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ToolContext:
    """ Everything Oceanus can give a tool during one task """
    # Each tool picks the fields it needs in the tool list (registry.py).
    # The approval functions already apply the permission mode and check for cancelling.
    # The model can't set any of these values itself.
    workspace_root: Path
    active_model: str
    # Only Full Access mode runs shell commands on the host
    full_access: bool
    # Read Only mode asks before workspace writes too
    require_write_approval: bool
    should_cancel: Callable[[], bool]
    report_progress: Callable[[str], None]
    shell_approval: Callable[[str, str], bool]
    file_approval: Callable[[str, str], bool]
    sensitive_approval: Callable[[str, str, str], bool]
    edit_approval: Callable[[str, str], bool]
    search_approval: Callable[[str, str, str], bool]
    discovery_approval: Callable[[str, str], bool]
    web_approval: Callable[[str], bool]
    fetch_approval: Callable[[str], bool]
    render_approval: Callable[[str], bool]
    pdf_fetch_approval: Callable[[str], bool]
    # Limits Reddit lookups to the boards the user named in this task
    reddit_scope: object
    # Keeps track of which skills are loaded. It is None when skills aren't in use.
    skill_loader: object = None
    # The user's own messages for this task, word for word. The image prompt writer reads them.
    user_request: str = ""
    # The image profile picked in the terminal app's switcher. Empty uses the configuration file's profile.
    image_profile: str = ""
    # Runs the explore tool's read-only helper and returns its report
    run_explorer: Callable[[str], str] | None = None
    # Shows the model's question to the user and returns the answer, or None when skipped.
    # It is None when nobody can answer, such as in a run without a terminal.
    answer_question: Callable[[str, list[str]], str | None] | None = None


def build_tool_arguments(model_arguments: object, runtime: dict[str, str], context: ToolContext) -> dict:
    """ Add Oceanus's values to the arguments the model sent """
    # runtime says which value goes into which parameter.
    # For example {"on_file_approval": "file_approval"} passes the file approval function
    # as the tool's on_file_approval parameter.
    if not isinstance(model_arguments, dict):
        raise TypeError("Tool arguments must be a JSON object")

    # The model must not set values that Oceanus controls, such as full_access
    blocked_names = []
    for keyword in runtime:
        if keyword in model_arguments:
            blocked_names.append(keyword)
    if blocked_names:
        raise TypeError(f"Tool arguments can't set runtime options: {', '.join(sorted(blocked_names))}")

    arguments = dict(model_arguments)
    for keyword, field_name in runtime.items():
        arguments[keyword] = getattr(context, field_name)
    return arguments
