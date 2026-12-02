"""Runtime values that Oceanus gives to tools, separate from the model's arguments"""
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ToolContext:
    """Everything the runtime can hand to a tool during one task.

    Each registry entry lists the fields its tool receives and the keyword
    each one uses. The approval functions already include the permission mode
    and cancellation checks. The model's own arguments can never set these
    values.
    """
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
    # Tracks loaded skills; None when the run offers every tool and no load_skill
    skill_loader: object = None


def build_tool_arguments(model_arguments: object, runtime: dict[str, str], context: ToolContext) -> dict:
    """Combine the model's arguments with the runtime values one tool receives.

    runtime maps each tool keyword to a ToolContext field, for example
    {"on_file_approval": "file_approval"}.
    """
    if not isinstance(model_arguments, dict):
        raise TypeError("Tool arguments must be a JSON object")

    # Stop the model from supplying a value the runtime controls, such as full_access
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
