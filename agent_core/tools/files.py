# File-related tools
from pathlib import Path
from collections.abc import Callable
import json
import io

from agent_core.guardrails import resolve_workspace_path


MAX_READ_CHARS = 16000
MAX_READ_LINES = 200
# The most text one write_file call may write. It matches the edit tool's diff limit.
# A model that knows the limit splits a big new file across calls from the start,
# instead of writing one reply so long that it's cut off.
MAX_WRITE_CHARS = 16_000


def _open_text_file(path: Path) -> io.TextIOWrapper:
    """ Decode a BOM-marked UTF-16 file or strict UTF-8 after access approval """
    source = path.open("rb")
    try:
        prefix = source.read(4)
        source.seek(0)
        encoding = "utf-8"
        if prefix.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
            raise ValueError("UTF-32 text is unsupported; use a UTF-8 copy in the workspace.")
        if prefix.startswith((b"\xff\xfe", b"\xfe\xff")):
            encoding = "utf-16"
        return io.TextIOWrapper(source, encoding=encoding, errors="strict", newline="")
    except BaseException:
        source.close()
        raise


def read_file(
        path: str,
        *,
        workspace_root: Path, on_file_approval: Callable[[str, str], bool] | None = None,
        on_sensitive_approval: Callable[[str, str, str], bool] | None = None
) -> str:
    """ Read UTF-8 file, request approval for eternal access. """
    file_path = resolve_workspace_path(path, workspace_root, operation="read", on_file_approval=on_file_approval, on_sensitive_approval=on_sensitive_approval)
    return file_path.read_text(encoding="utf-8")


def write_file(
        path: str,
        content: str,
        *,
        workspace_root: Path,
        on_file_approval: Callable[[str, str], bool] | None = None,
        on_sensitive_approval: Callable[[str, str, str], bool] | None = None,
        require_write_approval: bool = False
) -> str:
    """ Create a new UTF-8 file, request approval for access """
    if len(content) > MAX_WRITE_CHARS:
        raise ValueError(
            f"The content is {len(content):,} characters, and write_file takes at most {MAX_WRITE_CHARS:,}. "
            "Write the first part now, then add the rest with edit_file."
        )
    file_path = resolve_workspace_path(
        path, workspace_root, operation="write",
        on_file_approval=on_file_approval,
        on_sensitive_approval=on_sensitive_approval,
        require_write_approval=require_write_approval,
    )
    # A model once replaced a whole game with a short new file this way.
    # Existing files are changed with edit_file instead, which shows each change as a diff.
    if file_path.exists():
        # A model once moved the refused file away with the shell and wrote a new one.
        # So the message also says that getting around the refusal isn't allowed.
        raise FileExistsError(
            f"{file_path} already exists, and write_file only creates new files. "
            "Change it with edit_file, or put new work in a new file. "
            "Don't delete, move or rename the existing file to get around this. "
            "It holds the user's work."
        )
    text_written = file_path.write_text(content, encoding="utf-8")
    return f"Wrote {text_written} into {file_path}."


def read_file_page(
        path: str,
        offset: int = 0,
        max_chars: int = 8000,
        *,
        workspace_root: Path,
        on_file_approval: Callable[[str, str], bool] | None = None,
        on_sensitive_approval: Callable[[str, str, str], bool] | None = None
) -> str:
    """ Read a page of text using a character offset """

    # Validation
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    if type(max_chars) is not int or not 1 <= max_chars <= MAX_READ_CHARS:
        raise ValueError(f"max_chars must be between 1 and {MAX_READ_CHARS}")

    file_path = resolve_workspace_path(path, workspace_root, operation="read", on_file_approval=on_file_approval, on_sensitive_approval=on_sensitive_approval)

    # Skip to requested character offset
    with _open_text_file(file_path) as source:
        remaining = offset
        while remaining:
            skipped = source.read(min(remaining, 4096))
            if not skipped:
                raise ValueError("offset is beyond the end of the file")
            remaining -= len(skipped)

        text = source.read(max_chars + 1)

    truncated = len(text) > max_chars
    content = text[:max_chars]

    # Return content and its continuation offset
    return json.dumps({
        "path": str(file_path),
        "offset": offset,
        "content": content,
        "truncated": truncated,
        "next_offset": offset + len(content) if truncated else None,
    }, ensure_ascii=False)

def read_file_lines(
        path: str,
        start_line: int = 1,
        end_line: int = 100,
        *,
        workspace_root: Path,
        on_file_approval: Callable[[str, str], bool] | None = None,
        on_sensitive_approval: Callable[[str, str, str], bool] | None = None
) -> str:
    """ Read an inclusive line range. Preserve original line endings """

    # Range validation
    if type(start_line) is not int or start_line < 1:
        raise ValueError("start_line must be a positive integer.")

    if type(end_line) is not int or end_line < start_line:
        raise ValueError("end_line must be an integer at least start_line")

    if end_line - start_line + 1 > MAX_READ_LINES:
        last_allowed = start_line + MAX_READ_LINES - 1
        raise ValueError(
            f"Request at most {MAX_READ_LINES} lines per read operation. "
            f"For start_line={start_line}, use end_line={last_allowed} or smaller, "
            "then continue from the returned next_line if needed."
        )

    file_path = resolve_workspace_path(
        path,
        workspace_root,
        operation="read",
        on_file_approval=on_file_approval,
        on_sensitive_approval=on_sensitive_approval
    )

    lines = []
    content_chars = 0

    with _open_text_file(file_path) as source:
        # Start from the beginning to count lines
        for number in range(1, end_line + 1):
            read_limit = MAX_READ_CHARS
            if number >= start_line:
                read_limit = MAX_READ_CHARS - content_chars

            text = source.readline(read_limit + 1)
            if not text:
                if start_line > 1 and number <= start_line:
                    raise ValueError(
                        f"start_line={start_line} is beyond the end of the file. "
                        f"The file has {number - 1} lines."
                    )
                break

            if len(text) > read_limit:
                raise ValueError(
                    "Line-based read exceeds the character limit; "
                    "request fewer or use read_file character paging"
                )

            if number >= start_line:
                lines.append({
                    "number": number,
                    "text": text
                })
                content_chars += len(text)

        # Check whether more content follows after limit
        truncated = bool(source.read(1))

    last_line = None
    next_line = None

    # Identify where to continue
    if lines:
        last_line = lines[-1]["number"]
        if truncated:
            next_line = last_line + 1

    return json.dumps({
        "path": str(file_path),
        "start_line": start_line,
        "end_line": last_line,
        "lines": lines,
        "truncated": truncated,
        "next_line": next_line
    }, ensure_ascii=False)
