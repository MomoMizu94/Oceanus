import hashlib
import os
import stat
from collections.abc import Callable
from difflib import unified_diff
from pathlib import Path
from tempfile import NamedTemporaryFile

from agent_core.guardrails import resolve_workspace_path


MAX_DIFF_CHARS = 16_000
MAX_EDIT_BYTES = 1_000_000

# How old_text matched the file
EXACT_MATCH = "exact"
TRAILING_SPACE_MATCH = "trailing spaces ignored"
SHIFTED_INDENT_MATCH = "indentation shifted"
# The edit result tells the model when its text didn't match exactly
MATCH_NOTES = {
    TRAILING_SPACE_MATCH: "old_text matched only with spaces at line ends ignored.",
    SHIFTED_INDENT_MATCH: (
        "old_text matched only with its indentation shifted, so new_text was shifted the same way."
    ),
}
AMBIGUOUS_MESSAGE = "old_text matches more than once; include more surrounding text"


def leading_space(line: str) -> str:
    """ Return the spaces and tabs at the start of a line """
    return line[:len(line) - len(line.lstrip(" \t"))]

def window_matches(file_window: list[str], old_lines: list[str], file_indent: str, old_indent: str) -> bool:
    """ Check whether file lines match old_text lines, ignoring spaces at line ends """
    # Each old line must start with old_indent and each file line with file_indent.
    # The rest of the two lines must then be equal.
    # With both indents empty, this compares the lines with only their trailing spaces ignored.
    for file_line, old_line in zip(file_window, old_lines):
        file_text = file_line.rstrip()
        old_text = old_line.rstrip()
        # Blank lines match each other, whatever spaces they hold
        if not file_text and not old_text:
            continue
        if not file_text.startswith(file_indent) or not old_text.startswith(old_indent):
            return False
        if file_text[len(file_indent):] != old_text[len(old_indent):]:
            return False
    return True

def find_line_matches(original: str, old_text: str, *, allow_shifted_indent: bool) -> list[tuple[int, int, str, str]]:
    """ Find whole-line matches of old_text that differ only in whitespace """
    # Returns the start and end of each match in original, and the two indents that were swapped
    file_lines = original.splitlines(keepends=True)
    old_lines = old_text.splitlines()
    if not old_lines:
        return []
    # Indentation is compared from the first line that holds text
    first_text_line = None
    for index, line in enumerate(old_lines):
        if line.strip():
            first_text_line = index
            break
    if first_text_line is None:
        return []

    # Where each file line starts, so a match can be cut out of the original text
    line_starts = []
    position = 0
    for line in file_lines:
        line_starts.append(position)
        position += len(line)

    matches = []
    line_count = len(old_lines)
    for first in range(len(file_lines) - line_count + 1):
        window = file_lines[first:first + line_count]
        if allow_shifted_indent:
            file_indent = leading_space(window[first_text_line])
            old_indent = leading_space(old_lines[first_text_line])
        else:
            file_indent = ""
            old_indent = ""
        if not window_matches(window, old_lines, file_indent, old_indent):
            continue

        start = line_starts[first]
        last_line = window[-1]
        end = line_starts[first + line_count - 1] + len(last_line)
        # Without a line break at the end of old_text, the last line's break stays in the file
        if not old_text.endswith(("\n", "\r")):
            end -= len(last_line) - len(last_line.rstrip("\r\n"))
        matches.append((start, end, file_indent, old_indent))
    return matches

def shift_indent(new_text: str, old_indent: str, file_indent: str) -> str:
    """ Give new_text the file's indentation in place of old_text's """
    shifted = []
    for line in new_text.splitlines(keepends=True):
        if not line.strip():
            shifted.append(line)
        elif line.startswith(old_indent):
            shifted.append(file_indent + line[len(old_indent):])
        else:
            raise ValueError(
                "old_text matched only with different indentation, and new_text has lines "
                "indented less than old_text, so they can't be shifted; copy the file's exact indentation"
            )
    return "".join(shifted)

def keep_trailing_spaces(replacement: str, matched_text: str) -> str:
    """ Put back the file's spaces at line ends on lines that new_text keeps """
    # A loose match ignored the file's spaces at line ends, so new_text usually lacks them.
    # In Markdown, two spaces at a line end make a line break, so dropping them changes the page.
    file_lines = matched_text.splitlines()
    next_file_line = 0
    kept_lines = []
    for line in replacement.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        ending = line[len(body):]
        text = body.rstrip()
        # Only lines with text and without spaces at their end can get the file's spaces back
        if text and text == body:
            # Look further down the matched lines, so the order stays the same
            for index in range(next_file_line, len(file_lines)):
                if file_lines[index].rstrip() == text:
                    body = file_lines[index]
                    next_file_line = index + 1
                    break
        kept_lines.append(body + ending)
    return "".join(kept_lines)

def replace_once(original: str, old_text: str, new_text: str) -> tuple[str, str]:
    """ Replace one match of old_text, and say how it matched """
    if not all(isinstance(value, str) for value in (original, old_text, new_text)):
        raise TypeError("original, old_text and new_text must all be strings")

    if not old_text:
        raise ValueError("old_text must not be empty")

    if old_text == new_text:
        raise ValueError("old_text and new_text must be different")

    # Find requested text
    start = original.find(old_text)
    if start != -1:
        # If another match, search for more surrounding text to determine which is the one that needed edits
        if original.find(old_text, start + 1) != -1:
            raise ValueError(AMBIGUOUS_MESSAGE)
        end = start + len(old_text)
        # Return og prefix, replacement and original suffix
        return original[:start] + new_text + original[end:], EXACT_MATCH

    # Local models often copy a block with different spaces at line ends, or with the wrong indentation.
    # Try whole lines again, first ignoring spaces at line ends, then also allowing the whole block
    # to sit at a different indentation. Each try still needs exactly one match.
    match_mode = TRAILING_SPACE_MATCH
    matches = find_line_matches(original, old_text, allow_shifted_indent=False)
    if not matches:
        match_mode = SHIFTED_INDENT_MATCH
        matches = find_line_matches(original, old_text, allow_shifted_indent=True)
    if not matches:
        raise ValueError("old_text was not found; read the current file before editing")
    if len(matches) > 1:
        raise ValueError(AMBIGUOUS_MESSAGE)

    start, end, file_indent, old_indent = matches[0]
    matched_text = original[start:end]
    replacement = new_text
    if match_mode == SHIFTED_INDENT_MATCH:
        replacement = shift_indent(new_text, old_indent, file_indent)
    replacement = keep_trailing_spaces(replacement, matched_text)
    # When the match reaches a last line without a line break, don't add one
    old_ends_with_break = old_text.endswith(("\n", "\r"))
    if old_ends_with_break and not matched_text.endswith(("\n", "\r")):
        if replacement.endswith("\r\n"):
            replacement = replacement[:-2]
        elif replacement.endswith(("\n", "\r")):
            replacement = replacement[:-1]
    # A file with Windows line breaks keeps them, even when the model wrote plain ones.
    # The break right after the match counts too, for a match that holds no break of its own.
    if "\r\n" in original[start:end + 2] and "\r" not in replacement:
        replacement = replacement.replace("\n", "\r\n")
    return original[:start] + replacement + original[end:], match_mode

def build_edit_preview(original: str, updated: str, *, max_chars: int = MAX_DIFF_CHARS) -> dict:
    """ Return bounded diff for display, without changing anything """
    if not all(isinstance(value, str) for value in (original,updated)):
        raise TypeError("original and updated must be strings")

    if type(max_chars) is not int or not 1 <= max_chars <= MAX_DIFF_CHARS:
        raise ValueError(f"max_chars must be between 1 and {MAX_DIFF_CHARS}")

    # og and updated text comparison, prefixing and inclusion of 3 surrounding lines for context
    lines = unified_diff(
        original.splitlines(keepends=True),
        updated.splitlines(keepends=True),
        fromfile="original",
        tofile="updated",
        n=3
    )

    parts = []
    remaining = max_chars + 1

    for line in lines:
        if not line.endswith("\n"):
            line += "\n\\ No newline at end of file\n"

        piece = line[:remaining]
        parts.append(piece)
        remaining -= len(piece)

        if remaining == 0:
            break

    preview = "".join(parts)
    return {
        "diff": preview[:max_chars],
        "truncated": len(preview) > max_chars
    }

def read_edit_snapshot(
        path: str,
        *,
        workspace_root: Path,
        on_file_approval: Callable[[str, str], bool] | None = None,
        on_sensitive_approval: Callable[[str, str, str], bool] | None = None
) -> dict:
    """ Read a bounded UTF-8 snapshot without changing the file """
    # Resolve path & approval request
    file_path = resolve_workspace_path(path, workspace_root, operation="read", on_file_approval=on_file_approval, on_sensitive_approval=on_sensitive_approval)

    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
    # Open file for reading
    descriptor = os.open(file_path, flags)

    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("Editin requires a normal file")

        with os.fdopen(descriptor, "rb", closefd=False) as source:
            raw = source.read(MAX_EDIT_BYTES + 1)

    finally:
        os.close(descriptor)

    if len(raw) > MAX_EDIT_BYTES:
        raise ValueError(f"File exceeds the {MAX_EDIT_BYTES}-byte editing limit")

    content = raw.decode("utf-8")
    if "\x00" in content:
        raise ValueError("Editing does not support text containing NUL characters")

    return {
        # Content with SHA-256 fingerprint
        "path": str(file_path),
        "content": content,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }

def prepare_edit(
        path: str,
        old_text: str,
        new_text: str,
        *,
        workspace_root: Path,
        on_file_approval: Callable[[str, str], bool] | None = None,
        on_sensitive_approval: Callable[[str, str, str], bool] | None = None
) -> dict:
    """ Prepare a complete edit for review without writing to disk """
    # Read original file through approval checks
    snapshot = read_edit_snapshot(path, workspace_root=workspace_root, on_file_approval=on_file_approval, on_sensitive_approval=on_sensitive_approval)
    # Replace the requested text in memory
    updated, match_mode = replace_once(snapshot["content"], old_text, new_text)
    # A whitespace-tolerant match can leave the file as it was
    if updated == snapshot["content"]:
        raise ValueError("This edit wouldn't change the file")

    # Checks if within byte limit
    if "\x00" in updated:
        raise ValueError("Editing does not support text containing NUL characters")
    if len(updated.encode("utf-8")) > MAX_EDIT_BYTES:
        raise ValueError(f"Edited file exceeds the {MAX_EDIT_BYTES}-byte eiditing limit")

    # Diff generation. Rejection if not able to show completely.
    preview = build_edit_preview(snapshot["content"], updated)
    if preview["truncated"]:
        # Say the limit, so the model can size its next edit in one try
        raise ValueError(
            f"Edit diff too large to review: the diff of this edit is over {MAX_DIFF_CHARS:,} characters. "
            "That counts removed lines, added lines and a few unchanged lines around them. "
            "Split the change into smaller edits, such as one class or function at a time."
        )

    # Return proposed content, diff and OG fingerprint
    proposal = {
        "path": snapshot["path"],
        "original_sha256": snapshot["sha256"],
        "updated_content": updated,
        "diff": preview["diff"],
        "match_mode": match_mode,
    }

    requested = Path(path).expanduser()
    if not requested.is_absolute():
        requested = workspace_root.resolve() / requested

    if str(requested) != snapshot["path"]:
        proposal["access_path"] = str(requested)

    return proposal

def verify_edit_snapshot(
        proposal: dict,
        *,
        workspace_root: Path,
        on_file_approval: Callable[[str, str], bool] | None = None,
        on_sensitive_approval: Callable[[str, str, str], bool] | None = None
) -> dict:
    """ Check an edit proposal against current file contents """
    # Rechecks proposal
    current = read_edit_snapshot(
        proposal.get("access_path", proposal["path"]), # Acess path if present. Otherwise proposal path
        workspace_root=workspace_root,
        on_file_approval=on_file_approval,
        on_sensitive_approval=on_sensitive_approval
    )

    # Checks path & compares sha256 fingerprints of current contents and one returned by prepare_edit
    if current["path"] != proposal["path"]:
        raise ValueError("File path changed! Prepare and review a new edit")
    if current["sha256"] != proposal["original_sha256"]:
        raise ValueError("File contents changed! Prepare and review a new edit")

    return current

def apply_edit(
        proposal: dict,
        *,
        workspace_root: Path,
        on_file_approval: Callable[[str, str], bool] | None = None,
        on_edit_approval: Callable[[str, str], bool] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        on_sensitive_approval: Callable[[str, str, str], bool] | None = None
        ) -> str:
    """ Apply an internal proposal after diff approval and a fresh file check """

    def check_cancelled():
        if should_cancel is not None and should_cancel():
            raise PermissionError("Edit cancelled. Nothing was written!")

    check_cancelled()

    if on_edit_approval is None:
        raise PermissionError("Edit approval is required")

    proposal = dict(proposal)
    current = verify_edit_snapshot(proposal, workspace_root=workspace_root, on_file_approval=on_file_approval, on_sensitive_approval=on_sensitive_approval)

    updated = proposal["updated_content"]
    if not isinstance(updated, str):
        raise TypeError("updated_content must be a string")

    raw = updated.encode("utf-8")
    if "\x00" in updated or len(raw) > MAX_EDIT_BYTES:
        raise ValueError("Edited contents  exceed the limit or contain NUL characters")

    preview = build_edit_preview(current["content"], updated)
    if not preview["diff"] or preview["truncated"] or preview["diff"] != proposal["diff"]:
        raise ValueError("Edit preview is unvalid; prepare a new edit")

    target = Path(current["path"])


    def file_state(info):
        return (
            info.st_dev, info.st_ino, info.st_mode,
            info.st_uid, info.st_gid, info.st_nlink,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns,
        )

    original_info = target.lstat()
    before = file_state(original_info)

    if not stat.S_ISREG(original_info.st_mode) or original_info.st_nlink != 1:
        raise  ValueError("Editing requires a regular file with one hard link")

    if (original_info.st_uid != os.geteuid() or original_info.st_mode & 0o7000 or os.listxattr(target)):
        raise ValueError("This file has ownership or metadata that this editor cannot preserve")

    if not os.access(target, os.W_OK):
        raise PermissionError("File is not writable")
    
    check_cancelled()
    if on_edit_approval(str(target), preview["diff"]) is not True:
        raise PermissionError("Edit denied. Nothing was written")
    check_cancelled()

    approved = resolve_workspace_path(
        proposal.get("access_path", str(target)),
        workspace_root,
        operation="write",
        on_file_approval=on_file_approval,
        on_sensitive_approval=on_sensitive_approval,
    )
    if approved != target:
        raise ValueError("File path changed; prepare a new edit")

    # Reuse read access granted earlier
    def approved_read(operation, path):
        return operation == "read" and path == str(target)

    def approved_sensitive_read(operation, path, reason):
        return operation == "read" and path == str(target)

    def recheck():
        check_cancelled()

        verify_edit_snapshot(
            proposal,
            workspace_root=workspace_root,
            on_file_approval=approved_read,
            on_sensitive_approval=approved_sensitive_read,
        )
        if file_state(target.lstat()) != before:
            raise ValueError("File changed. Prepare and review a new edit")

        check_cancelled()

    temporary = None
    try:
        recheck()

        with NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=".oceanus-edit-",
            delete=False,
        ) as output:
            temporary = Path(output.name)
            output.write(raw)
            output.flush()

            if os.fstat(output.fileno()).st_gid != original_info.st_gid:
                os.fchown(output.fileno(), -1, original_info.st_gid)

            os.fchmod(output.fileno(), stat.S_IMODE(original_info.st_mode))
            os.fsync(output.fileno())

        recheck()
        # Commit the edit
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    result = f"Edited {target}."
    # Say when old_text matched only after ignoring whitespace, so the model can check the diff
    match_note = MATCH_NOTES.get(proposal.get("match_mode"))
    if match_note is not None:
        result += " " + match_note
    return result


def edit_file(
        path: str,
        old_text: str,
        new_text: str,
        *,
        workspace_root: Path,
        on_file_approval: Callable[[str, str], bool] | None = None,
        on_edit_approval: Callable[[str, str], bool] | None = None,
        should_cancel: Callable[[], bool] | None =  None,
        on_sensitive_approval: Callable[[str, str, str], bool] | None = None,
) -> str:
    """ Prepare and apply one exact replacement with fresh diff approval """
    if should_cancel is not None and should_cancel():
        raise PermissionError("Edit cancelled. Nothing was written!")

    if on_edit_approval is None:
        raise PermissionError("Edit approval is required!")

    approved_sensitive_reads = set()

    def sensitive_approval(operation, resolved_path, reason):
        """ Remembers which sensitive reads have been approved by user """
        if should_cancel is not None and should_cancel():
            return False

        grant = (resolved_path, reason)
        if operation == "read" and grant in approved_sensitive_reads:
            return True

        if on_sensitive_approval is None:
            return False

        decision = on_sensitive_approval(operation, resolved_path, reason)
        if decision is not True:
            return False
        if should_cancel is not None and should_cancel():
            return False

        if operation == "read":
            approved_sensitive_reads.add(grant)
        return True

    proposal = prepare_edit(
        path,
        old_text,
        new_text,
        workspace_root=workspace_root,
        on_file_approval=on_file_approval,
        on_sensitive_approval=sensitive_approval
    )

    def file_approval(operation, resolved_path):
        if should_cancel is not None and should_cancel():
            return False

        # Exact path was already read with permission during preparation
        if operation == "read" and resolved_path == proposal["path"]:
            return True

        if on_file_approval is None:
            return False

        return on_file_approval(operation, resolved_path) is True

    return apply_edit(
        proposal,
        workspace_root=workspace_root,
        on_file_approval=file_approval,
        on_edit_approval=on_edit_approval,
        should_cancel=should_cancel,
        on_sensitive_approval=sensitive_approval
    )