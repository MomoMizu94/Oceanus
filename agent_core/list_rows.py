""" One-line rows for the terminal app's lists: a name, then a short description """

# Every list uses the same row: the name in a fixed column, then the description.
# The lists set "text-wrap: nowrap" in their CSS, so a long description ends with "…"
# instead of wrapping onto more lines.
from collections.abc import Iterable

from textual.content import Content


NAME_STYLE = "bold $text-accent"
# "dim" fades the row's own color, so a description stays readable on the highlighted row too.
# Textual's $text-muted can't be used here, because it shows as plain white inside a row.
DETAIL_STYLE = "dim"
# Spaces between the name column and the description
GAP = 2
# CSS for any OptionList that shows these rows
ONE_LINE_ROWS_CSS = "text-wrap: nowrap; text-overflow: ellipsis;"


def name_column_width(names: Iterable[str], *, maximum: int = 24) -> int:
    """ Return the width of the name column, so every description starts in the same place """
    longest = 0
    for name in names:
        longest = max(longest, len(name))
    return min(longest, maximum) + GAP


def list_row(name: str, detail: str = "", *, width: int, name_style: str = NAME_STYLE) -> Content:
    """ Return one row with the name in its column and the description after it """
    room = width - GAP
    shown_name = name
    # A name longer than the column is cut, so the descriptions stay lined up
    if len(name) > room:
        shown_name = name[:room - 1] + "…"
    name_part = Content.styled(shown_name.ljust(width), name_style)
    # Line breaks and runs of spaces become single spaces, so the row stays one line
    one_line = " ".join(detail.split())
    detail_part = Content.styled(one_line, DETAIL_STYLE)
    return Content.assemble(name_part, detail_part)
