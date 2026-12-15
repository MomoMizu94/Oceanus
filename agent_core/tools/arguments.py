""" The arguments each tool accepts """

# Oceanus turns these classes into the tool descriptions the model reads.
# The order of the fields, their limits and their descriptions are all part of
# what the model sees, so change them on purpose.
# tests/check_tool_schemas_generated.py compares the result with a saved copy.
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_core.csv_records import FILTER_OPERATORS
from agent_core.pdf_read_limits import MAX_PDF_PAGES, MAX_PDF_READ_CHARS
from agent_core.report_limits import MAX_REPORT_TITLE_CHARS
from agent_core.tools.fetch import MAX_FETCH_URL_CHARS
from agent_core.tools.files import MAX_READ_CHARS, MAX_READ_LINES
from agent_core.tools.web import MAX_QUERY_CHARS


class ToolArguments(BaseModel):
    """ Shared rules for every tool's arguments """
    # extra="forbid" rejects argument names the tool doesn't have.
    # strict=True rejects values of the wrong type. For example, the text "8000"
    # isn't accepted where a whole number is expected.
    # Some fields have a default value. Local models may leave those fields out,
    # and the tool then uses the same default.
    model_config = ConfigDict(extra="forbid", strict=True)


Delimiter = Literal["comma", "semicolon", "tab", "pipe"]
DecimalSeparator = Literal[".", ","]
ColumnIndex = Annotated[int, Field(ge=0)]
# The allowed filter names come from csv_records.py, so this list never falls out of date
FilterOperator = Literal[FILTER_OPERATORS]


# Files and directories

class ReadFileArguments(ToolArguments):
    path: str = Field(description=(
        "File path, either absolute or relative to the workspace directory. "
        "Access outside the workspace requires approval for each read."
    ))
    offset: int = Field(0, ge=0, description=(
        "Character offset, not a line number. Use 0 to start, then the returned next_offset. "
        "To read by line numbers, use read_file_lines."
    ))
    max_chars: int = Field(8000, ge=1, le=MAX_READ_CHARS, description=(
        "Maximum content characters to return. Use 8000 for a normal page."
    ))


class ReadFileLinesArguments(ToolArguments):
    path: str = Field(description="File path, absolute or relative to the workspace.")
    start_line: int = Field(1, ge=1, description="First line to include. Line numbers start at 1.")
    end_line: int = Field(100, ge=1, description=(
        "Last line to include, at least start_line. "
        f"Request at most {MAX_READ_LINES} lines."
    ))


class WriteFileArguments(ToolArguments):
    path: str = Field(description=(
        "File path, either absolute or relative to the workspace directory. "
        "Access outside the workspace requires explicit user approval for this operation. "
        "Access is denied if approval is unavailable."
    ))
    content: str = Field(description=(
        "The text of the new file, at most 16,000 characters. "
        "For a larger file, write the first part, then add the rest with edit_file."
    ))


class EditFileArguments(ToolArguments):
    path: str = Field(description="Existing file path, absolute or relative to the workspace.")
    old_text: str = Field(description="Nonempty exact text to replace. Include enough context for one unique match.")
    new_text: str = Field(description="Replacement text. Must differ from old_text. Empty text deletes the match.")


class ListDirectoryArguments(ToolArguments):
    path: str = Field(description="Directory path, absolute or relative to the workspace. Use '.' for the workspace.")
    max_entries: int = Field(200, ge=1, le=1000, description="Maximum entries to return. Use 200 for a normal listing.")


class SearchFilesArguments(ToolArguments):
    path: str = Field(description="Directory path, absolute or relative to the workspace.")
    query: str = Field(description="Literal text on one line, between 1 and 1000 characters.")
    pattern: str = Field("*", description=(
        "Case-sensitive basename pattern such as *.py or *.txt. Use * for all names. "
        "Use 1 to 100 characters without path separators or line breaks."
    ))


class FindFilesArguments(ToolArguments):
    path: str = Field(description=(
        "Search root, absolute or relative to the workspace. Use '.' for the workspace. "
        "External roots require approval."
    ))
    pattern: str = Field("*", description=(
        "Filename pattern such as *.py or *test*. Use * for all names. "
        "Use 1 to 100 characters without path separators or line breaks."
    ))


class RunShellArguments(ToolArguments):
    command: str = Field(description="The exact shell commmand to execute.")


class LoadSkillArguments(ToolArguments):
    name: str = Field(description="Skill name from the list of available skills.")


class AskUserArguments(ToolArguments):
    question: str = Field(
        min_length=1, max_length=1000,
        description="One short, direct question that ends with a question mark.",
    )
    options: list[str] = Field(
        default=[], max_length=4,
        description="Up to 4 short suggested answers. Put the one you recommend first. The user can also type their own.",
    )


class ExploreArguments(ToolArguments):
    question: str = Field(
        min_length=1, max_length=2000,
        description="One specific question about the workspace's files, with any names or paths you already know.",
    )


# PDFs

class ReadPdfArguments(ToolArguments):
    path: str = Field(description="Local PDF path relative to the workspace or absolute; not a URL.")
    page: int = Field(1, ge=1, le=MAX_PDF_PAGES)
    offset: int = Field(0, ge=0, description="Character offset within this page's extracted text.")
    max_chars: int = Field(8000, ge=1, le=MAX_PDF_READ_CHARS)


class FetchPdfArguments(ToolArguments):
    url: str = Field(min_length=1, max_length=MAX_FETCH_URL_CHARS)
    page: int = Field(1, ge=1, le=MAX_PDF_PAGES)
    offset: int = Field(0, ge=0)
    max_chars: int = Field(8000, ge=1, le=MAX_PDF_READ_CHARS)
    expected_sha256: str | None = Field(None, description="Null for the first read; use the previous sha256 for continuation.")


# Web

class WebSearchArguments(ToolArguments):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS, description=(
        "A nonblank, printable search query on one line."
    ))


class SearchRedditArguments(ToolArguments):
    subreddit: str = Field(description="Board name without r/.")
    query: str = Field(description="Public topic keywords, or empty for general discovery.")
    window: Literal["day", "week", "month"]


class FetchPageArguments(ToolArguments):
    url: str = Field(min_length=1, max_length=MAX_FETCH_URL_CHARS, description=(
        "The exact public page URL to request approval for."
    ))
    only_new: bool = Field(False, description=(
        "True for feed entries unseen since earlier checks. False for ordinary page and full feed reads. "
        "A first feed read establishes the baseline."
    ))


class RenderPageArguments(ToolArguments):
    url: str = Field(min_length=1, max_length=MAX_FETCH_URL_CHARS)


# Reports and images

class ExportPdfArguments(ToolArguments):
    source_path: str = Field(description="Existing Markdown file, absolute or relative to the workspace.")
    path: str = Field(description=(
        "User-requested new .pdf destination, absolute or relative to the workspace root, "
        "never implicitly relative to the source file. For reports/input.md -> output.pdf, pass output.pdf. "
        "If an alternative filename is authorized, preserve the requested parent directory."
    ))
    title: str = Field("Oceanus report", min_length=1, max_length=MAX_REPORT_TITLE_CHARS, description=(
        "PDF document title, such as Research report."
    ))


class ExportCanvasArguments(ToolArguments):
    source_path: str = Field(description="Existing Canvas JSON source, absolute or workspace-relative.")
    path: str = Field(description="New .canvas destination, absolute or workspace-relative.")


class GenerateImageArguments(ToolArguments):
    prompt: str = Field(min_length=1, max_length=4000)
    negative_prompt: str = Field(max_length=4000)
    path: str = Field(description="New .png file, workspace-relative or absolute.")
    size: Literal["square", "landscape", "portrait"]
    seed: int = Field(ge=0, le=9007199254740991)


# CSV

class ProfileCsvArguments(ToolArguments):
    path: str
    delimiter: Delimiter


class CsvFilter(ToolArguments):
    column: ColumnIndex
    operator: FilterOperator
    value: str = Field(max_length=200, description=(
        "Exact text or decimal threshold; empty string for blank/not_blank."
    ))


class LookupCsvRecordsArguments(ToolArguments):
    path: str
    delimiter: Delimiter
    decimal_separator: DecimalSeparator
    columns: list[ColumnIndex] = Field(min_length=1, max_length=20)
    filters: list[CsvFilter] = Field(max_length=8)
    offset: int = Field(ge=0, le=50000)
    limit: int = Field(ge=1, le=100)
    expected_sha256: str | None


class CsvMeasure(ToolArguments):
    column: ColumnIndex
    currency_column: int | None


class CsvExpectedTotal(ToolArguments):
    column: ColumnIndex
    currency: str = Field(description="Three uppercase currency letters, or unspecified.")
    total: str = Field(description="Exact signed decimal using a dot, no grouping separators.")


class CsvAnalysisOptions(ToolArguments):
    delimiter: Delimiter
    decimal_separator: DecimalSeparator
    group_column: int | None = Field(description="Zero-based grouping column, or null.")
    date_column: int | None = Field(description="Zero-based YYYY-MM-DD column for monthly sums, or null.")
    measures: list[CsvMeasure] = Field(min_length=1, max_length=8)
    expected_totals: list[CsvExpectedTotal] = Field(max_length=32)


class AnalyzeCsvArguments(ToolArguments):
    source_path: str
    path: str = Field(description="New .json file in an existing directory.")
    options: CsvAnalysisOptions


class ExportCsvReportArguments(ToolArguments):
    analysis_path: str = Field(description="Existing analyze_csv .json artifact.")
    source_path: str = Field(description="Original CSV used for the analysis.")
    path: str = Field(description="New .md destination.")


class CsvChartOptions(ToolArguments):
    column: ColumnIndex
    currency: str = Field(description="One label present in that measure's totals, such as EUR.")
    grouping: Literal["group", "month"]
    kind: Literal["bar", "line"]
    title: str = Field(min_length=1, max_length=120)
    x_label: str = Field(min_length=1, max_length=120)
    y_label: str = Field(min_length=1, max_length=120)


class ExportCsvChartArguments(ToolArguments):
    analysis_path: str
    source_path: str
    path: str = Field(description="New .png destination relative to workspace root, or absolute.")
    options: CsvChartOptions
