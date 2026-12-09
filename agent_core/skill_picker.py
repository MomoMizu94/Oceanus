from collections import Counter
import asyncio

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from agent_core.list_rows import ONE_LINE_ROWS_CSS, list_row, name_column_width
from agent_core.skills import Skill, discover_skills


def skill_options(catalog: list[Skill], warnings: list[str], prefix: str = "") -> list[Option]:
    """ Return one row per skill whose name starts with the prefix, then any warnings """
    counts = Counter(skill.name for skill in catalog)
    width = name_column_width(f"${skill.name}" for skill in catalog)
    entries = []
    for skill in catalog:
        if not skill.name.startswith(prefix):
            continue
        if counts[skill.name] > 1:
            # Two skills with one name can't be told apart, so neither can be chosen
            detail = f"Another skill has this name. Rename one of them: {skill.path}"
            entries.append(Option(list_row(f"${skill.name}", detail, width=width), disabled=True))
        else:
            entries.append(Option(list_row(f"${skill.name}", skill.description, width=width), id=skill.name))
    for warning in warnings:
        entries.append(Option(Content.styled(warning, "$text-warning"), disabled=True))
    return entries


def matching_skills(catalog: list[Skill], query: str) -> list[Skill]:
    """ Return the skills whose name or description contains every typed word """
    words = query.lower().split()
    found = []
    for skill in catalog:
        text = f"{skill.name} {skill.description}".lower()
        if all(word in text for word in words):
            found.append(skill)
    return found


class SkillPicker(ModalScreen[str | None]):
    """ Choose a skill name to insert into the current prompt """

    BINDINGS = [
        ("escape", "cancel", "Cancel"),
        # The filter box keeps the keyboard, so these keys move through the list instead
        ("up", "move(-1)", "Up"),
        ("down", "move(1)", "Down"),
    ]
    DEFAULT_CSS = f"""
    SkillPicker {{ align: center middle; }}
    #skill-dialog {{
        width: 90%; max-width: 100; height: auto; max-height: 90%;
        padding: 1 2; border: round $primary; background: $surface;
    }}
    #skill-filter, #skill-filter:focus {{
        border: none; padding: 0; height: 1; margin-bottom: 1; background: $surface;
    }}
    #skill-options {{ height: auto; max-height: 14; {ONE_LINE_ROWS_CSS} }}
    #skill-detail {{
        height: 3; margin-top: 1; color: $text-muted;
        text-overflow: ellipsis;
    }}
    #skill-hint {{ margin-top: 1; color: $text-muted; }}
    """

    def __init__(self) -> None:
        super().__init__()
        self.catalog: list[Skill] = []
        self.warnings: list[str] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="skill-dialog"):
            yield Static("Choose a skill")
            yield Input(placeholder="Type to filter by name or description", id="skill-filter")
            yield OptionList(id="skill-options")
            yield Static("", id="skill-detail", markup=False)
            yield Static("Loading skills…", id="skill-hint", markup=False)

    async def on_mount(self) -> None:
        self.query_one(Input).focus()
        hint = self.query_one("#skill-hint", Static)
        try:
            self.catalog, self.warnings = await asyncio.to_thread(discover_skills)
        except (OSError, ValueError) as error:
            hint.update(f"Could not load skills: {error}")
            return
        self.show_skills(self.query_one(Input).value)
        if self.catalog:
            hint.update("↑↓ choose   Enter insert into your draft   Esc close")
        else:
            hint.update("No local skills found. Check your skill folders. Esc closes this list.")

    def show_skills(self, query: str) -> None:
        """ Fill the list with the skills that match the filter """
        options = self.query_one(OptionList)
        options.clear_options()
        options.add_options(skill_options(matching_skills(self.catalog, query), self.warnings))
        # The first skill that can be chosen is highlighted
        options.action_first()
        if options.highlighted is None:
            self.query_one("#skill-detail", Static).update("")

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        self.show_skills(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        # Enter in the filter box chooses the highlighted skill
        event.stop()
        options = self.query_one(OptionList)
        if options.highlighted is None:
            return
        option = options.get_option_at_index(options.highlighted)
        if not option.disabled and option.id:
            self.dismiss(option.id)

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        # The strip under the list shows the whole description of the highlighted skill
        event.stop()
        detail = ""
        for skill in self.catalog:
            if skill.name == event.option.id:
                detail = skill.description
                break
        self.query_one("#skill-detail", Static).update(detail)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(event.option.id)

    def action_move(self, step: int) -> None:
        options = self.query_one(OptionList)
        if step < 0:
            options.action_cursor_up()
        else:
            options.action_cursor_down()

    def action_cancel(self) -> None:
        self.dismiss(None)
