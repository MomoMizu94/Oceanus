from collections.abc import Iterator
from textual.app import App, ComposeResult, SystemCommand
from textual.screen import Screen
from textual.widgets import OptionList, Select, Static, TextArea
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.binding import Binding
from textual.events import Click
from textual import work
from functools import partial
import html
from importlib.resources import files
from pathlib import Path
from inspect import isawaitable
import os
import re
from threading import Event
from copy import deepcopy
from datetime import datetime
import asyncio
import json
import secrets
from http.client import HTTPException

from agent_core.loop import run_agent, DEFAULT_MAX_TURNS
from agent_core.approval_screen import ShellApprovalScreen
from agent_core.file_approval_screen import FileApprovalScreen
from agent_core.memory.session import load_session_state, save_session
from agent_core.memory.recovery import (
    RECOVERY_NOTICE, has_interrupted_tools, load_recovery_session,
    new_session_path, prepare_recovery_messages,
)
from agent_core.shell_sandbox import validate_workspace_root
from agent_core.workspace_screen import WorkspaceScreen
from agent_core.session_picker import SessionPicker
from agent_core.slash_commands import COMMANDS, CommandMenu
from agent_core.model_client import DEFAULT_MODEL
from agent_core.model_profiles import ensure_model_profile, preferred_startup_model
from agent_core.model_discovery import list_ollama_models
from agent_core.edit_approval_screen import EditApprovalScreen
from agent_core.sensitive_approval_screen import SensitiveApprovalScreen
from agent_core.instructions import build_system_prompt
from agent_core.skills import add_skill_catalog, prepare_skill_prompt
from agent_core.tools.registry import CORE_TOOLS, TOOL_REGISTRY
from agent_core.web_approval_screen import WebApprovalScreen
from agent_core.fetch_approval_screen import FetchApprovalScreen
from agent_core.question_screen import QuestionScreen
from agent_core.conversation_message import ConversationMessage
from agent_core.activity_line import ActivityLine
from agent_core.tool_progress import describe_tool_call
from agent_core.streamed_reply import PieceBuffer, StreamedReply
from agent_core.user_settings import load_settings, save_setting
from agent_core.image_preview import ImagePreview
from agent_core.greeting import GreetingPortrait
from agent_core.wal_theme import load_wal_theme
from agent_core.prompt_editor import PromptEditor
from agent_core.reasoning_selector import ReasoningSelector
from agent_core.permission_selector import PermissionSelector
from agent_core.turn_selector import TurnSelector
from agent_core.image_profile_selector import ImageProfileSelector
from agent_core.permissions import PermissionMode, automatically_approve, permission_instructions
from agent_core.chat_reply import ModelConnectionError
from agent_core.digest.notify import notify
from agent_core.digest.settings import load_digest_settings
from agent_core.digest.steps import collect_step, digest_names, open_in_browser, stop_if_cancelled, write_step
from agent_core.model_client import ModelResponseError
from agent_core.tools.image_generation import generate_image_for_user


def saved_tool_heading(function: dict) -> str:
    """ Return the row title for a tool call in a saved conversation, such as "Read notes.txt" """
    # Saved calls keep their arguments as JSON text. Damaged text leaves only the tool's name.
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except (TypeError, ValueError):
        arguments = {}
    return describe_tool_call(function["name"], arguments, finished=True)


# The longest first line a desktop notification shows
NOTIFICATION_BODY_CHARS = 160

# A long conversation slows the screen, because every entry on it is laid out again
# whenever something changes. So only the newest entries stay on screen.
# Older ones are hidden, and "Show earlier messages" brings them back.
LIVE_ENTRIES = 150
# Hiding starts only past this many extra entries, so it doesn't run for every new message
HIDE_AFTER_EXTRA = 50
# How many entries, or saved messages, one click on "Show earlier messages" brings back
EARLIER_BATCH = 100
# An opened session builds only its newest messages. The rest are built when asked for.
SAVED_MESSAGES_SHOWN = 120


def saved_tool_headings(history: list[dict]) -> list[str | None]:
    """ Return each saved message's tool heading, or None, in history order """
    # A tool result names only its call's id. The heading comes from the call itself,
    # which can be in a part of the history that isn't on screen yet.
    # Ids only need to be unique within one reply, and some models reuse ids like "call_0".
    # So each result looks only at the calls of the newest reply before it.
    headings = []
    newest_calls = {}
    for message in history:
        heading = None
        if message.get("role") == "assistant":
            newest_calls = {}
            for call in message.get("tool_calls") or []:
                function = call.get("function")
                if isinstance(function, dict) and isinstance(function.get("name"), str):
                    newest_calls[call.get("id")] = saved_tool_heading(function)
        elif message.get("role") == "tool":
            heading = newest_calls.get(message.get("tool_call_id"))
        headings.append(heading)
    return headings


def notification_body(text: str) -> str:
    """ Return the first line of a reply, short and safe for a notification """
    first_line = ""
    for line in text.splitlines():
        if line.strip():
            first_line = line.strip()
            break
    # Leave out Markdown marks such as "**" or "#", which the notification would show as-is
    first_line = first_line.lstrip("#>-* ").replace("**", "").replace("`", "")
    if len(first_line) > NOTIFICATION_BODY_CHARS:
        first_line = first_line[:NOTIFICATION_BODY_CHARS - 1].rstrip() + "…"
    # Notification servers read the body as simple markup, so "<" and "&" are escaped
    return html.escape(first_line, quote=False)


def has_text_below_view(conversation: VerticalScroll) -> bool:
    """ Tell whether part of the conversation is below what the screen shows """
    # A conversation shorter than the screen fits whole, so nothing is below it.
    # Textual then keeps it at the bottom with a negative scroll position.
    # Its own is_vertical_scroll_end check would say False, as if text were below.
    if conversation.max_scroll_y == 0:
        return False
    return conversation.scroll_offset.y < conversation.max_scroll_y


class OceanusApp(App, inherit_bindings=False):
    """ A terminal interface (TUI) for Oceanus """

    TITLE = "Oceanus"
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (84, "-wide")]
    VERTICAL_BREAKPOINTS = [(0, "-short"), (22, "-regular-height")]

    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("escape", "interrupt_conversation", "Cancel task", show=False),
        # The input box would use these keys to move its cursor, so the app takes them first
        Binding("pageup", "scroll_conversation_page(-1)", "Scroll up", show=False, priority=True),
        Binding("pagedown", "scroll_conversation_page(1)", "Scroll down", show=False, priority=True),
    ]

    # Style
    CSS = """
    Screen {
        layout: vertical;
    }

    #top-line {
        height: 1;
        margin: 1 2 0 2;
    }
    #brand { width: auto; color: $text-accent; text-style: bold; }
    #workspace-path {
        width: 1fr; height: 1; padding-left: 2; color: $text-muted;
        text-overflow: ellipsis; text-wrap: nowrap;
    }
    #transcript-area { layers: greeting default; }
    #conversation.opening { layer: greeting; }
    /* No scrollbar. The "more below" line says when the end is out of view. */
    #conversation { height: 1fr; padding: 1 2; scrollbar-size-vertical: 0; }
    /* "overlay: screen" takes the line out of the layout, so showing it doesn't shrink the
       conversation and shift the text. The offset moves it up onto the conversation's last row. */
    #more-below {
        display: none; overlay: screen; offset: 0 -1; width: 100%; height: 1;
        content-align: center middle; color: $text-accent; background: $panel;
    }
    #more-below:hover { background: $primary-muted; }
    #conversation > ConversationMessage { width: 1fr; }
    #show-earlier {
        display: none; width: 1fr; height: 1; margin-bottom: 1;
        content-align: center middle; color: $text-accent; background: $panel;
    }
    #show-earlier:hover { background: $primary-muted; }
    #activity { height: auto; max-height: 2; color: $text-muted; margin: 0 2; }
    #composer {
        height: auto; min-height: 3; padding: 1; margin: 0 1;
        background: $surface;
    }
    #prompt-mark { width: 2; height: 1; color: $text-accent; text-style: bold; }
    #task-input, #task-input:focus {
        width: 1fr; height: auto; min-height: 1; max-height: 6;
        padding: 0; border: none; background: $surface;
    }
    /* The controls read as one status line: each part as wide as its text, without arrows */
    #model-controls { height: 1; margin: 0 1; }
    #model-controls Select { height: 1; width: auto; margin-right: 1; }
    #model-controls SelectCurrent {
        border: none; background: transparent; padding: 0 1; width: auto;
    }
    #model-controls SelectCurrent .arrow { display: none; }
    /* Hovering or focusing a part shows that it opens a list */
    #model-controls Select:focus > SelectCurrent,
    #model-controls Select:hover > SelectCurrent { background: $panel; }
    /* The row is one line high, so a label that wrapped would hide its end */
    #model-controls SelectCurrent #label { width: auto; text-wrap: nowrap; text-overflow: ellipsis; }
    /* An open list has room for long model names, framed so it stands apart from the prompt */
    #model-controls SelectOverlay {
        width: 44; constrain: inside inside; text-style: none;
        border: round $primary; background: $panel;
    }
    /* The model name takes the space the settings leave, and ends with "…" when there isn't enough */
    #model-controls #model-select { color: $text-accent; text-style: bold; width: 1fr; }
    #model-select SelectCurrent, #model-select SelectCurrent #label { max-width: 100%; }
    #permission-select { color: $accent; }
    Screen.-narrow #model-controls {
        layout: grid; height: 3; grid-size: 2 3; grid-columns: 1fr 1fr; grid-rows: 1 1 1;
    }
    Screen.-narrow #model-controls Select { width: 1fr; }
    #shortcuts { height: 1; margin: 0 2; color: $text-muted; }
    #command-menu {
        display: none; dock: bottom; height: auto; max-height: 100%; margin: 0 1;
        padding: 0 1; border: none; background: $panel;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    /* Every dialog: one frame, then a plain bold title as its first line */
    ModalScreen > Vertical > Static:first-child {
        margin-bottom: 1;
        color: $text-accent;
        text-style: bold;
    }

    ModalScreen > Vertical > VerticalScroll > Static {
        margin-bottom: 1;
    }

    /* Lists inside a dialog have no frame of their own, so frames never nest */
    ModalScreen > Vertical > OptionList,
    ModalScreen > Vertical > OptionList:focus {
        border: none;
        padding: 0;
        background: $surface;
    }

    ModalScreen > Vertical > OptionList > .option-list--option {
        padding: 0 1;
    }

    ModalScreen.-short > Vertical {
        height: 100%;
        padding: 0 2;
    }

    #pending-prompts {
        display: none;
        height: auto;
        max-height: 5;
        border-top: solid $primary;
        padding: 0 2;
    }
    """

    def __init__(self) -> None:
        """ App state initialization """
        super().__init__()
        # Lines that one turn of the mouse wheel scrolls. Textual's default is 2.
        self.scroll_sensitivity_y = 4.0

        # Load wallpaper palette before building the interface
        self.wal_path = Path.home() / ".cache" / "wal" / "colors.json"
        wal_theme = load_wal_theme(self.wal_path)
        self.wal_theme = wal_theme

        if wal_theme is not None:
            self.register_theme(wal_theme)
            self.theme = wal_theme.name

        self.model = DEFAULT_MODEL
        self.busy = False
        # The tool call that's running now, and the title its row gets when it finishes.
        # Only the task's thread changes these.
        self.running_tool_description: str | None = None
        self.tool_row_title: str | None = None
        self.command_selector: Select | None = None
        self.draft_dollar_count = 0
        self.cancel_event = Event()
        self.pending_messages: list[dict] = []
        self.request_previews: dict[Path, ImagePreview] = {}
        # Pieces of the reply the model is writing now, and the widget that shows them
        self.stream_pieces = PieceBuffer()
        self.streamed_reply: StreamedReply | None = None
        # /thinking switches this, and ~/.oceanus/settings.json remembers it
        settings, self.settings_warning = load_settings()
        self.expand_thinking = settings["expand_thinking"]
        # The UI owns the queue. The worker only checks this flag between tool batches
        self.followup_event = Event()
        self.conversation_history: list[dict] = []
        self.active_messages: list[dict] | None = None
        # The oldest saved messages of an opened session that aren't built on screen yet
        self.unbuilt_history: list[dict] = []
        self.tool_headings: list[str | None] = []
        # While older messages are built, new entries go above this one instead of at the end.
        # Their mounts are collected, so the view can wait until they have their heights.
        self.mount_before = None
        self.earlier_mounts: list = []
        self.workspace = Path.cwd().resolve()
        self.session_path = new_session_path()
        self.session_state_saved = False
        self.checkpoint_failed = Event()
        self.coding_prompt = (
            files("agents.coding")
            .joinpath("system_prompt.md")
            .read_text(encoding="utf-8")
        )
        

    def compose(self) -> ComposeResult:
        """ Supplied widgets on screen """
        with Horizontal(id="top-line"):
            yield Static("❯_ Oceanus", id="brand", markup=False)
            workspace_label = Static(str(self.workspace), id="workspace-path", markup=False)
            workspace_label.tooltip = f"{self.workspace}\nSession file: {self.session_path}"
            yield workspace_label
        with Vertical(id="transcript-area"):
            # Tab skips the conversation. Moving focus into it scrolled to the focused entry,
            # which could jump far up a long conversation. Clicks still reach its entries.
            with VerticalScroll(
                id="conversation", classes="opening", can_focus=False, can_focus_children=False,
            ):
                yield Static("↑ Show earlier messages", id="show-earlier", markup=False)
                yield GreetingPortrait()
            yield Static("↓ More below", id="more-below", markup=False)
            yield CommandMenu(id="command-menu")
        yield ActivityLine(id="activity")
        with VerticalScroll(id="pending-prompts") as pending:
            pending.border_title = "Queued"
            yield Static("", id="pending-text", markup=False)
        with Horizontal(id="composer"):
            yield Static("›", id="prompt-mark")
            yield PromptEditor(disabled=True, id="task-input")
        with Horizontal(id="model-controls"):
            yield Select(
                [("GPT-4.1", DEFAULT_MODEL)], value=self.model,
                allow_blank=False, disabled=True, compact=True, id="model-select",
            )
            yield ReasoningSelector(id="reasoning-select", compact=True)
            yield PermissionSelector(id="permission-select", compact=True)
            yield TurnSelector(id="turn-select", compact=True)
            yield ImageProfileSelector(id="image-select", compact=True)
        yield Static("/ commands   $ skills   Shift+Enter newline", id="shortcuts", markup=False)

    async def on_mount(self) -> None:
        # Runs after interface mounts
        if self.settings_warning is not None:
            self.notify(self.settings_warning, severity="warning")
        editor = self.query_one(PromptEditor)
        editor.command_menu = self.query_one(CommandMenu)
        editor.command_names = set(self.command_descriptions())
        for control in self.query("#model-controls Select"):
            self.watch(control, "expanded", partial(self.selector_toggled, control), init=False)
        self.set_interval(1.0, self.reload_wal_theme)
        # Show or hide the "more below" line whenever the view or the content moves
        conversation = self.query_one("#conversation", VerticalScroll)
        self.watch(conversation, "scroll_y", self.check_more_below_soon, init=False)
        self.watch(conversation, "virtual_size", self.check_more_below_soon, init=False)
        self.watch(conversation, "size", self.check_more_below_soon, init=False)
        # About ten screen updates a second keep up with the model without slowing the screen
        self.set_interval(0.1, self.show_stream_pieces)
        self.sub_title = "Loading Ollama models..."
        selector = self.query_one("#model-select", Select)
        task_input = self.query_one("#task-input", PromptEditor).focus()

        try:
            names = await asyncio.to_thread(list_ollama_models)
        except (OSError, ValueError, HTTPException):
            names = []
            self.notify("Could not list Ollama models. Only GPT-4.1 is listed.", severity="warning")

        local_options = [
            (name, f"ollama_chat/{name}")
            for name in names
        ]
        selector.set_options(
            [
                ("GPT-4.1 - OpenAI API", DEFAULT_MODEL),
                *local_options,
            ]
        )

        local_models = [value for _, value in local_options]
        self.model = local_models[0] if local_models else DEFAULT_MODEL
        try:
            preferred = preferred_startup_model(local_models)
        except (OSError, ValueError) as error:
            # A broken profiles file is reported, and the app still starts
            preferred = None
            self.notify(f"Couldn't read the model profiles: {error}", severity="warning")
        if preferred is not None:
            self.model = preferred
        elif "ollama_chat/qwen2.5:7b" in local_models:
            self.model = "ollama_chat/qwen2.5:7b"

        selector.value = self.model
        self.query_one(ReasoningSelector).set_model(self.model)
        selector.disabled = False
        task_input.disabled = False
        self.sub_title = self.model
        task_input.focus()

    def notify_if_away(self, summary: str, text: str) -> None:
        """ Show a desktop notification when the Oceanus window isn't in front """
        # The terminal tells Textual when its window gains or loses focus.
        # While the user looks at Oceanus, a notification would only get in the way.
        if self.app_focus:
            return
        body = notification_body(text)
        # notify-send runs as a separate program, so it gets its own thread
        self.run_worker(partial(notify, summary, body), thread=True, exit_on_error=False)

    def check_more_below_soon(self, _value=None) -> None:
        # Sizes change in steps while the screen lays itself out.
        # Checking after the next screen update reads the settled sizes.
        self.call_after_refresh(self.update_more_below)

    def update_more_below(self) -> None:
        """ Show the "more below" line only while the end of the conversation is out of view """
        conversation = self.query_one("#conversation", VerticalScroll)
        more_below = self.query_one("#more-below", Static)
        # The greeting screen has nothing below it
        greeting_shown = conversation.has_class("opening")
        more_below.display = not greeting_shown and has_text_below_view(conversation)

    def on_click(self, event: Click) -> None:
        # The input box is taller than its one line of text.
        # A click on its frame or on the "›" mark also starts typing.
        clicked = event.widget
        if clicked is None:
            return
        if clicked.id in ("composer", "prompt-mark"):
            editor = self.query_one("#task-input", PromptEditor)
            if not editor.disabled:
                editor.focus()
        elif clicked.id == "more-below":
            conversation = self.query_one("#conversation", VerticalScroll)
            conversation.scroll_end(animate=False)
            conversation.anchor()
        elif clicked.id == "show-earlier":
            self.run_worker(self.show_earlier_entries(), exclusive=True, group="show-earlier")

    def reload_wal_theme(self) -> None:
        new_theme = load_wal_theme(self.wal_path)

        # Keep the current colors until a complete palette is available
        if new_theme is None or new_theme ==  self.wal_theme:
            return

        self.wal_theme = new_theme
        self.register_theme(new_theme)

        if self.theme == new_theme.name:
            # The name stayed the same. Colors changed
            # Only assigning the name would not trigger Textual theme update
            self.mutate_reactive(App.theme)
        else:
            self.theme = new_theme.name

    def write_message(
        self,
        message: str,
        *,
        kind: str = "notice",
        heading: str | None = None,
        attachments=None,
    ) -> None:
        if kind == "user":
            self.request_previews.clear()
        entry = ConversationMessage(
            kind, message, heading=heading, attachments=attachments, workspace=self.workspace,
            request_previews=self.request_previews,
        )
        self.mount_entry(entry)

    def mount_entry(self, entry) -> None:
        """ Add one entry to the end of the conversation """
        conversation = self.query_one("#conversation", VerticalScroll)
        if conversation.has_class("opening"):
            conversation.remove_class("opening")
            conversation.remove_children(GreetingPortrait)
        # Older messages that are built on request go above the oldest entry
        if self.mount_before is not None:
            self.earlier_mounts.append(conversation.mount(entry, before=self.mount_before))
            return
        follow_output = not has_text_below_view(conversation)
        conversation.mount(entry)

        # Follow later layout changes while at the bottom
        if follow_output:
            conversation.anchor()
            # Hide old entries only while the user is at the bottom.
            # Hiding entries above the view would move the text the user is reading.
            self.hide_old_entries()

    def conversation_entries(self) -> list:
        """ Return the conversation's messages and replies, oldest first """
        conversation = self.query_one("#conversation", VerticalScroll)
        entries = []
        for child in conversation.children:
            if isinstance(child, (ConversationMessage, StreamedReply)):
                entries.append(child)
        return entries

    def hide_old_entries(self) -> None:
        """ Hide the oldest entries when too many are on screen """
        shown = []
        for entry in self.conversation_entries():
            if entry.display:
                shown.append(entry)
        if len(shown) <= LIVE_ENTRIES + HIDE_AFTER_EXTRA:
            return
        # Textual skips hidden widgets when it lays out the screen, so they cost almost nothing
        hide_count = len(shown) - LIVE_ENTRIES
        for entry in shown[:hide_count]:
            entry.display = False
        self.update_show_earlier()

    def update_show_earlier(self) -> None:
        """ Show the "Show earlier messages" line while older entries are hidden or not built """
        has_hidden = False
        for entry in self.conversation_entries():
            if not entry.display:
                has_hidden = True
                break
        line = self.query_one("#show-earlier", Static)
        line.display = has_hidden or bool(self.unbuilt_history)

    async def show_earlier_entries(self) -> None:
        """ Bring back one batch of older entries above the ones on screen """
        entries = self.conversation_entries()
        # The newest entry above the view stays where it is, so the text doesn't jump
        first_shown = None
        hidden = []
        for entry in entries:
            if entry.display:
                if first_shown is None:
                    first_shown = entry
            else:
                hidden.append(entry)

        if hidden:
            # Hidden entries are newer than unbuilt ones, so they come back first
            for entry in hidden[-EARLIER_BATCH:]:
                entry.display = True
        elif self.unbuilt_history:
            batch = self.unbuilt_history[-EARLIER_BATCH:]
            del self.unbuilt_history[-EARLIER_BATCH:]
            # The unbuilt part is always the start of the history, so the batch starts here
            batch_start = len(self.unbuilt_history)
            # Building old user messages must not change the image previews of the current request
            current_previews = self.request_previews
            self.request_previews = {}
            self.mount_before = entries[0] if entries else None
            self.earlier_mounts = []
            try:
                self.write_saved_messages(batch, batch_start)
            finally:
                self.mount_before = None
                self.request_previews = current_previews
            # Wait until the new entries are on screen, so they have their heights
            for mounting in self.earlier_mounts:
                await mounting
            self.earlier_mounts = []
        self.update_show_earlier()

        if first_shown is not None:
            conversation = self.query_one("#conversation", VerticalScroll)
            conversation.release_anchor()
            # Keep the entry that was at the top where it was, after the new entries got their size.
            # The layout sometimes needs a second screen update, so the scroll is repeated once.
            for _ in range(2):
                # Textual gives the app no waiting task of its own outside tests.
                # The app's wait_for_refresh() fails there, so the conversation waits instead.
                await conversation.wait_for_refresh()
                conversation.scroll_to_widget(first_shown, top=True, animate=False, immediate=True)

    def write_user_message(self, text: str, attachments=None) -> None:
        heading = None
        if isinstance(attachments, list) and attachments:
            count = len(attachments)
            noun = "image" if count == 1 else "images"
            heading = f"You · {count} {noun}"
        self.write_message(text, kind="user", heading=heading, attachments=attachments)

    def selector_toggled(self, selector: Select, expanded: bool) -> None:
        if expanded or self.command_selector is not selector:
            return
        self.command_selector = None
        self.call_after_refresh(self.focus_after_selection, selector)

    def focus_after_selection(self, selector: Select) -> None:
        if self.focused is selector:
            self.query_one(PromptEditor).focus()

    def get_system_commands(self, screen: Screen) -> Iterator[SystemCommand]:
        for command in super().get_system_commands(screen):
            if command.title in ("Theme", "Keys"):
                yield command

    def command_descriptions(self) -> dict[str, str]:
        commands = COMMANDS.copy()
        if self.checkpoint_failed.is_set() and not self.busy:
            commands["save"] = "Retry saving this conversation"
        for command in self.get_system_commands(self.screen):
            commands[command.title.lower()] = command.help
        return commands

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        editor = event.text_area
        if not isinstance(editor, PromptEditor) or editor.command_menu is None:
            return
        menu = editor.command_menu
        draft = editor.text
        word = editor.skill_word_at_cursor()
        opening_skills = word is not None and (menu.skill_prefix is None or not menu.display)
        dollar_count = draft.count("$")
        if dollar_count > self.draft_dollar_count or opening_skills:
            menu.skill_catalog = None
            menu.load_skills()
        self.draft_dollar_count = dollar_count
        editor.highlight_tokens(menu.skill_names)
        self.update_prompt_menu(editor)

    def on_text_area_selection_changed(self, event: TextArea.SelectionChanged) -> None:
        # Moving the cursor away from a $skill word closes its list, and moving back opens it
        editor = event.text_area
        if isinstance(editor, PromptEditor) and editor.command_menu is not None:
            self.update_prompt_menu(editor)

    def update_prompt_menu(self, editor: PromptEditor) -> None:
        """ Show the commands for a draft like "/mo", or the skills for the $word at the cursor """
        menu = editor.command_menu
        draft = editor.text
        # Commands only work as the whole draft. Skills can be named anywhere in it.
        word = editor.skill_word_at_cursor()
        if re.fullmatch(r"/[a-z]*", draft):
            menu.show_matches(draft[1:], self.command_descriptions())
        elif word is not None:
            typed = word[2]
            # Typing more letters filters the list. Opening it again starts from the top.
            if not menu.display or menu.skill_prefix != typed:
                menu.show_skill_matches(typed)
        else:
            menu.display = False

    def on_command_menu_skills_loaded(self, event: CommandMenu.SkillsLoaded) -> None:
        editor = self.query_one(PromptEditor)
        editor.highlight_tokens(self.query_one(CommandMenu).skill_names)

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if isinstance(event.option_list, CommandMenu) and event.option.id:
            event.stop()
            editor = self.query_one(PromptEditor)
            if not event.option_list.display:
                return
            if event.option_list.skill_prefix is not None:
                editor.complete_skill(event.option.id)
            elif re.fullmatch(r"/[a-z]*", editor.text):
                await self.invoke_prompt_command(event.option.id)

    async def invoke_prompt_command(self, name: str) -> None:
        editor = self.query_one(PromptEditor)
        if editor.disabled or editor.paste_pending or len(self.screen_stack) != 1:
            return
        system_actions = {command.title.lower(): command.callback for command in self.get_system_commands(self.screen)}
        if name not in self.command_descriptions():
            self.notify(f"Unknown command /{name}. Type / to see the commands.")
            return
        if name == "image":
            # /image needs words after it, so leave the command in the editor for the user to finish
            editor.load_text("/image ")
            editor.move_cursor(editor.document.end)
            self.query_one(CommandMenu).display = False
            editor.focus()
            return
        if name == "digest":
            # /digest needs a digest's name. With only one digest set up, its name is filled in.
            names = digest_names()
            text = "/digest "
            if len(names) == 1:
                text += names[0]
            editor.load_text(text)
            editor.move_cursor(editor.document.end)
            self.query_one(CommandMenu).display = False
            editor.focus()
            if not names:
                self.notify("No digests are set up yet. Add one in ~/.oceanus/digests/.")
            elif len(names) > 1:
                self.notify("Digests: " + ", ".join(names))
            return
        editor.load_text("")
        self.query_one(CommandMenu).display = False
        editor.focus()
        if name in ("model", "reasoning", "permissions", "turns", "imagemodel"):
            selector_id = {"permissions": "permission", "turns": "turn", "imagemodel": "image"}.get(name, name)
            selector = self.query_one(f"#{selector_id}-select", Select)
            if selector.disabled:
                reason = "Wait for the current task to finish." if self.busy else str(selector.tooltip)
                self.notify(reason)
            else:
                self.command_selector = selector
                selector.focus()
                selector.action_show_overlay()
            return
        actions = {
            "exit": self.action_quit, "continue": self.action_continue_session,
            "open": self.action_open_session,
            "cancel": self.action_cancel_task, "skills": editor.action_choose_skill,
            "save": self.retry_session_save, "thinking": self.toggle_thinking,
        }
        actions.update(system_actions)
        result = actions[name]()
        if isawaitable(result):
            await result

    async def on_prompt_editor_submitted(self, event: PromptEditor.Submitted) -> None:
        event.stop()
        task_input = self.query_one("#task-input", PromptEditor)
        task = event.text

        if task_input.disabled or task_input.read_only or task_input.paste_pending:
            return
        # Keep image-only prompts and preserve the user's exact text
        if not task.strip() and not event.attachments:
            return
        if not event.attachments and task.strip() == "$":
            self.query_one(CommandMenu).show_skill_matches("")
            return
        if task.lstrip().startswith("/"):
            token, *arguments = task.split(maxsplit=1)
            if token == "/image" and event.attachments:
                self.notify("/image takes only words, not images.", severity="warning")
                return
            if token == "/image" and arguments:
                self.start_image_command(arguments[0])
                return
            if token == "/digest" and event.attachments:
                self.notify("/digest takes a digest's name, not images.", severity="warning")
                return
            if token == "/digest" and arguments:
                self.start_digest_command(arguments[0].strip())
                return
            if (arguments or event.attachments) and token[1:] in self.command_descriptions():
                self.notify(f"Enter {token} on its own. It takes no arguments or images.", severity="warning")
                return
        if not event.attachments and re.fullmatch(r"/[a-z]*", task.strip()):
            prefix = task.strip()[1:]
            selected = self.query_one(CommandMenu).selection_name()
            if selected and selected.startswith(prefix):
                await self.invoke_prompt_command(selected)
            elif prefix:
                await self.invoke_prompt_command(prefix)
            else:
                self.query_one(CommandMenu).show_matches("", self.command_descriptions())
            return

        if self.busy and self.cancel_event.is_set():
            self.notify("Wait for cancellation to finish before sending.")
            return
        if not self.busy and self.checkpoint_failed.is_set() and not self.retry_session_save():
            return
        message = {"role": "user", "content": task}
        if event.attachments:
            message["attachments"] = deepcopy(event.attachments)
        task_input.load_text("")
        if self.busy:
            self.pending_messages.append(message)
            self.followup_event.set()
            self.refresh_pending_prompts()
            return
        self.start_messages([message])

    def start_image_command(self, request: str) -> None:
        """ Start /image, which skips the chat model """
        # The chat model never sees the request.
        # The prompt-writing model writes the prompt, and ComfyUI draws the picture.
        if self.busy:
            self.notify("Wait for the current task to finish before using /image.")
            return
        self.query_one("#task-input", PromptEditor).load_text("")
        self.cancel_event.clear()
        self.busy = True
        self.query_one("#model-select", Select).disabled = True
        self.query_one(ReasoningSelector).set_task_busy(True)
        permission_selector = self.query_one(PermissionSelector)
        permission_mode = permission_selector.mode
        permission_selector.set_task_busy(True)
        self.query_one(TurnSelector).set_task_busy(True)
        image_selector = self.query_one(ImageProfileSelector)
        image_profile = image_selector.image_profile
        image_selector.set_task_busy(True)
        self.sub_title = f"{self.model} | Drawing..."
        # The request is shown here but isn't added to the conversation the chat model reads
        self.write_user_message(f"/image {request}")
        self.query_one(PromptEditor).placeholder = "Queue a follow-up"
        self.query_one(ActivityLine).start("Drawing…")
        self.run_image_command(request, self.model, permission_mode, image_profile)

    def image_approval(self, permission_mode: PermissionMode, action: str, ask_user, *arguments) -> bool:
        """ Decide a /image approval the same way chat tasks do """
        if self.cancel_event.is_set():
            return False
        # Full Access approves on its own. Other modes ask the user.
        if automatically_approve(permission_mode, action, self.workspace):
            return True
        decision = ask_user(*arguments)
        return decision is True and not self.cancel_event.is_set()

    @work(thread=True)
    def run_image_command(
        self, request: str, model: str, permission_mode: PermissionMode, image_profile: str,
    ) -> None:
        """ Make the /image picture in a background thread """
        # The time in the file name gives each picture a new file
        file_name = datetime.now().strftime("image-%Y%m%d-%H%M%S.png")
        seed = secrets.randbelow(2**32)

        def file_approval(operation: str, path: str) -> bool:
            return self.image_approval(permission_mode, "file", self.request_file_approval, operation, path)

        def sensitive_approval(operation: str, path: str, reason: str) -> bool:
            return self.image_approval(
                permission_mode, "sensitive", self.request_sensitive_approval, operation, path, reason,
            )

        try:
            result = generate_image_for_user(
                request, file_name, "square", seed, workspace_root=self.workspace, active_model=model,
                on_file_approval=file_approval, on_sensitive_approval=sensitive_approval,
                should_cancel=self.cancel_event.is_set, on_progress=self.report_progress,
                require_write_approval=permission_mode == PermissionMode.READ_ONLY,
                image_profile=image_profile,
            )
        except Exception as error:
            self.call_from_thread(self.finish_image_command, None, f"{type(error).__name__}: {error}")
        else:
            self.call_from_thread(self.finish_image_command, result, None)

    def finish_image_command(self, result: str | None, error: str | None) -> None:
        """ Show the /image result and unlock the editor """
        if error is not None:
            self.write_message(error, kind="error")
        else:
            # A tool message with a path shows the picture's preview
            self.write_message(result, kind="tool", heading="Drew a picture")
        # No conversation changed, so finish_task only unlocks the editor and sends queued messages
        self.finish_task(None, None, failed=error is not None)

    def start_digest_command(self, name: str) -> None:
        """ Start /digest, which collects a digest's sources and writes its report """
        # The digest picks its own model from its settings, not the chat's model.
        # Its report goes to files, and the chat model's conversation stays as it was.
        if self.busy:
            self.notify("Wait for the current task to finish before using /digest.")
            return
        try:
            settings = load_digest_settings(name)
        except ValueError as error:
            self.notify(str(error), severity="error")
            return
        self.query_one("#task-input", PromptEditor).load_text("")
        self.cancel_event.clear()
        self.busy = True
        self.query_one("#model-select", Select).disabled = True
        self.query_one(ReasoningSelector).set_task_busy(True)
        self.query_one(PermissionSelector).set_task_busy(True)
        self.query_one(TurnSelector).set_task_busy(True)
        self.query_one(ImageProfileSelector).set_task_busy(True)
        self.sub_title = f"{self.model} | Writing the {name} digest..."
        self.write_user_message(f"/digest {name}")
        self.query_one(PromptEditor).placeholder = "Queue a follow-up"
        self.query_one(ActivityLine).start("Collecting…")
        self.run_digest_command(name, settings)

    @work(thread=True)
    def run_digest_command(self, name: str, settings) -> None:
        """ Collect and write the digest in a background thread """

        def say(line: str) -> None:
            self.call_from_thread(self.show_activity, line)

        def sleep(seconds: float) -> None:
            # Waiting for Twelve Data's next minute ends at once when the user presses Esc
            if self.cancel_event.wait(seconds):
                raise InterruptedError("The digest was cancelled")

        now = datetime.now().astimezone()
        try:
            snapshot_file, worked = collect_step(name, settings, now, say=say, sleep=sleep)
            if worked == 0:
                raise ValueError("No source worked, so there's nothing to write about")
            stop_if_cancelled(self.cancel_event.is_set)
            page = write_step(
                name, settings, snapshot_file, None, say=say, should_cancel=self.cancel_event.is_set, sleep=sleep,
            )
        except InterruptedError:
            self.call_from_thread(self.finish_digest_command, None, "The digest was cancelled.")
        except (ValueError, ModelResponseError, ModelConnectionError) as error:
            self.call_from_thread(self.finish_digest_command, None, f"The digest stopped: {error}")
        except Exception as error:
            self.call_from_thread(self.finish_digest_command, None, f"{type(error).__name__}: {error}")
        else:
            self.call_from_thread(self.finish_digest_command, page, None)

    def finish_digest_command(self, page: Path | None, error: str | None) -> None:
        """ Show where the digest was saved, open it, and unlock the editor """
        if error is not None:
            self.write_message(error, kind="error")
        else:
            text = f"Saved {page}, with the Markdown copy next to it."
            if open_in_browser(page):
                text += " It's opening in your browser."
            self.write_message(text, kind="tool", heading="Wrote the digest")
        # No conversation changed, so finish_task only unlocks the editor and sends queued messages
        self.finish_task(None, None, failed=error is not None)

    def refresh_pending_prompts(self) -> None:
        panel = self.query_one("#pending-prompts", VerticalScroll)
        panel.display = bool(self.pending_messages)
        rows = []
        for message in self.pending_messages:
            text = message["content"].strip() or "Image attachment"
            rows.append(text)
        panel.query_one(Static).update("\n".join(rows))
        if rows:
            panel.scroll_end(animate=False)

    def start_messages(self, messages: list[dict], *, continues_unfinished_task: bool = False) -> None:
        # continues_unfinished_task is True when these messages stopped a task halfway
        self.cancel_event.clear()
        self.busy = True
        self.query_one("#model-select", Select).disabled = True
        reasoning_selector = self.query_one(ReasoningSelector)
        reasoning = reasoning_selector.reasoning
        reasoning_selector.set_task_busy(True)
        permission_selector = self.query_one(PermissionSelector)
        permission_mode = permission_selector.mode
        permission_selector.set_task_busy(True)
        turn_selector = self.query_one(TurnSelector)
        max_turns = turn_selector.max_turns
        turn_selector.set_task_busy(True)
        image_selector = self.query_one(ImageProfileSelector)
        image_profile = image_selector.image_profile
        image_selector.set_task_busy(True)
        self.sub_title = f"{self.model} | Working..."
        for message in messages:
            self.write_user_message(message["content"], message.get("attachments"))
        self.query_one(PromptEditor).placeholder = "Queue a follow-up"
        self.query_one(ActivityLine).start("Working…")

        latest = messages[-1]
        self.run_task(
            latest["content"], deepcopy(self.conversation_history), self.model,
            attachments=latest.get("attachments", []), earlier_submissions=messages[:-1],
            reasoning=reasoning,
            permission_mode=permission_mode,
            active_messages=deepcopy(self.active_messages),
            max_turns=max_turns,
            image_profile=image_profile,
            continues_unfinished_task=continues_unfinished_task,
        )

    def report_progress(self, message: str) -> None:
        # The loop adds this prefix to intermediate agent replies
        if message.startswith("Agent: "):
            text = message.removeprefix("Agent: ")
            self.call_from_thread(self.write_message, text, kind="assistant")
        elif message.startswith("Progress: "):
            # This sums up the last few tool calls for the model.
            # Their rows are already on screen, so the app doesn't repeat them.
            return
        elif message.startswith(("This is model turn: ", "Running tool: ")):
            activity = message.removeprefix("This is model turn: ")
            if activity != message:
                activity = f"Model turn {activity}"
            self.call_from_thread(self.show_activity, activity)
        else:
            self.call_from_thread(self.write_message, message, kind="status")

    def report_model_stream(self, event: str, text: str) -> None:
        """ Follow the reply the model is writing, from the task's thread """
        # Pieces only go into the buffer. Waiting for the screen after every piece would slow the task.
        if event in ("thinking", "content"):
            self.stream_pieces.add(event, text)
        elif event == "start":
            self.call_from_thread(self.start_streamed_reply)
        elif event == "end":
            self.call_from_thread(self.end_streamed_reply, text == "kept")

    def start_streamed_reply(self) -> None:
        """ Add an empty reply that fills in as the model writes """
        # Pieces left from an earlier reply belong to that reply
        self.stream_pieces.take()
        self.streamed_reply = StreamedReply(expand_thinking=self.expand_thinking)
        self.mount_entry(self.streamed_reply)

    async def show_stream_pieces(self) -> None:
        """ Move waiting pieces onto the screen """
        pieces = self.stream_pieces.take()
        reply = self.streamed_reply
        if pieces and reply is not None:
            await reply.add_pieces(pieces)

    async def end_streamed_reply(self, kept: bool) -> None:
        """ Show the last pieces, then keep only the thinking block """
        reply = self.streamed_reply
        self.streamed_reply = None
        pieces = self.stream_pieces.take()
        if reply is None:
            return
        # The reply's lock makes these wait for an update the timer may have started
        if pieces:
            await reply.add_pieces(pieces)
        await reply.finish(kept)

    def show_activity(self, message: str) -> None:
        self.query_one("#activity", Static).update(message)

    def report_tool_start(self, tool_name: str, arguments) -> None:
        """ Say which tool runs now, from the task's thread """
        self.running_tool_description = describe_tool_call(tool_name, arguments)
        # The row added when the tool finishes uses the past tense, such as "Read notes.txt"
        self.tool_row_title = describe_tool_call(tool_name, arguments, finished=True)
        self.call_from_thread(self.show_activity, self.running_tool_description)

    def report_tool_result(self, tool_name: str, result: str) -> None:
        # A tool that was refused never started, so its row shows the tool's own name
        heading = self.tool_row_title or tool_name
        self.tool_row_title = None
        self.running_tool_description = None
        self.call_from_thread(
            self.write_message,
            result,
            kind="tool",
            heading=heading,
        )

    def report_tool_status(self, tool_name: str, status: str) -> None:
        # The loop reports the status just before the result.
        # A failed call's row says so in its title, such as "Reading notes.txt: error".
        if status != "success":
            attempt = self.running_tool_description or tool_name
            self.tool_row_title = f"{attempt}: {status}"

    def request_file_approval(self, operation: str, path: str) -> bool:
        # Schedules show_file_approval to the UI thread
        return self.call_from_thread(self.show_file_approval, operation, path)    

    def request_approval(self, command: str, working_directory: str) -> bool:
        # Schedules show_shell_approval to the UI thread
        return self.call_from_thread(self.show_shell_approval, command, working_directory)

    def request_search_approval(self, path: str, query: str, pattern: str) -> bool:
        return self.call_from_thread(self.show_search_approval, path, query, pattern)

    def request_edit_approval(self, path: str, diff: str) -> bool:
        # Schedules show_shell_approval to the UI thread
        return self.call_from_thread(self.show_edit_approval, path, diff)

    def request_sensitive_approval(self, operation: str, path: str, reason: str) -> bool:
        return self.call_from_thread(self.show_sensitive_approval, operation, path, reason)

    def request_discovery_approval(self, path: str, pattern: str) -> bool:
        return self.call_from_thread(self.show_discovery_approval, path, pattern)

    def request_web_approval(self, query: str) -> bool:
        return self.call_from_thread(self.show_web_approval, query)

    def request_render_approval(self, url: str) -> bool:
        return self.call_from_thread(self.show_render_approval, url)

    def request_pdf_fetch_approval(self, url: str) -> bool:
        return self.call_from_thread(self.show_pdf_fetch_approval, url)

    def request_fetch_approval(self, url: str) -> bool:
        return self.call_from_thread(self.show_fetch_approval, url)

    def request_user_answer(self, question: str, options: list[str]) -> str | None:
        # The task runs in its own thread, so the dialog is opened on the screen's thread
        return self.call_from_thread(self.show_question, question, options)

    async def show_question(self, question: str, options: list[str]) -> str | None:
        """ Show the model's question and wait for the answer """
        if self.cancel_event.is_set():
            return None
        answer = await self.push_screen_wait(QuestionScreen(question, options))
        if self.cancel_event.is_set():
            return None
        return answer

    def on_select_changed(self, event: Select.Changed) -> None:
        """ Called when model selection changes. Updates model & header.
         Busy check rejects selection that was triggered after task start. """
        if event.select.id != "model-select":
            return

        if self.busy:
            event.select.value = self.model
            return

        if not isinstance(event.value, str) or event.value != event.select.value:
            return

        self.model = event.value
        self.sub_title = self.model
        self.query_one(ReasoningSelector).set_model(self.model)

    async def show_file_approval(self, operation: str, path: str) -> bool:
        # Avoid opening a dialog after cancellation
        if self.cancel_event.is_set():
            return False

        decision = await self.push_screen_wait(FileApprovalScreen(operation, path))
        return decision is True and not self.cancel_event.is_set()

    async def show_shell_approval(self, command: str, working_directory: str) -> bool:
        # Avoid openining a dialog after cancellation
        if self.cancel_event.is_set():
            return False

        decision = await self.push_screen_wait(ShellApprovalScreen(command, working_directory))
        return decision is True and not self.cancel_event.is_set()

    async def show_search_approval(self, path: str, query: str, pattern: str) -> bool:
        if self.cancel_event.is_set():
            return False

        decision = await self.push_screen_wait(FileApprovalScreen("search", path, query=query, pattern=pattern))
        return decision is True and not self.cancel_event.is_set()

    async def show_edit_approval(self, path: str, diff: str) -> bool:
        # Avoid openining a dialog after cancellation
        if self.cancel_event.is_set():
            return False

        decision = await self.push_screen_wait(EditApprovalScreen(path, diff))
        return decision is True and not self.cancel_event.is_set()

    async def show_sensitive_approval(self, operation: str, path: str, reason: str) -> bool:
        # Avoid openining a dialog after cancellation
        if self.cancel_event.is_set():
            return False

        decision = await self.push_screen_wait(SensitiveApprovalScreen(operation, path, reason))
        return decision is True and not self.cancel_event.is_set()

    async def show_discovery_approval(self, path: str, pattern: str) -> bool:
        if self.cancel_event.is_set():
            return False

        screen = FileApprovalScreen("discovery", path, pattern=pattern)
        decision = await self.push_screen_wait(screen)

        if decision is not True:
            return False

        if self.cancel_event.is_set():
            return False

        return True

    async def show_web_approval(self, query: str) -> bool:
        # Cancellation can arrive before UI receives the request
        if self.cancel_event.is_set():
            return False

        decision = await self.push_screen_wait(WebApprovalScreen(query))
        if decision is not True:
            return False

        # Cancellation can arrive while user is deciding
        if self.cancel_event.is_set():
            return False

        return True
    

    async def show_render_approval(self, url: str) -> bool:
        if self.cancel_event.is_set():
            return False
        decision = await self.push_screen_wait(FetchApprovalScreen(url, rendered=True))
        return decision is True and not self.cancel_event.is_set()

    async def show_pdf_fetch_approval(self, url: str) -> bool:
        if self.cancel_event.is_set():
            return False
        decision = await self.push_screen_wait(FetchApprovalScreen(url, pdf=True))
        return decision is True and not self.cancel_event.is_set()

    async def show_fetch_approval(self, url: str) -> bool:
        # Cancellation may arrive before or during the dialog
        if self.cancel_event.is_set():
            return False

        decision = await self.push_screen_wait(FetchApprovalScreen(url))
        return decision is True and not self.cancel_event.is_set()

    @work(thread=True)
    def run_task(
        self, task: str, history: list[dict], model: str,
        *, attachments: list[dict] | None = None,
        earlier_submissions: list[dict] | None = None,
        reasoning: str | bool | None = None,
        permission_mode: PermissionMode = PermissionMode.ASK,
        active_messages: list[dict] | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        image_profile: str = "",
        continues_unfinished_task: bool = False,
    ) -> None:
        """ Runs the prompt. Executed in a background thread. """
        if active_messages is None:
            active_messages = deepcopy(history)
        try:
            coding_prompt = build_system_prompt(self.coding_prompt, workspace=self.workspace)
            earlier_tasks = [item["content"] for item in earlier_submissions or []]
            coding_prompt, skill_notices = prepare_skill_prompt(
                coding_prompt, task, available_tools=TOOL_REGISTRY, workspace=self.workspace,
                earlier_tasks=earlier_tasks,
            )
            # Tell the model which skills it can load. A skill's tools appear once it is loaded.
            coding_prompt, skill_loader, catalog_warnings = add_skill_catalog(
                coding_prompt, task, core_tools=CORE_TOOLS, workspace=self.workspace,
                earlier_tasks=earlier_tasks,
            )
            for warning in catalog_warnings:
                if warning not in skill_notices:
                    skill_notices.append(warning)
            coding_prompt += permission_instructions(permission_mode)
            for notice in skill_notices:
                self.report_progress(notice)
            # The first task with a new local model writes its profile
            for notice in ensure_model_profile(model):
                self.report_progress(notice)
            # The initial checkpoint includes every queued message, in submission order
            if earlier_submissions:
                history.extend(deepcopy(earlier_submissions))
                active_messages.extend(deepcopy(earlier_submissions))
            answer = run_agent(
                task,
                model=model,
                system_prompt=coding_prompt,
                conversation_history=history,
                active_messages=active_messages,
                checkpoint_path=self.session_path,
                on_checkpoint_failure=self.checkpoint_failed.set,
                on_progress=self.report_progress,
                on_approval=self.request_approval,
                on_file_approval=self.request_file_approval,
                on_tool_result=self.report_tool_result,
                on_tool_start=self.report_tool_start,
                should_cancel=self.cancel_event.is_set,
                followups_waiting=self.followup_event.is_set,
                on_tool_status=self.report_tool_status,
                on_search_approval=self.request_search_approval,
                on_edit_approval=self.request_edit_approval,
                on_sensitive_approval=self.request_sensitive_approval,
                on_discovery_approval=self.request_discovery_approval,
                on_web_approval=self.request_web_approval,
                on_fetch_approval=self.request_fetch_approval,
                on_render_approval=self.request_render_approval,
                on_pdf_fetch_approval=self.request_pdf_fetch_approval,
                on_user_question=self.request_user_answer,
                attachments=attachments,
                reasoning=reasoning,
                permission_mode=permission_mode,
                max_turns=max_turns,
                workspace=self.workspace,
                skill_loader=skill_loader,
                image_profile=image_profile,
                on_model_stream=self.report_model_stream,
                continues_unfinished_task=continues_unfinished_task,
            )
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            try:
                # A failed tool may have acted before it raised an unexpected error
                recovered_history = prepare_recovery_messages(history)
                recovered_active = prepare_recovery_messages(active_messages)
                history = recovered_history
                active_messages = recovered_active
            except ValueError as recovery_error:
                message += f" History could not be prepared for recovery: {recovery_error}"
            self.call_from_thread(
                self.finish_task,
                message,
                history,
                failed=True,
                active_messages=active_messages,
            )
        else:
            self.call_from_thread(
                self.finish_task, answer, history, active_messages=active_messages,
            )

    def finish_task(
        self, message: str | None, history: list[dict] | None, *, failed: bool = False,
        active_messages: list[dict] | None = None,
    ) -> None:
        # Keep submitted attachments and completed tool actions after a failure
        if history is not None:
            self.conversation_history = history
            self.active_messages = active_messages
            self.session_state_saved = False
        if self.checkpoint_failed.is_set():
            failed = True
        # The loop always ends a reply, but an unexpected error must not leave one looking live
        if self.streamed_reply is not None:
            self.call_later(self.end_streamed_reply, False)
        if failed or history is None:
            kind = "error"
        else:
            kind = "assistant"

        if message is not None:
            self.write_message(message, kind=kind)

        pending = self.pending_messages
        self.pending_messages = []
        self.followup_event.clear()
        if pending:
            self.refresh_pending_prompts()
            # Only hand off a completed answer or a fully recorded tool batch
            last_reply = history[-1] if history else {}
            answered = (
                last_reply.get("role") == "assistant"
                and not last_reply.get("tool_calls")
                and (last_reply.get("content") or "") == message
            )
            if not failed and not self.cancel_event.is_set() and (message is None or answered):
                # The loop returns no message when it stopped between tool calls for these messages.
                # The work it was doing isn't finished, so the next task is told to go on with it.
                self.start_messages(pending, continues_unfinished_task=message is None)
                return
            for item in pending:
                self.write_message(item["content"], kind="user", heading="Unsent follow-up",
                                   attachments=item.get("attachments"))
        self.busy = False
        self.sub_title = self.model
        self.query_one("#model-select", Select).disabled = False
        self.query_one(ReasoningSelector).set_task_busy(False)
        self.query_one(PermissionSelector).set_task_busy(False)
        self.query_one(TurnSelector).set_task_busy(False)
        self.query_one(ImageProfileSelector).set_task_busy(False)

        task_input = self.query_one("#task-input", PromptEditor)
        task_input.placeholder = "Ask Oceanus anything"
        activity = self.query_one(ActivityLine)
        if self.checkpoint_failed.is_set():
            activity.stop("Conversation unsaved. Fix the storage issue, then type /save to retry.")
            task_input.command_names.add("save")
            task_input.highlight_tokens(self.query_one(CommandMenu).skill_names)
            if re.fullmatch(r"/[a-z]*", task_input.text):
                self.query_one(CommandMenu).show_matches(task_input.text[1:], self.command_descriptions())
        else:
            activity.stop()
        task_input.disabled = False
        task_input.focus()
        # Tell the user that Oceanus waits for their reply, in case they're in another window
        if failed or history is None:
            self.notify_if_away("Oceanus stopped", message or "The task stopped.")
        else:
            self.notify_if_away("Oceanus is ready", message or "The task finished.")

    def action_continue_session(self) -> None:
        editor = self.query_one(PromptEditor)
        if self.busy or editor.paste_pending:
            self.notify("Wait for the current operation before switching conversations.")
            return
        workspace = self.workspace.resolve()

        def resume_here(path: Path | None) -> None:
            self.restore_session(path, required_workspace=workspace)

        picker = SessionPicker(
            [], directory=self.session_path.parent, workspace=workspace, open_path=self.session_path,
        )
        self.push_screen(picker, resume_here)

    def action_open_session(self) -> None:
        # Do not open another picker over an existing dialog
        if len(self.screen_stack) > 1:
            return

        if self.busy:
            self.notify("Wait for the current task to finish before opening a session.")
            return

        task_input = self.query_one("#task-input", PromptEditor)

        if task_input.paste_pending:
            self.notify("Wait for the image paste to finish before opening a session.")
            return

        if self.conversation_history or task_input.text:
            self.notify(
                "Use /continue to switch conversations here. Open other workspaces from a fresh TUI."
            )
            return

        try:
            paths = [
                path
                for path in self.session_path.parent.glob("*json")
                if path.is_file()
            ]
            paths.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        except OSError as error:
            self.notify(f"Could not list sessions: {error}", severity="error")
            return

        if not paths:
            self.notify("No saved sessions found.")
            return

        picker = SessionPicker(paths, directory=self.session_path.parent, open_path=self.session_path)
        self.push_screen(picker, self.restore_session)

    def restore_session(self, path: Path | None, *, required_workspace: Path | None = None) -> None:
        if path is None:
            return

        if self.busy or self.query_one("#task-input", PromptEditor).paste_pending:
            self.notify("Wait for the current operation before opening a session.")
            return

        try:
            path = path.resolve()
            if required_workspace is not None and path == self.session_path and self.conversation_history:
                self.notify("This conversation is already open.")
                return
            history, active_messages, workspace = load_recovery_session(path)
            if not history:
                raise ValueError("This session is empty!")
            if required_workspace is not None:
                if workspace is None or workspace.resolve() != required_workspace:
                    raise ValueError("This conversation belongs to a different workspace.")
                if path != self.session_path and self.conversation_history:
                    self.preserve_outgoing_session()
        except (OSError, ValueError, RuntimeError) as error:
            self.notify(f"Could not open session: {error}", severity="error")
            return

        if workspace is None:
            def choose_workspace(selected: Path | None) -> None:
                if selected is not None:
                    self.apply_session(path, history, selected, active_messages=active_messages)

            self.push_screen(WorkspaceScreen(self.workspace), choose_workspace)
            return

        self.apply_session(path, history, workspace, active_messages=active_messages)

    def preserve_outgoing_session(self) -> Path:
        destination = self.session_path
        try:
            saved, active, workspace = load_session_state(destination)
        except FileNotFoundError:
            destination.parent.mkdir(parents=True, exist_ok=True)
        else:
            # An idle terminal may still be displaying an older saved conversation
            if self.session_state_saved and workspace == self.workspace:
                return destination
            history = self.conversation_history
            local_active = self.active_messages if self.active_messages is not None else history
            if workspace == self.workspace and saved == history and active == local_active:
                return destination
            # Keep both versions when local work differs from the checkpoint
            destination = destination.with_name(new_session_path().name)
        save_session(
            destination, self.conversation_history, workspace=self.workspace,
            active_messages=self.active_messages, overwrite=False,
        )
        if destination != self.session_path:
            self.notify(f"Saved the local conversation separately at {destination}")
        return destination

    def retry_session_save(self) -> bool:
        try:
            path = self.preserve_outgoing_session()
        except (OSError, ValueError, TypeError) as error:
            self.write_message(f"Conversation still unsaved: {error}. Type /save to retry.", kind="error")
            return False
        self.session_path = path
        self.session_state_saved = True
        self.checkpoint_failed.clear()
        self.query_one(PromptEditor).command_names.discard("save")
        self.query_one("#activity", Static).update("")
        self.query_one("#workspace-path", Static).tooltip = f"{self.workspace}\nSession file: {path}"
        self.write_message(f"Conversation saved to {path}", kind="notice")
        return True

    def apply_session(
        self, path: Path, history: list[dict], workspace: Path,
        *, active_messages: list[dict] | None = None,
    ) -> None:
        if self.busy or self.query_one("#task-input", PromptEditor).paste_pending:
            self.notify("Wait for the current operation before opening a session.")
            return
        try:
            workspace = validate_workspace_root(workspace)
            # Tools use the process cwd; switch only while the agent is idle
            os.chdir(workspace)
        except (OSError, ValueError) as error:
            self.notify(f"Could not open the session's project folder: {error}", severity="error")
            return

        self.workspace = workspace
        self.query_one(PermissionSelector).value = PermissionMode.ASK.value
        workspace_label = self.query_one("#workspace-path", Static)
        workspace_label.update(str(workspace))
        workspace_label.tooltip = f"{workspace}\nSession file: {path}"
        self.conversation_history = history
        if active_messages is None:
            active_messages = deepcopy(history)
        self.active_messages = active_messages
        self.session_path = path
        self.session_state_saved = True
        self.checkpoint_failed.clear()
        self.query_one(PromptEditor).command_names.discard("save")
        self.query_one("#activity", Static).update("")
        conversation = self.query_one("#conversation", VerticalScroll)
        conversation.remove_children(ConversationMessage)
        conversation.remove_children(StreamedReply)
        self.request_previews.clear()

        # Build only the newest messages, so a long session opens fast.
        # The older ones wait until the user asks for them with "Show earlier messages".
        self.tool_headings = saved_tool_headings(history)
        first_shown = max(0, len(history) - SAVED_MESSAGES_SHOWN)
        self.unbuilt_history = list(history[:first_shown])
        self.write_saved_messages(history[first_shown:], first_shown)
        self.update_show_earlier()

        self.write_message(f"Session opened: {path}")
        if has_interrupted_tools(history) or has_interrupted_tools(active_messages):
            self.write_message(RECOVERY_NOTICE, kind="notice")
        conversation.scroll_end(animate=False)
        self.query_one("#task-input", PromptEditor).focus()

    def write_saved_messages(self, messages: list[dict], first_index: int) -> None:
        """ Show saved messages on screen without changing the model's history """
        # first_index is the place of the first message in the whole history
        for offset, message in enumerate(messages):
            role = message.get("role")
            content = message.get("content")
            if isinstance(content, str):
                if role == "user":
                    self.write_user_message(content, message.get("attachments"))
                elif role == "tool":
                    heading = self.tool_headings[first_index + offset]
                    self.write_message(content, kind=role, heading=heading)
                elif role == "assistant":
                    self.write_saved_thinking(message)
                    self.write_message(content, kind=role)
            elif role == "assistant":
                # A reply with only tool calls has no text, but it may have thinking
                self.write_saved_thinking(message)

    def toggle_thinking(self) -> None:
        """ Switch whether new thinking blocks start open, and remember the choice """
        self.expand_thinking = not self.expand_thinking
        if self.expand_thinking:
            choice = "Thinking blocks now start open."
        else:
            choice = "Thinking blocks now start folded."
        # Blocks already on screen keep their state, so a long conversation doesn't jump around
        try:
            save_setting("expand_thinking", self.expand_thinking)
        except OSError as error:
            self.notify(f"{choice} This lasts until Oceanus closes, because saving failed: {error}",
                        severity="warning")
            return
        self.notify(choice)

    def write_saved_thinking(self, message: dict) -> None:
        """ Show a saved reply's thinking as a folded block """
        thinking = message.get("reasoning_content")
        if isinstance(thinking, str) and thinking.strip():
            self.mount_entry(StreamedReply(expand_thinking=self.expand_thinking, saved_thinking=thinking))

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """ Leave Page Up and Page Down to a dialog or picker while one is open """
        # When this returns False, Textual passes the key on to the open dialog
        if action == "scroll_conversation_page":
            return len(self.screen_stack) == 1
        return True

    def action_scroll_conversation_page(self, direction: int) -> None:
        """ Scroll the conversation one page up (-1) or down (1) """
        conversation = self.query_one("#conversation", VerticalScroll)
        if direction < 0:
            conversation.scroll_page_up(animate=False)
        else:
            conversation.scroll_page_down(animate=False)

    def action_interrupt_conversation(self) -> None:
        if len(self.screen_stack) == 1:
            self.action_cancel_task()

    def action_cancel_task(self) -> None:
        if not self.busy or self.cancel_event.is_set():
            return

        self.cancel_event.set()
        self.sub_title = f"{self.model} | Cancelling..."
        self.query_one("#activity", Static).update("Cancelling…")

        self.notify("Cancellation requested. Waiting for the current operation to finish.")

    async def action_quit(self) -> None:
        if self.busy:
            self.notify("wait for the current task to finish before quitting.")
            return
        if self.checkpoint_failed.is_set() and not self.retry_session_save():
            return
        self.exit()

if __name__ == "__main__":
    OceanusApp().run()
