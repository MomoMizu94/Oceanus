# Connect conversation messages to the TUI

Apply these replacements in `agent_core/tui.py`. Keep the approval methods,
model selection, and agent loop as they are. The assistant has prepared the tests;
you write the application changes below.

The flow will be: a callback supplies text and its message type, `write_message`
creates a `ConversationMessage`, and `VerticalScroll` holds the message widgets.
Saved sessions use the same widgets.

## 1. Update the imports

Replace the `textual.widgets` import with these two lines:

```python
from textual.widgets import Footer, Header, Input, Select
from textual.containers import VerticalScroll
```

`VerticalScroll` is a container that holds widgets and scrolls through them.
We no longer need `RichLog`, because each conversation entry now has its own widget.

Add this import alongside the other `agent_core` imports:

```python
from agent_core.conversation_message import ConversationMessage
```

This makes your existing message widget available to the main TUI.

## 2. Replace the conversation container

Inside `CSS`, replace the existing `#conversation` block with these two blocks:

```css
#conversation {
    height: 1fr;
    padding: 1 2;
    align-horizontal: center;
}

#conversation > ConversationMessage {
    width: 1fr;
    max-width: 80;
}
```

The container fills the available height. Its messages stay centered and at most
80 terminal columns wide. On a smaller terminal, they shrink and wrap.
Your widget's existing CSS still controls message colors and spacing.

In `compose`, replace the entire `yield RichLog(...)` call with:

```python
        yield VerticalScroll(id="conversation")
```

The ID stays the same so the rest of the TUI can find this container.

## 3. Replace `write_message`

```python
    def write_message(
        self,
        message: str,
        *,
        kind: str = "notice",
        heading: str | None = None,
    ) -> None:
        conversation = self.query_one("#conversation", VerticalScroll)
        follow_output = conversation.is_vertical_scroll_end
        entry = ConversationMessage(kind, message, heading=heading)
        conversation.mount(entry)

        # Keep the view still when reading earlier messages
        if follow_output:
            conversation.scroll_end(animate=False)
```

`kind` selects the widget's message type. `heading` optionally replaces its
usual label. The `*` means callers must name these options, as in `kind="user"`.
`mount` adds the new widget to the container. We check the scroll
position before adding it. New output follows the bottom if you were already
there; scrolling up to read earlier messages keeps your view still.
Textual's `scroll_end` waits for a refresh by default, so it uses the new message's
layout when calculating the bottom position.

## 4. Pass the user message type

In `on_input_submitted`, replace `self.write_message(f"You: {task}")` with:

```python
        self.write_message(task, kind="user")
```

The widget supplies the heading. Its body receives only the user's original text.

## 5. Replace the three display callbacks

```python
    def report_progress(self, message: str) -> None:
        # The loop adds this prefix to intermediate agent replies
        if message.startswith("Agent: "):
            text = message.removeprefix("Agent: ")
            self.call_from_thread(self.write_message, text, kind="assistant")
        else:
            self.call_from_thread(self.write_message, message, kind="status")
```

The loop currently prefixes intermediate agent replies with `Agent: `.
This callback removes that one known prefix and displays those replies as agent
messages. Other progress entries are status messages. This reads a format
produced by our loop, rather than guessing whether arbitrary content is an error.

```python
    def report_tool_result(self, tool_name: str, result: str) -> None:
        self.call_from_thread(
            self.write_message,
            result,
            kind="tool",
            heading=f"Tool result: {tool_name}",
        )
```

The result stays intact in the body, and the tool name goes in the heading.
`call_from_thread` runs the display update on Textual's UI thread because the
agent loop runs in a background thread.

```python
    def report_tool_status(self, tool_name: str, status: str) -> None:
        self.call_from_thread(
            self.write_message,
            status,
            kind="status",
            heading=f"Tool execution: {tool_name}",
        )
```

The operation's status gets its own entry. A successful file read containing
the word `PermissionError` still has a success status and an unchanged tool body.

## 6. Remove headings from the worker's answer strings

At the bottom of `run_task`, replace its `except` and `else` blocks with:

```python
        except Exception as error:
            self.call_from_thread(
                self.finish_task,
                f"{type(error).__name__}: {error}",
                None,
            )
        else:
            self.call_from_thread(self.finish_task, answer, history)
```

The worker now passes the body text without adding `Error:` or `Agent:` labels.
The `None` history already means that the worker failed. We use that information
in the next method to choose the error message type.

## 7. Replace `finish_task`

```python
    def finish_task(self, message: str, history: list[dict] | None) -> None:
        if history is None:
            kind = "error"
        else:
            self.conversation_history = history
            kind = "assistant"

        self.write_message(message, kind=kind)
        self.busy = False
        self.sub_title = self.model
        self.query_one("#model-select", Select).disabled = False

        task_input = self.query_one("#task-input", Input)
        task_input.disabled = False
        task_input.focus()
```

A failed worker displays an error and retains the previous conversation history.
A completed worker displays an agent reply and stores the updated history.
Both paths re-enable model selection and return focus to the input.
An agent answer that starts with `Error:` stays an agent message.

## 8. Replace `restore_session`

```python
    def restore_session(self, path: Path | None) -> None:
        if path is None:
            return

        try:
            history = load_session(path)
            if not history:
                raise ValueError("This session is empty!")
        except (OSError, ValueError) as error:
            self.notify(f"Could not open session: {error}", severity="error")
            return

        self.conversation_history = history
        self.session_path = path
        conversation = self.query_one("#conversation", VerticalScroll)
        conversation.remove_children()

        # Display saved content without changing the model's history
        for message in history:
            role = message.get("role")
            content = message.get("content")
            if role in ("user", "assistant", "tool") and isinstance(content, str):
                self.write_message(content, kind=role)

        self.write_message(f"Session opened: {path}")
        conversation.scroll_end(animate=False)
        self.query_one("#task-input", Input).focus()
```

We validate the file before removing anything from the display.
`remove_children` schedules removal of the current message widgets; the new
widgets added afterward are separate objects. Saved user, agent, and tool text
gets its original role. System instructions remain in history but stay out of
the conversation display. The final notice reports the opened session and does
not become a model message.

Leave `action_save_session` unchanged. Its existing `write_message` call uses
the default `notice` type, so saving also creates a display-only notice.

## Run the checks

Run this in your normal terminal from the project directory, after saving the changes:

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True .venv/bin/python -m unittest tests.check_conversation_message tests.check_conversation_tui tests.check_file_status_interfaces tests.check_instruction_tui tests.check_shell_integration.ShellTUIIntegrationTests
```

The five new TUI checks cover live callbacks, recovery after a worker error,
session restoration, invalid session files, and scrolling without losing your
place. The existing interface checks now inspect message types and bodies
separately. They still check real file results and UI-thread updates.
No model or API request is needed for these checks.

This step connects the display. Markdown rendering and expandable tool details
come afterward. For now, all message bodies remain literal text, including raw
tool JSON in restored sessions.
