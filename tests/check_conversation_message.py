"""Check the standalone conversation widget without calling a model"""

import html
import unittest

from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Button, Collapsible, Markdown, Static
from textual.widgets.markdown import MarkdownFence
from unittest.mock import patch

from agent_core.conversation_message import ConversationMessage


class MessageApp(App):
    def __init__(self, messages):
        super().__init__()
        self.messages = messages

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="conversation"):
            yield from self.messages


class ConversationMessageTests(unittest.IsolatedAsyncioTestCase):
    def assert_body(self, message, kind, text):
        if kind == "assistant":
            body = message.query_one(".message-body", Markdown)
            self.assertEqual(body.source, text)
        else:
            body = message.query_one(".message-body", Static)
            self.assertEqual(body.content, text)
        return body

    async def test_each_message_type_has_a_visible_heading(self):
        labels = {
            "user": "You",
            "assistant": "Agent",
            "tool": "Tool result",
            "status": "Status",
            "notice": "Notice",
            "error": "Error",
        }
        messages = []
        for kind in labels:
            messages.append(ConversationMessage(kind, "Example content"))
        app = MessageApp(messages)
        async with app.run_test(size=(80, 35)) as pilot:
            await pilot.pause()
            for message, kind in zip(messages, labels):
                with self.subTest(kind=kind):
                    body = self.assert_body(message, kind, "Example content")
                    self.assertEqual(message.heading, labels[kind])
                    if kind == "tool":
                        details = message.query_one(Collapsible)
                        self.assertEqual(details.title, labels[kind])
                        self.assertTrue(details.collapsed)
                        details.collapsed = False
                        await pilot.pause()
                    elif kind in ("status", "notice"):
                        # Notes from Oceanus have no mark. Their color sets them apart.
                        self.assertEqual(len(message.query(".message-heading")), 0)
                    else:
                        markers = {"user": "›", "error": "Error"}
                        heading = message.query_one(".message-heading", Static)
                        self.assertEqual(heading.content, markers.get(kind, "•"))
                        self.assertGreater(heading.size.height, 0)
                    self.assertGreater(body.size.height, 0)

    async def test_custom_heading_and_body_preserve_literal_text(self):
        heading = "Tool result: read_file [bold]demo[/bold]"
        text = '[bold]literal text[/bold]\n  indented code\n{"value": "[red]example[/red]"}'
        message = ConversationMessage("tool", text, heading=heading)
        app = MessageApp([message])
        async with app.run_test(size=(100, 20)) as pilot:
            await pilot.pause()
            self.assertEqual(message.query_one("CollapsibleTitle").label.plain, heading)
            self.assertEqual(message.query_one(".message-body", Static).content, text)
            message.query_one(Collapsible).collapsed = False
            await pilot.pause()
            screenshot = html.unescape(app.export_screenshot()).replace("\u00a0", " ")
            self.assertIn("[bold]demo[/bold]", screenshot)
            self.assertIn("[bold]literal text[/bold]", screenshot)
            self.assertIn("[red]example[/red]", screenshot)

    async def test_error_words_in_tool_content_do_not_change_its_heading(self):
        message = ConversationMessage("tool", "PermissionError: example text inside a file")
        app = MessageApp([message])
        async with app.run_test(size=(80, 20)) as pilot:
            await pilot.pause()
            self.assertEqual(message.query_one(Collapsible).title, "Tool result")
            self.assertIn("PermissionError", message.query_one(".message-body", Static).content)

    async def test_tool_details_toggle_by_mouse_and_keyboard_without_changing_text(self):
        text = "[bold]Literal output[/bold]\n  Keep indentation\nPermissionError: example"
        message = ConversationMessage("tool", text)
        app = MessageApp([message])
        async with app.run_test(size=(90, 20)) as pilot:
            await pilot.pause()
            details = message.query_one(Collapsible)
            contents = details.query_one(Collapsible.Contents)
            self.assertTrue(details.collapsed)
            self.assertFalse(contents.display)
            folded_height = message.size.height
            self.assertTrue(await pilot.click("CollapsibleTitle"))
            await pilot.pause()
            self.assertFalse(details.collapsed)
            self.assertTrue(contents.display)
            self.assertGreater(message.size.height, folded_height)
            self.assert_body(message, "tool", text)
            details.query_one("CollapsibleTitle").focus()
            await pilot.press("enter")
            await pilot.pause()
            self.assertTrue(details.collapsed)
            self.assertEqual(message.size.height, folded_height)
            await pilot.press("enter")
            await pilot.pause()
            self.assertFalse(details.collapsed)
            self.assert_body(message, "tool", text)
            self.assertEqual(message.text, text)

    async def test_tab_skips_tool_details_and_image_preview_in_both_directions(self):
        before = Button("Before")
        after = Button("After")
        result = ConversationMessage("tool", "First result")
        preview = ConversationMessage("assistant", "![Plot](missing.png)")
        app = MessageApp([before, result, preview, after])
        async with app.run_test(size=(80, 35)) as pilot:
            self.assertEqual(len(app.query("CollapsibleTitle")), 2)
            result.query_one(Collapsible).collapsed = False
            before.focus()
            await pilot.press("tab")
            self.assertIs(app.focused, after)
            await pilot.press("shift+tab")
            self.assertIs(app.focused, before)

    async def test_only_tool_results_fold_and_each_toggle_is_independent(self):
        messages = [ConversationMessage("tool", ""), ConversationMessage("tool", "Result")]
        for kind in ("user", "assistant", "status", "notice", "error"):
            messages.append(ConversationMessage(kind, "Visible information"))
        app = MessageApp(messages)
        async with app.run_test(size=(90, 35)) as pilot:
            await pilot.pause()
            first = messages[0].query_one(Collapsible)
            second = messages[1].query_one(Collapsible)
            first.collapsed = False
            await pilot.pause()
            self.assertFalse(first.collapsed)
            self.assertTrue(second.collapsed)
            self.assert_body(messages[0], "tool", "")
            for message in messages[2:]:
                self.assertEqual(len(message.query(Collapsible)), 0)
                self.assertGreater(message.query_one(".message-body").size.height, 0)

    async def test_expanded_tool_output_wraps_and_scrolls_after_resize(self):
        text = "  A long output line with exact spacing. " * 100
        message = ConversationMessage("tool", text)
        app = MessageApp([message])
        async with app.run_test(size=(90, 20)) as pilot:
            await pilot.pause()
            message.query_one(Collapsible).collapsed = False
            await pilot.pause()
            body = self.assert_body(message, "tool", text)
            wide_height = body.size.height
            await pilot.resize_terminal(38, 20)
            await pilot.pause()
            self.assertGreater(body.size.height, wide_height)
            conversation = app.query_one("#conversation", VerticalScroll)
            self.assertGreater(conversation.max_scroll_y, 0)
            conversation.scroll_end(animate=False)
            await pilot.pause()
            self.assertTrue(conversation.is_vertical_scroll_end)
            self.assert_body(message, "tool", text)

    async def test_long_body_wraps_and_remains_accessible_after_resizing(self):
        text = "Read this line carefully. " * 40
        message = ConversationMessage("assistant", text)
        app = MessageApp([message])
        async with app.run_test(size=(80, 12)) as pilot:
            await pilot.pause()
            body = message.query_one(".message-body", Markdown)
            wide_height = body.size.height
            await pilot.resize_terminal(36, 12)
            await pilot.pause()
            self.assertGreater(body.size.height, wide_height)
            heading = message.query_one(".message-heading", Static)
            self.assertGreaterEqual(message.size.height, max(heading.size.height, body.size.height))
            conversation = app.query_one("#conversation", VerticalScroll)
            self.assertGreater(conversation.max_scroll_y, 0)
            conversation.scroll_end(animate=False)
            await pilot.pause()
            self.assertEqual(conversation.scroll_y, conversation.max_scroll_y)
            self.assertEqual(body.source, text)

    async def test_empty_body_can_be_displayed(self):
        message = ConversationMessage("assistant", "")
        app = MessageApp([message])
        async with app.run_test(size=(80, 20)) as pilot:
            await pilot.pause()
            self.assertEqual(message.query_one(".message-heading", Static).content, "•")
            self.assert_body(message, "assistant", "")

    async def test_assistant_formats_markdown_and_preserves_code_indentation(self):
        code = 'def total(values):\n    return sum(values)\n'
        text = '## Result\n\n**Done.** Use `total`.\n\n- Added a helper\n- Checked it\n\n```python\n' + code + '```'
        message = ConversationMessage("assistant", text)
        app = MessageApp([message])
        async with app.run_test(size=(80, 30)) as pilot:
            await pilot.pause()
            body = self.assert_body(message, "assistant", text)
            self.assertEqual(len(body.query("MarkdownH2")), 1)
            self.assertEqual(len(body.query("MarkdownBulletList")), 1)
            fence = body.query_one(MarkdownFence)
            self.assertEqual(fence.code, code.rstrip("\n"))
            self.assertEqual(fence.lexer, "python")
            screenshot = html.unescape(app.export_screenshot()).replace("\u00a0", " ")
            self.assertIn("Done.", screenshot)
            self.assertNotIn("**Done.**", screenshot)
            self.assertEqual(message.text, text)

    async def test_unlabelled_command_renders_as_plain_text(self):
        command = ".venv/bin/python main.py   # then press 1-6 to switch levels"
        text = f"```\n{command}\n```"
        message = ConversationMessage("assistant", text)
        app = MessageApp([message])
        async with app.run_test() as pilot:
            await pilot.pause()
            fence = message.query_one(MarkdownFence)
            self.assertEqual(fence.lexer, "text")
            self.assertEqual(fence.code, command)

    async def test_other_message_types_keep_markdown_literal(self):
        text = '## Heading\n**bold** [bold]literal[/bold]\n```python\n    value = 1\n```'
        kinds = ["user", "tool", "status", "notice", "error"]
        messages = [ConversationMessage(kind, text) for kind in kinds]
        app = MessageApp(messages)
        async with app.run_test(size=(80, 35)) as pilot:
            await pilot.pause()
            for kind, message in zip(kinds, messages):
                with self.subTest(kind=kind):
                    self.assert_body(message, kind, text)
                    self.assertEqual(len(message.query(Markdown)), 0)

    async def test_unknown_language_and_unclosed_code_fence_still_display(self):
        code = '    unfinished example\n'
        text = '```not-a-real-language\n' + code
        message = ConversationMessage("assistant", text)
        app = MessageApp([message])
        async with app.run_test(size=(50, 15)) as pilot:
            await pilot.pause()
            body = self.assert_body(message, "assistant", text)
            self.assertEqual(body.query_one(MarkdownFence).code, code.rstrip("\n"))

    async def test_clicking_markdown_label_and_bare_url_opens_exact_browser_target(self):
        url = "https://example.org/a%2Fb?q=one%26two#details"
        text = f"[Documentation]({url})\n\n{url}."
        message = ConversationMessage("assistant", text)
        app = MessageApp([message])
        with patch.object(app, "open_url") as open_url:
            async with app.run_test(size=(80, 20)) as pilot:
                await pilot.pause()
                open_url.assert_not_called()
                for paragraph in message.query("MarkdownParagraph"):
                    self.assertTrue(await pilot.click(paragraph, offset=(2, 0)))
                self.assertEqual(open_url.call_count, 2)
                for call in open_url.call_args_list:
                    self.assertEqual(call.args, (url,))

    async def test_non_web_markdown_targets_and_inline_code_stay_in_transcript(self):
        message = ConversationMessage("assistant", "[File](note.md) [Email](mailto:a@example.org) `https://example.org`")
        app = MessageApp([message])
        with patch.object(app, "open_url") as open_url:
            async with app.run_test() as pilot:
                for x in (1, 7, 14):
                    await pilot.click("MarkdownParagraph", offset=(x, 0))
                open_url.assert_not_called()

    async def test_bare_urls_open_from_literal_user_and_tool_text(self):
        url = "https://example.org/feeds?q=a%26b"
        user = ConversationMessage("user", f"See {url}.")
        tool = ConversationMessage("tool", rf'{{\"url\":\"{url}\"}}')
        app = MessageApp([user, tool])
        with patch.object(app, "open_url") as open_url:
            async with app.run_test(size=(100, 35)) as pilot:
                await pilot.click("CollapsibleTitle")
                open_url.assert_not_called()
                for message, offset in [(user, 5), (tool, 14)]:
                    await pilot.click(message.query_one(".message-body"), offset=(offset, 0))
                    open_url.assert_called_once_with(url)
                    open_url.reset_mock()

    def test_unknown_message_type_is_rejected(self):
        with self.assertRaises(ValueError):
            ConversationMessage("unknown", "Example")


if __name__ == "__main__":
    unittest.main()
