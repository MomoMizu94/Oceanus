""" Checks for the live activity line and the plain-language titles of tool rows """

import json
from unittest.mock import Mock, patch
import unittest

from textual.color import Color
from textual.widgets import Collapsible

from agent_core.activity_line import ActivityLine, elapsed_label
from agent_core.loop import run_agent
from agent_core.tool_progress import describe_tool_call
from agent_core.tui import OceanusApp, saved_tool_heading
from tests.check_tool_allowlist import final_reply, request


class DescriptionTests(unittest.TestCase):

    def test_tool_calls_read_as_plain_steps(self):
        self.assertEqual(describe_tool_call("read_file", {"path": "notes.txt"}), "Reading notes.txt")
        self.assertEqual(describe_tool_call("read_file", {"path": "notes.txt"}, finished=True), "Read notes.txt")
        lines = {"path": "a.py", "start_line": 3, "end_line": 9}
        self.assertEqual(describe_tool_call("read_file_lines", lines), "Reading a.py, lines 3–9")
        # Later parts of a long file say where they start
        later_part = {"path": "level2.py", "offset": 16000}
        self.assertEqual(describe_tool_call("read_file", later_part, finished=True), "Read level2.py, from character 16,000")
        self.assertEqual(describe_tool_call("read_file", {"path": "a.py", "offset": 0}), "Reading a.py")
        self.assertEqual(describe_tool_call("read_pdf", {"path": "a.pdf", "page": 3}), "Reading a.pdf, page 3")
        # A search names what it looks for, not the folder
        search = {"path": ".", "query": "TODO"}
        self.assertEqual(describe_tool_call("search_files", search, finished=True), "Searched for TODO")

    def test_long_or_odd_targets_stay_short_and_safe(self):
        command = {"command": "python -m unittest\nrm -rf build"}
        self.assertEqual(describe_tool_call("run_shell", command), "Running python -m unittest …")
        long_query = describe_tool_call("web_search", {"query": "x" * 200})
        self.assertLessEqual(len(long_query), len("Searching the web for ") + 60)
        self.assertTrue(long_query.endswith("…"))
        self.assertEqual(describe_tool_call("read_file", {"path": "a\x1b[2J.txt"}), "Reading a\\x1b[2J.txt")

    def test_unknown_tools_and_missing_arguments_fall_back_to_the_name(self):
        self.assertEqual(describe_tool_call("new_tool", {"path": "a"}), "Running new_tool")
        self.assertEqual(describe_tool_call("read_file", "not a dict", finished=True), "read_file")
        self.assertEqual(saved_tool_heading({"name": "read_file", "arguments": "{broken"}), "read_file")
        saved = {"name": "edit_file", "arguments": json.dumps({"path": "level.py"})}
        self.assertEqual(saved_tool_heading(saved), "Edited level.py")

    def test_elapsed_time_reads_briefly(self):
        self.assertEqual(elapsed_label(4.9), "4s")
        self.assertEqual(elapsed_label(185), "3m 05s")


class LoopTests(unittest.TestCase):

    def test_the_loop_says_which_tool_starts_but_not_for_a_refused_one(self):
        started = []
        responses = iter([request("read_file", "write_file"), final_reply()])
        with patch("agent_core.loop.call_model", side_effect=lambda messages, **kwargs: next(responses)), \
                patch("agent_core.loop.get_tool_function", return_value=Mock(return_value="text")):
            run_agent(
                "Read it.", conversation_history=[], allowed_tools={"read_file"},
                on_tool_start=lambda name, arguments: started.append((name, arguments)),
            )
        # write_file wasn't allowed, so it never started
        self.assertEqual(started, [("read_file", {"path": "demo.txt"})])


class ActivityLineTests(unittest.IsolatedAsyncioTestCase):

    async def test_a_task_shows_its_steps_and_rows_use_past_tense(self):
        seen_while_running = []

        def run(task, **options):
            options["on_progress"]("This is model turn: 1/10")
            options["on_tool_start"]("read_file", {"path": "notes.txt"})
            seen_while_running.append(app.query_one(ActivityLine).message)
            options["on_tool_result"]("read_file", "file text")
            # A refused tool never started, so its row keeps the tool's name
            options["on_tool_result"]("write_file", "Tool error: PermissionError: not allowed")
            options["conversation_history"].append({"role": "assistant", "content": "Done."})
            return "Done."

        app = OceanusApp()
        with patch("agent_core.tui.run_agent", side_effect=run):
            async with app.run_test(size=(100, 35)) as pilot:
                await pilot.pause(0.3)
                editor = app.query_one("#task-input")
                editor.focus()
                editor.text = "Read my notes"
                await pilot.press("enter")
                await app.workers.wait_for_complete()
                await pilot.pause()
                self.assertEqual(seen_while_running, ["Reading notes.txt"])
                titles = [str(entry.query_one(Collapsible).title) for entry in app.query("ConversationMessage.tool")]
                self.assertEqual(titles, ["Read notes.txt", "write_file"])
                # The finished task leaves an empty line with no timer running
                activity = app.query_one(ActivityLine)
                self.assertIsNone(activity.started_at)
                self.assertEqual(activity.content, "")

    async def test_tool_rows_sit_together_and_other_entries_keep_a_blank_line(self):
        app = OceanusApp()
        async with app.run_test(size=(100, 35)) as pilot:
            await pilot.pause(0.3)
            app.write_message("I'll look.", kind="assistant")
            app.write_message("a", kind="tool", heading="Read a.txt")
            app.write_message("b", kind="tool", heading="Read b.txt")
            app.write_message("Done.", kind="assistant")
            await pilot.pause()
            reply, first_tool, second_tool, answer = app.query("ConversationMessage")
            self.assertEqual(first_tool.region.y - reply.region.bottom, 1)
            self.assertEqual(second_tool.region.y, first_tool.region.bottom)
            self.assertEqual(answer.region.y - second_tool.region.bottom, 1)

    async def test_notes_from_oceanus_have_their_own_color_and_line_up_with_tool_rows(self):
        app = OceanusApp()
        async with app.run_test(size=(100, 35)) as pilot:
            await pilot.pause(0.3)
            app.write_message("I'll look.", kind="assistant")
            app.write_message("a", kind="tool", heading="Read a.txt")
            app.write_message("Output limit reached.", kind="status")
            await pilot.pause()
            reply, tool, note = app.query("ConversationMessage")
            reply_mark = reply.query_one(".message-heading")
            self.assertEqual(str(reply_mark.render()), "•")
            # A note has no mark. Its text starts where the tool rows' titles start.
            self.assertEqual(len(note.query(".message-heading")), 0)
            tool_title = tool.query_one("CollapsibleTitle")
            # The title's text comes after its padding and the "▶ " arrow
            title_text_x = tool_title.region.x + tool_title.styles.padding.left + 2
            note_body = note.query_one(".message-body")
            self.assertEqual(note_body.region.x, title_text_x)
            # The note's color differs from the agent's words
            reply_body = reply.query_one(".message-body")
            self.assertNotEqual(note_body.styles.color, reply_body.styles.color)
            self.assertEqual(note_body.styles.color, Color.parse(app.theme_variables["text-primary"]))

    async def test_the_tool_summary_for_the_model_is_not_shown_again(self):
        def run(task, **options):
            options["on_progress"]("Progress: read 'a.py', read 'a.py', read 'a.py'. Next request: read_file.")
            options["on_progress"]("Output limit reached.")
            options["conversation_history"].append({"role": "assistant", "content": "Done."})
            return "Done."

        app = OceanusApp()
        with patch("agent_core.tui.run_agent", side_effect=run):
            async with app.run_test(size=(100, 35)) as pilot:
                await pilot.pause(0.3)
                editor = app.query_one("#task-input")
                editor.focus()
                editor.text = "Read a.py"
                await pilot.press("enter")
                await app.workers.wait_for_complete()
                await pilot.pause()
                notes = [entry.text for entry in app.query("ConversationMessage.status")]
                self.assertEqual(notes, ["Output limit reached."])

    async def test_the_line_shows_a_spinner_and_time_while_running(self):
        app = OceanusApp()
        async with app.run_test(size=(100, 35)) as pilot:
            activity = app.query_one(ActivityLine)
            activity.start("Working…")
            await pilot.pause(0.25)
            shown = str(activity.render())
            self.assertIn("Working…", shown)
            self.assertIn("0s", shown)
            self.assertIn("Esc cancels", shown)
            # Square brackets in a step are plain text, not style markup
            activity.update("Reading [bold]x[/bold].txt")
            self.assertIn("[bold]x[/bold]", str(activity.render()))
            activity.stop("Saved.")
            self.assertEqual(str(activity.render()), "Saved.")


if __name__ == "__main__":
    unittest.main()
