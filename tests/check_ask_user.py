""" Checks for the ask_user tool, its dialog and its terminal prompt """

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from textual.app import App
from textual.widgets import Input

from agent_core import model_client
from agent_core.cli import answer_in_terminal
from agent_core.conversation_message import ConversationMessage
from agent_core.loop import run_agent
from agent_core.prompt_editor import PromptEditor
from agent_core.question_screen import QuestionScreen
from agent_core.tools.ask_user import ask_user
from agent_core.tools.explore import EXPLORE_TOOLS
from agent_core.tools.registry import CORE_TOOLS
from agent_core.tui import OceanusApp
from tests.check_model_truncation import response, tool


MODEL = model_client.QWEN_Q4_MODEL
QUESTION = "Should the battle music loop?"
OPTIONS = ["Loop it", "Play once"]


def reply(*arguments, **options):
    """ Return a fake model message, the way call_model returns it """
    return response(*arguments, **options).choices[0].message


class AskUserToolTests(unittest.TestCase):
    def test_without_anyone_to_answer_the_tool_refuses(self):
        with self.assertRaisesRegex(ValueError, "Nobody can answer"):
            ask_user(QUESTION)

    def test_the_answer_is_returned(self):
        answer_question = Mock(return_value="  Loop it ")
        result = ask_user(QUESTION, OPTIONS, answer_question=answer_question)
        self.assertEqual(result, "The user answered: Loop it")
        answer_question.assert_called_once_with(QUESTION, OPTIONS)

    def test_a_skipped_question_says_to_go_on(self):
        for skipped in (None, "", "   "):
            with self.subTest(answer=skipped):
                result = ask_user(QUESTION, answer_question=Mock(return_value=skipped))
                self.assertIn("skipped the question", result)

    def test_the_tool_is_always_offered_but_not_to_the_explorer(self):
        self.assertIn("ask_user", CORE_TOOLS)
        self.assertNotIn("ask_user", EXPLORE_TOOLS)


class AskUserLoopTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {"HOME": os.environ["HOME"]}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.workspace = Path(folder.name).resolve()

    def run_task(self, **options):
        """ Run a task whose model asks one question, then finishes """
        arguments = json.dumps({"question": QUESTION, "options": OPTIONS})
        replies = [reply("tool_calls", None, [tool("ask_user", arguments, "call_1")]), reply()]
        history = []
        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=1000), \
                patch("agent_core.loop.call_model", side_effect=replies):
            answer = run_agent(
                "Add battle music", model=MODEL, allowed_tools={"ask_user"},
                workspace=self.workspace, conversation_history=history, **options,
            )
        self.assertEqual(answer, "Done.")
        results = []
        for message in history:
            if message["role"] == "tool":
                results.append(json.loads(message["content"]))
        self.assertEqual(len(results), 1)
        return results[0]

    def test_the_users_answer_reaches_the_model(self):
        answer_question = Mock(return_value="Play once")
        result = self.run_task(on_user_question=answer_question)
        answer_question.assert_called_once_with(QUESTION, OPTIONS)
        self.assertEqual(result, {"tool": "ask_user", "status": "success", "content": "The user answered: Play once"})

    def test_without_a_callback_the_model_is_told_to_go_on(self):
        result = self.run_task()
        self.assertEqual(result["status"], "error")
        self.assertIn("best assumption", result["message"])

    def test_an_answer_given_after_cancelling_is_dropped(self):
        cancelled = []

        def answer_then_cancel(question, options):
            cancelled.append(True)
            return "Loop it"

        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=1000), \
                patch("agent_core.loop.call_model", side_effect=[
                    reply("tool_calls", None, [tool("ask_user", json.dumps({"question": QUESTION}), "call_1")]),
                ]):
            history = []
            answer = run_agent(
                "Add battle music", model=MODEL, allowed_tools={"ask_user"}, workspace=self.workspace,
                conversation_history=history, on_user_question=answer_then_cancel,
                should_cancel=lambda: bool(cancelled),
            )
        self.assertEqual(answer, "Task cancelled.")
        self.assertNotIn("Loop it", json.dumps(history))


class TerminalQuestionTests(unittest.TestCase):
    def ask(self, typed):
        with patch("builtins.input", return_value=typed), patch("builtins.print"):
            return answer_in_terminal(QUESTION, OPTIONS)

    def test_a_number_picks_a_suggestion(self):
        self.assertEqual(self.ask("2"), "Play once")

    def test_other_text_is_the_answer(self):
        self.assertEqual(self.ask("Loop only in boss fights"), "Loop only in boss fights")
        # A number without a matching suggestion is kept as text
        self.assertEqual(self.ask("7"), "7")

    def test_an_empty_line_or_closed_input_skips(self):
        self.assertIsNone(self.ask("   "))
        with patch("builtins.input", side_effect=EOFError), patch("builtins.print"):
            self.assertIsNone(answer_in_terminal(QUESTION, OPTIONS))

    def test_control_characters_are_shown_as_escapes(self):
        # Escape codes in the model's text could otherwise move the cursor or erase lines
        printed = []
        with patch("builtins.input", return_value="1"), patch("builtins.print", side_effect=printed.append):
            answer = answer_in_terminal("Which one?\x1b[2K\x1b[1A", ["Fast\x1b[31m"])
        output = "\n".join(str(line) for line in printed)
        self.assertNotIn("\x1b", output)
        self.assertIn("\\x1b[2K", output)
        # The model still gets the option it suggested, unchanged
        self.assertEqual(answer, "Fast\x1b[31m")


class QuestionApp(App):
    """ A bare app that opens one question dialog and keeps its answer """

    def __init__(self, options, question=QUESTION):
        super().__init__()
        self.options = options
        self.question = question
        self.answers = []
        self.notify_if_away = Mock()

    def on_mount(self) -> None:
        self.push_screen(QuestionScreen(self.question, self.options), self.answers.append)


class QuestionDialogTests(unittest.IsolatedAsyncioTestCase):
    async def test_number_key_picks_a_suggestion(self):
        app = QuestionApp(OPTIONS)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("2")
            await pilot.pause()
        self.assertEqual(app.answers, ["Play once"])
        app.notify_if_away.assert_called_once_with("Oceanus has a question", QUESTION)

    async def test_enter_picks_the_first_suggestion(self):
        app = QuestionApp(OPTIONS)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
        self.assertEqual(app.answers, ["Loop it"])

    async def test_arrow_keys_and_enter_pick_a_suggestion(self):
        app = QuestionApp(OPTIONS)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("down")
            await pilot.pause()
            self.assertEqual(app.focused.id, "option-1")
            await pilot.press("enter")
            await pilot.pause()
        self.assertEqual(app.answers, ["Play once"])

    async def test_arrow_keys_go_round_through_the_answers_and_the_text_field(self):
        app = QuestionApp(OPTIONS)
        async with app.run_test() as pilot:
            await pilot.pause()
            focused_ids = []
            for _ in range(3):
                await pilot.press("down")
                await pilot.pause()
                focused_ids.append(app.focused.id)
            # After the text field, Down goes back to the first answer
            self.assertEqual(focused_ids, ["option-1", "question-answer", "option-0"])
            await pilot.press("up")
            await pilot.pause()
            self.assertEqual(app.focused.id, "question-answer")
            # The answer typed after arriving with the arrows is sent as usual
            await pilot.press(*"Fade out")
            await pilot.press("enter")
            await pilot.pause()
        self.assertEqual(app.answers, ["Fade out"])

    async def test_arrow_keys_move_between_answers_below_a_long_question(self):
        # A question too long for the dialog makes its area scroll.
        # That area would take the arrow keys for scrolling if the dialog didn't take them first.
        long_question = "\n".join(f"Detail {number}" for number in range(60))
        app = QuestionApp(OPTIONS, question=long_question)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            details = app.screen.query_one("#question-details")
            self.assertGreater(details.max_scroll_y, 0)
            await pilot.press("down")
            await pilot.pause()
            self.assertEqual(app.focused.id, "option-1")

    async def test_typed_answer_is_sent_with_enter(self):
        app = QuestionApp([])
        async with app.run_test() as pilot:
            await pilot.pause()
            # Without suggestions, the text field starts with the focus
            self.assertIsInstance(app.focused, Input)
            # An empty field doesn't count as an answer
            await pilot.press("enter")
            await pilot.press(*"Only 2 loops")
            await pilot.press("enter")
            await pilot.pause()
        self.assertEqual(app.answers, ["Only 2 loops"])

    async def test_escape_skips(self):
        app = QuestionApp(OPTIONS)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
        self.assertEqual(app.answers, [None])


class OceanusQuestionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        self.enterContext(patch("agent_core.tui.run_agent", side_effect=self.fake_run_agent))
        self.app = OceanusApp()
        self.app.session_path = self.root / "session.json"

    def fake_run_agent(self, task, **options):
        # The task's thread asks, the way the ask_user tool does
        answer = options["on_user_question"](QUESTION, OPTIONS)
        return f"You said: {answer}"

    async def test_the_task_thread_gets_the_answer_from_the_dialog(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            editor = self.app.query_one(PromptEditor)
            editor.focus()
            editor.load_text("Add battle music")
            await pilot.press("enter")
            while not isinstance(self.app.screen, QuestionScreen):
                await pilot.pause(0.05)
            await pilot.press("2")
            await self.app.workers.wait_for_complete()
            await pilot.pause()
            replies = [message.text for message in self.app.query(ConversationMessage) if message.has_class("assistant")]
        self.assertEqual(replies[-1], "You said: Play once")


if __name__ == "__main__":
    unittest.main()
