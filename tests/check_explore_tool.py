""" Checks for the explore tool and its read-only helper task """

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core import model_client
from agent_core.loop import run_agent
from agent_core.tools.explore import (
    EXPLORE_MAX_TURNS, EXPLORE_TOOLS, MAX_EXPLORE_REPORT_CHARS, explore, load_explore_prompt,
)
from tests.check_model_truncation import response, tool


MODEL = model_client.QWEN_Q4_MODEL
MAIN_TOOLS = {"read_file", "read_file_lines", "edit_file", "explore"}
REPORT = "parse() is defined at parser.py:1."


def reply(*arguments, **options):
    """ Return a fake model message, the way call_model returns it """
    return response(*arguments, **options).choices[0].message


def is_explorer_request(messages: list[dict]) -> bool:
    """ Tell the helper's requests apart from the main task's """
    return messages[0]["role"] == "system" and messages[0]["content"] == load_explore_prompt()


def tool_results(messages: list[dict]) -> list[dict]:
    """ Return the JSON of every tool result in a message list """
    results = []
    for message in messages:
        if message["role"] == "tool":
            results.append(json.loads(message["content"]))
    return results


class ExploreToolTests(unittest.TestCase):
    def test_without_a_runner_the_tool_is_refused(self):
        with self.assertRaisesRegex(ValueError, "isn't available"):
            explore("Where is parse defined?")

    def test_a_blank_question_is_refused(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            explore("   ", run_explorer=Mock())

    def test_a_long_report_is_cut(self):
        report = explore("Where?", run_explorer=Mock(return_value="x" * (MAX_EXPLORE_REPORT_CHARS + 50)))
        self.assertTrue(report.startswith("x" * MAX_EXPLORE_REPORT_CHARS))
        self.assertIn("cut at 6,000 characters", report)


class ExploreLoopTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {"HOME": os.environ["HOME"]}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.workspace = Path(folder.name).resolve()
        (self.workspace / "parser.py").write_text("def parse():\n    return 1\n")
        self.explorer_requests = []
        self.main_requests = []
        self.progress = []

    def fake_model(self, explorer_replies, main_replies):
        """ Answer the helper and the main task from separate reply lists """
        def call_model(messages, **options):
            if is_explorer_request(messages):
                self.explorer_requests.append((messages, options["allowed_tools"]))
                return explorer_replies.pop(0)
            self.main_requests.append((messages, options["allowed_tools"]))
            return main_replies.pop(0)
        return call_model

    def run_task(self, explorer_replies, main_replies, **options):
        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=1000), \
                patch("agent_core.loop.call_model", side_effect=self.fake_model(explorer_replies, main_replies)):
            return run_agent(
                "Change parse to return 2", model=MODEL, allowed_tools=MAIN_TOOLS,
                workspace=self.workspace, on_progress=self.progress.append, **options,
            )

    def explore_call(self):
        return reply("tool_calls", None, [tool("explore", '{"question":"Where is parse defined?"}', "main_1")])

    def test_the_helper_reads_on_its_own_and_returns_a_report(self):
        explorer_replies = [
            reply("tool_calls", None, [tool("read_file_lines", '{"path":"parser.py","start_line":1,"end_line":2}', "help_1")]),
            reply(content=REPORT),
        ]
        history = []
        answer = self.run_task(explorer_replies, [self.explore_call(), reply()], conversation_history=history)

        self.assertEqual(answer, "Done.")
        # The helper gets only the read tools, never explore itself
        for _, offered_tools in self.explorer_requests:
            self.assertEqual(set(offered_tools), set(EXPLORE_TOOLS))
        # It really read the file
        helper_results = tool_results(self.explorer_requests[1][0])
        self.assertEqual(helper_results[0]["status"], "success")
        self.assertIn("def parse()", helper_results[0]["content"])
        # The main task sees only the report
        main_results = tool_results(self.main_requests[1][0])
        self.assertEqual(main_results, [{"tool": "explore", "status": "success", "content": REPORT}])
        # None of the helper's messages are saved in the main conversation
        for message in history:
            self.assertNotEqual(message.get("content"), load_explore_prompt())
            for call in message.get("tool_calls") or []:
                self.assertNotEqual(call["id"], "help_1")
        self.assertIn("Explorer: Running tool: read_file_lines", self.progress)

    def test_a_helper_that_runs_out_of_turns_reports_an_error(self):
        explorer_replies = []
        for number in range(EXPLORE_MAX_TURNS):
            call = tool("read_file_lines", '{"path":"parser.py","start_line":1,"end_line":1}', f"help_{number}")
            explorer_replies.append(reply("tool_calls", None, [call]))
        self.run_task(explorer_replies, [self.explore_call(), reply()])

        self.assertEqual(len(self.explorer_requests), EXPLORE_MAX_TURNS)
        result = tool_results(self.main_requests[1][0])[0]
        self.assertEqual(result["status"], "error")
        self.assertIn("stopped before its report", result["message"])

    def test_the_helper_asks_for_the_same_approvals(self):
        with TemporaryDirectory() as outside:
            outside_file = Path(outside).resolve() / "notes.txt"
            outside_file.write_text("private")
            arguments = json.dumps({"path": str(outside_file), "start_line": 1, "end_line": 1})
            explorer_replies = [
                reply("tool_calls", None, [tool("read_file_lines", arguments, "help_1")]),
                reply(content="The read was denied."),
            ]
            approval = Mock(return_value=False)
            self.run_task(explorer_replies, [self.explore_call(), reply()], on_file_approval=approval)

        approval.assert_called_once()
        self.assertEqual(approval.call_args.args[1], str(outside_file))
        helper_results = tool_results(self.explorer_requests[1][0])
        self.assertEqual(helper_results[0]["status"], "error")

    def test_cancelling_stops_the_helper_and_the_task(self):
        cancelled = []

        def should_cancel():
            return bool(cancelled)

        def first_helper_reply(*args, **options):
            cancelled.append(True)
            return reply(content=REPORT)

        explorer_replies = [first_helper_reply]

        def call_model(messages, **options):
            if is_explorer_request(messages):
                return explorer_replies.pop(0)()
            self.main_requests.append(messages)
            return self.explore_call()

        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=1000), \
                patch("agent_core.loop.call_model", side_effect=call_model):
            answer = run_agent(
                "Change parse", model=MODEL, allowed_tools=MAIN_TOOLS,
                workspace=self.workspace, should_cancel=should_cancel,
            )
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(len(self.main_requests), 1)

    def test_explore_is_offered_only_when_named(self):
        with patch("agent_core.compaction_runtime.estimate_request_tokens", return_value=1000), \
                patch("agent_core.loop.call_model", return_value=reply()) as call_model:
            run_agent("Hi", model=MODEL, workspace=self.workspace)
        offered_tools = call_model.call_args.kwargs["allowed_tools"]
        self.assertNotIn("explore", offered_tools)
        self.assertIn("read_file", offered_tools)


if __name__ == "__main__":
    unittest.main()
