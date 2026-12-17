"""Terminal web approval and CLI wiring with fake models and searches."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core.cli import main
from agent_core.memory.session import load_session
from agent_core.web_approval import approve_web_search, describe_web_search
from tests.check_tool_allowlist import request, final_reply


class WebApprovalTests(unittest.TestCase):
    def test_description_shows_exact_query_provider_and_disclosure(self):
        query = '  Python "käyttö" docs  '
        text = describe_web_search(query)
        self.assertIn(repr(query), text)
        for phrase in ("Tavily", "https://api.tavily.com/search", "5 results",
                       "private information", "selected model", "session",
                       "shell networking"):
            self.assertIn(phrase, text)

    def test_only_y_approves(self):
        for answer, expected in (("y", True), ("Y", True), (" y ", True),
                                 ("", False), ("n", False), ("yes", False),
                                 ("true", False), ("1", False)):
            with self.subTest(answer=answer):
                with patch("builtins.input", return_value=answer), redirect_stdout(StringIO()):
                    self.assertIs(approve_web_search("Python docs"), expected)

    def test_closed_input_denies(self):
        with patch("builtins.input", side_effect=EOFError), redirect_stdout(StringIO()):
            self.assertFalse(approve_web_search("Python docs"))

    def test_description_is_printed_before_input(self):
        output = StringIO()

        def answer(prompt):
            self.assertIn(repr("  Python docs  "), output.getvalue())
            self.assertIn("Tavily", output.getvalue())
            self.assertIn("[y/N]", prompt)
            return "n"

        with patch("builtins.input", side_effect=answer), redirect_stdout(output):
            self.assertFalse(approve_web_search("  Python docs  "))

    def test_invalid_queries_fail_before_printing_or_prompting(self):
        for query in (None, "", "a\x1bb", "x" * 1001):
            with self.subTest(query=query):
                output = StringIO()
                with patch("builtins.input") as prompt, redirect_stdout(output):
                    with self.assertRaises(ValueError):
                        approve_web_search(query)
                prompt.assert_not_called()
                self.assertEqual(output.getvalue(), "")


class WebCLITests(unittest.TestCase):
    def run_cli(self, answer="y", flags=None, query="Python docs"):
        if flags is None:
            flags = ["--tools", "web_search"]
        output = StringIO()
        history_seen = []
        replies = iter([request("web_search", arguments=json.dumps({"query": query})),
                        final_reply()])

        def model(history, **kwargs):
            history_seen.append(json.loads(json.dumps(history)))
            return next(replies)

        def user_answer(prompt):
            self.assertIn(repr(query), output.getvalue())
            self.assertIn("Tavily", output.getvalue())
            if answer is EOFError:
                raise EOFError
            return answer

        arguments = ["oceanus", "Search the documentation.", "--model", "test/model"] + flags
        with (
            TemporaryDirectory() as temporary,
            patch("agent_core.cli.new_session_path", return_value=Path(temporary) / "checkpoint.json"),
            patch("sys.argv", arguments),
            patch("agent_core.cli.build_system_prompt", return_value="Test instructions."),
            patch("agent_core.loop.call_model", side_effect=model) as call_model,
            patch("agent_core.tools.web._request_tavily_search",
                  return_value={"results": [], "truncated": False}) as transport,
            patch("builtins.input", side_effect=user_answer) as prompt,
            redirect_stdout(output),
        ):
            main()
        messages = [item for item in history_seen[-1] if item["role"] == "tool"]
        result = json.loads(messages[-1]["content"])
        return result, prompt, transport, call_model, output.getvalue()

    def test_cli_approval_reaches_transport_and_prints_status(self):
        result, prompt, transport, model, output = self.run_cli(query="  Python docs  ")
        self.assertEqual(result["status"], "success")
        self.assertEqual(json.loads(result["content"])["query"], "  Python docs  ")
        prompt.assert_called_once()
        transport.assert_called_once_with("  Python docs  ")
        self.assertIn("Tool execution (web_search): success", output)
        for call in model.call_args_list:
            self.assertEqual(call.kwargs["allowed_tools"], frozenset({"web_search"}))

    def test_cli_denial_and_eof_never_request(self):
        for answer in ("n", "", EOFError):
            with self.subTest(answer=answer):
                result, prompt, transport, _, output = self.run_cli(answer=answer)
                self.assertEqual(result["error_type"], "PermissionError")
                self.assertIn("Tool execution (web_search): error", output)
                prompt.assert_called_once()
                transport.assert_not_called()

    def test_cli_tool_restrictions_prevent_prompt_and_request(self):
        for flags in (["--no-tools"], ["--tools", "read_file"]):
            with self.subTest(flags=flags):
                result, prompt, transport, _, _ = self.run_cli(flags=flags)
                self.assertEqual(result["error_type"], "PermissionError")
                prompt.assert_not_called()
                transport.assert_not_called()

    def test_saved_approval_requires_fresh_decision_on_resume(self):
        with TemporaryDirectory() as directory:
            saved = Path(directory) / "session.json"
            self.run_cli(flags=["--tools", "web_search", "--save", str(saved)])
            history = load_session(saved)
            self.assertTrue(any(item["role"] == "tool" for item in history))
            result, prompt, transport, _, _ = self.run_cli(
                answer="n", flags=["--tools", "web_search", "--resume", str(saved)])
            self.assertEqual(result["error_type"], "PermissionError")
            prompt.assert_called_once()
            transport.assert_not_called()


if __name__ == "__main__":
    unittest.main()
