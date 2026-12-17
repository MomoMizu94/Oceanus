"""Page approval and CLI wiring with mocked models and workers"""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import ANY, patch

from tests.check_fetch_integration import URL, REPLY

from agent_core.cli import main
from agent_core.memory.session import load_session
from agent_core.fetch_approval import approve_page_fetch, describe_page_fetch
from tests.check_tool_allowlist import request, final_reply


class FetchApprovalTests(unittest.TestCase):
    def test_description_shows_exact_url_provider_and_disclosure(self):
        url = 'https://example.org/docs?q=python#sample'
        text = describe_page_fetch(url)
        self.assertIn(repr(url), text)
        for phrase in ("example.org", "DNS resolver", "16000 returned characters",
                       "private information", "selected model", "session",
                       "shell networking", "marks the returned entries as seen",
                       "across your sessions and workspaces"):
            self.assertIn(phrase, text)

    def test_only_y_approves(self):
        for answer, expected in (("y", True), ("Y", True), (" y ", True),
                                 ("", False), ("n", False), ("yes", False),
                                 ("true", False), ("1", False)):
            with self.subTest(answer=answer):
                with patch("builtins.input", return_value=answer), redirect_stdout(StringIO()):
                    self.assertIs(approve_page_fetch("https://example.org/docs?q=python#sample"), expected)

    def test_closed_input_denies(self):
        with patch("builtins.input", side_effect=EOFError), redirect_stdout(StringIO()):
            self.assertFalse(approve_page_fetch("https://example.org/docs?q=python#sample"))

    def test_description_is_printed_before_input(self):
        output = StringIO()

        def answer(prompt):
            self.assertIn(repr("https://example.org/docs?q=python#sample"), output.getvalue())
            self.assertIn("example.org", output.getvalue())
            self.assertIn("[y/N]", prompt)
            return "n"

        with patch("builtins.input", side_effect=answer), redirect_stdout(output):
            self.assertFalse(approve_page_fetch("https://example.org/docs?q=python#sample"))

    def test_invalid_urls_fail_before_printing_or_prompting(self):
        for url in (None, "", "a\x1bb", "x" * 2049):
            with self.subTest(url=url):
                output = StringIO()
                with patch("builtins.input") as prompt, redirect_stdout(output):
                    with self.assertRaises(ValueError):
                        approve_page_fetch(url)
                prompt.assert_not_called()
                self.assertEqual(output.getvalue(), "")

    def test_description_distinguishes_http_and_https_without_network(self):
        with patch("socket.getaddrinfo") as dns:
            http = describe_page_fetch("http://example.org/path?q=hello#part")
            https = describe_page_fetch("https://[2606:4700:4700::1111]/")
        self.assertIn("HTTP is unencrypted", http)
        self.assertIn("fragment after # is not sent", http)
        self.assertIn("HTTPS verifies the server certificate", https)
        self.assertIn("https://[2606:4700:4700::1111]", https)
        dns.assert_not_called()

    def test_blocked_destinations_never_prompt(self):
        for url in ("http://localhost/", "http://127.0.0.1/", "https://example.org//path"):
            with self.subTest(url=url), patch("builtins.input") as prompt:
                with self.assertRaises((ValueError, PermissionError)):
                    approve_page_fetch(url)
                prompt.assert_not_called()


class FetchCLITests(unittest.TestCase):
    def run_cli(self, answer="y", flags=None, url="https://example.org/docs?q=python#sample"):
        if flags is None:
            flags = ["--tools", "fetch_page"]
        output = StringIO()
        history_seen = []
        replies = iter([request("fetch_page", arguments=json.dumps({"url": url})),
                        final_reply()])

        def model(history, **kwargs):
            history_seen.append(json.loads(json.dumps(history)))
            return next(replies)

        def user_answer(prompt):
            self.assertIn(repr(url), output.getvalue())
            self.assertIn("example.org", output.getvalue())
            if answer is EOFError:
                raise EOFError
            return answer

        arguments = ["oceanus", "Read the documentation page.", "--model", "test/model"] + flags
        with (
            TemporaryDirectory() as temporary,
            patch("agent_core.cli.new_session_path", return_value=Path(temporary) / "checkpoint.json"),
            patch("sys.argv", arguments),
            patch("agent_core.cli.build_system_prompt", return_value="Test instructions."),
            patch("agent_core.loop.call_model", side_effect=model) as call_model,
            patch("agent_core.fetch_runtime._collect_fetch_reply",
                  return_value=REPLY) as transport,
            patch("builtins.input", side_effect=user_answer) as prompt,
            redirect_stdout(output),
        ):
            main()
        messages = [item for item in history_seen[-1] if item["role"] == "tool"]
        result = json.loads(messages[-1]["content"])
        return result, prompt, transport, call_model, output.getvalue()

    def test_cli_approval_reaches_transport_and_prints_status(self):
        result, prompt, transport, model, output = self.run_cli(url="https://example.org/docs?q=python#sample")
        self.assertEqual(result["status"], "success")
        self.assertEqual(json.loads(result["content"])["url"], "https://example.org/docs?q=python#sample")
        prompt.assert_called_once()
        transport.assert_called_once_with(URL, should_cancel=ANY)
        self.assertIn("Tool execution (fetch_page): success", output)
        for call in model.call_args_list:
            self.assertEqual(call.kwargs["allowed_tools"], frozenset({"fetch_page"}))

    def test_cli_denial_and_eof_never_request(self):
        for answer in ("n", "", EOFError):
            with self.subTest(answer=answer):
                result, prompt, transport, _, output = self.run_cli(answer=answer)
                self.assertEqual(result["error_type"], "PermissionError")
                self.assertIn("Tool execution (fetch_page): error", output)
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
            self.run_cli(flags=["--tools", "fetch_page", "--save", str(saved)])
            history = load_session(saved)
            self.assertTrue(any(item["role"] == "tool" for item in history))
            result, prompt, transport, _, _ = self.run_cli(
                answer="n", flags=["--tools", "fetch_page", "--resume", str(saved)])
            self.assertEqual(result["error_type"], "PermissionError")
            prompt.assert_called_once()
            transport.assert_not_called()


if __name__ == "__main__":
    unittest.main()
