""" Checks for streamed OpenAI replies, with recorded pieces and a local fake server """

# Nothing here contacts OpenAI. The network checks point the openai package at a local server.
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time
import unittest
from unittest.mock import patch

from agent_core import openai_chat
from agent_core.chat_reply import ModelConnectionError


def chunk(delta=None, finish_reason=None, usage=None, choices=True):
    """ One streamed piece in OpenAI's format """
    piece = {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1,
             "model": "gpt-4.1-2025-04-14", "choices": []}
    if choices:
        piece["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish_reason}]
    if usage is not None:
        piece["usage"] = usage
    return piece


USAGE = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}

TEXT_STREAM = [
    chunk({"role": "assistant", "content": ""}),
    chunk({"content": "Hello"}), chunk({"content": " there"}), chunk({"content": "!"}),
    chunk(finish_reason="stop"),
    chunk(usage=USAGE, choices=False),
]

# Two tool calls. Their arguments arrive in small pieces, and index says which call each piece is for.
TOOL_STREAM = [
    chunk({"role": "assistant", "content": None, "tool_calls": [
        {"index": 0, "id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": ""}}]}),
    chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"pa'}}]}),
    chunk({"tool_calls": [{"index": 0, "function": {"arguments": 'th": "notes.txt"}'}}]}),
    chunk({"tool_calls": [
        {"index": 1, "id": "call_b", "type": "function", "function": {"name": "list_files", "arguments": ""}}]}),
    chunk({"tool_calls": [{"index": 1, "function": {"arguments": "{}"}}]}),
    chunk(finish_reason="tool_calls"),
    chunk(usage=USAGE, choices=False),
]


class ReadStreamTests(unittest.TestCase):
    def test_text_is_joined_and_reported_in_order(self):
        pieces = []
        data = openai_chat.read_stream(TEXT_STREAM, lambda kind, text: pieces.append((kind, text)))
        reply = openai_chat.parse_reply(data)
        self.assertEqual(reply.choices[0].message.content, "Hello there!")
        self.assertEqual(reply.choices[0].finish_reason, "stop")
        self.assertEqual(reply.usage.total_tokens, 150)
        self.assertEqual(pieces, [("content", "Hello"), ("content", " there"), ("content", "!")])

    def test_tool_calls_are_rebuilt_from_pieces(self):
        reply = openai_chat.parse_reply(openai_chat.read_stream(TOOL_STREAM))
        message = reply.choices[0].message
        # A reply with only tool calls has no text, like a non-streamed one
        self.assertIsNone(message.content)
        self.assertEqual(reply.choices[0].finish_reason, "tool_calls")
        calls = []
        for call in message.tool_calls:
            calls.append((call.id, call.function.name, call.function.arguments))
        self.assertEqual(calls, [("call_a", "read_file", '{"path": "notes.txt"}'),
                                 ("call_b", "list_files", "{}")])

    def test_streamed_reply_matches_the_non_streamed_one(self):
        whole = {"model": "gpt-4.1-2025-04-14", "usage": USAGE, "choices": [{
            "index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_a", "type": "function",
                     "function": {"name": "read_file", "arguments": '{"path": "notes.txt"}'}},
                    {"id": "call_b", "type": "function", "function": {"name": "list_files", "arguments": "{}"}},
                ]}}]}
        streamed = openai_chat.parse_reply(openai_chat.read_stream(TOOL_STREAM))
        expected = openai_chat.parse_reply(whole)
        # Each reply gets its own random id, so the parts are compared one by one
        self.assertEqual(streamed.choices, expected.choices)
        self.assertEqual(streamed.usage, expected.usage)
        self.assertEqual(streamed.model, expected.model)

    def test_unfinished_or_broken_streams_are_refused(self):
        without_finish = TOOL_STREAM[:3]
        without_id = [chunk({"tool_calls": [{"index": 0, "function": {"name": "read_file", "arguments": "{}"}}]}),
                      chunk(finish_reason="tool_calls")]
        for name, stream, message in (("no finish", without_finish, "stopped before"),
                                      ("no id", without_id, "without an id")):
            with self.subTest(name), self.assertRaisesRegex(ModelConnectionError, message):
                openai_chat.read_stream(stream)


class CompleteTests(unittest.TestCase):
    def test_complete_streams_when_asked(self):
        calls = []

        def fake_stream(request, timeout_seconds, max_retries, should_cancel=None):
            calls.append((request, max_retries, should_cancel))
            yield from TEXT_STREAM

        pieces = []
        cancel_check = lambda: False
        with patch.object(openai_chat, "open_chat_stream", side_effect=fake_stream), \
                patch.object(openai_chat, "send_request") as send:
            reply = openai_chat.complete("openai/gpt-4.1", [{"role": "user", "content": "hi"}],
                                         max_completion_tokens=10, stream=True, max_retries=0,
                                         on_delta=lambda kind, text: pieces.append(text),
                                         should_cancel=cancel_check)
        send.assert_not_called()
        request, max_retries, should_cancel = calls[0]
        self.assertEqual(request["model"], "gpt-4.1")
        self.assertEqual(max_retries, 0)
        self.assertIs(should_cancel, cancel_check)
        self.assertEqual(reply.choices[0].message.content, "Hello there!")
        self.assertEqual("".join(pieces), "Hello there!")


class FakeOpenAI(BaseHTTPRequestHandler):
    """ A local server that answers like OpenAI's chat API with a stream of events """

    requests_seen = 0
    first_request_at = None
    last_payload = None

    def do_POST(self):
        FakeOpenAI.requests_seen += 1
        if FakeOpenAI.first_request_at is None:
            FakeOpenAI.first_request_at = time.monotonic()
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOpenAI.last_payload = payload
        prompt = payload["messages"][0]["content"]
        if prompt == "bad key":
            body = json.dumps({"error": {"message": "Incorrect API key", "type": "invalid_request_error"}}).encode()
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if prompt == "slow start":
            time.sleep(5)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        pieces = TEXT_STREAM
        if prompt == "slow stream":
            pieces = [chunk({"content": "word "})] * 50 + [chunk(finish_reason="stop")]
        for piece in pieces:
            try:
                self.wfile.write(b"data: " + json.dumps(piece).encode() + b"\n\n")
                self.wfile.flush()
            except OSError:
                return
            if prompt == "slow stream":
                time.sleep(0.1)
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *arguments):
        pass


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
        cls.server.daemon_threads = True
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        port = cls.server.server_address[1]
        cls.environment = {"OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1", "OPENAI_API_KEY": "test-key"}

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.enterContext(patch.dict(os.environ, self.environment))
        FakeOpenAI.requests_seen = 0
        FakeOpenAI.first_request_at = None

    def complete(self, prompt, should_cancel=None, on_delta=None):
        return openai_chat.complete("openai/gpt-4.1", [{"role": "user", "content": prompt}],
                                    max_completion_tokens=10, stream=True, timeout=30,
                                    on_delta=on_delta, should_cancel=should_cancel)

    def cancel_after(self, seconds):
        started = time.monotonic()
        return lambda: time.monotonic() - started > seconds

    def test_the_openai_package_reads_the_stream(self):
        reply = self.complete("hello")
        self.assertEqual(reply.choices[0].message.content, "Hello there!")
        self.assertEqual(reply.usage.prompt_tokens, 120)

    def test_other_servers_get_no_stream_options(self):
        # This fake server isn't api.openai.com, and some such servers refuse unknown fields
        self.complete("hello")
        self.assertIs(FakeOpenAI.last_payload["stream"], True)
        self.assertNotIn("stream_options", FakeOpenAI.last_payload)

    def test_only_openai_itself_counts_as_openai(self):
        for base_url, expected in (("", True), ("https://api.openai.com/v1", True),
                                   ("http://127.0.0.1:8000/v1", False)):
            with self.subTest(base_url=base_url), patch.dict(os.environ, {"OPENAI_BASE_URL": base_url}):
                self.assertIs(openai_chat.is_openai_server(), expected)

    def test_http_error_is_a_connection_error(self):
        with self.assertRaisesRegex(ModelConnectionError, "HTTP 401"):
            self.complete("bad key")

    def test_esc_before_the_answer_starts_is_not_retried(self):
        def server_waited_a_moment():
            # Press Esc 0.3 seconds after the server got the request, while it's still silent
            arrived = FakeOpenAI.first_request_at
            return arrived is not None and time.monotonic() - arrived > 0.3

        with self.assertRaises(InterruptedError):
            self.complete("slow start", server_waited_a_moment)
        # A retry would wait at least 0.375 seconds first, then send a second request
        self.assertLess(time.monotonic() - FakeOpenAI.first_request_at, 1.0)
        self.assertEqual(FakeOpenAI.requests_seen, 1)

    def test_esc_in_the_middle_of_the_answer(self):
        pieces = []
        started = time.monotonic()
        with self.assertRaises(InterruptedError):
            self.complete("slow stream", self.cancel_after(0.35), lambda kind, text: pieces.append(text))
        self.assertGreater(len(pieces), 0)
        self.assertLess(len(pieces), 50)
        self.assertLess(time.monotonic() - started, 1.5)


if __name__ == "__main__":
    unittest.main()
