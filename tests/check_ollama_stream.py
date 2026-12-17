""" Checks for streamed Ollama replies, with recorded lines and a local fake server """

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import unittest
from unittest.mock import patch

from agent_core import ollama_chat
from agent_core.chat_reply import ModelConnectionError, ModelTimeoutError


def line(message=None, **fields):
    """ One streamed line in Ollama's format """
    chunk = {"model": "qwen3.8:27b-q4_K_M", "created_at": "2026-12-02T18:39:28Z",
             "message": {"role": "assistant", "content": "", **(message or {})}, "done": False}
    chunk.update(fields)
    return json.dumps(chunk)


DONE = {"done": True, "done_reason": "stop", "prompt_eval_count": 299, "eval_count": 47}

# The shape of a real recording: thinking in small pieces, one whole tool call, then the counts
TOOL_STREAM = [
    line({"thinking": "The"}), line({"thinking": " user"}), line({"thinking": " wants notes."}),
    line({"tool_calls": [{"id": "call_l5xsqdlj",
                          "function": {"index": 0, "name": "read_file", "arguments": {"path": "notes.txt"}}}]}),
    line(**DONE),
]
TEXT_STREAM = [
    line({"thinking": "Short"}), line({"thinking": " answer."}),
    line({"content": "Hello"}), line({"content": " there"}), line({"content": "!"}),
    line(**DONE),
]


class ReadStreamTests(unittest.TestCase):
    def test_pieces_are_joined_and_reported_in_order(self):
        pieces = []
        answer = ollama_chat.read_stream(TEXT_STREAM, lambda kind, text: pieces.append((kind, text)))
        self.assertEqual(answer["message"], {"role": "assistant", "content": "Hello there!",
                                             "thinking": "Short answer."})
        self.assertEqual(answer["done_reason"], "stop")
        self.assertEqual(answer["eval_count"], 47)
        self.assertEqual(pieces, [("thinking", "Short"), ("thinking", " answer."),
                                  ("content", "Hello"), ("content", " there"), ("content", "!")])

    def test_streamed_reply_matches_the_non_streamed_one(self):
        # What Ollama sends for the same answer when stream is false
        whole_answers = {
            "tool": {"model": "qwen3.8:27b-q4_K_M", "message": {
                "role": "assistant", "content": "", "thinking": "The user wants notes.",
                "tool_calls": [{"id": "call_l5xsqdlj", "function": {
                    "index": 0, "name": "read_file", "arguments": {"path": "notes.txt"}}}]}, **DONE},
            "text": {"model": "qwen3.8:27b-q4_K_M", "message": {
                "role": "assistant", "content": "Hello there!", "thinking": "Short answer."}, **DONE},
        }
        for name, stream in (("tool", TOOL_STREAM), ("text", TEXT_STREAM)):
            with self.subTest(reply=name):
                streamed = ollama_chat.parse_data(ollama_chat.read_stream(stream), "ollama_chat/qwen")
                whole = ollama_chat.parse_reply(json.dumps(whole_answers[name]), "ollama_chat/qwen")
                self.assertEqual(streamed.choices[0].message.model_dump(exclude_none=True),
                                 whole.choices[0].message.model_dump(exclude_none=True))
                self.assertEqual(streamed.choices[0].finish_reason, whole.choices[0].finish_reason)
                self.assertEqual(streamed.ollama_status, whole.ollama_status)
                self.assertEqual(streamed.usage, whole.usage)

    def test_reply_without_thinking_has_no_thinking(self):
        answer = ollama_chat.read_stream([line({"content": "Hi"}), line(**DONE)])
        self.assertNotIn("thinking", answer["message"])

    def test_error_and_broken_lines_stop_the_reply(self):
        for stream, message in (([line({"content": "Hi"}), json.dumps({"error": "out of memory"})], "out of memory"),
                                (["{not json"], "valid JSON"), (["[1, 2]"], "JSON object")):
            with self.subTest(message=message), self.assertRaisesRegex(ModelConnectionError, message):
                ollama_chat.read_stream(stream)

    def test_stream_that_stops_early_is_not_trusted(self):
        reply = ollama_chat.parse_data(ollama_chat.read_stream(TEXT_STREAM[:-1]), "ollama_chat/qwen")
        self.assertIsNone(reply.ollama_status.stop_reason)


class CompleteTests(unittest.TestCase):
    def test_complete_streams_when_asked(self):
        calls = []

        def fake_stream(base_url, payload, timeout_seconds, should_cancel=None):
            calls.append((payload, should_cancel))
            yield from TEXT_STREAM

        pieces = []
        cancel_check = lambda: False
        with patch.object(ollama_chat, "open_chat_stream", side_effect=fake_stream), \
                patch.object(ollama_chat, "post_chat") as post:
            reply = ollama_chat.complete("ollama_chat/qwen", [{"role": "user", "content": "hi"}],
                                         max_completion_tokens=10, stream=True, think=True,
                                         on_delta=lambda kind, text: pieces.append(kind),
                                         should_cancel=cancel_check)
        post.assert_not_called()
        payload, should_cancel = calls[0]
        self.assertIs(payload["stream"], True)
        self.assertIs(payload["think"], True)
        self.assertIs(should_cancel, cancel_check)
        self.assertEqual(reply.choices[0].message.content, "Hello there!")
        self.assertEqual(reply.choices[0].message.reasoning_content, "Short answer.")
        self.assertEqual(pieces.count("content"), 3)


class FakeOllama(BaseHTTPRequestHandler):
    """ A local server that answers /api/chat like Ollama, slowly when asked """

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = payload["messages"][0]["content"]
        if prompt == "too long":
            body = json.dumps({"error": "the prompt is longer than the context length"}).encode()
            self.send_response(400)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if prompt == "slow prompt":
            # Like Ollama reading a long prompt before it sends anything
            time.sleep(5)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        lines = TEXT_STREAM
        if prompt == "slow writer":
            # A model that keeps writing, one piece every 0.1 seconds
            lines = [line({"content": "word "})] * 100 + [line(**DONE)]
        for text in lines:
            try:
                self.wfile.write(text.encode() + b"\n")
                self.wfile.flush()
            except OSError:
                return
            if prompt == "slow writer":
                time.sleep(0.1)

    def log_message(self, *arguments):
        pass


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        cls.server.daemon_threads = True
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def stream(self, prompt, should_cancel=None, timeout_seconds=30):
        payload = {"model": "qwen", "stream": True, "messages": [{"role": "user", "content": prompt}]}
        lines = ollama_chat.open_chat_stream(self.base, payload, timeout_seconds, should_cancel)
        return ollama_chat.read_stream(lines)

    def test_time_limit_covers_the_whole_streamed_answer(self):
        # Each piece arrives quickly, but the whole answer takes 10 seconds
        started = time.monotonic()
        with self.assertRaisesRegex(ModelTimeoutError, "did not finish within 0.5 seconds"):
            self.stream("slow writer", timeout_seconds=0.5)
        self.assertLess(time.monotonic() - started, 1.5)

    def test_lines_arrive_from_the_server(self):
        self.assertEqual(self.stream("hello")["message"]["content"], "Hello there!")

    def test_http_error_shows_ollamas_explanation(self):
        with self.assertRaisesRegex(ModelConnectionError, "HTTP 400: the prompt is longer"):
            self.stream("too long")

    def test_esc_stops_the_wait_before_anything_arrives(self):
        started = time.monotonic()
        with self.assertRaises(InterruptedError):
            self.stream("slow prompt", lambda: time.monotonic() - started > 0.3)
        # The server stays silent for 5 seconds
        self.assertLess(time.monotonic() - started, 1.5)

    def test_unreachable_server_is_a_connection_error(self):
        payload = {"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}
        with self.assertRaisesRegex(ModelConnectionError, "Could not reach Ollama"):
            list(ollama_chat.open_chat_stream("http://127.0.0.1:9", payload, 5))


if __name__ == "__main__":
    unittest.main()
