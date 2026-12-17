""" Exercise the real Ollama client with faked HTTP replies """
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from threading import Barrier
import unittest
from unittest.mock import patch

import httpx

from agent_core import model_client
from agent_core.chat_reply import ModelConnectionError
from agent_core.loop import run_agent
from agent_core.server.api import ChatRequest, chat_completions
from tests.check_model_truncation import response


MODEL = "ollama_chat/qwen2.5:7b"
MESSAGES = [{"role": "user", "content": "Read demo.txt."}]


def native_response(reason="stop", with_tools=True):
    message = {"role": "assistant", "content": "" if with_tools else "Done."}
    if with_tools:
        message["tool_calls"] = [{"function": {
            "name": "read_file", "arguments": {"path": "demo.txt"},
        }}]
    return {
        "model": "qwen2.5:7b", "message": message,
        "done": True, "done_reason": reason,
        "prompt_eval_count": 10, "eval_count": 20,
    }


class OllamaTruncationTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("OCEANUS_MAX_COMPLETION_TOKENS", None)
        os.environ.pop("OCEANUS_OLLAMA_NUM_CTX", None)
        self.payload = native_response()
        self.chat_requests = []
        # Fake Ollama at the client's two network calls; everything above them runs for real
        transport = patch("agent_core.ollama_chat.post_chat", side_effect=self.post)
        self.transport = transport.start()
        self.addCleanup(transport.stop)
        # Qwen's thinking budget makes the loop stream each reply, so streamed requests are faked too
        stream_transport = patch("agent_core.ollama_chat.open_chat_stream", side_effect=self.open_stream)
        stream_transport.start()
        self.addCleanup(stream_transport.stop)

    def post(self, base_url, payload, timeout_seconds):
        # Keep each request in the shape the assertions below read
        self.chat_requests.append({"data": json.dumps(payload), "timeout": timeout_seconds})
        return json.dumps(deepcopy(self.payload))

    def open_stream(self, base_url, payload, timeout_seconds, should_cancel=None):
        """ Send the same fake reply as streamed lines """
        self.chat_requests.append({"data": json.dumps(payload), "timeout": timeout_seconds})
        reply = deepcopy(self.payload)
        return self.stream_lines(reply)

    def stream_lines(self, reply):
        """ Yield the message first, then a last line with the stop reason and token counts """
        # Ollama streams the message in pieces with "done": false.
        # Only the last line has "done": true, the stop reason and the counts.
        yield json.dumps({"message": reply["message"], "done": False})
        last_line = dict(reply)
        last_line["message"] = {"role": "assistant", "content": ""}
        yield json.dumps(last_line)

    def test_native_length_survives_real_adapter_with_and_without_tools(self):
        for with_tools in (False, True):
            with self.subTest(with_tools=with_tools):
                self.payload = native_response("length", with_tools)
                result = model_client.call_completion(MESSAGES, model=MODEL)
                self.assertEqual(result.choices[0].finish_reason, "length")
                self.assertEqual(bool(result.choices[0].message.tool_calls), with_tools)
        self.assertEqual(len(self.chat_requests), 2)

    def test_normal_tool_and_text_responses_are_preserved(self):
        for with_tools, reason in ((True, "tool_calls"), (False, "stop")):
            with self.subTest(with_tools=with_tools):
                self.payload = native_response("stop", with_tools)
                result = model_client.call_completion(MESSAGES, model=MODEL)
                self.assertEqual(result.choices[0].finish_reason, reason)
                if with_tools:
                    self.assertEqual(json.loads(result.choices[0].message.tool_calls[0].function.arguments), {"path": "demo.txt"})
                else:
                    self.assertEqual(result.choices[0].message.content, "Done.")

    def test_native_length_stops_loop_before_dispatch(self):
        self.payload = native_response("length")
        history = []
        with patch("agent_core.loop.get_tool_function") as lookup:
            answer = run_agent("Read.", model=MODEL, conversation_history=history)
        self.assertIn("output limit", answer)
        self.assertEqual(history, [{"role": "user", "content": "Read."}])
        # The first request and its two retries
        self.assertEqual(len(self.chat_requests), 3)
        lookup.assert_not_called()

    def test_native_length_then_stop_recovers_through_real_adapter(self):
        self.payload = native_response("length")
        original_post = self.post

        def post(base_url, payload, timeout_seconds):
            result = original_post(base_url, payload, timeout_seconds)
            self.payload = native_response("stop", with_tools=False)
            return result

        history = []
        self.transport.side_effect = post
        with patch("agent_core.loop.get_tool_function") as lookup:
            answer = run_agent("Read.", model=MODEL, conversation_history=history)
        self.assertEqual(answer, "Done.")
        self.assertEqual(len(self.chat_requests), 2)
        self.assertEqual(history, [{"role": "user", "content": "Read."},
                                   {"role": "assistant", "content": "Done."}])
        lookup.assert_not_called()

    def test_http_endpoint_returns_restored_length_reason(self):
        self.payload = native_response("length", with_tools=False)
        request = ChatRequest(model=MODEL, messages=MESSAGES)
        result = chat_completions(request)
        self.assertEqual(result["choices"][0]["finish_reason"], "length")

    def test_missing_or_unrecognized_native_status_blocks_execution(self):
        for changes in ({"done_reason": None}, {"done_reason": "unknown"}, {"done": False}, {"done": 1}):
            with self.subTest(changes=changes):
                self.payload = native_response()
                self.payload.update(changes)
                history = []
                with patch("agent_core.loop.get_tool_function") as lookup:
                    answer = run_agent("Read.", model=MODEL, conversation_history=history)
                self.assertIn("could not verify Ollama", answer)
                self.assertNotIn("output limit", answer)
                self.assertEqual(len(history), 1)
                lookup.assert_not_called()

    def test_reply_without_ollama_status_fails_closed(self):
        # response() builds a reply without the status the Ollama client attaches
        with patch("agent_core.model_client.completion", return_value=response()):
            with self.assertRaises(model_client.ModelResponseError):
                model_client.call_completion(MESSAGES, model=MODEL)

    def test_bad_raw_data_does_not_expose_content_in_error(self):
        # Answers that aren't JSON objects fail in the client. A JSON object without a reason fails in model_client.
        for raw in ("PRIVATE invalid JSON", "[]", json.dumps({"done": True}), "null"):
            with self.subTest(raw=raw):
                self.transport.side_effect = lambda base_url, payload, timeout_seconds: raw
                with self.assertRaises((model_client.ModelResponseError, ModelConnectionError)) as error:
                    model_client.call_completion(MESSAGES, model=MODEL)
                self.assertNotIn("PRIVATE", str(error.exception))

    def test_a_reply_never_uses_an_earlier_replys_status(self):
        # The first answer is finished. The second says nothing about how it ended, so it must be refused.
        answers = [native_response(), {**native_response(), "done": False}]
        self.transport.side_effect = lambda base_url, payload, timeout_seconds: json.dumps(answers.pop(0))
        model_client.call_completion(MESSAGES, model=MODEL)
        with self.assertRaisesRegex(model_client.ModelResponseError, "could not verify"):
            model_client.call_completion(MESSAGES, model=MODEL)

    def test_concurrent_requests_do_not_share_native_reason(self):
        barrier = Barrier(2)
        def post(base_url, payload, timeout_seconds):
            # Each request asks for the stop reason named in its message
            reason = payload["messages"][0]["content"]
            barrier.wait(timeout=5)
            return json.dumps(native_response(reason))
        def call(reason):
            return model_client.call_completion([{"role": "user", "content": reason}], model=MODEL).choices[0].finish_reason
        self.transport.side_effect = post
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(call, ["length", "stop"]))
        self.assertEqual(results, ["length", "tool_calls"])

    def test_other_providers_do_not_require_native_ollama_metadata(self):
        original = response()
        with patch("agent_core.model_client.completion", return_value=original):
            result = model_client.call_completion(MESSAGES, model="openai/gpt-4.1")
        self.assertIs(result, original)

    def test_qwen_q4_sends_native_medium_with_and_without_tools(self):
        for use_tools in (False, True):
            with self.subTest(use_tools=use_tools):
                self.payload = native_response("stop", with_tools=use_tools)
                model_client.call_completion(
                    MESSAGES, model="ollama_chat/qwen3.8:27b-q4_K_M",
                    use_tools=use_tools, allowed_tools={"read_file"},
                )
                payload = json.loads(self.chat_requests[-1]["data"])
                self.assertEqual(payload["think"], "medium")
                self.assertNotIn("think", payload["options"])
                self.assertEqual(payload["options"]["num_ctx"], 98_304)
                self.assertEqual(payload["options"]["num_predict"], 24_576)
                expected_messages = deepcopy(MESSAGES)
                expected_messages[0]["images"] = []
                self.assertEqual(payload["messages"], expected_messages)
                self.assertEqual(bool(payload.get("tools")), use_tools)

    def test_qwen_q4_medium_keeps_output_truncation_protection(self):
        self.payload = native_response("length")
        with self.assertRaisesRegex(model_client.ModelOutputTruncatedError, "24,576 tokens"):
            model_client.call_model(MESSAGES, model="ollama_chat/qwen3.8:27b-q4_K_M")
        payload = json.loads(self.chat_requests[-1]["data"])
        self.assertEqual(payload["think"], "medium")

    def test_explicit_reasoning_overrides_qwen_default_without_boolean_coercion(self):
        for mode in (False, True, "low", "medium", "xhigh"):
            with self.subTest(mode=mode):
                model_client.call_completion(
                    MESSAGES, model=model_client.QWEN_Q4_MODEL, reasoning=mode,
                )
                payload = json.loads(self.chat_requests[-1]["data"])
                self.assertEqual(payload["think"], mode)
                self.assertIs(type(payload["think"]), type(mode))

    def test_invalid_reasoning_does_not_send_a_request(self):
        for mode in (0, 1, [], {}, "", "[bold]", "HIGH", "x" * 33):
            with self.subTest(mode=mode):
                with self.assertRaises(model_client.ModelResponseError):
                    model_client.call_completion(MESSAGES, model=MODEL, reasoning=mode)
        with self.assertRaises(model_client.ModelResponseError):
            model_client.call_completion(MESSAGES, model="openai/gpt-4.1", reasoning="low")
        self.assertEqual(self.chat_requests, [])

    def test_other_ollama_models_keep_their_thinking_defaults(self):
        for model in (MODEL, "ollama_chat/oceanus-qwen3.8:27b-ud-q5_K_M-eval",
                      "ollama_chat/gemma4:31b-it-q4_K_M"):
            with self.subTest(model=model):
                model_client.call_completion(MESSAGES, model=model)
                payload = json.loads(self.chat_requests[-1]["data"])
                self.assertNotIn("think", payload)
                self.assertNotIn("think", payload["options"])
                self.assertNotIn("num_ctx", payload["options"])
                self.assertEqual(payload["options"]["num_predict"], 4096)

    def test_explicit_context_and_output_overrides_reach_ollama(self):
        os.environ["OCEANUS_OLLAMA_NUM_CTX"] = "32768"
        os.environ["OCEANUS_MAX_COMPLETION_TOKENS"] = "8192"
        for model in (MODEL, model_client.QWEN_Q4_MODEL):
            with self.subTest(model=model):
                model_client.call_completion(MESSAGES, model=model)
                payload = json.loads(self.chat_requests[-1]["data"])
                self.assertEqual(payload["options"]["num_ctx"], 32_768)
                self.assertEqual(payload["options"]["num_predict"], 8192)
                self.assertNotIn("num_ctx", payload)

    def test_invalid_context_and_output_combination_stops_before_http(self):
        for context in ("", "0", "-1", "1.5", "many", "True"):
            with self.subTest(context=context):
                os.environ["OCEANUS_OLLAMA_NUM_CTX"] = context
                with self.assertRaisesRegex(ValueError, "OCEANUS_OLLAMA_NUM_CTX"):
                    model_client.call_completion(MESSAGES, model=MODEL)
        os.environ["OCEANUS_OLLAMA_NUM_CTX"] = "8192"
        for output in ("8192", "16384"):
            with self.subTest(output=output):
                os.environ["OCEANUS_MAX_COMPLETION_TOKENS"] = output
                with self.assertRaisesRegex(model_client.ModelResponseError, "Leave room"):
                    model_client.call_completion(MESSAGES, model=MODEL)
        self.assertEqual(self.chat_requests, [])

    def test_long_complete_response_is_accepted_but_length_still_stops(self):
        self.payload = native_response("stop", with_tools=False)
        self.payload["eval_count"] = 6000
        answer = model_client.call_model(MESSAGES, model=model_client.QWEN_Q4_MODEL)
        self.assertEqual(answer.content, "Done.")
        self.payload["done_reason"] = "length"
        with self.assertRaises(model_client.ModelOutputTruncatedError):
            model_client.call_model(MESSAGES, model=model_client.QWEN_Q4_MODEL)

    def test_context_full_is_not_reported_as_output_exhaustion(self):
        os.environ["OCEANUS_OLLAMA_NUM_CTX"] = "65536"
        for with_tools in (False, True):
            with self.subTest(with_tools=with_tools):
                self.payload = native_response("length", with_tools=with_tools)
                self.payload.update(prompt_eval_count=65_448, eval_count=88)
                history = []
                with patch("agent_core.loop.get_tool_function") as lookup:
                    answer = run_agent("Continue.", model=model_client.QWEN_Q4_MODEL,
                                       conversation_history=history)
                self.assertIn("context window is full", answer)
                self.assertIn("65,448 input tokens and 88 generated tokens", answer)
                self.assertIn("24,576-token output allowance was not exhausted", answer)
                self.assertIn("OCEANUS_OLLAMA_NUM_CTX", answer)
                self.assertEqual(history, [{"role": "user", "content": "Continue."}])
                lookup.assert_not_called()

    def test_output_exhaustion_with_context_room_keeps_output_error(self):
        self.payload = native_response("length")
        self.payload.update(prompt_eval_count=1000, eval_count=24_576)
        with self.assertRaises(model_client.ModelOutputTruncatedError):
            model_client.call_model(MESSAGES, model=model_client.QWEN_Q4_MODEL)

    def test_context_diagnosis_requires_valid_native_counts_and_known_context(self):
        os.environ["OCEANUS_OLLAMA_NUM_CTX"] = "65536"
        for counts in ({"prompt_eval_count": None, "eval_count": 88},
                       {"prompt_eval_count": "65448", "eval_count": 88},
                       {"prompt_eval_count": -1, "eval_count": 88},
                       {"prompt_eval_count": 65536, "eval_count": True},
                       {"prompt_eval_count": 65448, "eval_count": None},
                       {"prompt_eval_count": 65448, "eval_count": 87}):
            with self.subTest(counts=counts):
                # Bad counts are left empty, so the context can't be called full. The last case is one token short.
                self.payload = native_response("length")
                self.payload.update(counts)
                result = model_client.call_completion(MESSAGES, model=model_client.QWEN_Q4_MODEL)
                self.assertEqual(result.choices[0].finish_reason, "length")
        os.environ.pop("OCEANUS_OLLAMA_NUM_CTX")
        self.payload = native_response("length")
        self.payload.update(prompt_eval_count=65448, eval_count=88)
        result = model_client.call_completion(MESSAGES, model=MODEL)
        self.assertEqual(result.choices[0].finish_reason, "length")

    def test_context_status_is_reported_by_http_endpoint(self):
        os.environ["OCEANUS_OLLAMA_NUM_CTX"] = "65536"
        self.payload = native_response("length", with_tools=False)
        self.payload.update(prompt_eval_count=65448, eval_count=88)
        request = ChatRequest(model=model_client.QWEN_Q4_MODEL, messages=MESSAGES)
        result = chat_completions(request)
        self.assertEqual(result.status_code, 400)
        error = json.loads(result.body)["error"]
        self.assertEqual(error["code"], "context_limit_exceeded")
        self.assertIn("context window is full", error["message"])

    def test_a_reply_never_uses_an_earlier_replys_token_counts(self):
        os.environ["OCEANUS_OLLAMA_NUM_CTX"] = "65536"
        full = native_response("length")
        full.update(prompt_eval_count=65448, eval_count=88)
        without_counts = native_response("length")
        del without_counts["prompt_eval_count"], without_counts["eval_count"]
        answers = [full, without_counts]
        self.transport.side_effect = lambda base_url, payload, timeout_seconds: json.dumps(answers.pop(0))

        with self.assertRaises(model_client.ModelContextLimitError):
            model_client.call_completion(MESSAGES, model=model_client.QWEN_Q4_MODEL)
        # Without counts of its own, the second reply is only cut off, not a full context
        result = model_client.call_completion(MESSAGES, model=model_client.QWEN_Q4_MODEL)
        self.assertEqual(result.choices[0].finish_reason, "length")

    def test_cloud_models_do_not_receive_qwen_thinking_settings(self):
        os.environ["OCEANUS_OLLAMA_NUM_CTX"] = "invalid local setting"
        with patch("agent_core.model_client.completion", return_value=response()) as provider:
            model_client.call_completion(MESSAGES, model="openai/gpt-4.1")
        self.assertNotIn("think", provider.call_args.kwargs)
        self.assertNotIn("reasoning_effort", provider.call_args.kwargs)
        self.assertNotIn("num_ctx", provider.call_args.kwargs)
        self.assertEqual(provider.call_args.kwargs["max_completion_tokens"], 4096)


if __name__ == "__main__":
    unittest.main()
