"""Check measurement records without contacting a model"""

from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from tests.model_metrics import build_model_metrics


MODEL = "ollama_chat/example:tag"


class ModelMetricsTests(unittest.TestCase):
    def test_records_requested_model_returned_model_and_usage(self):
        response = SimpleNamespace(
            model="example:tag",
            usage=SimpleNamespace(
                prompt_tokens=120, completion_tokens=30, total_tokens=150,
            ),
        )

        result = build_model_metrics(MODEL, 1.25, response)

        self.assertEqual(result, {
            "requested_model": MODEL,
            "response_model": "example:tag",
            "request_seconds": 1.25,
            "input_tokens": 120,
            "output_tokens": 30,
            "total_tokens": 150,
        })

    def test_no_response_retains_time_with_unknown_usage(self):
        result = build_model_metrics(MODEL, 2.5)

        self.assertEqual(result["request_seconds"], 2.5)
        self.assertIsNone(result["response_model"])
        self.assertIsNone(result["input_tokens"])
        self.assertIsNone(result["output_tokens"])
        self.assertIsNone(result["total_tokens"])

    def test_missing_usage_is_not_zero(self):
        for response in (SimpleNamespace(), SimpleNamespace(usage=None)):
            with self.subTest(response=response):
                result = build_model_metrics(MODEL, 0.75, response)
                self.assertIsNone(result["input_tokens"])
                self.assertIsNone(result["output_tokens"])
                self.assertIsNone(result["total_tokens"])

    def test_explicit_zero_counts_are_preserved(self):
        response = SimpleNamespace(usage=SimpleNamespace(
            prompt_tokens=0, completion_tokens=0, total_tokens=0,
        ))

        result = build_model_metrics(MODEL, 0.0, response)

        self.assertEqual(result["input_tokens"], 0)
        self.assertEqual(result["output_tokens"], 0)
        self.assertEqual(result["total_tokens"], 0)

    def test_partial_usage_does_not_invent_other_counts(self):
        response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=12))

        result = build_model_metrics(MODEL, 0.5, response)

        self.assertEqual(result["input_tokens"], 12)
        self.assertIsNone(result["output_tokens"])
        self.assertIsNone(result["total_tokens"])

    def test_reported_total_is_not_recomputed(self):
        response = SimpleNamespace(usage=SimpleNamespace(
            prompt_tokens=12, completion_tokens=3, total_tokens=20,
        ))

        result = build_model_metrics(MODEL, 0.5, response)

        self.assertEqual(result["total_tokens"], 20)

    def test_invalid_counts_remain_unknown(self):
        for value in (True, False, -1, 1.5, "12", [], {}):
            with self.subTest(value=value):
                response = SimpleNamespace(usage=SimpleNamespace(
                    prompt_tokens=value, completion_tokens=value,
                    total_tokens=value,
                ))
                result = build_model_metrics(MODEL, 0.5, response)
                self.assertIsNone(result["input_tokens"])
                self.assertIsNone(result["output_tokens"])
                self.assertIsNone(result["total_tokens"])

    def test_response_model_must_be_nonempty_text(self):
        for value in (None, "", "   ", 12, False):
            with self.subTest(value=value):
                response = SimpleNamespace(model=value)
                result = build_model_metrics(MODEL, 0.5, response)
                self.assertEqual(result["requested_model"], MODEL)
                self.assertIsNone(result["response_model"])

    def test_record_contains_no_response_text_and_serializes(self):
        response = SimpleNamespace(
            model="example:tag",
            choices=[{"message": {"content": "private response text"}}],
            usage=SimpleNamespace(prompt_tokens=12),
        )
        original = deepcopy(response)

        result = build_model_metrics(MODEL, 0.123456, response)
        serialized = json.dumps(result)

        self.assertNotIn("private response text", serialized)
        self.assertNotIn("choices", result)
        self.assertEqual(response, original)
        self.assertEqual(json.loads(serialized), result)
        self.assertEqual(result["request_seconds"], 0.123456)


if __name__ == "__main__":
    unittest.main()
