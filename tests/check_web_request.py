"""Check search request data without a real key, network call, or model."""
import json
import unittest

from agent_core.tools.web import build_search_payload


class WebRequestTests(unittest.TestCase):
    def test_preserves_the_exact_query_including_unicode_and_spaces(self):
        # Approval must later show the same text that we send to Tavily.
        query = '  Python "asyncio" käyttö site:docs.python.org  '
        self.assertEqual(build_search_payload(query)["query"], query)

    def test_rejects_non_text_queries(self):
        for query in (None, 3, True, b"Python", [], {}):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    build_search_payload(query)

    def test_rejects_empty_and_blank_queries(self):
        for query in ("", "   ", "\t", "\n", "\u2003"):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    build_search_payload(query)

    def test_character_limit_accepts_boundary_and_rejects_overflow(self):
        # Count characters, so non-ASCII searches get the same allowance.
        query = "ä" * 1000
        self.assertEqual(build_search_payload(query)["query"], query)
        with self.assertRaises(ValueError):
            build_search_payload(query + "a")
        # Surrounding spaces still count toward the outbound request size.
        with self.assertRaises(ValueError):
            build_search_payload(" " + query)

    def test_rejects_characters_that_could_obscure_an_approval_prompt(self):
        for character in ("\n", "\r", "\t", "\x00", "\x1b", "\x7f",
                          "\u2028", "\u202e", "\ud800"):
            with self.subTest(character=repr(character)):
                with self.assertRaises(ValueError):
                    build_search_payload("before" + character + "after")

    def test_request_uses_fixed_basic_search_settings(self):
        # Keep this contract explicit: no key, history, or optional content.
        payload = build_search_payload("Python unittest documentation")
        self.assertEqual(payload, {
            "query": "Python unittest documentation",
            "topic": "general",
            "search_depth": "basic",
            "max_results": 5,
            "auto_parameters": False,
            "include_answer": False,
            "include_raw_content": False,
            "include_images": False,
        })
        self.assertEqual(json.loads(json.dumps(payload)), payload)

    def test_changing_one_request_does_not_change_later_requests(self):
        first = build_search_payload("First query")
        first["search_depth"] = "advanced"
        first["max_results"] = 100
        second = build_search_payload("Second query")
        self.assertIsNot(first, second)
        self.assertEqual(second["search_depth"], "basic")
        self.assertEqual(second["max_results"], 5)


if __name__ == "__main__":
    unittest.main()
