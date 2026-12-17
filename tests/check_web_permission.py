"""Check per-query approval without contacting Tavily or using real keys."""
import json
import unittest
from unittest.mock import MagicMock, Mock, patch

from agent_core.tools import web


class WebPermissionTests(unittest.TestCase):
    def setUp(self):
        # The wrapper should not need credentials until permission is granted.
        environment = patch.dict(web.os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        transport = patch.object(web, "_request_tavily_search")
        self.transport = transport.start()
        self.addCleanup(transport.stop)
        self.transport.return_value = {"results": [], "truncated": False}

    def test_missing_handler_denies_before_transport(self):
        with self.assertRaises(PermissionError):
            web.web_search("Python docs")
        self.transport.assert_not_called()

    def test_only_boolean_true_grants_permission(self):
        for decision in (False, None, 0, 1, "yes", "True", [], [True], {}):
            with self.subTest(decision=decision):
                approval = Mock(return_value=decision)
                with self.assertRaises(PermissionError):
                    web.web_search("Python docs", on_web_approval=approval)
                approval.assert_called_once_with("Python docs")
        self.transport.assert_not_called()

    def test_invalid_query_fails_before_approval_or_transport(self):
        for query in (None, "", "  ", "a\nb", "x" * 1001):
            with self.subTest(query=query):
                approval = Mock(return_value=True)
                with self.assertRaises(ValueError):
                    web.web_search(query, on_web_approval=approval)
                approval.assert_not_called()
        self.transport.assert_not_called()

    def test_approval_precedes_transport_and_exact_query_is_preserved(self):
        query = '  Python "käyttö" documentation  '
        events = []

        def approve(text):
            events.append(("approve", text))
            return True

        def request(text):
            events.append(("request", text))
            return {"results": [], "truncated": False}

        self.transport.side_effect = request
        output = json.loads(web.web_search(query, on_web_approval=approve))
        self.assertEqual(events, [("approve", query), ("request", query)])
        self.assertEqual(output, {
            "provider": "tavily", "query": query,
            "results": [], "truncated": False,
        })

    def test_keeps_result_text_and_truncation_metadata(self):
        result = {
            "title": "Example", "url": "https://example.org/",
            "snippet": "PermissionError: access denied.",
            "title_truncated": False, "snippet_truncated": True,
        }
        self.transport.return_value = {"results": [result], "truncated": True}
        output = json.loads(web.web_search("example", on_web_approval=Mock(return_value=True)))
        self.assertEqual(output["results"], [result])
        self.assertTrue(output["truncated"])

    def test_each_call_gets_a_new_decision_after_approval_or_denial(self):
        approval = Mock(side_effect=[True, False, True])
        web.web_search("Python docs", on_web_approval=approval)
        with self.assertRaises(PermissionError):
            web.web_search("Python docs", on_web_approval=approval)
        web.web_search("Python docs", on_web_approval=approval)
        self.assertEqual(approval.call_count, 3)
        self.assertEqual(self.transport.call_count, 2)

    def test_failed_approval_callback_prevents_transport(self):
        for error in (EOFError(), RuntimeError("dialog failed")):
            with self.subTest(error=type(error).__name__):
                approval = Mock(side_effect=error)
                with self.assertRaises(type(error)):
                    web.web_search("Python docs", on_web_approval=approval)
        self.transport.assert_not_called()

    def test_transport_failure_propagates_without_retry(self):
        self.transport.side_effect = TimeoutError("request timed out")
        approval = Mock(return_value=True)
        with self.assertRaises(TimeoutError):
            web.web_search("Python docs", on_web_approval=approval)
        self.transport.assert_called_once_with("Python docs")
        approval.assert_called_once_with("Python docs")


class WebPermissionTransportTests(unittest.TestCase):
    def test_approved_wrapper_uses_real_helpers_with_a_fake_http_response(self):
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.getheader.return_value = "identity"
        response.read.return_value = b'{"results": []}'
        approval = Mock(return_value=True)
        with patch.dict(web.os.environ, {"TAVILY_API_KEY": "fake-key"}, clear=True):
            with patch.object(web.http.client, "HTTPSConnection") as factory:
                connection = factory.return_value
                connection.getresponse.return_value = response

                def check_approval(*args, **kwargs):
                    approval.assert_called_once_with("Python docs")

                connection.request.side_effect = check_approval
                output = json.loads(web.web_search("Python docs", on_web_approval=approval))
                self.assertEqual(output["provider"], "tavily")
                self.assertEqual(output["results"], [])
                connection.request.assert_called_once()
                connection.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
