import json
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

from agent_core.fetch_runtime import _parse_fetch_reply
from agent_core.fetch_worker import _run_fetch_job
from agent_core.loop import run_agent
from agent_core.tools.reddit import RedditLookupScope, search_reddit
from tests.check_tool_allowlist import final_reply, request
from tests.check_model_truncation import response, tool


class RedditDiscoveryTests(unittest.TestCase):
    def test_mixed_board_names_and_successful_lookup_scope(self):
        scope = RedditLookupScope(["Compare the subreddits r/rust and Python"])
        link = "https://www.reddit.com/r/Python/comments/abc/thread"
        hit = {"title": "Undated thread", "url": link}
        approval = Mock(return_value=True)
        with patch("agent_core.tools.reddit._send_search_payload", return_value={"results": [hit]}) as send:
            result = search_reddit("Python", "", "week", on_web_approval=approval, lookup_scope=scope)
            self.assertEqual(json.loads(result)["unverified_date"][0]["url"], link)
            with self.assertRaisesRegex(ValueError, "already been searched"):
                search_reddit("PYTHON", "", "week", on_web_approval=approval, lookup_scope=scope)
            approval.assert_called_once()
            send.assert_called_once()
        scope.check_board("rust")
        with self.assertRaisesRegex(ValueError, "spelling"):
            scope.check_board("Pyth")
        scope.closed["rust"] = "Declined"
        scope.check_web_request(link)
        with self.assertRaisesRegex(ValueError, "Declined"):
            scope.check_web_request("https://www.reddit.com/r/rust/new/")

    def test_undated_thread_with_clipped_snippet_and_indexed_challenge(self):
        items = [
            {"url": "https://www.reddit.com/r/LocalLLaMA/comments/abc/benchmarks",
             "title": "Benchmark results", "snippet": "Timing results", "snippet_truncated": True},
            {"url": "https://www.reddit.com/r/LocalLLaMA/comments/xyz/another_thread",
             "title": "Reddit - Prove your humanity", "snippet": "Complete the challenge"},
        ]
        with patch("agent_core.tools.reddit._send_search_payload", return_value={"results": items, "truncated": True}):
            result = json.loads(search_reddit("LocalLLaMA", "benchmarks", "week", on_web_approval=Mock(return_value=True)))
        self.assertEqual(result["candidates_checked"], 2)
        self.assertEqual(result["matching_threads"], 1)
        self.assertEqual(result["excluded_candidates"], {"access_challenge": 1})
        self.assertNotIn("coverage_note", result)
        self.assertEqual(result["results"], [])
        self.assertEqual(result["unverified_date"], items[:1])
        self.assertFalse(result["truncated"])

    def test_more_than_five_matching_threads_marks_the_list_truncated(self):
        items = [{"url": f"https://reddit.com/r/Board/comments/{i}/thread", "title": "Example"} for i in range(6)]
        with patch("agent_core.tools.reddit._send_search_payload", return_value={"results": items, "truncated": False}):
            result = json.loads(search_reddit("Board", "", "week", on_web_approval=Mock(return_value=True)))
        self.assertEqual(result["matching_threads"], 6)
        self.assertEqual(len(result["unverified_date"]), 5)
        self.assertTrue(result["truncated"])

    def test_filters_threads_and_separates_missing_dates_in_live_dispatch(self):
        now = datetime.now(timezone.utc)
        yesterday = (now - timedelta(days=1)).isoformat()
        old = (now - timedelta(days=10)).isoformat()
        samples = [
            ("www.reddit.com/r/Board/comments/abc/test", yesterday),
            ("old.reddit.com/r/board/comments/abc/", yesterday),
            ("www.reddit.com/r/board/comments/xyz/test", None),
            ("reddit.com/r/other/comments/bcd/title", yesterday),
            ("reddit.com/r/board/comments/abc/title/comment", yesterday),
            ("reddit.com.example/r/board/comments/qrs/title", yesterday),
            ("reddit.com/r/board/comments/old/title", None),
            ("reddit.com/r/board/comments/old/title", old),
        ]
        items = [{"url": "https://" + path, "published_date": date, "title": "Thread", "snippet": "Text"}
                 for path, date in samples]
        args = {"query": "topic", "subreddit": "Board", "window": "week"}
        call = request("search_reddit", arguments=json.dumps(args))
        approval = Mock(return_value=True)
        history = []
        with patch("agent_core.tools.reddit._send_search_payload", return_value={"results": items, "truncated": False}) as send:
            with patch("agent_core.loop.call_model", side_effect=[call, final_reply()]):
                run_agent("Find threads", conversation_history=history,
                          allowed_tools={"search_reddit"}, on_web_approval=approval)
        payload = send.call_args.args[0]
        approval.assert_called_once_with(payload["query"])
        self.assertEqual(payload["time_range"], "week")
        message = next(m for m in history if m["role"] == "tool")
        result = json.loads(json.loads(message["content"])["content"])
        self.assertEqual(result["excluded_candidates"], {
            "duplicate": 2, "other_subreddit": 1, "not_thread_link": 2, "outside_window": 1,
        })
        self.assertEqual([i["url"] for i in result["results"]], ["https://www.reddit.com/r/Board/comments/abc/test"])
        self.assertEqual([i["url"] for i in result["unverified_date"]], ["https://www.reddit.com/r/board/comments/xyz/test"])

    def test_empty_or_denied_lookup_stops_board_fallbacks_until_next_request(self):
        def board(name):
            return {"subreddit": name, "query": "purchase", "window": "month"}

        def batch(*calls):
            tools = [tool(name, json.dumps(args), f"call_{i}") for i, (name, args) in enumerate(calls)]
            return response(content=None, calls=tools).choices[0].message

        for approved in (False, True):
            with self.subTest(approved=approved):
                history = []
                transport = Mock(return_value={"results": [], "truncated": False})
                initial_decision = Mock(return_value=approved)
                fallback_approval = Mock(return_value=True)
                replies = [
                    batch(("search_reddit", board("Dakimakuras")), ("search_reddit", board("Dakimakuras"))),
                    batch(("search_reddit", board("Dakimakura")),
                          ("web_search", {"query": "reddit Dakimakuras purchase"}),
                          ("fetch_page", {"url": "https://old.reddit.com/r/Dakimakuras/new/"}),
                          ("render_page", {"url": "https://www.reddit.com/r/Dakimakuras/new/"}),
                          ("search_reddit", board("OtherBoard"))),
                    final_reply(),
                ]
                with patch("agent_core.tools.reddit._send_search_payload", transport), patch(
                    "agent_core.tools.web._request_tavily_search"
                ) as general_search, patch("agent_core.fetch_runtime._collect_fetch_reply") as fetch:
                    with patch("agent_core.loop.call_model", side_effect=replies):
                        run_agent("Check r/Dakimakuras and r/OtherBoard", conversation_history=history,
                                  on_web_approval=initial_decision, on_fetch_approval=fallback_approval,
                                  on_render_approval=fallback_approval)
                    outcomes = [json.loads(m["content"]) for m in history if m["role"] == "tool"]
                    first_status = "success" if approved else "error"
                    self.assertEqual([r["status"] for r in outcomes],
                                     [first_status, "error", "error", "error", "error", "error", first_status])
                    if approved:
                        first_result = json.loads(outcomes[0]["content"])
                        self.assertEqual(first_result["matching_threads"], 0)
                        self.assertIn("activity is unknown", first_result["coverage_note"])
                    self.assertEqual(initial_decision.call_count, 2)
                    self.assertEqual(transport.call_count, 2 if approved else 0)
                    general_search.assert_not_called()
                    fetch.assert_not_called()
                    fallback_approval.assert_not_called()
                    with patch("agent_core.loop.call_model", side_effect=[
                        batch(("search_reddit", board("Dakimakuras"))), final_reply(),
                    ]):
                        run_agent("Try r/Dakimakuras again", conversation_history=history,
                                  on_web_approval=fallback_approval)
                    fallback_approval.assert_called_once()

    def test_validation_and_denial(self):
        with patch("agent_core.tools.reddit._send_search_payload") as send:
            for board, window in [("test/other", "week"), ("Test", "soon")]:
                with self.assertRaises(ValueError):
                    search_reddit(board, "", window)
            with self.assertRaises(PermissionError):
                search_reddit("Test", "", "day", on_web_approval=Mock(return_value=False))
            send.assert_not_called()


class FeedTests(unittest.TestCase):
    url = "https://example.org/news/feed.xml"

    def fetch(self, body, mime):
        page = {"url": self.url, "body": body.encode(), "content_type": mime, "charset": "utf-8"}
        with patch("agent_core.fetch_worker._request_fetch_page", return_value=page):
            reply = _run_fetch_job(self.url)
        return _parse_fetch_reply(json.dumps(reply).encode(), self.url)

    def test_rss(self):
        item = "<item><title>A &amp; B</title><pubDate>Monday</pubDate><link>post</link></item>"
        result = self.fetch("<rss><channel>" + item * 31 + "</channel></rss>", "application/rss+xml")
        self.assertTrue(result["truncated"])
        self.assertEqual(result["content"].splitlines(), ["A & B | Monday | https://example.org/news/post"] * 30)

    def test_rss_one(self):
        feed = """<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns="http://purl.org/rss/1.0/"><channel/><item><title>Release</title>
        <link>https://example.org/release</link></item></rdf:RDF>"""
        self.assertEqual(self.fetch(feed, "application/xml")["content"], "Release | https://example.org/release")

    def test_atom(self):
        feed = """<feed xmlns="http://www.w3.org/2005/Atom" xml:base="/blog/"><entry>
        <title>Update</title><updated>2026-11-18</updated><link rel="self" href="meta"/>
        <link href="article"/></entry><entry><title>Undated</title>
        <link href="javascript:void(0)"/></entry></feed>"""
        self.assertEqual(self.fetch(feed, "application/atom+xml")["content"].splitlines(),
                         ["Update | 2026-11-18 | https://example.org/blog/article", "Undated"])

    def test_malformed_unrelated_and_dtd_xml_are_rejected(self):
        for text in ("<rss>", "<root/>", '<!DOCTYPE rss [<!ENTITY x "hello">]><rss><channel/></rss>'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.fetch(text, "text/xml")

    def test_empty_feed(self):
        self.assertEqual(self.fetch("<rss><channel/></rss>", "application/xml")["content"], "")


if __name__ == "__main__":
    unittest.main()
