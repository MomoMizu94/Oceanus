import json
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_core.fetch_worker import _run_fetch_job
from agent_core.tools.fetch import fetch_page


class FeedHistoryTests(unittest.TestCase):
    url = "https://example.org/feed"

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.enterContext(patch("pathlib.Path.home", return_value=self.home))
        self.channel()
        self.collect = self.enterContext(patch("agent_core.fetch_runtime._collect_fetch_reply",
                                               side_effect=self.worker))

    def channel(self, *pairs):
        items = [f"<item><guid>{key}</guid><title>{title}</title></item>" for key, title in pairs]
        self.body = "<rss><channel>" + "".join(items) + "</channel></rss>"

    def worker(self, url, **options):
        page = {"url": url, "body": self.body.encode(), "charset": "utf-8", "content_type": "application/xml"}
        with patch("agent_core.fetch_worker._request_fetch_page", return_value=page):
            return json.dumps(_run_fetch_job(url)).encode()

    def read(self, only_new=False, url=None):
        return json.loads(fetch_page(url or self.url, only_new=only_new, on_fetch_approval=lambda _: True))

    def test_full_reads_and_updates_share_history_across_connections(self):
        self.channel(("a", "First"), ("b", "Second"))
        initial = self.read()
        self.assertEqual(initial["feed_history"], "first_check")
        self.assertIsNone(initial["new_entries"])
        self.assertNotIn("entry_keys", initial)
        self.channel(("b", "Edited title"), ("c", "Third"), ("c", "Repeated"))
        changed = self.read(True)
        self.assertEqual(changed["new_entries"], 1)
        self.assertEqual(changed["content"], "Third")
        self.channel(("a", "First"))
        self.assertEqual(self.read(True)["content"], "")
        self.assertEqual(self.read()["content"], "First")
        self.assertEqual(self.read(True, self.url + "?other")["feed_history"], "first_check")

    def test_empty_feed_establishes_a_baseline_and_checks_are_atomic(self):
        self.assertEqual(self.read(True)["feed_history"], "first_check")
        self.channel(("a", "First"))
        raw = self.worker(self.url)
        self.collect.side_effect = None
        self.collect.return_value = raw
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(self.read, [True, True]))
        self.assertEqual(sorted(r["new_entries"] for r in results), [0, 1])

    def test_atom_id_link_and_fallback_text_survive_reordering(self):
        entries = ['<entry><id>item</id><title>A</title></entry>',
                   '<entry><link href="post"/><title>B</title></entry>',
                   '<entry><title>C</title><updated>today</updated></entry>']
        def atom(items):
            return '<feed xmlns="http://www.w3.org/2005/Atom">' + "".join(items) + "</feed>"
        self.body = atom(entries)
        self.read()
        self.body = atom([entries[2], entries[1].replace(">B<", ">Changed<"), entries[0].replace(">A<", ">Changed<")])
        self.assertEqual(self.read(True)["new_entries"], 0)

    def test_only_returned_entries_are_remembered(self):
        self.channel(*[(str(i), str(i)) for i in range(31)])
        self.assertTrue(self.read(True)["truncated"])
        self.channel(("30", "Last"))
        self.assertEqual(self.read(True)["content"], "Last")

    def test_description_only_entries_use_full_text_before_display_clipping(self):
        def channel(*descriptions):
            items = [f"<item><description>{text}</description></item>" for text in descriptions]
            return "<rss><channel>" + "".join(items) + "</channel></rss>"

        prefix = "x" * 500
        self.body = channel("First   item", prefix + "A")
        self.assertEqual(self.read()["content"].splitlines()[0], "First item")
        self.body = channel("First item", prefix + "A", prefix + "B")
        result = self.read(True)
        self.assertEqual(result["new_entries"], 1)
        self.assertEqual(result["content"], prefix[:499] + "…")
        self.assertEqual(self.read(True)["new_entries"], 0)

    def test_denial_invalid_xml_and_cancelled_commit_do_not_record_entries(self):
        with self.assertRaises(PermissionError):
            fetch_page(self.url, only_new=True, on_fetch_approval=lambda _: False)
        self.collect.assert_not_called()
        self.body = "<broken>"
        with self.assertRaises(ValueError):
            self.read(True)
        self.channel(("a", "First"))
        def cancel_during_transaction():
            return bool(list(self.home.rglob("seen.sqlite3")))
        with self.assertRaises(InterruptedError):
            fetch_page(self.url, on_fetch_approval=lambda _: True, should_cancel=cancel_during_transaction)
        self.assertEqual(self.read(True)["feed_history"], "first_check")

    def test_unavailable_storage_preserves_full_view_and_fails_updates(self):
        self.channel(("a", "First"))
        with patch("agent_core.memory.feeds.sqlite3.connect", side_effect=sqlite3.OperationalError()):
            full = self.read()
            self.assertEqual(full["feed_history"], "unavailable")
            self.assertEqual(full["content"], "First")
            with self.assertRaisesRegex(OSError, "history unavailable"):
                self.read(True)
        self.assertEqual(self.read(True)["feed_history"], "first_check")

    def test_bad_keys_and_nonfeed_pages_cannot_update_history(self):
        self.channel(("a", "First"))
        reply = json.loads(self.worker(self.url))
        self.collect.side_effect = None
        for keys in [[], ["bogus"], ["0" * 64] * 2]:
            reply["result"]["entry_keys"] = keys
            self.collect.return_value = json.dumps(reply).encode()
            with self.assertRaises(ValueError):
                self.read(True)
        reply["result"].pop("entry_keys")
        reply["result"]["content_type"] = "text/html"
        self.collect.return_value = json.dumps(reply).encode()
        with self.assertRaisesRegex(ValueError, "requires an RSS or Atom feed"):
            self.read(True)
        self.assertNotIn("feed_history", self.read())
        self.assertFalse(list(self.home.rglob("*.sqlite3")))


if __name__ == "__main__":
    unittest.main()
