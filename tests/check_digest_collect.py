""" Checks for collecting a digest's news and prices into a snapshot """

from datetime import datetime, timedelta, timezone
from importlib.resources import files
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

from agent_core.digest.settings import load_digest_settings
from agent_core.digest.snapshot import (
    collect_snapshot, count_problems, earlier_reports, mark_new_newsletters, news_cutoff, save_snapshot,
    snapshot_path,
)
from agent_core.digest.sources import (
    ECB_RATES_URL, MAX_DOWNLOAD_BYTES, MAX_SUMMARY_CHARS, download, parse_crypto_prices,
    parse_exchange_rates, parse_feed, parse_newest_newsletter, wordpress_pages_url,
)


HELSINKI = timezone(timedelta(hours=2))
# A Tuesday evening
NOW = datetime(2026, 12, 8, 17, 30, tzinfo=HELSINKI)

RSS = b"""<?xml version="1.0"?>
<rss version="2.0"><channel><title>News</title>
<item><title>Older story</title><link>https://example.com/old</link>
  <pubDate>Mon, 07 Dec 2026 09:00:00 GMT</pubDate><description>Old</description></item>
<item><title>Fed &amp; markets</title><link>https://example.com/fed</link>
  <pubDate>Tue, 08 Dec 2026 12:00:00 GMT</pubDate>
  <description><![CDATA[<p>Stocks <b>rose</b>.</p><script>bad()</script>]]></description></item>
<item><title>Newest story</title><link>javascript:alert(1)</link>
  <pubDate>Tue, 08 Dec 2026 14:00:00 GMT</pubDate><description>Plain</description></item>
<item><title>Story without a date</title><link>https://example.com/undated</link></item>
</channel></rss>"""

ATOM = b"""<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>Blog</title>
<entry><title>An essay</title>
  <link rel="enclosure" href="https://example.com/audio.mp3"/>
  <link rel="alternate" href="https://example.com/essay"/>
  <updated>2026-12-08T08:00:00Z</updated><summary>About money</summary></entry>
</feed>"""

ECB = b"""<?xml version="1.0" encoding="UTF-8"?>
<gesmes:Envelope xmlns:gesmes="http://www.gesmes.org/xml/2002-08-01"
    xmlns="http://www.ecb.int/vocabulary/2002-08-01/eurofxref">
<Cube>
  <Cube time="2026-12-04"><Cube currency="USD" rate="1.0801"/><Cube currency="JPY" rate="160.1"/></Cube>
  <Cube time="2026-12-07"><Cube currency="USD" rate="1.0865"/><Cube currency="JPY" rate="161.2"/></Cube>
  <Cube time="2026-12-03"><Cube currency="USD" rate="1.0827"/></Cube>
</Cube></gesmes:Envelope>"""

# A WordPress page list, newest first, as the site sends it.
# Paywalled pages come without text, and other pages don't end in -newsletter.
PAGES = json.dumps([
    {"date_gmt": "2026-12-15T09:00:00", "slug": "members-only-newsletter", "link": "https://example.com/members/",
     "title": {"rendered": "Members newsletter"}, "content": {"rendered": "<p> </p>"}},
    {"date_gmt": "2026-12-14T09:00:00", "slug": "premium-2026-12-14", "link": "https://example.com/premium/",
     "title": {"rendered": "Premium report"}, "content": {"rendered": ""}},
    {"date_gmt": "2026-12-13T18:21:56", "slug": "december-2026-newsletter",
     "link": "https://example.com/december-2026-newsletter/?utm_source=x",
     "title": {"rendered": "December Newsletter: State &#8216;Capitalism&#8217;"},
     "content": {"rendered": "<h2>The Fiscal Situation</h2><p>Debt is <b>high</b>.</p>\n\n<p>Deficits   stay.</p>"}},
    {"date_gmt": "2026-12-01T10:00:00", "slug": "about", "link": "https://example.com/about/",
     "title": {"rendered": "About"}, "content": {"rendered": "<p>About the site.</p>"}},
    {"date_gmt": "2026-06-04T20:43:54", "slug": "june-2026-newsletter", "link": "https://example.com/june-2026-newsletter/",
     "title": {"rendered": "June Newsletter"}, "content": {"rendered": "<p>Older views.</p>"}},
]).encode()

COINGECKO = json.dumps({
    "bitcoin": {"usd": 48082, "usd_24h_change": 1.4567, "eur": 44356, "last_updated_at": 1796732400},
}).encode()

SETTINGS = """
title = "Test digest"
output_folder = "{folder}"

[[feeds]]
name = "News"
url = "https://example.com/news.xml"
group = "news"

[[feeds]]
name = "Broken"
url = "https://example.com/broken.xml"
group = "news"

[crypto]
coins = ["bitcoin", "notacoin"]
vs_currencies = ["usd", "eur"]

[exchange_rates]
pairs = ["EUR/USD", "USD/JPY", "USD/XXX"]
days = 2
"""


class SettingsTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, text: str) -> Path:
        path = self.folder / "market.toml"
        path.write_text(text)
        return path

    def test_the_bundled_example_loads(self):
        example = Path(str(files("agent_core.digest").joinpath("market.example.toml")))
        settings = load_digest_settings("market", example)
        self.assertEqual(settings.exchange_rates.pairs, ["EUR/USD"])
        # The example doesn't name any coins
        self.assertIsNone(settings.crypto)

    def test_the_settings_file_is_found_by_name_in_the_home_folder(self):
        digests = self.folder / ".oceanus" / "digests"
        digests.mkdir(parents=True)
        (digests / "market.toml").write_text(SETTINGS.format(folder="~/out"))
        with patch.dict(os.environ, {"HOME": str(self.folder)}):
            settings = load_digest_settings("market")
            self.assertEqual(settings.output_path(), self.folder / "out")

    def test_a_missing_file_names_where_it_was_looked_for(self):
        with self.assertRaisesRegex(ValueError, "No settings file for the market digest"):
            load_digest_settings("market", self.folder / "missing.toml")

    def test_unknown_keys_and_plain_http_are_refused(self):
        path = self.write('title = "T"\noutput_folder = "x"\ncolour = "blue"\n'
                          '[[feeds]]\nname = "A"\nurl = "http://example.com"\ngroup = "news"\n')
        with self.assertRaises(ValueError) as caught:
            load_digest_settings("market", path)
        self.assertIn("colour", str(caught.exception))
        self.assertIn("https://", str(caught.exception))

    def test_newsletter_sites_need_https_and_lose_a_trailing_slash(self):
        text = 'title = "T"\noutput_folder = "/tmp/x"\n[[newsletters]]\nname = "N"\nsite = "{site}"\n'
        settings = load_digest_settings("market", self.write(text.format(site="https://example.com/")))
        self.assertEqual(settings.newsletters[0].site, "https://example.com")
        self.assertEqual(settings.newsletters[0].page_ending, "-newsletter")
        with self.assertRaisesRegex(ValueError, "newsletters.0.site"):
            load_digest_settings("market", self.write(text.format(site="http://example.com")))

    def test_a_name_with_a_path_in_it_is_refused(self):
        with self.assertRaisesRegex(ValueError, "lowercase letters"):
            load_digest_settings("../secrets")


class FeedTests(unittest.TestCase):
    def test_rss_items_are_newest_first_and_old_ones_left_out(self):
        items = parse_feed(RSS, max_items=10, newer_than=news_cutoff(NOW, 24))
        titles = [item["title"] for item in items]
        self.assertEqual(titles, ["Newest story", "Fed & markets", "Story without a date"])

    def test_html_is_turned_into_plain_text_without_scripts(self):
        items = parse_feed(RSS, max_items=10, newer_than=news_cutoff(NOW, 24))
        self.assertEqual(items[1]["summary"], "Stocks rose.")
        self.assertEqual(items[1]["published"], "2026-12-08T12:00+00:00")

    def test_block_tags_keep_words_apart(self):
        feed = RSS.replace(b"<description>Plain</description>",
                           b"<description><![CDATA[<p>First</p><p>Second<br>Third</p>]]></description>")
        items = parse_feed(feed, max_items=10, newer_than=news_cutoff(NOW, 24))
        self.assertEqual(items[0]["summary"], "First Second Third")

    def test_only_web_links_are_kept(self):
        items = parse_feed(RSS, max_items=10, newer_than=news_cutoff(NOW, 24))
        self.assertIsNone(items[0]["link"])
        self.assertEqual(items[1]["link"], "https://example.com/fed")

    def test_max_items_is_respected(self):
        items = parse_feed(RSS, max_items=1, newer_than=news_cutoff(NOW, 24))
        self.assertEqual(len(items), 1)

    def test_long_summaries_are_cut(self):
        long_feed = RSS.replace(b"<description>Plain</description>",
                                b"<description>" + b"word " * 500 + b"</description>")
        items = parse_feed(long_feed, max_items=10, newer_than=news_cutoff(NOW, 24))
        self.assertLessEqual(len(items[0]["summary"]), MAX_SUMMARY_CHARS + 1)
        self.assertTrue(items[0]["summary"].endswith("…"))

    def test_atom_entries_use_the_alternate_link(self):
        items = parse_feed(ATOM, max_items=10, newer_than=news_cutoff(NOW, 24))
        self.assertEqual(items, [{
            "title": "An essay", "link": "https://example.com/essay",
            "published": "2026-12-08T08:00+00:00", "summary": "About money",
        }])

    def test_broken_xml_is_refused(self):
        with self.assertRaisesRegex(ValueError, "isn't valid XML"):
            parse_feed(b"<rss><item>", max_items=5, newer_than=NOW)

    def test_mondays_reach_back_over_the_weekend(self):
        monday = datetime(2026, 12, 7, 17, 30, tzinfo=HELSINKI)
        self.assertEqual(news_cutoff(monday, 24), monday - timedelta(hours=72))
        self.assertEqual(news_cutoff(NOW, 24), NOW - timedelta(hours=24))


class NewsletterTests(unittest.TestCase):
    def test_the_newest_newsletter_with_text_is_kept(self):
        page = parse_newest_newsletter(PAGES, "-newsletter")
        # The newer members' newsletter has no text, and the About page isn't a newsletter
        self.assertEqual(page["title"], "December Newsletter: State \u2018Capitalism\u2019")
        self.assertEqual(page["link"], "https://example.com/december-2026-newsletter/")
        self.assertEqual(page["published"], "2026-12-13T18:21+00:00")
        # Each paragraph stays on its own line
        self.assertEqual(page["text"], "The Fiscal Situation\nDebt is high.\nDeficits stay.")

    def test_a_site_without_newsletters_gives_none(self):
        self.assertIsNone(parse_newest_newsletter(PAGES, "-letter-of-the-week"))

    def test_a_page_list_that_isnt_a_json_list_is_refused(self):
        with self.assertRaisesRegex(ValueError, "isn't JSON"):
            parse_newest_newsletter(b"<html>", "-newsletter")
        with self.assertRaisesRegex(ValueError, "isn't a JSON list"):
            parse_newest_newsletter(b'{"code": "rest_no_route"}', "-newsletter")

    def test_the_page_list_asks_only_for_the_parts_it_uses(self):
        url = wordpress_pages_url("https://example.com")
        self.assertTrue(url.startswith("https://example.com/wp-json/wp/v2/pages?orderby=date&order=desc"))
        self.assertIn("_fields=date_gmt%2Cslug%2Clink%2Ctitle%2Ccontent", url)


class PriceTests(unittest.TestCase):
    def test_exchange_rates_are_newest_first_and_only_the_chosen_pairs(self):
        days = parse_exchange_rates(ECB, pairs=["EUR/USD"], days=2)
        self.assertEqual(days, [
            {"date": "2026-12-07", "rates": {"EUR/USD": 1.0865}},
            {"date": "2026-12-04", "rates": {"EUR/USD": 1.0801}},
        ])

    def test_pairs_without_the_euro_are_worked_out_from_two_euro_rates(self):
        days = parse_exchange_rates(ECB, pairs=["USD/JPY", "JPY/EUR"], days=1)
        # 161.2 yen per euro divided by 1.0865 dollars per euro
        self.assertEqual(days[0]["rates"]["USD/JPY"], 148.366)
        self.assertEqual(days[0]["rates"]["JPY/EUR"], 0.00620347)

    def test_a_day_without_one_currency_leaves_only_that_pair_out(self):
        days = parse_exchange_rates(ECB, pairs=["EUR/USD", "USD/JPY"], days=3)
        self.assertEqual(days[2], {"date": "2026-12-03", "rates": {"EUR/USD": 1.0827}})

    def test_badly_written_pairs_are_refused(self):
        for pairs in ('["usd/jpy"]', '["EURUSD"]', '["USD/USD"]'):
            with self.subTest(pairs=pairs), TemporaryDirectory() as folder:
                path = Path(folder) / "market.toml"
                path.write_text(f'title = "T"\noutput_folder = "x"\n[exchange_rates]\npairs = {pairs}\n')
                with self.assertRaisesRegex(ValueError, "exchange_rates.pairs"):
                    load_digest_settings("market", path)

    def test_crypto_prices_and_changes_are_read(self):
        prices = parse_crypto_prices(COINGECKO, coins=["bitcoin", "notacoin"], vs_currencies=["usd", "eur"])
        self.assertEqual(prices[0]["price"], {"usd": 48082, "eur": 44356})
        self.assertEqual(prices[0]["change_24h_percent"], {"usd": 1.46})
        self.assertEqual(prices[1], {"coin": "notacoin", "missing": True})

    def test_a_crypto_answer_that_isnt_json_is_refused(self):
        with self.assertRaisesRegex(ValueError, "isn't JSON"):
            parse_crypto_prices(b"<html>", coins=["bitcoin"], vs_currencies=["usd"])


class DownloadTests(unittest.TestCase):
    def client(self, handler) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)

    def test_a_large_answer_is_refused(self):
        def handler(request):
            return httpx.Response(200, content=b"x" * (MAX_DOWNLOAD_BYTES + 1))
        with self.assertRaisesRegex(ValueError, "more than"):
            download("https://example.com/feed", client=self.client(handler))

    def test_a_redirect_to_plain_http_is_refused(self):
        def handler(request):
            if request.url.scheme == "https":
                return httpx.Response(302, headers={"Location": "http://example.com/feed"})
            return httpx.Response(200, content=b"<rss/>")
        with self.assertRaisesRegex(ValueError, "non-HTTPS"):
            download("https://example.com/feed", client=self.client(handler))

    def test_an_error_status_is_refused(self):
        with self.assertRaisesRegex(ValueError, "HTTP 503"):
            download("https://example.com/feed", client=self.client(lambda request: httpx.Response(503)))


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        path = self.folder / "market.toml"
        path.write_text(SETTINGS.format(folder=self.folder / "out"))
        self.settings = load_digest_settings("market", path)

    def fetch(self, url: str) -> bytes:
        """ Stand in for the network """
        if url == "https://example.com/news.xml":
            return RSS
        if url == ECB_RATES_URL:
            return ECB
        if url.startswith("https://api.coingecko.com/"):
            return COINGECKO
        raise ValueError(f"{url} answered with HTTP 404")

    def test_one_failed_feed_doesnt_stop_the_others(self):
        snapshot = collect_snapshot("market", self.settings, now=NOW, fetch=self.fetch)
        news, broken = snapshot["feeds"]
        self.assertEqual(news["status"], "ok")
        self.assertEqual(len(news["items"]), 3)
        self.assertEqual(broken["status"], "failed")
        self.assertIn("HTTP 404", broken["error"])
        self.assertEqual(snapshot["crypto"]["status"], "ok")
        self.assertEqual(len(snapshot["exchange_rates"]["days"]), 2)
        # The ECB has no XXX, so that pair is reported as missing
        self.assertEqual(snapshot["exchange_rates"]["missing_pairs"], ["USD/XXX"])
        self.assertEqual(snapshot["collected_at"], "2026-12-08T17:30:00+02:00")
        self.assertEqual(count_problems(snapshot), (3, 1))

    def test_a_time_without_a_time_zone_is_refused(self):
        with self.assertRaisesRegex(ValueError, "time zone"):
            collect_snapshot("market", self.settings, now=NOW.replace(tzinfo=None), fetch=self.fetch)

    def test_the_snapshot_is_saved_under_todays_date(self):
        snapshot = collect_snapshot("market", self.settings, now=NOW, fetch=self.fetch)
        path = snapshot_path("market", self.settings, NOW)
        save_snapshot(snapshot, path)
        self.assertEqual(path, self.folder / "out" / "snapshots" / "market-2026-12-08.json")
        self.assertEqual(json.loads(path.read_text()), snapshot)
        # No temporary files are left behind
        self.assertEqual([p.name for p in path.parent.iterdir()], ["market-2026-12-08.json"])


class NewsletterSnapshotTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.output = self.folder / "out"
        path = self.folder / "market.toml"
        path.write_text(
            f'title = "T"\noutput_folder = "{self.output}"\n'
            '[[newsletters]]\nname = "Letters"\nsite = "https://example.com"\n'
            '[[newsletters]]\nname = "Down"\nsite = "https://down.example.com"\n'
        )
        self.settings = load_digest_settings("market", path)
        self.link = "https://example.com/december-2026-newsletter/"

    def fetch(self, url: str) -> bytes:
        if url == wordpress_pages_url("https://example.com"):
            return PAGES
        raise ValueError(f"{url} answered with HTTP 503")

    def report(self, date: str, text: str) -> None:
        self.output.mkdir(exist_ok=True)
        (self.output / f"market-{date}.md").write_text(text)

    def test_each_sites_newsletter_goes_in_and_a_failed_site_is_named(self):
        snapshot = collect_snapshot("market", self.settings, now=NOW, fetch=self.fetch)
        letters, down = snapshot["newsletters"]
        self.assertEqual(letters["status"], "ok")
        self.assertEqual(letters["page"]["link"], self.link)
        self.assertEqual(down["status"], "failed")
        self.assertIn("HTTP 503", down["error"])
        self.assertEqual(count_problems(snapshot), (1, 1))

    def test_a_newsletter_is_new_until_an_earlier_report_links_to_it(self):
        snapshot = collect_snapshot("market", self.settings, now=NOW, fetch=self.fetch)
        # Today's report doesn't count, because the same day's report may be written again
        self.report("2026-12-07", "Nothing about it.")
        self.report("2026-12-08", f"[The letter]({self.link})")
        mark_new_newsletters(snapshot, earlier_reports("market", self.settings, NOW))
        self.assertTrue(snapshot["newsletters"][0]["page"]["new"])

        self.report("2026-12-04", f"[The letter]({self.link})")
        mark_new_newsletters(snapshot, earlier_reports("market", self.settings, NOW))
        self.assertFalse(snapshot["newsletters"][0]["page"]["new"])

    def test_only_the_ten_newest_earlier_reports_are_read(self):
        self.report("2026-11-01", f"[The letter]({self.link})")
        for day in range(20, 30):
            self.report(f"2026-11-{day}", "Other news.")
        texts = earlier_reports("market", self.settings, NOW)
        self.assertEqual(len(texts), 10)
        self.assertNotIn(self.link, "".join(texts))


if __name__ == "__main__":
    unittest.main()
