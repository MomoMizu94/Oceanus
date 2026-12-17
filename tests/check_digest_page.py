""" Checks for the watchlist prices and the report's web page """

from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import httpx

from agent_core.digest.page import build_page, chart_points, format_number, series_changes, split_title
from agent_core.digest.settings import load_digest_settings
from agent_core.digest.snapshot import RATE_LIMIT_PAUSE_SECONDS, collect_snapshot, count_problems
from agent_core.digest.sources import download, parse_time_series
from agent_core.digest.writer import number_links, render_snapshot, report_footer
from tests.check_digest_write import SNAPSHOT


NOW = datetime(2026, 12, 8, 17, 30, tzinfo=timezone(timedelta(hours=2)))


def series_answer(symbol: str, closes: list[float]) -> bytes:
    """ Return a Twelve Data answer with one close per day, newest first like the real one """
    values = []
    for index, close in enumerate(closes):
        values.append({"datetime": f"2026-12-{index + 1:02d}", "close": f"{close:.5f}"})
    values.reverse()
    return json.dumps({
        "meta": {"symbol": symbol, "currency": "USD", "exchange": "NYSE", "type": "ETF"},
        "values": values, "status": "ok",
    }).encode()


REFUSAL = json.dumps({"code": 404, "message": "**symbol** not found: NOPE", "status": "error"}).encode()

WATCHLIST_SNAPSHOT = dict(SNAPSHOT, watchlist={"source": "Twelve Data", "status": "ok", "series": [
    {"symbol": "SPY", "label": "S&P 500 (via SPY)", "status": "ok", "currency": "USD",
     "points": [["2026-12-04", 600.0], ["2026-12-07", 594.0], ["2026-12-08", 597.0]]},
    {"symbol": "NOPE", "label": "Nothing", "status": "failed", "error": "Twelve Data refused: not found"},
]})


def watchlist_settings(folder: Path, count: int) -> str:
    """ Return settings text with a watchlist of count symbols """
    text = f'title = "Test digest"\noutput_folder = "{folder}"\nchart_days = 5\n'
    for index in range(count):
        text += f'\n[[watchlist]]\nsymbol = "S{index}"\nlabel = "Symbol {index}"\n'
    return text


class LinkCollector(HTMLParser):
    """ Collect each tag's addresses and each link's attributes from a page """

    def __init__(self):
        super().__init__()
        self.addresses = []
        self.links = []
        self.scripts_with_source = 0

    def handle_starttag(self, tag, attributes):
        values = dict(attributes)
        for name in ("src", "href"):
            if name in values:
                self.addresses.append(values[name])
        if tag == "a":
            self.links.append(values)
        if tag == "script" and "src" in values:
            self.scripts_with_source += 1


class TimeSeriesTests(unittest.TestCase):
    def test_prices_are_read_oldest_first_as_numbers(self):
        series = parse_time_series(series_answer("SPY", [600, 594, 597.5]))
        self.assertEqual(series["points"], [["2026-12-01", 600.0], ["2026-12-02", 594.0], ["2026-12-03", 597.5]])
        self.assertEqual(series["currency"], "USD")

    def test_a_pairs_currency_is_its_quote_currency(self):
        answer = json.loads(series_answer("BTC/USD", [1, 2]))
        del answer["meta"]["currency"]
        answer["meta"]["currency_quote"] = "US Dollar"
        self.assertEqual(parse_time_series(json.dumps(answer).encode())["currency"], "USD")

    def test_a_refusal_keeps_twelve_datas_reason(self):
        with self.assertRaisesRegex(ValueError, "Twelve Data refused: .*not found: NOPE"):
            parse_time_series(REFUSAL)

    def test_an_answer_that_isnt_json_or_has_no_prices_is_refused(self):
        with self.assertRaisesRegex(ValueError, "isn't JSON"):
            parse_time_series(b"<html>busy</html>")
        with self.assertRaisesRegex(ValueError, "no prices"):
            parse_time_series(json.dumps({"status": "ok", "values": []}).encode())

    def test_an_error_answer_can_be_kept_for_its_reason(self):
        client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(401, content=REFUSAL)))
        data = download("https://api.twelvedata.com/time_series", client=client, keep_error_answers=True)
        self.assertEqual(data, REFUSAL)


class WatchlistCollectTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.requests = []
        self.pauses = []

    def settings(self, count: int):
        path = self.folder / "market.toml"
        path.write_text(watchlist_settings(self.folder / "out", count))
        return load_digest_settings("market", path)

    def fetch(self, url: str, **options) -> bytes:
        """ Stand in for Twelve Data. Symbol S1 is unknown. """
        self.requests.append((url, options))
        if "symbol=S1&" in url:
            return REFUSAL
        return series_answer("S", [10, 11, 12])

    def collect(self, count: int, key: str = "secret-key") -> dict:
        return collect_snapshot(
            "market", self.settings(count), now=NOW, fetch=self.fetch,
            environment={"TWELVE_DATA_API_KEY": key}, sleep=self.pauses.append,
        )

    def test_the_key_goes_in_a_header_and_never_in_the_address(self):
        self.collect(1)
        url, options = self.requests[0]
        self.assertNotIn("secret-key", url)
        self.assertEqual(options["headers"], {"Authorization": "apikey secret-key"})
        self.assertIn("outputsize=5", url)

    def test_one_unknown_symbol_doesnt_stop_the_others(self):
        watchlist = self.collect(3)["watchlist"]
        self.assertEqual(watchlist["status"], "ok")
        statuses = [entry["status"] for entry in watchlist["series"]]
        self.assertEqual(statuses, ["ok", "failed", "ok"])
        self.assertIn("not found", watchlist["series"][1]["error"])

    def test_every_ninth_request_waits_for_the_next_minute(self):
        self.collect(17)
        self.assertEqual(len(self.requests), 17)
        self.assertEqual(self.pauses, [RATE_LIMIT_PAUSE_SECONDS, RATE_LIMIT_PAUSE_SECONDS])

    def test_without_a_key_the_watchlist_is_skipped_and_not_a_failure(self):
        snapshot = self.collect(2, key="")
        self.assertEqual(snapshot["watchlist"]["status"], "skipped")
        self.assertIn("TWELVE_DATA_API_KEY", snapshot["watchlist"]["error"])
        self.assertEqual(self.requests, [])
        self.assertEqual(count_problems(snapshot), (0, 0))


class ChartTests(unittest.TestCase):
    def test_changes_compare_with_the_day_before_and_the_first_day(self):
        changes = series_changes([["a", 100.0], ["b", 200.0], ["c", 150.0]])
        self.assertEqual(changes["newest"], 150.0)
        self.assertEqual(changes["day"], -25.0)
        self.assertEqual(changes["period"], 50.0)

    def test_the_highest_price_is_drawn_at_the_top(self):
        placed = chart_points([["a", 1.0], ["b", 3.0], ["c", 2.0]])
        heights = [y for _, _, _, y in placed]
        self.assertEqual(min(heights), placed[1][3])
        # Left to right in time
        self.assertLess(placed[0][2], placed[2][2])

    def test_a_flat_line_or_a_single_day_can_be_drawn(self):
        self.assertEqual(len(chart_points([["a", 5.0], ["b", 5.0]])), 2)
        self.assertEqual(len(chart_points([["a", 5.0]])), 1)
        self.assertIsNone(series_changes([["a", 5.0]])["day"])


class PageTests(unittest.TestCase):
    def setUp(self):
        report = (
            "# Evening digest, Tuesday December 08 2026\n\n## News\n"
            "The Fed hiked [rates](https://example.com/fed?id=1).\n\n"
            "<script>alert(1)</script> <img src=https://tracker.example/x.png>\n\n"
            "See <https://made-up.example/x> and [the source][a].\n\n"
            "[a]: https://evil.example\n"
        )
        self.page = build_page(report, WATCHLIST_SNAPSHOT)
        self.parsed = LinkCollector()
        self.parsed.feed(self.page)

    def test_html_from_the_report_is_shown_as_text(self):
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", self.page)
        self.assertEqual(self.parsed.scripts_with_source, 0)
        # The only address on the page is the report's checked link.
        # A bare address, one in angle brackets, or a link defined on its own line stays plain text.
        self.assertEqual(self.parsed.addresses, ["https://example.com/fed?id=1"])
        self.assertIn("https://evil.example", self.page)
        self.assertIn("https://tracker.example/x.png", self.page)

    def test_the_browser_may_load_nothing_from_other_sites(self):
        self.assertIn("default-src 'none'", self.page)
        self.assertIn('name="referrer" content="no-referrer"', self.page)

    def test_links_open_in_a_new_tab(self):
        link = self.parsed.links[0]
        self.assertEqual(link["target"], "_blank")
        self.assertEqual(link["rel"], "noopener noreferrer")

    def test_the_title_is_split_into_the_name_and_the_date(self):
        self.assertIn("<h1>Evening digest</h1>", self.page)
        self.assertIn("<p>Tuesday December 08 2026. Data collected at 17:30.</p>", self.page)
        # The browser tab keeps the whole title, and the report doesn't repeat it
        self.assertIn("<title>Evening digest, Tuesday December 08 2026</title>", self.page)
        self.assertEqual(self.page.count("Evening digest, Tuesday"), 1)

    def test_a_title_with_commas_keeps_them_in_the_name(self):
        self.assertEqual(split_title("Markets, crypto and FX, Tuesday December 08 2026"),
                         ("Markets, crypto and FX", "Tuesday December 08 2026"))
        self.assertEqual(split_title("No date"), ("No date", ""))

    def test_tiny_prices_keep_their_digits(self):
        self.assertEqual(format_number(0.0000123), "0.00001230")
        self.assertEqual(format_number(0.8571), "0.8571")
        self.assertEqual(format_number(0), "0.0000")
        self.assertEqual(format_number(1234.5), "1,234")

    def test_watchlist_and_pairs_open_to_a_chart_and_coins_get_a_row(self):
        # SPY, EUR/USD and USD/JPY have a history. The failed symbol gets a note instead.
        self.assertEqual(self.page.count('<details class="quote">'), 3)
        self.assertEqual(self.page.count('class="quote quote-row"'), 1)
        self.assertIn("S&amp;P 500 (via SPY)", self.page)
        self.assertIn("Nothing: no prices today (Twelve Data refused: not found).", self.page)
        self.assertIn('<span class="change up">+0.51%</span>', self.page)

    def test_a_label_that_names_its_symbol_doesnt_repeat_it(self):
        self.assertNotIn('<span class="symbol">SPY</span>', self.page)
        self.assertIn('<span class="symbol">ECB reference rate</span>', self.page)

    def test_the_moves_chart_runs_from_the_biggest_gain_to_the_biggest_loss(self):
        mentions = {"source": "Twelve Data", "notes": [], "series": [
            {"symbol": "TSLA", "label": "Tesla", "status": "ok", "points": [["2026-12-07", 100.0], ["2026-12-08", 90.0]]},
        ]}
        page = build_page("## News\nQuiet.", WATCHLIST_SNAPSHOT, mentions)
        moves = page[page.index('<ul class="bars">'):page.index("</ul></section>")]
        self.assertLess(moves.index("S&amp;P 500"), moves.index("Tesla"))
        # The largest move fills its half of the track. Losses use a real minus sign.
        self.assertIn('<li class="down" style="--size: 1.000">', moves)
        self.assertIn("\u221210.00%", moves)
        # Currencies stay out of the moves chart
        self.assertNotIn("EUR/USD", moves)

    def test_a_skipped_watchlist_says_why(self):
        snapshot = dict(SNAPSHOT, watchlist={"source": "Twelve Data", "status": "skipped",
                                             "error": "TWELVE_DATA_API_KEY isn't set"})
        page = build_page("## News\nQuiet day.", snapshot)
        self.assertIn("Watchlist charts skipped: TWELVE_DATA_API_KEY isn&#x27;t set.", page)


class WriterWatchlistTests(unittest.TestCase):
    def test_the_model_gets_the_watchlist_numbers_in_a_table(self):
        text = render_snapshot(WATCHLIST_SNAPSHOT, number_links(WATCHLIST_SNAPSHOT))
        self.assertIn("| S&P 500 (via SPY) | SPY | 597.00 USD | 2026-12-08 | +0.51% | -0.50% since 2026-12-04 |", text)
        self.assertNotIn("| Nothing |", text)

    def test_the_footer_names_the_price_source(self):
        footer = report_footer(WATCHLIST_SNAPSHOT, "ollama_chat/test", 0)
        self.assertIn("Stock and fund prices: Twelve Data.", footer)


if __name__ == "__main__":
    unittest.main()
