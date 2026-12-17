""" Checks for charting what a finished report mentions """

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from agent_core.chat_reply import ModelConnectionError
from agent_core.digest.mentions import chart_mentions, names_match, parse_mentions, short_listing_name
from agent_core.digest.page import build_page
from agent_core.digest.settings import load_digest_settings
from agent_core.digest.snapshot import RATE_LIMIT_PAUSE_SECONDS
from agent_core.digest.sources import parse_us_listing
from tests.check_digest_page import WATCHLIST_SNAPSHOT, series_answer
from tests.check_digest_write import SNAPSHOT


# What Twelve Data lists for each symbol in these checks. "GOOG" is a guess that belongs to another company.
LISTINGS = {
    "TSLA": ("Tesla, Inc.", "United States", "Common Stock"),
    "AMD": ("Advanced Micro Devices Inc.", "United States", "Common Stock"),
    "GOOG": ("Goodness Corp", "United States", "Common Stock"),
    "SOL/USD": ("Solana US Dollar", "", "Digital Currency"),
    "SHOP": ("Shopify Inc.", "Canada", "Common Stock"),
}


def search_answer(symbol: str) -> bytes:
    """ Return a Twelve Data search answer with a loose match first, like the real one """
    listings = [{"symbol": symbol + "X", "instrument_name": "Loose match", "country": "United States",
                 "instrument_type": "Common Stock"}]
    if symbol in LISTINGS:
        name, country, kind = LISTINGS[symbol]
        listings.append({"symbol": symbol, "instrument_name": name, "country": country, "instrument_type": kind})
    return json.dumps({"data": listings, "status": "ok"}).encode()


class ParseTests(unittest.TestCase):
    def test_a_list_in_a_code_block_is_read(self):
        text = 'Here you go:\n```json\n[{"name": "Tesla", "symbol": "tsla"}]\n```'
        self.assertEqual(parse_mentions(text, limit=6, excluded=set()), [{"symbol": "TSLA", "name": "Tesla"}])

    def test_bad_charted_and_repeated_symbols_are_left_out(self):
        text = json.dumps([
            {"name": "Bad", "symbol": "NOT A SYMBOL"},
            {"name": "S&P", "symbol": "SPY"},
            {"name": "Tesla", "symbol": "TSLA"},
            {"name": "Tesla again", "symbol": "TSLA"},
            {"name": "", "symbol": "AMD"},
            "just text",
        ])
        mentions = parse_mentions(text, limit=6, excluded={"SPY"})
        self.assertEqual([mention["symbol"] for mention in mentions], ["TSLA"])

    def test_the_list_stops_at_the_limit(self):
        text = json.dumps([{"name": f"Company {index}", "symbol": f"C{index}"} for index in range(9)])
        self.assertEqual(len(parse_mentions(text, limit=4, excluded=set())), 4)

    def test_an_answer_without_a_list_gives_nothing(self):
        for text in ("", "None today.", "[not json]", '{"symbol": "TSLA"}'):
            with self.subTest(text=text):
                self.assertEqual(parse_mentions(text, limit=6, excluded=set()), [])

    def test_only_the_exact_symbols_us_listing_or_a_coin_counts(self):
        self.assertEqual(parse_us_listing(search_answer("TSLA"), "TSLA")["name"], "Tesla, Inc.")
        self.assertEqual(parse_us_listing(search_answer("SOL/USD"), "SOL/USD")["name"], "Solana US Dollar")
        for symbol in ("SHOP", "NOPE"):
            with self.subTest(symbol=symbol), self.assertRaisesRegex(ValueError, "no US listing"):
                parse_us_listing(search_answer(symbol), symbol)

    def test_share_class_endings_are_dropped_from_chart_titles(self):
        self.assertEqual(short_listing_name("Coinbase Global Inc. Class A Common Stock"), "Coinbase Global")
        self.assertEqual(short_listing_name("Tesla, Inc."), "Tesla")
        self.assertEqual(short_listing_name("Booking Holdings Inc."), "Booking")
        self.assertEqual(short_listing_name("Nokia Corporation Sponsored ADR"), "Nokia")
        self.assertEqual(short_listing_name("Solana US Dollar"), "Solana US Dollar")

    def test_names_match_on_a_word_the_ticker_or_the_initials(self):
        self.assertTrue(names_match("Tesla", "TSLA", "Tesla, Inc."))
        self.assertTrue(names_match("AMD", "AMD", "Advanced Micro Devices Inc."))
        self.assertTrue(names_match("Nokia", "NOK", "Nokia Corporation Sponsored ADR"))
        self.assertFalse(names_match("Google", "GOOG", "Goodness Corp"))
        # Words such as "Inc" or "Corp" don't count as a match
        self.assertFalse(names_match("Example Corp", "EXM", "Other Corp"))


class ChartMentionTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "market.toml"
        self.write_settings("")
        self.requests = []
        self.pauses = []

    def write_settings(self, extra: str) -> None:
        self.path.write_text(f'title = "Test"\noutput_folder = "{self.path.parent}"\nchart_days = 5\n{extra}')
        self.settings = load_digest_settings("market", self.path)

    def fetch(self, url: str, **options) -> bytes:
        """ Stand in for Twelve Data's search and price answers """
        self.requests.append((url, options))
        symbol = url.split("symbol=")[1].split("&")[0].replace("%2F", "/")
        if "symbol_search" in url:
            return search_answer(symbol)
        return series_answer(symbol, [10, 11, 12])

    def chart(self, answer: str, *, key: str = "secret-key", snapshot: dict = WATCHLIST_SNAPSHOT, ask=None):
        if ask is None:
            ask = Mock(return_value=answer)
        self.ask = ask
        return chart_mentions(
            "## News\nTesla fell.", self.settings, snapshot, model="ollama_chat/test",
            environment={"TWELVE_DATA_API_KEY": key}, fetch=self.fetch, sleep=self.pauses.append, ask=ask,
        )

    def test_checked_symbols_are_charted_under_twelve_datas_name(self):
        answer = json.dumps([
            {"name": "Tesla", "symbol": "TSLA"},
            {"name": "Google", "symbol": "GOOG"},
            {"name": "Shopify", "symbol": "SHOP"},
            {"name": "Solana", "symbol": "SOL/USD"},
        ])
        mentions = self.chart(answer)
        labels = [entry["label"] for entry in mentions["series"]]
        self.assertEqual(labels, ["Tesla", "Solana US Dollar"])
        self.assertEqual(mentions["notes"], [
            "No chart for Google: the symbol GOOG belongs to Goodness Corp.",
            "No chart for Shopify (SHOP): SHOP has no US listing at Twelve Data.",
        ])
        # The key goes in a header, never in an address
        for url, options in self.requests:
            self.assertNotIn("secret-key", url)
            self.assertEqual(options["headers"], {"Authorization": "apikey secret-key"})

    def test_watchlist_symbols_are_named_to_the_model_and_left_out(self):
        self.chart(json.dumps([{"name": "S&P", "symbol": "SPY"}]))
        self.assertEqual(self.ask.call_args.kwargs["excluded"], ["SPY", "NOPE"])
        self.assertEqual(self.requests, [])

    def test_six_mentions_wait_once_for_the_minute_limit(self):
        answer = json.dumps([{"name": "Tesla", "symbol": "TSLA"}] + [
            {"name": f"Initials {index}", "symbol": f"I{index}"} for index in range(5)
        ])
        for index in range(5):
            LISTINGS[f"I{index}"] = (f"Initials {index} Inc.", "United States", "Common Stock")
        self.addCleanup(lambda: [LISTINGS.pop(f"I{index}") for index in range(5)])
        mentions = self.chart(answer)
        self.assertEqual(len(mentions["series"]), 6)
        self.assertEqual(len(self.requests), 12)
        self.assertEqual(self.pauses, [RATE_LIMIT_PAUSE_SECONDS])

    def test_without_a_key_or_with_zero_charts_nothing_is_asked(self):
        self.assertIsNone(self.chart("[]", key=""))
        self.write_settings("mention_charts = 0\n")
        self.assertIsNone(self.chart("[]"))
        self.ask.assert_not_called()

    def test_a_failed_model_request_costs_only_these_charts(self):
        ask = Mock(side_effect=ModelConnectionError("Ollama isn't running"))
        mentions = self.chart("", ask=ask)
        self.assertEqual(mentions["series"], [])
        self.assertIn("Ollama isn't running", mentions["notes"][0])


class PageTests(unittest.TestCase):
    def test_mentioned_charts_get_their_own_row_with_notes(self):
        mentions = {"source": "Twelve Data", "notes": ["No chart for Google: wrong symbol."], "series": [
            {"symbol": "TSLA", "label": "Tesla, Inc.", "status": "ok", "points": [["2026-12-07", 1.0], ["2026-12-08", 2.0]]},
        ]}
        page = build_page("## News\nTesla rose.", SNAPSHOT, mentions)
        self.assertIn("<h2>Mentioned in the report</h2>", page)
        self.assertIn("Tesla, Inc.", page)
        self.assertIn("No chart for Google: wrong symbol.", page)

    def test_without_mentions_the_row_is_left_out(self):
        page = build_page("## News\nQuiet day.", SNAPSHOT, None)
        self.assertNotIn("Mentioned in the report", page)


if __name__ == "__main__":
    unittest.main()
