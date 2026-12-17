""" Checks for writing a digest's report from its snapshot """

from copy import deepcopy
from datetime import datetime
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.digest.settings import load_digest_settings
from agent_core.digest.snapshot import load_snapshot, save_snapshot
from agent_core.digest.sources import drop_tracking
from agent_core.digest.writer import (
    ask_local_model, build_messages, choose_model, load_writer_prompt, number_links, render_snapshot,
    report_path, resolve_links, write_report,
)
from agent_core.model_client import ModelResponseError
from tests.check_model_truncation import response


SNAPSHOT = {
    "digest": "market",
    "title": "Evening digest",
    "collected_at": "2026-12-08T17:30:00+02:00",
    "news_since": "2026-12-07T17:30:00+02:00",
    "feeds": [
        {"name": "Wire", "group": "news", "url": "https://example.com/wire.xml", "status": "ok", "items": [
            {"title": "Fed hikes", "link": "https://example.com/fed?id=1",
             "published": "2026-12-08T12:00+00:00", "summary": "Rates rose."},
            {"title": "Oil jumps", "link": "https://example.com/oil",
             "published": "2026-12-08T11:00+00:00", "summary": ""},
        ]},
        {"name": "Second wire", "group": "news", "url": "https://example.com/2.xml", "status": "ok", "items": [
            # The same story in two feeds shares one id
            {"title": "Fed hikes again", "link": "https://example.com/fed?id=1",
             "published": None, "summary": "Same story"},
        ]},
        {"name": "Quiet feed", "group": "commentary", "url": "https://example.com/q.xml", "status": "ok", "items": []},
        {"name": "Broken feed", "group": "news", "url": "https://example.com/b.xml", "status": "failed",
         "error": "HTTP 503"},
    ],
    "crypto": {"source": "CoinGecko", "status": "ok", "prices": [
        {"coin": "examplecoin", "price": {"usd": 100.5}, "change_24h_percent": {"usd": -1.25}},
    ]},
    "exchange_rates": {"source": "ECB", "status": "ok", "days": [
        {"date": "2026-12-07", "rates": {"EUR/USD": 1.0865, "USD/JPY": 160.433}},
        {"date": "2026-12-04", "rates": {"EUR/USD": 1.0801, "USD/JPY": 161.05}},
    ]},
}

SETTINGS = 'title = "Evening digest"\noutput_folder = "{folder}"\n'

# The same snapshot with one site's newsletter, one site without one, and one failed site
WITH_NEWSLETTERS = dict(SNAPSHOT, newsletters=[
    {"name": "Letters", "site": "https://letters.example.com", "status": "ok", "page": {
        "title": "December Newsletter", "link": "https://letters.example.com/december-newsletter/",
        "published": "2026-12-06T18:00+00:00", "text": "The Fiscal Situation\nDebt is high.", "new": True,
    }},
    {"name": "Quiet letters", "site": "https://quiet.example.com", "status": "ok", "page": None},
    {"name": "Down letters", "site": "https://down.example.com", "status": "failed", "error": "HTTP 503"},
])


class HomeFolderTest(unittest.TestCase):
    """ Each check gets an empty home folder and a settings file """

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        environment = patch.dict(os.environ, {"HOME": str(self.home)})
        environment.start()
        self.addCleanup(environment.stop)
        self.digests = self.home / ".oceanus" / "digests"
        self.digests.mkdir(parents=True)
        (self.digests / "market.toml").write_text(SETTINGS.format(folder=self.home / "out"))
        self.settings = load_digest_settings("market")


class LinkTests(unittest.TestCase):
    def test_each_link_gets_one_short_id(self):
        self.assertEqual(number_links(SNAPSHOT), {
            "L1": "https://example.com/fed?id=1", "L2": "https://example.com/oil",
        })

    def test_a_newsletter_gets_the_next_id_after_the_news(self):
        links = number_links(WITH_NEWSLETTERS)
        self.assertEqual(links["L1"], "https://example.com/fed?id=1")
        self.assertEqual(links["L3"], "https://letters.example.com/december-newsletter/")

    def test_ids_become_links_and_unknown_links_are_removed(self):
        links = number_links(SNAPSHOT)
        report = (
            "See [the Fed](L1), [oil](https://example.com/oil), "
            "[a guess](L99) and [a made-up page](https://example.com/invented)."
        )
        resolved, removed = resolve_links(report, links)
        self.assertEqual(resolved, (
            "See [the Fed](https://example.com/fed?id=1), [oil](https://example.com/oil), "
            "a guess and a made-up page."
        ))
        self.assertEqual(removed, 2)

    def test_an_id_written_alone_becomes_a_source_link(self):
        links = number_links(SNAPSHOT)
        resolved, removed = resolve_links("Tesla fell [L2]. Rates rose [L99]. See [the Fed](L1).", links)
        self.assertEqual(resolved, (
            "Tesla fell ([source](https://example.com/oil)). Rates rose. "
            "See [the Fed](https://example.com/fed?id=1)."
        ))
        self.assertEqual(removed, 1)

    def test_tracking_codes_are_dropped_and_other_parts_kept(self):
        address = "https://example.com/a?utm_source=rss&id=7&UTM_Medium=x#part"
        self.assertEqual(drop_tracking(address), "https://example.com/a?id=7#part")


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.text = render_snapshot(SNAPSHOT, number_links(SNAPSHOT))

    def test_news_items_carry_ids_and_no_web_addresses(self):
        self.assertIn("- [L1] Fed hikes | Dec 08 14:00 | Rates rose.", self.text)
        self.assertIn("- [L1] Fed hikes again | no date | Same story", self.text)
        self.assertNotIn("https://", self.text)

    def test_times_are_shown_in_the_snapshots_time_zone(self):
        self.assertIn("Snapshot collected Tuesday Dec 08 2026 17:30 local time.", self.text)
        self.assertIn("News published since Dec 07 17:30.", self.text)

    def test_data_tables_hold_the_exact_numbers(self):
        self.assertIn("| examplecoin | 100.5 USD | -1.25% in USD |", self.text)
        self.assertIn("| Date | EUR/USD | USD/JPY |", self.text)
        self.assertIn("| 2026-12-04 | 1.0801 | 161.05 |", self.text)

    def test_empty_and_failed_feeds_are_named(self):
        self.assertIn("### Quiet feed (about: commentary)\nNothing new.", self.text)
        self.assertIn("## Sources that failed today\nBroken feed", self.text)


class NewsletterRenderTests(unittest.TestCase):
    def render(self, new: bool) -> str:
        snapshot = deepcopy(WITH_NEWSLETTERS)
        snapshot["newsletters"][0]["page"]["new"] = new
        return render_snapshot(snapshot, number_links(snapshot))

    def test_the_newsletter_follows_the_news_with_its_whole_text(self):
        text = self.render(new=True)
        self.assertIn(
            "## Newsletters\n### Letters\n"
            "[L3] December Newsletter | published Dec 06 20:00 | new since the last report\n"
            "The Fiscal Situation\nDebt is high.\n",
            text,
        )
        self.assertGreater(text.index("## Newsletters"), text.index("## News\n"))
        self.assertIn("### Quiet letters\nNo newsletter found.", text)
        self.assertIn("## Sources that failed today\nBroken feed, Down letters", text)
        self.assertNotIn("https://", text)

    def test_a_newsletter_shown_before_says_so(self):
        self.assertIn("| shown in an earlier report\n", self.render(new=False))

    def test_the_rules_say_how_to_use_each_kind(self):
        rules = load_writer_prompt()
        self.assertIn('"new since the last report"', rules)
        self.assertIn('"shown in an earlier report"', rules)

    def test_the_rules_keep_facts_apart_from_the_writers_view(self):
        rules = load_writer_prompt()
        # Facts are copied as the source gives them, names included
        self.assertIn("Keep facts and your own view apart.", rules)
        self.assertIn("don't merge two people who share a surname", rules)
        # The writer may still give its own reading, marked as its own
        self.assertIn("Your own view is welcome", rules)
        # The freshness labels must not become link text
        self.assertIn("are notes for you, not titles", rules)

    def test_the_footer_names_the_newsletters_and_the_failed_site(self):
        ask = Mock(return_value="## News\nNothing.")
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"HOME": folder}):
            settings_file = Path(folder) / "market.toml"
            settings_file.write_text(SETTINGS.format(folder=Path(folder) / "out"))
            settings = load_digest_settings("market", settings_file)
            report = write_report("market", settings, WITH_NEWSLETTERS, model="ollama_chat/test", ask=ask)
        self.assertIn("Newsletters: Letters, Quiet letters.", report)
        self.assertIn("Failed today: Broken feed, Down letters.", report)


class MessageTests(HomeFolderTest):
    def test_the_users_instructions_follow_the_built_in_rules(self):
        messages = build_messages(SNAPSHOT, "Write in Finnish.", number_links(SNAPSHOT))
        self.assertTrue(messages[0]["content"].startswith(load_writer_prompt()))
        self.assertTrue(messages[0]["content"].endswith("Write in Finnish."))
        self.assertIn("BEGIN SNAPSHOT", messages[1]["content"])
        self.assertTrue(messages[1]["content"].endswith("END SNAPSHOT"))

    def test_without_instructions_a_short_overview_is_asked_for(self):
        messages = build_messages(SNAPSHOT, "", number_links(SNAPSHOT))
        self.assertIn("No instructions were given", messages[0]["content"])


class WriteTests(HomeFolderTest):
    def test_the_report_gets_a_title_resolved_links_and_a_footer(self):
        (self.digests / "market.md").write_text("Two sections, please.")
        ask = Mock(return_value="## News\nThe Fed hiked [rates](L1). [Invented](L42).")
        report = write_report("market", self.settings, SNAPSHOT, model="ollama_chat/test", ask=ask)

        # The user's instructions reached the model
        self.assertIn("Two sections, please.", ask.call_args.args[0][0]["content"])
        self.assertTrue(report.startswith("# Evening digest, Tuesday December 08 2026\n\n## News\n"))
        self.assertIn("The Fed hiked [rates](https://example.com/fed?id=1). Invented.", report)
        self.assertIn("Data collected 2026-12-08 17:30 local time. Written by ollama_chat/test.", report)
        self.assertIn("Coin prices: data from CoinGecko.", report)
        self.assertIn("Failed today: Broken feed.", report)
        self.assertIn("1 links that weren't in the collected news were removed.", report)

    def test_the_report_is_named_after_the_digest_and_day(self):
        self.assertEqual(report_path("market", self.settings, "2026-12-08"), self.home / "out" / "market-2026-12-08.md")

    def test_a_snapshot_round_trips_through_its_file(self):
        path = self.home / "out" / "snapshots" / "market-2026-12-08.json"
        save_snapshot(SNAPSHOT, path)
        self.assertEqual(load_snapshot(path), SNAPSHOT)
        with self.assertRaisesRegex(ValueError, "Run the collect step first"):
            load_snapshot(self.home / "missing.json")


class ModelTests(HomeFolderTest):
    def test_the_settings_model_comes_first(self):
        (self.digests / "market.toml").write_text(
            SETTINGS.format(folder="x") + 'model = "ollama_chat/other"\n')
        self.assertEqual(choose_model(load_digest_settings("market")), "ollama_chat/other")

    def test_without_a_setting_the_preferred_local_model_writes(self):
        model = choose_model(self.settings)
        self.assertTrue(model.startswith("ollama_chat/"))

    def test_without_any_preferred_model_the_user_is_told_to_set_one(self):
        with patch("agent_core.digest.writer.preferred_startup_model", return_value=None):
            with self.assertRaisesRegex(ValueError, "Set model"):
                choose_model(self.settings)

    def test_a_cut_off_or_empty_answer_is_refused(self):
        for reply, message in ((response("length", "Half a rep"), "cut off"), (response(content=""), "empty")):
            with self.subTest(message=message), \
                    patch("agent_core.digest.writer.call_completion", return_value=reply) as call:
                with self.assertRaisesRegex(ModelResponseError, message):
                    ask_local_model([], model="ollama_chat/test")
                # The writer never offers tools
                self.assertIs(call.call_args.kwargs["use_tools"], False)


if __name__ == "__main__":
    unittest.main()
