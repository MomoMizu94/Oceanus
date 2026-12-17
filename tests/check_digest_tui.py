""" Checks for /digest in the terminal app and the shared digest steps, with the work faked """

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from agent_core.chat_reply import ModelConnectionError
from agent_core.conversation_message import ConversationMessage
from agent_core.digest.settings import load_digest_settings
from agent_core.digest.steps import digest_names, open_in_browser, write_step
from agent_core.prompt_editor import PromptEditor
from agent_core.tui import OceanusApp
from tests.check_digest_write import SNAPSHOT


SETTINGS = 'title = "Test digest"\noutput_folder = "{folder}"\n'


class DigestTuiTestCase(unittest.IsolatedAsyncioTestCase):
    """ Starts the app with a market digest set up and its steps faked """

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        self.enterContext(patch.dict(os.environ, {"HOME": str(self.root)}))
        self.digests = self.root / ".oceanus" / "digests"
        self.digests.mkdir(parents=True)
        (self.digests / "market.toml").write_text(SETTINGS.format(folder=self.root / "out"))
        self.page = self.root / "out" / "market-2026-12-08.html"

        self.enterContext(patch("agent_core.tui.list_ollama_models", return_value=[]))
        self.chat_model = self.enterContext(patch("agent_core.tui.run_agent", return_value="Done."))
        self.collect = self.enterContext(patch(
            "agent_core.tui.collect_step", return_value=(self.root / "snapshot.json", 3)))
        self.write = self.enterContext(patch("agent_core.tui.write_step", return_value=self.page))
        self.browser = self.enterContext(patch("agent_core.tui.open_in_browser", return_value=True))
        self.app = OceanusApp()
        self.app.session_path = self.root / "session.json"

    async def submit(self, pilot, text):
        editor = self.app.query_one(PromptEditor)
        editor.focus()
        editor.load_text(text)
        await pilot.press("enter")
        await self.app.workers.wait_for_complete()
        await pilot.pause()

    def messages(self, kind):
        found = []
        for message in self.app.query(ConversationMessage):
            if message.has_class(kind):
                found.append(message)
        return found

    def assert_unlocked(self):
        self.assertFalse(self.app.busy)
        self.assertFalse(self.app.query_one(PromptEditor).disabled)


class DigestCommandTests(DigestTuiTestCase):
    async def test_the_digest_is_collected_written_and_opened_without_the_chat_model(self):
        async with self.app.run_test() as pilot:
            await self.submit(pilot, "/digest market")
            self.chat_model.assert_not_called()
            self.assertEqual(self.collect.call_args.args[0], "market")
            # The digest's own settings pick the model, not the chat
            self.assertIsNone(self.write.call_args.args[3])
            self.browser.assert_called_once_with(self.page)
            self.assertEqual(self.app.conversation_history, [])
            self.assertEqual(len(self.messages("tool")), 1)
            self.assert_unlocked()

    async def test_the_command_alone_fills_in_the_only_digest(self):
        async with self.app.run_test() as pilot:
            await self.submit(pilot, "/digest")
            self.assertEqual(self.app.query_one(PromptEditor).text, "/digest market")
            self.collect.assert_not_called()

    async def test_an_unknown_digest_is_refused_before_anything_runs(self):
        async with self.app.run_test() as pilot:
            await self.submit(pilot, "/digest nosuch")
            self.collect.assert_not_called()
            self.assert_unlocked()

    async def test_a_failed_model_is_shown_and_the_editor_unlocks(self):
        self.write.side_effect = ModelConnectionError("Ollama isn't running")
        async with self.app.run_test() as pilot:
            await self.submit(pilot, "/digest market")
            errors = self.messages("error")
            self.assertEqual(len(errors), 1)
            self.browser.assert_not_called()
            self.assert_unlocked()

    async def test_nothing_is_written_when_no_source_worked(self):
        self.collect.return_value = (self.root / "snapshot.json", 0)
        async with self.app.run_test() as pilot:
            await self.submit(pilot, "/digest market")
            self.write.assert_not_called()
            self.assertEqual(len(self.messages("error")), 1)

    async def test_esc_ends_the_wait_for_the_next_minute_at_once(self):
        def collect_until_cancelled(name, settings, now, *, say, sleep):
            self.app.cancel_event.set()
            sleep(62)

        self.collect.side_effect = collect_until_cancelled
        async with self.app.run_test() as pilot:
            started = time.monotonic()
            await self.submit(pilot, "/digest market")
            self.assertLess(time.monotonic() - started, 10)
            self.write.assert_not_called()
            self.assertEqual(len(self.messages("error")), 1)
            self.assert_unlocked()


class StepTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"HOME": str(self.root)}))
        self.digests = self.root / ".oceanus" / "digests"
        self.digests.mkdir(parents=True)
        (self.digests / "market.toml").write_text(SETTINGS.format(folder=self.root / "out"))
        self.settings = load_digest_settings("market")
        self.snapshot_file = self.root / "snapshot.json"
        self.snapshot_file.write_text(json.dumps(SNAPSHOT))

    def test_digest_names_come_from_the_settings_files(self):
        (self.digests / "jobs.toml").write_text("")
        (self.digests / "market.md").write_text("Instructions, not settings")
        self.assertEqual(digest_names(), ["jobs", "market"])

    def test_writing_saves_the_report_and_its_page(self):
        lines = []
        with patch("agent_core.digest.steps.write_report", return_value="# Title\n\n## News\nQuiet."), \
                patch("agent_core.digest.steps.chart_mentions", return_value=None):
            page = write_step("market", self.settings, self.snapshot_file, "ollama_chat/test", say=lines.append)
        self.assertEqual(page, self.root / "out" / "market-2026-12-08.html")
        self.assertTrue(page.with_suffix(".md").exists())
        self.assertIn("<h1>Title</h1>", page.read_text())
        self.assertEqual(lines[0], "Writing the report with ollama_chat/test...")

    def test_a_cancel_after_the_report_skips_the_charts_but_keeps_the_report(self):
        with patch("agent_core.digest.steps.write_report", return_value="## News\nQuiet."), \
                patch("agent_core.digest.steps.chart_mentions") as mentions:
            with self.assertRaises(InterruptedError):
                write_step("market", self.settings, self.snapshot_file, "ollama_chat/test",
                           say=lambda line: None, should_cancel=lambda: True)
        mentions.assert_not_called()
        self.assertTrue((self.root / "out" / "market-2026-12-08.md").exists())

    def test_the_browser_starts_detached_and_silent(self):
        # Outside a systemd service, the browser starts directly
        environment = dict(os.environ)
        environment.pop("INVOCATION_ID", None)
        with patch.dict(os.environ, environment, clear=True), \
                patch("agent_core.digest.steps.shutil.which", return_value="/usr/bin/xdg-open"), \
                patch("agent_core.digest.steps.subprocess.Popen") as popen:
            self.assertTrue(open_in_browser(self.root / "page.html"))
        arguments = popen.call_args
        self.assertEqual(arguments.args[0], ["/usr/bin/xdg-open", (self.root / "page.html").as_uri()])
        self.assertIs(arguments.kwargs["stdout"], subprocess.DEVNULL)
        self.assertIs(arguments.kwargs["stderr"], subprocess.DEVNULL)
        self.assertTrue(arguments.kwargs["start_new_session"])
        with patch("agent_core.digest.steps.shutil.which", return_value=None):
            self.assertFalse(open_in_browser(self.root / "page.html"))

    def test_inside_a_service_the_browser_starts_in_its_own_unit(self):
        # The timer's service ends right after the click. systemd then stops everything the
        # service started, so the browser has to start in a unit of its own.
        def which(name):
            return f"/usr/bin/{name}"

        page = self.root / "page.html"
        with patch.dict(os.environ, {"INVOCATION_ID": "test-run"}), \
                patch("agent_core.digest.steps.shutil.which", side_effect=which), \
                patch("agent_core.digest.steps.subprocess.Popen") as popen, \
                patch("agent_core.digest.steps.subprocess.run",
                      return_value=subprocess.CompletedProcess([], 0)) as run:
            self.assertTrue(open_in_browser(page))
        popen.assert_not_called()
        command = run.call_args.args[0]
        self.assertEqual(command[:2], ["/usr/bin/systemd-run", "--user"])
        self.assertIn("--property=KillMode=process", command)
        self.assertEqual(command[-2:], ["/usr/bin/xdg-open", page.as_uri()])
        # A failed start is reported, so the timer can log it
        with patch.dict(os.environ, {"INVOCATION_ID": "test-run"}), \
                patch("agent_core.digest.steps.shutil.which", side_effect=which), \
                patch("agent_core.digest.steps.subprocess.run",
                      return_value=subprocess.CompletedProcess([], 1)):
            self.assertFalse(open_in_browser(page))


if __name__ == "__main__":
    unittest.main()
