""" Checks for the scheduled digest: each timer run, the card check, notifications and the timer files """

from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from urllib.error import URLError

from agent_core.chat_reply import ModelConnectionError
from agent_core.digest import gpu, notify, schedule, timer
from agent_core.digest.settings import ScheduleSettings, load_digest_settings
from agent_core.digest.steps import collect_step


HELSINKI_WINTER = timezone(timedelta(hours=2))
# 2026-12-08 is a Tuesday
TUESDAY = datetime(2026, 12, 8, tzinfo=HELSINKI_WINTER)
SETTINGS = """title = "Evening markets"
output_folder = "{folder}"
model = "ollama_chat/test:1b"
[schedule]
min_free_gpu_gb = 24
"""


def at(hour: int, minute: int, day: datetime = TUESDAY) -> datetime:
    """ Return the test day at a time of day """
    return day.replace(hour=hour, minute=minute)


class ScheduleTestCase(unittest.TestCase):
    """ Runs tick() with every step faked, and records what it did """

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        settings_file = self.root / "market.toml"
        settings_file.write_text(SETTINGS.format(folder=self.root / "out"))
        self.settings = load_digest_settings("market", settings_file)
        self.snapshots = self.root / "out" / "snapshots"
        self.calls = []
        self.lines = []
        # What the fakes do, changed by each check
        self.sources_that_worked = 3
        self.card = (True, "30.0 GB free")
        self.answers = []
        self.browser_opens = True
        self.write_error = None

    def fake_collect(self, name, settings, now, *, say):
        self.calls.append("collect")
        self.snapshots.mkdir(parents=True, exist_ok=True)
        path = self.snapshots / f"{name}-{now.date().isoformat()}.json"
        # Like the real step, a snapshot where nothing worked isn't kept
        if self.sources_that_worked > 0:
            path.write_text("{}")
        return path, self.sources_that_worked

    def fake_write(self, name, settings, snapshot_file, model, *, say):
        self.calls.append(f"write {model}")
        if self.write_error:
            raise self.write_error
        page = settings.output_path() / f"{name}-2026-12-08.html"
        page.write_text("<html></html>")
        return page

    def fake_room(self, min_free_gb):
        self.calls.append(f"room {min_free_gb:g}")
        return self.card

    def fake_notify(self, summary, body, **options):
        self.calls.append(f"notify {summary}")
        self.notify_options = options
        if self.answers:
            return self.answers.pop(0)
        return None

    def fake_open(self, page):
        self.calls.append(f"open {page.name}")
        return self.browser_opens

    def tick(self, now):
        return schedule.tick(
            "market", self.settings, now, say=self.lines.append,
            collect=self.fake_collect, write=self.fake_write, room=self.fake_room,
            notify_user=self.fake_notify, open_page=self.fake_open,
        )


class TickTests(ScheduleTestCase):

    def test_weekends_and_early_runs_do_nothing(self):
        saturday = TUESDAY + timedelta(days=4)
        self.assertEqual(self.tick(at(18, 0, saturday)), "weekend")
        self.assertEqual(self.tick(at(17, 44)), "too early")
        self.assertEqual(self.calls, [])

    def test_the_collect_run_collects_and_waits_for_the_write_time(self):
        self.assertEqual(self.tick(at(17, 45)), "collected")
        self.assertEqual(self.calls, ["collect"])
        # The next run writes from the same snapshot, without collecting again
        self.calls.clear()
        self.answers = ["open"]
        self.assertEqual(self.tick(at(18, 0)), "written")
        self.assertEqual(self.calls, [
            "room 24", "write ollama_chat/test:1b",
            "notify Evening markets is ready", "open market-2026-12-08.html",
        ])

    def test_a_finished_day_is_left_alone(self):
        self.tick(at(17, 45))
        self.tick(at(18, 0))
        self.calls.clear()
        self.assertEqual(self.tick(at(18, 5)), "done")
        self.assertEqual(self.calls, [])

    def test_the_ready_notice_opens_the_page_only_when_clicked(self):
        self.tick(at(17, 45))
        self.calls.clear()
        self.answers = [None]
        self.assertEqual(self.tick(at(18, 0)), "written")
        self.assertNotIn("open market-2026-12-08.html", self.calls)
        # Clicking the card counts the same as the Open button
        self.assertEqual(self.notify_options["actions"], {"open": "Open", "default": "Open"})

    def test_a_browser_that_cant_start_is_logged(self):
        self.tick(at(17, 45))
        self.answers = ["open"]
        self.browser_opens = False
        self.assertEqual(self.tick(at(18, 0)), "written")
        self.assertTrue(any("Couldn't open" in line for line in self.lines))

    def test_a_failed_collection_is_tried_again(self):
        self.sources_that_worked = 0
        self.assertEqual(self.tick(at(17, 45)), "collect failed")
        self.assertFalse(any(self.snapshots.glob("*.json")))
        self.sources_that_worked = 2
        self.assertEqual(self.tick(at(17, 50)), "collected")
        self.assertEqual(self.calls, ["collect", "collect"])

    def test_a_missed_collection_runs_late_but_not_after_the_ask_time(self):
        # The computer was off at the collect time and starts at 19:30
        self.assertEqual(self.tick(at(19, 30)), "written")
        self.assertEqual(self.calls[0], "collect")
        # A computer that starts after the ask time doesn't collect at all
        self.calls.clear()
        wednesday = TUESDAY + timedelta(days=1)
        self.assertEqual(self.tick(at(21, 30, wednesday)), "too late")
        self.assertEqual(self.calls, [])

    def test_a_busy_card_waits_without_asking_before_the_ask_time(self):
        self.tick(at(17, 45))
        self.card = (False, "8.0 GB free, 24 GB needed")
        self.assertEqual(self.tick(at(20, 55)), "waiting")
        self.assertNotIn("write ollama_chat/test:1b", self.calls)
        self.assertFalse(any(call.startswith("notify") for call in self.calls))
        self.assertIn("8.0 GB free, 24 GB needed", self.lines[-1])

    def test_at_the_ask_time_write_now_writes_anyway(self):
        self.tick(at(17, 45))
        self.card = (False, "8.0 GB free, 24 GB needed")
        self.calls.clear()
        self.answers = ["write", None]
        self.assertEqual(self.tick(at(21, 0)), "written")
        self.assertEqual(self.calls[1], "notify Evening markets is waiting for the graphics card")
        self.assertIn("write ollama_chat/test:1b", self.calls)

    def test_the_ask_stays_on_screen_until_answered(self):
        self.tick(at(17, 45))
        self.card = (False, "8.0 GB free, 24 GB needed")
        self.answers = ["skip"]
        self.tick(at(21, 0))
        self.assertEqual(self.notify_options["urgency"], "critical")
        self.assertEqual(self.notify_options["actions"], {"write": "Write now", "skip": "Skip today"})
        # It may wait until midnight, three hours after 21:00
        self.assertEqual(self.notify_options["expire_seconds"], 3 * 60 * 60)
        self.assertGreater(self.notify_options["wait_seconds"], self.notify_options["expire_seconds"])

    def test_skip_or_closing_the_ask_skips_the_rest_of_the_day(self):
        for answer in ("skip", None):
            with self.subTest(answer=answer):
                for marker in self.snapshots.glob("*.skipped"):
                    marker.unlink()
                self.tick(at(17, 45))
                self.card = (False, "8.0 GB free, 24 GB needed")
                self.calls.clear()
                self.answers = [answer]
                self.assertEqual(self.tick(at(21, 0)), "declined")
                self.assertNotIn("write ollama_chat/test:1b", self.calls)
                # A catch-up run later the same evening doesn't ask again
                self.assertEqual(self.tick(at(21, 30)), "skipped")

    def test_an_ask_that_cannot_be_shown_writes_instead_of_skipping(self):
        self.tick(at(17, 45))
        self.card = (False, "8.0 GB free, 24 GB needed")
        self.calls.clear()
        self.answers = [notify.NOT_SHOWN]
        self.assertEqual(self.tick(at(21, 0)), "written")
        self.assertFalse(any(self.snapshots.glob("*.skipped")))

    def test_a_failed_write_notifies_once_and_is_tried_again(self):
        self.tick(at(17, 45))
        self.write_error = ModelConnectionError("Ollama isn't running.")
        self.calls.clear()
        self.assertEqual(self.tick(at(18, 0)), "failed")
        self.assertEqual(self.tick(at(18, 5)), "failed")
        notices = [call for call in self.calls if call.startswith("notify")]
        self.assertEqual(notices, ["notify Evening markets couldn't be written"])
        self.assertEqual(self.calls.count("write ollama_chat/test:1b"), 2)
        # Once the model is back, the next run writes the report
        self.write_error = None
        self.assertEqual(self.tick(at(18, 10)), "written")


class CardTests(unittest.TestCase):

    def test_room_depends_on_free_memory(self):
        gigabytes = lambda amount: (lambda: int(amount * gpu.GIGABYTE))
        self.assertEqual(gpu.card_has_room(None, free_memory=gigabytes(8)), (True, "the card isn't checked"))
        self.assertEqual(gpu.card_has_room(24, free_memory=gigabytes(25.5)), (True, "25.5 GB free"))
        self.assertEqual(gpu.card_has_room(24, free_memory=gigabytes(8)), (False, "8.0 GB free, 24 GB needed"))
        # Without a reading, waiting could last all evening
        self.assertTrue(gpu.card_has_room(24, free_memory=lambda: None)[0])

    def test_memory_held_by_ollama_models_counts_as_free(self):
        # Ollama unloads an idle chat model when the writer needs the room
        with patch("agent_core.digest.gpu.read_free_graphics_memory", return_value=6 * gpu.GIGABYTE), \
                patch("agent_core.digest.gpu.ollama_loaded_graphics_memory", return_value=14 * gpu.GIGABYTE):
            self.assertEqual(gpu.free_memory_for_ollama(), 20 * gpu.GIGABYTE)
        # Ollama not running leaves the card's own reading
        with patch("agent_core.digest.gpu.read_free_graphics_memory", return_value=6 * gpu.GIGABYTE), \
                patch("agent_core.digest.gpu.ollama_loaded_graphics_memory", side_effect=URLError("refused")):
            self.assertEqual(gpu.free_memory_for_ollama(), 6 * gpu.GIGABYTE)
        with patch("agent_core.digest.gpu.read_free_graphics_memory", return_value=None):
            self.assertIsNone(gpu.free_memory_for_ollama())


class NotifyTests(unittest.TestCase):

    def setUp(self):
        self.commands = []
        self.enterContext(patch("agent_core.digest.notify.shutil.which", return_value="/usr/bin/notify-send"))

    def run_returning(self, stdout):
        def run(command, **options):
            self.commands.append((command, options))
            return subprocess.CompletedProcess(command, 0, stdout, "")
        return run

    def test_buttons_and_the_pressed_name(self):
        chosen = notify.notify(
            "Title", "Body", urgency="critical", actions={"write": "Write now", "skip": "Skip today"},
            expire_seconds=60, wait_seconds=120, run=self.run_returning("write\n"),
        )
        self.assertEqual(chosen, "write")
        command, options = self.commands[0]
        picture = notify.notification_image()
        self.assertEqual(command, [
            "/usr/bin/notify-send", "--app-name=Oceanus", "--urgency=critical", "--expire-time=60000",
            f"--icon={picture}", "--action=write=Write now", "--action=skip=Skip today", "Title", "Body",
        ])
        self.assertEqual(options["timeout"], 120)

    def test_notifications_show_the_start_screen_picture(self):
        notify.notify("Title", "Body", run=self.run_returning(""))
        command, _ = self.commands[0]
        picture = notify.notification_image()
        # The path must be absolute, because notify-send reads other text as an icon name
        self.assertTrue(picture.is_absolute())
        self.assertEqual(picture.name, "greeting.png")
        self.assertIn(f"--icon={picture}", command)

    def test_a_missing_picture_leaves_the_icon_out(self):
        with patch("agent_core.digest.notify.notification_image", return_value=None):
            notify.notify("Title", "Body", run=self.run_returning(""))
        command, _ = self.commands[0]
        for part in command:
            self.assertFalse(part.startswith("--icon"))

    def test_closed_or_stuck_notifications_return_nothing(self):
        self.assertIsNone(notify.notify("Title", "Body", run=self.run_returning("")))

        def stuck(command, **options):
            raise subprocess.TimeoutExpired(command, 1)
        self.assertIsNone(notify.notify("Title", "Body", run=stuck))

    def test_a_notification_that_never_showed_says_so(self):
        def no_server(command, **options):
            return subprocess.CompletedProcess(command, 1, "", "Cannot autolaunch D-Bus")
        self.assertEqual(notify.notify("Title", "Body", run=no_server), notify.NOT_SHOWN)
        with patch("agent_core.digest.notify.shutil.which", return_value=None):
            self.assertEqual(notify.notify("Title", "Body", run=no_server), notify.NOT_SHOWN)


class TimerTests(unittest.TestCase):

    def test_the_timer_fires_at_collect_then_every_five_minutes_until_the_ask(self):
        times = timer.run_times(ScheduleSettings())
        self.assertEqual(times[:3], ["17:45", "18:00", "18:05"])
        self.assertEqual(times[-1], "21:00")
        self.assertEqual(len(times), 1 + 3 * 12 + 1)
        self.assertEqual(timer.calendar_lines(["17:45", "18:00", "18:05", "21:00"]), [
            "OnCalendar=Mon..Fri 17:45", "OnCalendar=Mon..Fri 18:00,05", "OnCalendar=Mon..Fri 21:00",
        ])
        # A collect time equal to the write time isn't listed twice
        same = ScheduleSettings(collect_at="18:00", write_from="18:00", ask_at="18:10")
        self.assertEqual(timer.run_times(same), ["18:00", "18:05", "18:10"])
        # An ask time between two steps still gets a run, or nobody would be asked
        between = ScheduleSettings(write_from="18:00", ask_at="18:12")
        self.assertEqual(timer.run_times(between)[-2:], ["18:10", "18:12"])

    def test_unit_files_run_tick_with_the_key_file_and_catch_up(self):
        service, timer_text = timer.unit_texts("market", ScheduleSettings())
        self.assertIn("-m agent_core.digest tick market", service)
        self.assertIn("EnvironmentFile=-%h/.config/oceanus/keys.env", service)
        self.assertIn("Type=oneshot", service)
        self.assertIn("Persistent=true", timer_text)
        self.assertIn("WantedBy=timers.target", timer_text)

    def test_a_settings_file_given_at_install_is_used_by_every_run(self):
        service, _timer = timer.unit_texts("market", ScheduleSettings(), Path("/home/me/work/market.toml"))
        self.assertIn('tick market --settings "/home/me/work/market.toml"', service)
        service, _timer = timer.unit_texts("market", ScheduleSettings())
        self.assertNotIn("--settings", service)

    def test_every_calendar_line_is_valid_for_systemd(self):
        _service, timer_text = timer.unit_texts("market", ScheduleSettings())
        analyze = Path("/usr/bin/systemd-analyze")
        if not analyze.exists():
            self.skipTest("systemd-analyze isn't installed")
        for line in timer_text.splitlines():
            if line.startswith("OnCalendar="):
                expression = line.removeprefix("OnCalendar=")
                result = subprocess.run([analyze, "calendar", expression], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_install_and_remove_write_and_delete_the_files(self):
        with TemporaryDirectory() as home:
            commands = []
            fake_run = lambda command, **options: commands.append(command)
            with patch("agent_core.digest.timer.Path.home", return_value=Path(home)):
                written = timer.install_timer("market", ScheduleSettings(), run=fake_run)
                self.assertTrue(all(path.exists() for path in written))
                self.assertIn(["systemctl", "--user", "enable", "--now", "oceanus-digest-market.timer"], commands)
                removed = timer.remove_timer("market", run=fake_run)
                self.assertEqual(sorted(removed), sorted(written))
                self.assertFalse(any(path.exists() for path in written))


class CollectStepTests(ScheduleTestCase):

    def test_a_snapshot_where_nothing_worked_is_not_kept(self):
        # Otherwise a later scheduled run would write a report from it
        empty = {"feeds": [{"name": "A", "error": "timed out", "items": []}]}
        with patch("agent_core.digest.steps.collect_snapshot", return_value=empty), \
                patch("agent_core.digest.steps.describe_snapshot", return_value=[]), \
                patch("agent_core.digest.steps.count_problems", return_value=(0, 1)):
            path, worked = collect_step("market", self.settings, at(17, 45), say=self.lines.append)
        self.assertEqual(worked, 0)
        self.assertFalse(path.exists())
        self.assertIn("nothing was saved", self.lines[-1])


class SettingsTests(unittest.TestCase):

    def test_times_must_be_real_and_in_order(self):
        for bad in ({"collect_at": "7:45"}, {"ask_at": "24:00"}, {"collect_at": "19:00"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ScheduleSettings(**bad)
        self.assertIsNone(ScheduleSettings().min_free_gpu_gb)


if __name__ == "__main__":
    unittest.main()
