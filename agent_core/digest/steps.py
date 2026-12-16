""" Run a digest's steps, for the command line and the terminal app """

# Both callers pass say(line) to show progress: the command line prints each line,
# and the terminal app shows it on its activity line.
# A cancelled step raises InterruptedError, the same error a cancelled model request raises.
from collections.abc import Callable
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import time

from agent_core.digest.mentions import chart_mentions
from agent_core.digest.page import build_page
from agent_core.digest.settings import DigestSettings, settings_folder
from agent_core.digest.snapshot import (
    collect_snapshot, count_problems, earlier_reports, load_snapshot, mark_new_newsletters, save_snapshot,
    snapshot_path, write_text_safely,
)
from agent_core.digest.writer import choose_model, report_path, write_report


def digest_names() -> list[str]:
    """ Return the names of the digests that have a settings file, such as ["market"] """
    names = []
    for path in sorted(settings_folder().glob("*.toml")):
        names.append(path.stem)
    return names


def stop_if_cancelled(should_cancel: Callable[[], bool] | None) -> None:
    """ Raise InterruptedError when the user asked to stop """
    if should_cancel is not None and should_cancel():
        raise InterruptedError("The digest was cancelled")


def describe_snapshot(snapshot: dict) -> list[str]:
    """ Return one line per source, saying what it gave """
    lines = []
    for feed in snapshot["feeds"]:
        if feed["status"] == "ok":
            lines.append(f"{feed['name']}: {len(feed['items'])} items")
        else:
            lines.append(f"{feed['name']}: failed, {feed['error']}")
    for newsletter in snapshot.get("newsletters", []):
        if newsletter["status"] != "ok":
            lines.append(f"{newsletter['name']}: failed, {newsletter['error']}")
        elif newsletter["page"] is None:
            lines.append(f"{newsletter['name']}: none found among the site's newest pages")
        else:
            page = newsletter["page"]
            freshness = "new" if page.get("new") else "shown in an earlier report"
            lines.append(f"{newsletter['name']}: {page['title']}, {freshness}")
    crypto = snapshot.get("crypto")
    if crypto is not None:
        if crypto["status"] == "ok":
            lines.append(f"Coin prices: {len(crypto['prices'])} coins")
        else:
            lines.append(f"Coin prices: failed, {crypto['error']}")
    rates = snapshot.get("exchange_rates")
    if rates is not None:
        if rates["status"] == "ok":
            newest = rates["days"][0]["date"]
            line = f"Exchange rates: {len(rates['days'])} days, newest {newest}"
            if "missing_pairs" in rates:
                line += ", not published: " + ", ".join(rates["missing_pairs"])
            lines.append(line)
        else:
            lines.append(f"Exchange rates: failed, {rates['error']}")
    watchlist = snapshot.get("watchlist")
    if watchlist is not None:
        if watchlist["status"] == "skipped":
            lines.append(f"Watchlist: skipped, {watchlist['error']}")
        else:
            for entry in watchlist["series"]:
                if entry["status"] == "ok":
                    lines.append(f"Watchlist {entry['symbol']}: {len(entry['points'])} days")
                else:
                    lines.append(f"Watchlist {entry['symbol']}: failed, {entry['error']}")
    return lines


def collect_step(
        name: str, settings: DigestSettings, now: datetime, *,
        say: Callable[[str], None], sleep: Callable[[float], None] = time.sleep,
) -> tuple[Path, int]:
    """ Collect and save today's snapshot, and return its path and how many sources worked """
    say("Collecting the sources...")
    snapshot = collect_snapshot(name, settings, now=now, sleep=sleep)
    mark_new_newsletters(snapshot, earlier_reports(name, settings, now))
    path = snapshot_path(name, settings, now)
    save_snapshot(snapshot, path)
    for line in describe_snapshot(snapshot):
        say(line)
    worked, failed = count_problems(snapshot)
    if worked == 0:
        # A snapshot with nothing in it would be written up as if it were today's news
        path.unlink(missing_ok=True)
        say(f"No source worked, so nothing was saved. {failed} failed.")
        return path, worked
    say(f"Saved {path}. {worked} sources worked, {failed} failed.")
    return path, worked


def write_step(
        name: str, settings: DigestSettings, snapshot_file: Path, model: str | None, *,
        say: Callable[[str], None], should_cancel: Callable[[], bool] | None = None,
        sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """ Write the report and its web page from a snapshot, and return the page's path """
    snapshot = load_snapshot(snapshot_file)
    if model is None:
        model = choose_model(settings)
    say(f"Writing the report with {model}...")
    report = write_report(name, settings, snapshot, model=model, should_cancel=should_cancel)
    # The report is named after the day its data was collected
    date = datetime.fromisoformat(snapshot["collected_at"]).date().isoformat()
    path = report_path(name, settings, date)
    write_text_safely(report, path)

    stop_if_cancelled(should_cancel)
    say("Looking up charts for what the report mentions...")
    mentions = chart_mentions(report, settings, snapshot, model=model, sleep=sleep)
    if mentions is not None:
        for entry in mentions["series"]:
            say(f"Chart: {entry['label']} ({entry['symbol']})")
        for note in mentions["notes"]:
            say(note)
    # The web page sits next to the Markdown, with the same name
    page_path = path.with_suffix(".html")
    write_text_safely(build_page(report, snapshot, mentions), page_path)
    say(f"Saved {path} and {page_path.name}.")
    return page_path


# How long to wait for systemd-run to start the browser in its own unit
BROWSER_START_SECONDS = 30


def open_in_browser(path: Path) -> bool:
    """ Open a saved page in the default browser, and say whether that could start """
    opener = shutil.which("xdg-open")
    if opener is None:
        return False
    open_command = [opener, path.as_uri()]

    # The digest timer runs inside a systemd service. When the service ends, systemd stops
    # every program it started, so a browser started from here would close before it opened.
    # systemd sets INVOCATION_ID for each service run. In that case, systemd-run starts the
    # browser in a unit of its own, which outlives this service.
    launcher = shutil.which("systemd-run")
    if os.environ.get("INVOCATION_ID") and launcher is not None:
        # KillMode=process keeps the browser running after xdg-open itself exits
        command = [launcher, "--user", "--quiet", "--collect", "--property=KillMode=process", *open_command]
        # Wait for systemd-run, because this service may end right after this function returns
        try:
            result = subprocess.run(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=BROWSER_START_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0

    # The browser's own messages go nowhere, so they can't mix into the terminal app's screen
    subprocess.Popen(
        open_command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True,
    )
    return True
