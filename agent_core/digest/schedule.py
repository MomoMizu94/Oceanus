""" Decide what the scheduled digest does each time its timer fires """

# The timer runs tick() at the collect time, then every 5 minutes until the ask time.
# Each run looks at today's files and does the next missing step:
#     collect the sources, once
#     write the report when the card has room, from the write time on
#     at the ask time, if the card is still busy, ask whether to write anyway
# Files mark what's done, so a run that was missed or cut short is simply redone later.
from collections.abc import Callable
from datetime import datetime, time, timedelta
from pathlib import Path

from agent_core.chat_reply import ModelConnectionError
from agent_core.digest.gpu import card_has_room
from agent_core.digest.notify import NOT_SHOWN, notify
from agent_core.digest.settings import DigestSettings
from agent_core.digest.snapshot import snapshot_path
from agent_core.digest.steps import collect_step, open_in_browser, write_step
from agent_core.digest.writer import choose_model, report_path
from agent_core.model_client import ModelResponseError


SATURDAY = 5
# The "report is ready" notification closes by itself after this long
READY_NOTICE_SECONDS = 3 * 60 * 60


def clock_time(text: str) -> time:
    """ Turn "17:45" into a time of day """
    hours, minutes = text.split(":")
    return time(int(hours), int(minutes))


def skip_marker(name: str, settings: DigestSettings, date: str) -> Path:
    """ Return the file that says the user chose to skip today's report """
    return settings.output_path() / "snapshots" / f"{name}-{date}.skipped"


def failure_marker(name: str, settings: DigestSettings, date: str) -> Path:
    """ Return the file that says writing failed today and the user was told """
    return settings.output_path() / "snapshots" / f"{name}-{date}.failed"


def seconds_until_midnight(now: datetime) -> int:
    """ Return how long the ask may wait before the day is over """
    midnight = datetime.combine(now.date() + timedelta(days=1), time(0, 0), tzinfo=now.tzinfo)
    return max(60, int((midnight - now).total_seconds()))


def ask_to_write_anyway(title: str, reason: str, now: datetime, notify_user: Callable) -> bool:
    """ Ask with a notification that stays on screen, and say whether the user chose to write """
    # Closing the notification without pressing a button counts as "Skip today".
    # When the question can't be shown at all, the report is written, because a slow
    # report is better than one skipped without asking.
    wait = seconds_until_midnight(now)
    answer = notify_user(
        f"{title} is waiting for the graphics card",
        f"The card is still busy ({reason}). Writing now runs part of the model on the "
        "processor, so it takes a few minutes longer.",
        urgency="critical", actions={"write": "Write now", "skip": "Skip today"},
        expire_seconds=wait, wait_seconds=wait + 60,
    )
    return answer in ("write", NOT_SHOWN)


def tick(
        name: str, settings: DigestSettings, now: datetime, *,
        say: Callable[[str], None],
        collect: Callable = collect_step, write: Callable = write_step,
        room: Callable = card_has_room, notify_user: Callable = notify,
        open_page: Callable = open_in_browser,
) -> str:
    """ Do the next step of today's digest, and return a word that says what happened """
    # The steps, the card check, the notifications and the browser are replaceable,
    # so checks can run without the network, a model or a desktop
    schedule = settings.schedule
    if now.weekday() >= SATURDAY:
        say("No digest on weekends.")
        return "weekend"
    if now.time() < clock_time(schedule.collect_at):
        say(f"Too early. Collecting starts at {schedule.collect_at}.")
        return "too early"

    date = now.date().isoformat()
    page = report_path(name, settings, date).with_suffix(".html")
    if page.exists():
        say(f"Today's report is done: {page}")
        return "done"
    if skip_marker(name, settings, date).exists():
        say("You chose to skip today's report.")
        return "skipped"

    snapshot_file = snapshot_path(name, settings, now)
    if not snapshot_file.exists():
        # A computer that was off all evening doesn't collect late at night
        if now.time() >= clock_time(schedule.ask_at):
            say(f"Too late to collect today. Collecting ends at {schedule.ask_at}.")
            return "too late"
        snapshot_file, worked = collect(name, settings, now, say=say)
        # Collecting removes a snapshot where no source worked, so the next run tries again
        if worked == 0:
            say("The next run tries again.")
            return "collect failed"

    if now.time() < clock_time(schedule.write_from):
        say(f"Collected. Writing starts at {schedule.write_from}.")
        return "collected"

    model = settings.model or choose_model(settings)
    has_room, reason = room(schedule.min_free_gpu_gb)
    if not has_room:
        if now.time() < clock_time(schedule.ask_at):
            say(f"Waiting for the graphics card: {reason}.")
            return "waiting"
        if not ask_to_write_anyway(settings.title, reason, now, notify_user):
            skip_marker(name, settings, date).touch()
            say("Skipped today's report.")
            return "declined"
        say(f"Writing anyway: {reason}.")

    try:
        page = write(name, settings, snapshot_file, model, say=say)
    except (ValueError, ModelResponseError, ModelConnectionError) as error:
        say(f"Stopped: {error}")
        # The next run tries again. Only the first failure of the day shows a notification,
        # so a model that stays unreachable doesn't bring a new one every 5 minutes.
        marker = failure_marker(name, settings, date)
        if not marker.exists():
            marker.write_text(f"{error}\n", encoding="utf-8")
            notify_user(
                f"{settings.title} couldn't be written", f"{error} The next run tries again.",
                urgency="critical",
            )
        return "failed"

    # Clicking the notification or its button opens the report
    answer = notify_user(
        f"{settings.title} is ready", f"Saved as {page.name}. Open it to read tonight's report.",
        actions={"open": "Open", "default": "Open"},
        expire_seconds=READY_NOTICE_SECONDS, wait_seconds=READY_NOTICE_SECONDS + 60,
    )
    if answer in ("open", "default"):
        if not open_page(page):
            say(f"Couldn't open {page} in a browser.")
    return "written"
