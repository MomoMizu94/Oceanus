""" Install the systemd user timer that runs a digest on weekday evenings """

# systemd is Linux's service manager. A user timer starts a user service at set times,
# with no program of ours left running in between.
# The timer starts the service at the collect time, then every 5 minutes until the ask time.
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
import subprocess
import sys

from agent_core.digest.schedule import clock_time
from agent_core.digest.settings import ScheduleSettings


STEP_MINUTES = 5
# The repository's top folder, so the service can import agent_core
REPOSITORY = Path(__file__).resolve().parents[2]
# Keys such as TWELVE_DATA_API_KEY, one NAME=value per line. The dash makes the file optional.
KEY_FILE = "-%h/.config/oceanus/keys.env"


def unit_folder() -> Path:
    """ Return the folder where systemd looks for the user's own units """
    return Path.home() / ".config" / "systemd" / "user"


def unit_name(name: str) -> str:
    """ Return the unit name for a digest, such as oceanus-digest-market """
    return f"oceanus-digest-{name}"


def run_times(schedule: ScheduleSettings) -> list[str]:
    """ Return each "HH:MM" the timer fires: the collect time, then every 5 minutes up to the ask time """
    times = [schedule.collect_at]
    # Any date works here. Only the time of day is used.
    current = datetime.combine(datetime(2000, 1, 3), clock_time(schedule.write_from))
    last = datetime.combine(datetime(2000, 1, 3), clock_time(schedule.ask_at))
    while current <= last:
        text = current.strftime("%H:%M")
        if text not in times:
            times.append(text)
        current += timedelta(minutes=STEP_MINUTES)
    # An ask time between two steps, such as 21:02, still gets its own run
    if schedule.ask_at not in times:
        times.append(schedule.ask_at)
    return times


def calendar_lines(times: list[str]) -> list[str]:
    """ Group the times by hour into systemd calendar lines, such as "Mon..Fri 18:00,05,10" """
    minutes_by_hour = {}
    for text in times:
        hour, minute = text.split(":")
        minutes_by_hour.setdefault(hour, []).append(minute)
    lines = []
    for hour, minutes in minutes_by_hour.items():
        lines.append(f"OnCalendar=Mon..Fri {hour}:{','.join(minutes)}")
    return lines


def unit_texts(name: str, schedule: ScheduleSettings, settings_file: Path | None = None) -> tuple[str, str]:
    """ Return the service and timer files for a digest """
    command = f'"{sys.executable}" -m agent_core.digest tick {name}'
    # A settings file given to install-timer is the one every run reads
    if settings_file is not None:
        command += f' --settings "{settings_file.expanduser().resolve()}"'
    service = "\n".join([
        "[Unit]",
        f"Description=Oceanus {name} digest: collect, write and notify",
        "",
        "[Service]",
        "Type=oneshot",
        f"WorkingDirectory={REPOSITORY}",
        f"EnvironmentFile={KEY_FILE}",
        # The interpreter that installed the timer, so the same packages are used
        f"ExecStart={command}",
        "",
    ])
    timer = "\n".join([
        "[Unit]",
        f"Description=Weekday schedule for the Oceanus {name} digest",
        "",
        "[Timer]",
        *calendar_lines(run_times(schedule)),
        # A run missed while the computer was off happens when it next starts
        "Persistent=true",
        "AccuracySec=30s",
        "",
        "[Install]",
        "WantedBy=timers.target",
        "",
    ])
    return service, timer


def install_timer(
        name: str, schedule: ScheduleSettings, settings_file: Path | None = None, *,
        run: Callable = subprocess.run,
) -> list[Path]:
    """ Write the service and timer files, then turn the timer on """
    folder = unit_folder()
    folder.mkdir(parents=True, exist_ok=True)
    service, timer = unit_texts(name, schedule, settings_file)
    service_path = folder / f"{unit_name(name)}.service"
    timer_path = folder / f"{unit_name(name)}.timer"
    service_path.write_text(service, encoding="utf-8")
    timer_path.write_text(timer, encoding="utf-8")
    run(["systemctl", "--user", "daemon-reload"], check=True)
    run(["systemctl", "--user", "enable", "--now", timer_path.name], check=True)
    return [service_path, timer_path]


def remove_timer(name: str, *, run: Callable = subprocess.run) -> list[Path]:
    """ Turn the timer off and delete both files """
    folder = unit_folder()
    timer_path = folder / f"{unit_name(name)}.timer"
    service_path = folder / f"{unit_name(name)}.service"
    run(["systemctl", "--user", "disable", "--now", timer_path.name], check=False)
    removed = []
    for path in (timer_path, service_path):
        if path.exists():
            path.unlink()
            removed.append(path)
    run(["systemctl", "--user", "daemon-reload"], check=True)
    return removed
