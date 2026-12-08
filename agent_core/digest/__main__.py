""" Run a digest step from the command line """

# python -m agent_core.digest collect market   saves today's snapshot, without the model
# python -m agent_core.digest write market     writes today's report from that snapshot
# python -m agent_core.digest run market       does both
# python -m agent_core.digest tick market      does the next scheduled step, for the timer
# python -m agent_core.digest install-timer market   turns on the weekday timer
# python -m agent_core.digest remove-timer market    turns it off again
# Each step reads ~/.oceanus/digests/market.toml.
import argparse
from datetime import datetime
from functools import partial
from pathlib import Path
import sys

from agent_core.digest.settings import load_digest_settings
from agent_core.digest.snapshot import snapshot_path
from agent_core.digest.schedule import tick
from agent_core.digest.steps import collect_step, write_step
from agent_core.digest.timer import install_timer, remove_timer
from agent_core.chat_reply import ModelConnectionError
from agent_core.model_client import ModelResponseError


# Each progress line is printed at once, so a long step shows what it's doing
say = partial(print, flush=True)


def collect_or_exit(name: str, settings, now: datetime) -> Path:
    """ Collect today's snapshot, and stop with an error when no source worked """
    path, worked = collect_step(name, settings, now, say=say)
    # Stop with an error only when nothing worked, so a scheduler can tell a dead run apart
    if worked == 0:
        sys.exit(1)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m agent_core.digest")
    steps = parser.add_subparsers(dest="step", required=True)
    for step, help_text in (
        ("collect", "Fetch the digest's sources and save today's snapshot. No model is used."),
        ("write", "Write the report from a snapshot with the model."),
        ("run", "Collect today's snapshot, then write the report."),
        ("tick", "Do the next scheduled step: collect, write when the card is free, or ask."),
        ("install-timer", "Write and turn on the weekday systemd timer for this digest."),
        ("remove-timer", "Turn off the digest's timer and delete its files."),
    ):
        command = steps.add_parser(step, help=help_text)
        command.add_argument("name", help="The digest's name, such as market.")
        command.add_argument("--settings", type=Path, help="Use this settings file instead of ~/.oceanus/digests/<name>.toml.")
        if step in ("write", "run"):
            command.add_argument("--model", help="Write with this model instead of the one in the settings.")
        if step == "write":
            command.add_argument("--snapshot", type=Path, help="Write from this snapshot instead of today's.")
    arguments = parser.parse_args()

    try:
        settings = load_digest_settings(arguments.name, arguments.settings)
    except ValueError as error:
        parser.exit(2, f"{error}\n")

    # The local time, with its time zone, so files and times match the user's day
    now = datetime.now().astimezone()
    try:
        if arguments.step == "tick":
            outcome = tick(arguments.name, settings, now, say=say)
            # A failed step shows as failed in the timer's log
            if outcome in ("failed", "collect failed"):
                sys.exit(1)
        elif arguments.step == "install-timer":
            for path in install_timer(arguments.name, settings.schedule, arguments.settings):
                say(f"Wrote {path}")
            say(f"The timer is on. See it with: systemctl --user list-timers oceanus-digest-{arguments.name}.timer")
        elif arguments.step == "remove-timer":
            for path in remove_timer(arguments.name):
                say(f"Removed {path}")
        elif arguments.step == "collect":
            collect_or_exit(arguments.name, settings, now)
        elif arguments.step == "write":
            snapshot_file = arguments.snapshot or snapshot_path(arguments.name, settings, now)
            write_step(arguments.name, settings, snapshot_file, arguments.model, say=say)
        else:
            snapshot_file = collect_or_exit(arguments.name, settings, now)
            write_step(arguments.name, settings, snapshot_file, arguments.model, say=say)
    # A missing snapshot, an unreachable model or a cut-off report ends the step with a short message
    except (ValueError, ModelResponseError, ModelConnectionError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("Stopped. Nothing more was saved.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
