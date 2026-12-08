""" Run a digest step from the command line """

# python -m agent_core.digest collect market   saves today's snapshot, without the model
# python -m agent_core.digest write market     writes today's report from that snapshot
# python -m agent_core.digest run market       does both
# Each step reads ~/.oceanus/digests/market.toml.
import argparse
from datetime import datetime
from pathlib import Path
import sys

from agent_core.digest.settings import DigestSettings, load_digest_settings
from agent_core.digest.snapshot import (
    collect_snapshot, count_problems, load_snapshot, save_snapshot, snapshot_path, write_text_safely,
)
from agent_core.digest.mentions import chart_mentions
from agent_core.digest.page import build_page
from agent_core.digest.writer import choose_model, report_path, write_report
from agent_core.chat_reply import ModelConnectionError
from agent_core.model_client import ModelResponseError


def describe_snapshot(snapshot: dict) -> list[str]:
    """ Return one line per source, saying what it gave """
    lines = []
    for feed in snapshot["feeds"]:
        if feed["status"] == "ok":
            lines.append(f"{feed['name']}: {len(feed['items'])} items")
        else:
            lines.append(f"{feed['name']}: failed, {feed['error']}")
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


def run_collect(name: str, settings: DigestSettings, now: datetime) -> Path:
    """ Collect and save today's snapshot, and print what each source gave """
    snapshot = collect_snapshot(name, settings, now=now)
    path = snapshot_path(name, settings, now)
    save_snapshot(snapshot, path)
    for line in describe_snapshot(snapshot):
        print(line)
    worked, failed = count_problems(snapshot)
    print(f"Saved {path}. {worked} sources worked, {failed} failed.")
    # Stop with an error only when nothing worked, so a scheduler can tell a dead run apart
    if worked == 0:
        sys.exit(1)
    return path


def run_write(name: str, settings: DigestSettings, snapshot_file: Path, model: str | None) -> Path:
    """ Write and save the report from a snapshot """
    snapshot = load_snapshot(snapshot_file)
    if model is None:
        model = choose_model(settings)
    print(f"Writing the report with {model}...", flush=True)
    report = write_report(name, settings, snapshot, model=model)
    # The report is named after the day its data was collected
    date = datetime.fromisoformat(snapshot["collected_at"]).date().isoformat()
    path = report_path(name, settings, date)
    write_text_safely(report, path)
    print("Looking up charts for what the report mentions...", flush=True)
    mentions = chart_mentions(report, settings, snapshot, model=model)
    if mentions is not None:
        for entry in mentions["series"]:
            print(f"Chart: {entry['label']} ({entry['symbol']})")
        for note in mentions["notes"]:
            print(note)
    # The web page sits next to the Markdown, with the same name
    page_path = path.with_suffix(".html")
    write_text_safely(build_page(report, snapshot, mentions), page_path)
    print(f"Saved {path} and {page_path.name}.")
    return page_path


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m agent_core.digest")
    steps = parser.add_subparsers(dest="step", required=True)
    for step, help_text in (
        ("collect", "Fetch the digest's sources and save today's snapshot. No model is used."),
        ("write", "Write the report from a snapshot with the model."),
        ("run", "Collect today's snapshot, then write the report."),
    ):
        command = steps.add_parser(step, help=help_text)
        command.add_argument("name", help="The digest's name, such as market.")
        command.add_argument("--settings", type=Path, help="Use this settings file instead of ~/.oceanus/digests/<name>.toml.")
        if step != "collect":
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
        if arguments.step == "collect":
            run_collect(arguments.name, settings, now)
        elif arguments.step == "write":
            snapshot_file = arguments.snapshot or snapshot_path(arguments.name, settings, now)
            run_write(arguments.name, settings, snapshot_file, arguments.model)
        else:
            snapshot_file = run_collect(arguments.name, settings, now)
            run_write(arguments.name, settings, snapshot_file, arguments.model)
    # A missing snapshot, an unreachable model or a cut-off report ends the step with a short message
    except (ValueError, ModelResponseError, ModelConnectionError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("Stopped. Nothing more was saved.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
