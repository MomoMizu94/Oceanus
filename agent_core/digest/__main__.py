""" Run a digest step from the command line """

# python -m agent_core.digest collect market
#     reads ~/.oceanus/digests/market.toml and saves today's snapshot
import argparse
from datetime import datetime
from pathlib import Path
import sys

from agent_core.digest.settings import load_digest_settings
from agent_core.digest.snapshot import collect_snapshot, count_problems, save_snapshot, snapshot_path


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
            lines.append(f"Crypto prices: {len(crypto['prices'])} coins")
        else:
            lines.append(f"Crypto prices: failed, {crypto['error']}")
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
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m agent_core.digest")
    steps = parser.add_subparsers(dest="step", required=True)
    collect = steps.add_parser("collect", help="Fetch the digest's sources and save today's snapshot.")
    collect.add_argument("name", help="The digest's name, such as market.")
    collect.add_argument("--settings", type=Path, help="Use this settings file instead of ~/.oceanus/digests/<name>.toml.")
    arguments = parser.parse_args()

    try:
        settings = load_digest_settings(arguments.name, arguments.settings)
    except ValueError as error:
        parser.exit(2, f"{error}\n")

    # The local time, with its time zone, so the snapshot says when it was taken
    now = datetime.now().astimezone()
    snapshot = collect_snapshot(arguments.name, settings, now=now)
    path = snapshot_path(arguments.name, settings, now)
    save_snapshot(snapshot, path)

    for line in describe_snapshot(snapshot):
        print(line)
    worked, failed = count_problems(snapshot)
    print(f"Saved {path}. {worked} sources worked, {failed} failed.")
    # Exit with an error only when nothing worked, so a scheduler can tell a dead run apart
    if worked == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
