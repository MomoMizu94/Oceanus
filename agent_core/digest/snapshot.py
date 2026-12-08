""" Collect one digest's news and prices into a dated snapshot file """

# The snapshot is plain JSON. It records what every source said at collection time,
# including the sources that failed, so the report can say how fresh and complete it is.
from collections.abc import Callable
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import tempfile

from agent_core.digest.settings import DigestSettings
from agent_core.digest.sources import (
    ECB_RATES_URL, crypto_price_url, download, parse_crypto_prices, parse_exchange_rates, parse_feed,
)


MONDAY = 0
# On Mondays the news reaches back over the weekend: Friday evening to Monday evening
WEEKEND_EXTRA_HOURS = 48


def news_cutoff(now: datetime, max_age_hours: int) -> datetime:
    """ Return the time before which news is left out """
    hours = max_age_hours
    if now.weekday() == MONDAY:
        hours += WEEKEND_EXTRA_HOURS
    return now - timedelta(hours=hours)


def collect_snapshot(
        name: str, settings: DigestSettings, *, now: datetime,
        fetch: Callable[[str], bytes] = download,
) -> dict:
    """ Fetch every source in the settings and return the snapshot """
    # now must carry a time zone, so the times in the snapshot are unambiguous.
    # fetch is replaceable, so checks can run without the network.
    if now.tzinfo is None:
        raise ValueError("now must include a time zone")
    cutoff = news_cutoff(now, settings.max_age_hours)

    feeds = []
    for feed in settings.feeds:
        result = {"name": feed.name, "group": feed.group, "url": feed.url}
        try:
            data = fetch(feed.url)
            result["items"] = parse_feed(data, max_items=feed.max_items, newer_than=cutoff)
            result["status"] = "ok"
        except ValueError as error:
            # One broken feed shouldn't stop the others
            result["status"] = "failed"
            result["error"] = str(error)
        feeds.append(result)

    snapshot = {
        "digest": name,
        "title": settings.title,
        "collected_at": now.isoformat(timespec="seconds"),
        "news_since": cutoff.isoformat(timespec="seconds"),
        "feeds": feeds,
    }

    if settings.crypto is not None:
        crypto = {"source": "CoinGecko"}
        try:
            url = crypto_price_url(settings.crypto.coins, settings.crypto.vs_currencies)
            crypto["prices"] = parse_crypto_prices(
                fetch(url), coins=settings.crypto.coins, vs_currencies=settings.crypto.vs_currencies,
            )
            crypto["status"] = "ok"
        except ValueError as error:
            crypto["status"] = "failed"
            crypto["error"] = str(error)
        snapshot["crypto"] = crypto

    if settings.exchange_rates is not None:
        rates = {
            "source": "European Central Bank reference rates",
            "note": "Daily rates. Pairs without the euro are worked out from two euro rates.",
        }
        try:
            pairs = settings.exchange_rates.pairs
            rates["days"] = parse_exchange_rates(fetch(ECB_RATES_URL), pairs=pairs, days=settings.exchange_rates.days)
            # A currency the ECB doesn't publish leaves its pair out
            newest = rates["days"][0]["rates"]
            missing = [pair for pair in pairs if pair not in newest]
            if missing:
                rates["missing_pairs"] = missing
            rates["status"] = "ok"
        except ValueError as error:
            rates["status"] = "failed"
            rates["error"] = str(error)
        snapshot["exchange_rates"] = rates

    return snapshot


def snapshot_path(name: str, settings: DigestSettings, now: datetime) -> Path:
    """ Return where today's snapshot of this digest is saved """
    return settings.output_path() / "snapshots" / f"{name}-{now.date().isoformat()}.json"


def save_snapshot(snapshot: dict, path: Path) -> None:
    """ Write the snapshot, so a half-written file never replaces a whole one """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(snapshot, indent=2, ensure_ascii=False)
    # Write to a temporary file in the same folder, then swap it in with one rename
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".snapshot-", suffix=".json")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def count_problems(snapshot: dict) -> tuple[int, int]:
    """ Return how many sources worked and how many failed """
    worked = 0
    failed = 0
    sources = list(snapshot["feeds"])
    for key in ("crypto", "exchange_rates"):
        if key in snapshot:
            sources.append(snapshot[key])
    for source in sources:
        if source["status"] == "ok":
            worked += 1
        else:
            failed += 1
    return worked, failed
