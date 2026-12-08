""" Collect one digest's news and prices into a dated snapshot file """

# The snapshot is plain JSON. It records what every source said at collection time,
# including the sources that failed, so the report can say how fresh and complete it is.
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import tempfile
import time

from agent_core.digest.settings import DigestSettings
from agent_core.digest.sources import (
    ECB_RATES_URL, TWELVE_DATA_KEY_VARIABLE, TWELVE_DATA_REQUESTS_PER_MINUTE, crypto_price_url, download,
    parse_crypto_prices, parse_exchange_rates, parse_feed, parse_time_series, time_series_url,
    twelve_data_headers,
)


MONDAY = 0
# On Mondays the news reaches back over the weekend: Friday evening to Monday evening
WEEKEND_EXTRA_HOURS = 48
# A little over a minute, so the next requests fall in a new minute of Twelve Data's limit
RATE_LIMIT_PAUSE_SECONDS = 62


def news_cutoff(now: datetime, max_age_hours: int) -> datetime:
    """ Return the time before which news is left out """
    hours = max_age_hours
    if now.weekday() == MONDAY:
        hours += WEEKEND_EXTRA_HOURS
    return now - timedelta(hours=hours)


class MinuteLimit:
    """ Keep requests to Twelve Data within its limit of 8 a minute """

    def __init__(self, sleep: Callable[[float], None]):
        self.sleep = sleep
        self.requests = 0

    def before_request(self) -> None:
        """ Wait for the next minute when this minute's 8 requests are used """
        if self.requests and self.requests % TWELVE_DATA_REQUESTS_PER_MINUTE == 0:
            self.sleep(RATE_LIMIT_PAUSE_SECONDS)
        self.requests += 1


def fetch_price_series(symbol: str, label: str, days: int, *, key: str, fetch: Callable[..., bytes]) -> dict:
    """ Fetch one symbol's daily prices, and say why when there are none """
    entry = {"symbol": symbol, "label": label}
    try:
        data = fetch(time_series_url(symbol, days), headers=twelve_data_headers(key), keep_error_answers=True)
        entry.update(parse_time_series(data))
        entry["status"] = "ok"
    except ValueError as error:
        entry["status"] = "failed"
        entry["error"] = str(error)
    return entry


def collect_price_series(
        symbols: list[tuple[str, str]], days: int, *, key: str,
        fetch: Callable[..., bytes], limit: MinuteLimit,
) -> list[dict]:
    """ Fetch daily prices for each (symbol, label), within Twelve Data's minute limit """
    series = []
    for symbol, label in symbols:
        limit.before_request()
        series.append(fetch_price_series(symbol, label, days, key=key, fetch=fetch))
    return series


def collect_watchlist(
        settings: DigestSettings, *, environment: Mapping[str, str],
        fetch: Callable[..., bytes], sleep: Callable[[float], None],
) -> dict:
    """ Fetch the watchlist's prices, or say why they were skipped """
    watchlist = {"source": "Twelve Data"}
    key = environment.get(TWELVE_DATA_KEY_VARIABLE, "").strip()
    if not key:
        watchlist["status"] = "skipped"
        watchlist["error"] = f"{TWELVE_DATA_KEY_VARIABLE} isn't set"
        return watchlist
    symbols = [(item.symbol, item.label) for item in settings.watchlist]
    limit = MinuteLimit(sleep)
    watchlist["series"] = collect_price_series(symbols, settings.chart_days, key=key, fetch=fetch, limit=limit)
    worked = any(entry["status"] == "ok" for entry in watchlist["series"])
    watchlist["status"] = "ok" if worked else "failed"
    if not worked:
        watchlist["error"] = watchlist["series"][0]["error"]
    return watchlist


def collect_snapshot(
        name: str, settings: DigestSettings, *, now: datetime,
        fetch: Callable[..., bytes] = download,
        environment: Mapping[str, str] = os.environ,
        sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """ Fetch every source in the settings and return the snapshot """
    # now must carry a time zone, so the times in the snapshot are unambiguous.
    # fetch, environment and sleep are replaceable, so checks can run without the network.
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

    if settings.watchlist:
        snapshot["watchlist"] = collect_watchlist(settings, environment=environment, fetch=fetch, sleep=sleep)

    return snapshot


def snapshot_path(name: str, settings: DigestSettings, now: datetime) -> Path:
    """ Return where today's snapshot of this digest is saved """
    return settings.output_path() / "snapshots" / f"{name}-{now.date().isoformat()}.json"


def write_text_safely(text: str, path: Path) -> None:
    """ Write a file, so a half-written file never replaces a whole one """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file in the same folder, then swap it in with one rename
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".digest-", suffix=path.suffix)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def save_snapshot(snapshot: dict, path: Path) -> None:
    """ Write the snapshot as JSON """
    write_text_safely(json.dumps(snapshot, indent=2, ensure_ascii=False), path)


def load_snapshot(path: Path) -> dict:
    """ Read a saved snapshot """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"No snapshot at {path}. Run the collect step first.") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} isn't a valid snapshot: {error}") from None


def count_problems(snapshot: dict) -> tuple[int, int]:
    """ Return how many sources worked and how many failed """
    worked = 0
    failed = 0
    sources = list(snapshot["feeds"])
    for key in ("crypto", "exchange_rates", "watchlist"):
        if key in snapshot:
            sources.append(snapshot[key])
    for source in sources:
        if source["status"] == "ok":
            worked += 1
        elif source["status"] == "failed":
            failed += 1
    return worked, failed
