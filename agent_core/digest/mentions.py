""" Chart the companies, funds and coins that a finished report talks about """

# After the report is written, the model lists what the report discusses, with ticker symbols.
# The code then checks each symbol with Twelve Data before charting it, because a model
# can guess a ticker wrong. The chart shows the name Twelve Data gives, not the model's.
from collections.abc import Callable, Mapping
import json
import os
import re
import time

from agent_core.digest.settings import SYMBOL_PATTERN, DigestSettings
from agent_core.digest.snapshot import MinuteLimit, fetch_price_series
from agent_core.digest.sources import (
    TWELVE_DATA_KEY_VARIABLE, download, parse_us_listing, symbol_search_url, twelve_data_headers,
)
from agent_core.chat_reply import ModelConnectionError
from agent_core.model_client import ModelResponseError, call_completion


MENTION_PROMPT = """List the publicly traded companies, funds and coins that this report discusses, with their ticker symbols.

Rules:
    - Only ones the report names. Put the most discussed first. List at most {limit}.
    - Use the symbol of the US listing, such as TSLA for Tesla or NOK for Nokia.
    - For a coin, use its symbol against the US dollar, such as SOL/USD.
    - Leave out anything without a US listing, such as a private company.
    - Leave out these symbols, which already have charts: {excluded}.
    - Leave out indexes, currencies and commodities.
    - Answer with JSON only, such as [{{"name": "Tesla", "symbol": "TSLA"}}]. Answer [] when there are none.
"""

# Words that say nothing about which company a name means
COMMON_NAME_WORDS = {
    "inc", "corp", "corporation", "company", "co", "the", "and", "group", "holdings", "ltd", "plc",
    "class", "fund", "etf", "trust", "sponsored", "adr", "shares", "us", "dollar",
}


def ask_for_mentions(report: str, *, model: str, limit: int, excluded: list[str]) -> str:
    """ Ask the model which companies, funds and coins the report discusses """
    prompt = MENTION_PROMPT.format(limit=limit, excluded=", ".join(excluded) or "none")
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": "BEGIN REPORT\n" + report + "\nEND REPORT"},
    ]
    options = {}
    # A short list needs no thinking. Only local models take this setting.
    if model.startswith("ollama_chat/"):
        options["reasoning"] = False
    response = call_completion(messages, model=model, use_tools=False, **options)
    return response.choices[0].message.content or ""


def parse_mentions(text: str, *, limit: int, excluded: set[str]) -> list[dict]:
    """ Read the model's list, and keep well-formed symbols that aren't charted yet """
    # The model may wrap the JSON in a code block or a sentence, so read from [ to ]
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end < start:
        return []
    try:
        items = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []

    mentions = []
    seen = set(excluded)
    for item in items:
        if not isinstance(item, dict):
            continue
        symbol = str(item.get("symbol", "")).strip().upper()
        name = str(item.get("name", "")).strip()[:60]
        if not SYMBOL_PATTERN.match(symbol) or not name or symbol in seen:
            continue
        seen.add(symbol)
        mentions.append({"symbol": symbol, "name": name})
        if len(mentions) == limit:
            break
    return mentions


def name_words(name: str) -> set[str]:
    """ Return the telling words of a company name, in lower case """
    words = re.findall(r"[a-z0-9]+", name.lower())
    return {word for word in words if len(word) >= 2 and word not in COMMON_NAME_WORDS}


def names_match(model_name: str, symbol: str, listed_name: str) -> bool:
    """ Say whether the model's name fits the company listed under the symbol """
    # "Nokia" matches "Nokia Corporation Sponsored ADR".
    # "Google" doesn't match "Alphabet Inc.", so a guess like that is left out.
    model_words = name_words(model_name)
    listed_words = name_words(listed_name)
    if model_words & listed_words:
        return True
    # The report may use the ticker itself as the name, such as "AMD"
    short_name = model_name.strip().upper()
    if short_name == symbol:
        return True
    # Or the listing's initials: "AMD" for "Advanced Micro Devices Inc."
    initials = ""
    for word in re.findall(r"[a-z0-9]+", listed_name.lower()):
        if word not in COMMON_NAME_WORDS:
            initials += word[0]
    return short_name.lower() == initials


# Endings that only say what kind of company it is, cut from chart titles
COMPANY_ENDINGS = (", Inc.", " Inc.", " Inc", " Corporation", " Corp.", " Holdings", " plc", " N.V.", " Ltd.")


def short_listing_name(name: str) -> str:
    """ Shorten a listed name, so "Coinbase Global Inc. Class A Common Stock" becomes "Coinbase Global" """
    # First the share class, which comes after the company's name.
    # An ADR (American Depositary Receipt) is how a foreign company such as Nokia lists in the US.
    for ending in (" Class ", " Common Stock", " Ordinary Shares", " Sponsored ADR", " ADR"):
        position = name.find(ending)
        if position > 0:
            name = name[:position]
    name = name.strip()
    # Then the company type. "Booking Holdings Inc." loses both endings.
    shortened = True
    while shortened:
        shortened = False
        for ending in COMPANY_ENDINGS:
            if name.endswith(ending) and len(name) > len(ending):
                name = name[:-len(ending)].strip()
                shortened = True
    return name


def chart_mentions(
        report: str, settings: DigestSettings, snapshot: dict, *, model: str,
        environment: Mapping[str, str] = os.environ,
        fetch: Callable[..., bytes] = download,
        sleep: Callable[[float], None] = time.sleep,
        ask: Callable[..., str] = ask_for_mentions,
) -> dict | None:
    """ Return price charts for what the report mentions, or None when they're turned off """
    # fetch, sleep and ask are replaceable, so checks can run without the network or a model
    key = environment.get(TWELVE_DATA_KEY_VARIABLE, "").strip()
    if settings.mention_charts == 0 or not key:
        return None

    # Symbols on the watchlist already have a chart
    excluded = []
    watchlist = snapshot.get("watchlist") or {}
    for entry in watchlist.get("series", []):
        excluded.append(entry["symbol"])
    try:
        answer = ask(report, model=model, limit=settings.mention_charts, excluded=excluded)
    # The report is already written, so a failed list only costs these charts
    except (ModelResponseError, ModelConnectionError) as error:
        return {"source": "Twelve Data", "series": [], "notes": [f"No charts for mentioned companies: {error}"]}
    mentions = parse_mentions(answer, limit=settings.mention_charts, excluded=set(excluded))

    series = []
    notes = []
    limit = MinuteLimit(sleep)
    for mention in mentions:
        symbol = mention["symbol"]
        limit.before_request()
        try:
            data = fetch(symbol_search_url(symbol), headers=twelve_data_headers(key), keep_error_answers=True)
            listing = parse_us_listing(data, symbol)
        except ValueError as error:
            notes.append(f"No chart for {mention['name']} ({symbol}): {error}.")
            continue
        if not names_match(mention["name"], symbol, listing["name"]):
            # Names such as "Alphabet Inc." end in a period already
            listed_name = listing["name"].rstrip(".")
            notes.append(f"No chart for {mention['name']}: the symbol {symbol} belongs to {listed_name}.")
            continue
        limit.before_request()
        entry = fetch_price_series(symbol, short_listing_name(listing["name"]), settings.chart_days, key=key, fetch=fetch)
        if entry["status"] == "ok":
            series.append(entry)
        else:
            notes.append(f"No chart for {listing['name']} ({symbol}): {entry['error']}.")
    return {"source": "Twelve Data", "series": series, "notes": notes}
