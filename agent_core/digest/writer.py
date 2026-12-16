""" Write a digest's report from its snapshot with the local model """

# The model gets one request with no tools: the built-in rules, the user's own
# instructions for this digest, and the snapshot as compact text.
# The code adds what it can do reliably: the title, the footer with the sources,
# and a check that every link in the report came from the snapshot.
from collections.abc import Callable
from datetime import datetime
from importlib.resources import files
from pathlib import Path
import re

from agent_core.digest.page import format_number, series_changes
from agent_core.digest.settings import DigestSettings, settings_folder
from agent_core.model_client import ModelResponseError, call_completion
from agent_core.model_profiles import OLLAMA_PREFIX, TESTED_PROFILES, preferred_startup_model, read_user_profiles


# Markdown links such as [text](L12) or [text](https://example.com/page)
MARKDOWN_LINK = re.compile(r"\[([^\]\n]+)\]\((\S+?)\)")
# A link id written on its own, such as [L12], with no (address) after it
BARE_LINK_ID = re.compile(r" ?\[(L\d+)\](?!\()")


def load_writer_prompt() -> str:
    """ Return the built-in rules every report follows """
    return files("agent_core.digest").joinpath("writer_prompt.md").read_text(encoding="utf-8")


def load_user_instructions(name: str) -> str:
    """ Return the user's own instructions for this digest, or an empty text """
    # They live next to the settings, such as ~/.oceanus/digests/market.md
    path = settings_folder() / f"{name}.md"
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def choose_model(settings: DigestSettings) -> str:
    """ Return the settings' model, or the local model marked as preferred """
    if settings.model:
        return settings.model
    # Look through the tested profiles and the user's own, never a cloud model
    names = list(TESTED_PROFILES) + list(read_user_profiles())
    candidates = [OLLAMA_PREFIX + name for name in names]
    model = preferred_startup_model(candidates)
    if model is None:
        raise ValueError("No model to write with. Set model in the digest's settings file.")
    return model


def local_time(text: str, zone) -> str:
    """ Turn an ISO time from the snapshot into a short local time, such as "Dec 08 14:20" """
    return datetime.fromisoformat(text).astimezone(zone).strftime("%b %d %H:%M")


def render_data_tables(snapshot: dict) -> list[str]:
    """ Return the crypto prices and exchange rates as Markdown tables """
    lines = []
    crypto = snapshot.get("crypto")
    if crypto is not None and crypto["status"] == "ok":
        lines.append("## Data: coin prices from CoinGecko")
        lines.append("| Coin | Prices | 24-hour change |")
        lines.append("| --- | --- | --- |")
        for coin in crypto["prices"]:
            if coin.get("missing"):
                lines.append(f"| {coin['coin']} | not found | |")
                continue
            prices = ", ".join(f"{value} {currency.upper()}" for currency, value in coin["price"].items())
            changes = ", ".join(f"{value:+.2f}% in {currency.upper()}" for currency, value in coin["change_24h_percent"].items())
            lines.append(f"| {coin['coin']} | {prices} | {changes} |")
        lines.append("")

    rates = snapshot.get("exchange_rates")
    if rates is not None and rates["status"] == "ok":
        pairs = list(rates["days"][0]["rates"])
        lines.append("## Data: exchange rates from the European Central Bank, newest day first")
        lines.append("Daily reference rates. Each rate is the price of one unit of the first currency in the second.")
        lines.append("| Date | " + " | ".join(pairs) + " |")
        lines.append("| --- |" + " --- |" * len(pairs))
        for day in rates["days"]:
            values = [str(day["rates"].get(pair, "")) for pair in pairs]
            lines.append(f"| {day['date']} | " + " | ".join(values) + " |")
        lines.append("")

    watchlist = snapshot.get("watchlist")
    if watchlist is not None and watchlist["status"] == "ok":
        lines.append("## Data: daily prices from Twelve Data")
        lines.append("Funds such as SPY stand in for the index they follow. The newest day may still be trading.")
        lines.append("| Asset | Symbol | Newest price | Date | Change from the day before | Change over the period |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for entry in watchlist["series"]:
            if entry["status"] != "ok":
                continue
            changes = series_changes(entry["points"])
            day = "" if changes["day"] is None else f"{changes['day']:+.2f}%"
            period = "" if changes["period"] is None else f"{changes['period']:+.2f}% since {changes['first_date']}"
            # Rounded like the page's cards, so the report and the charts show the same price
            price = format_number(changes["newest"])
            lines.append(
                f"| {entry['label']} | {entry['symbol']} | {price} {entry.get('currency') or ''} "
                f"| {changes['newest_date']} | {day} | {period} |"
            )
        lines.append("")
    return lines


def number_links(snapshot: dict) -> dict[str, str]:
    """ Give each news link a short id, such as L12, and return the ids with their links """
    # The model writes the short id instead of copying a long web address.
    # Long addresses were copied with small mistakes, which broke the links.
    links = []
    for feed in snapshot["feeds"]:
        for item in feed.get("items", []):
            links.append(item["link"])
    # The newsletters come after the news, so the news ids stay the same as before
    for newsletter in snapshot.get("newsletters", []):
        page = newsletter.get("page")
        if page is not None:
            links.append(page["link"])

    links_by_id = {}
    ids_by_link = {}
    for link in links:
        if link and link not in ids_by_link:
            link_id = f"L{len(links_by_id) + 1}"
            links_by_id[link_id] = link
            ids_by_link[link] = link_id
    return links_by_id


def render_snapshot(snapshot: dict, links_by_id: dict[str, str]) -> str:
    """ Turn the snapshot into compact text for the model """
    # Plain lists and tables use far fewer tokens than the JSON file
    ids_by_link = {link: link_id for link_id, link in links_by_id.items()}
    collected = datetime.fromisoformat(snapshot["collected_at"])
    zone = collected.tzinfo
    lines = [
        f"Snapshot collected {collected.strftime('%A %b %d %Y %H:%M')} local time.",
        f"News published since {local_time(snapshot['news_since'], zone)}.",
        "",
    ]
    lines.extend(render_data_tables(snapshot))

    failed = [feed["name"] for feed in snapshot["feeds"] if feed["status"] != "ok"]
    for newsletter in snapshot.get("newsletters", []):
        if newsletter["status"] != "ok":
            failed.append(newsletter["name"])
    for key, label in (("crypto", "coin prices"), ("exchange_rates", "exchange rates"), ("watchlist", "watchlist prices")):
        if key in snapshot and snapshot[key]["status"] != "ok":
            failed.append(label)
    if failed:
        lines.append("## Sources that failed today")
        lines.append(", ".join(failed))
        lines.append("")

    lines.append("## News")
    for feed in snapshot["feeds"]:
        if feed["status"] != "ok":
            continue
        lines.append(f"### {feed['name']} (about: {feed['group']})")
        if not feed["items"]:
            lines.append("Nothing new.")
        for item in feed["items"]:
            when = local_time(item["published"], zone) if item["published"] else "no date"
            if item["link"]:
                label = f"[{ids_by_link[item['link']]}]"
            else:
                label = "[no link]"
            entry = f"- {label} {item['title']} | {when}"
            if item["summary"] and item["summary"] != item["title"]:
                entry += f" | {item['summary']}"
            lines.append(entry)
        lines.append("")
    lines.extend(render_newsletters(snapshot, ids_by_link, zone))
    return "\n".join(lines)


def render_newsletters(snapshot: dict, ids_by_link: dict[str, str], zone) -> list[str]:
    """ Return each site's newest newsletter with its whole text """
    newsletters = [entry for entry in snapshot.get("newsletters", []) if entry["status"] == "ok"]
    if not newsletters:
        return []
    lines = ["## Newsletters"]
    for newsletter in newsletters:
        lines.append(f"### {newsletter['name']}")
        page = newsletter["page"]
        if page is None:
            lines.append("No newsletter found.")
            lines.append("")
            continue
        # The writer's rules say how to use a new newsletter and one that was shown before
        if page.get("new"):
            freshness = "new since the last report"
        else:
            freshness = "shown in an earlier report"
        when = local_time(page["published"], zone)
        lines.append(f"[{ids_by_link[page['link']]}] {page['title']} | published {when} | {freshness}")
        lines.append(page["text"])
        lines.append("")
    return lines


def build_messages(snapshot: dict, instructions: str, links_by_id: dict[str, str]) -> list[dict]:
    """ Return the request for the model """
    system = load_writer_prompt()
    if instructions:
        system += "\n" + instructions
    else:
        system += "\nNo instructions were given. Write a short overview of the most important news and data."
    user = (
        "Write today's report from this snapshot.\n\n"
        "BEGIN SNAPSHOT\n" + render_snapshot(snapshot, links_by_id) + "\nEND SNAPSHOT"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def resolve_links(report: str, links_by_id: dict[str, str]) -> tuple[str, int]:
    """ Turn link ids into web links, and remove links that aren't from the snapshot """
    # Returns the report and how many links were removed
    known_links = set(links_by_id.values())
    removed = 0

    def replace(match: re.Match) -> str:
        nonlocal removed
        text, target = match.group(1), match.group(2)
        if target in links_by_id:
            return f"[{text}]({links_by_id[target]})"
        # A model may still copy a full address. It stays only when it's exactly right.
        if target in known_links:
            return match.group(0)
        # The words stay, without the link the model made up
        removed += 1
        return text

    def replace_bare_id(match: re.Match) -> str:
        nonlocal removed
        link_id = match.group(1)
        # The model cited a story by its id alone. It becomes a small "source" link.
        if link_id in links_by_id:
            return f" ([source]({links_by_id[link_id]}))"
        removed += 1
        return ""

    report = MARKDOWN_LINK.sub(replace, report)
    return BARE_LINK_ID.sub(replace_bare_id, report), removed


def report_footer(snapshot: dict, model: str, removed_links: int) -> str:
    """ Return the closing lines that say where the report's facts came from """
    collected = datetime.fromisoformat(snapshot["collected_at"])
    worked = [feed["name"] for feed in snapshot["feeds"] if feed["status"] == "ok"]
    failed = [feed["name"] for feed in snapshot["feeds"] if feed["status"] != "ok"]
    lines = [
        "---",
        f"Data collected {collected.strftime('%Y-%m-%d %H:%M')} local time. Written by {model}.",
        "News: " + (", ".join(worked) if worked else "none") + ".",
    ]
    newsletters = snapshot.get("newsletters", [])
    for newsletter in newsletters:
        if newsletter["status"] != "ok":
            failed.append(newsletter["name"])
    # Like the news line, this names every site that answered, even one without a newsletter
    answered = [entry["name"] for entry in newsletters if entry["status"] == "ok"]
    if answered:
        lines.append("Newsletters: " + ", ".join(answered) + ".")
    if "crypto" in snapshot:
        status = "" if snapshot["crypto"]["status"] == "ok" else " (failed today)"
        lines.append(f"Coin prices: data from CoinGecko{status}.")
    if "exchange_rates" in snapshot:
        status = "" if snapshot["exchange_rates"]["status"] == "ok" else " (failed today)"
        lines.append(f"Exchange rates: European Central Bank daily reference rates{status}.")
    watchlist = snapshot.get("watchlist")
    if watchlist is not None:
        if watchlist["status"] == "ok":
            lines.append("Stock and fund prices: Twelve Data.")
        else:
            lines.append(f"Stock and fund prices: none today ({watchlist['error']}).")
    if failed:
        lines.append("Failed today: " + ", ".join(failed) + ".")
    if removed_links:
        lines.append(f"{removed_links} links that weren't in the collected news were removed.")
    # Two spaces at the line ends keep the lines apart in Markdown viewers
    return "  \n".join(lines) + "\n"


def ask_local_model(messages: list[dict], *, model: str, should_cancel=None, on_delta=None) -> str:
    """ Send the request and return the model's answer """
    response = call_completion(
        messages, model=model, use_tools=False, should_cancel=should_cancel, on_delta=on_delta,
    )
    choice = response.choices[0]
    if choice.finish_reason == "length":
        raise ModelResponseError("The report was cut off at the model's output limit. Nothing was saved.")
    text = (choice.message.content or "").strip()
    if not text:
        raise ModelResponseError("The model returned an empty report. Nothing was saved.")
    return text


def write_report(
        name: str, settings: DigestSettings, snapshot: dict, *, model: str,
        ask: Callable[..., str] = ask_local_model, should_cancel=None, on_delta=None,
) -> str:
    """ Return the finished report in Markdown """
    # ask is replaceable, so checks can run without a model
    links_by_id = number_links(snapshot)
    messages = build_messages(snapshot, load_user_instructions(name), links_by_id)
    body = ask(messages, model=model, should_cancel=should_cancel, on_delta=on_delta)
    body, removed = resolve_links(body, links_by_id)
    collected = datetime.fromisoformat(snapshot["collected_at"])
    title = f"# {settings.title}, {collected.strftime('%A %B %d %Y')}"
    return f"{title}\n\n{body}\n\n{report_footer(snapshot, model, removed)}"


def report_path(name: str, settings: DigestSettings, date: str) -> Path:
    """ Return where the report for a date is saved, such as market-2026-12-08.md """
    return settings.output_path() / f"{name}-{date}.md"
