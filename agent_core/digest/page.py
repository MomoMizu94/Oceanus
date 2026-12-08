""" Turn a digest's report and its data into one web page with charts """

# The page is a single HTML file that loads nothing from the internet.
# The report text comes from the model's Markdown, with raw HTML switched off.
# The charts come from the snapshot's numbers, drawn here as SVG, never by the model.
from html import escape
import json

from agent_core.report_markdown import parse_report_markdown


CHART_WIDTH = 300
CHART_HEIGHT = 90
CHART_PADDING = 6

# The browser may load nothing from other addresses. Inline styles and the one inline
# script below are allowed, so the page works offline and can't be used to track reading.
CONTENT_POLICY = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:"

STYLE = """
:root { color-scheme: light dark; --text: #1d1f23; --muted: #626873; --card: #f4f5f7;
        --line: #d9dce1; --up: #1a7f4b; --down: #c0392b; --accent: #2f5fd0; }
@media (prefers-color-scheme: dark) {
  :root { --text: #e6e8eb; --muted: #9aa1ac; --card: #1c1f24; --line: #333842;
          --up: #3ccf7f; --down: #ff6b5e; --accent: #7aa2ff; } }
body { margin: 0; background: Canvas; color: var(--text);
       font: 16px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 1.7rem; margin: 0 0 4px; }
h3 { font-size: 1.05rem; margin: 24px 0 10px; }
h2 { font-size: 1.25rem; margin: 36px 0 10px; padding-bottom: 4px; border-bottom: 1px solid var(--line); }
a { color: var(--accent); }
.subtitle { color: var(--muted); margin: 0 0 24px; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; align-items: start; }
.card { background: var(--card); border-radius: 10px; padding: 12px 14px 8px; }
.card .label { font-weight: 600; }
.card .source { color: var(--muted); font-size: 0.8rem; }
.card .value { font-size: 1.3rem; font-variant-numeric: tabular-nums; }
.card .change { font-size: 0.9rem; font-variant-numeric: tabular-nums; }
.card .readout { color: var(--muted); font-size: 0.8rem; min-height: 1.3em; font-variant-numeric: tabular-nums; }
.up { color: var(--up); }
.down { color: var(--down); }
svg.chart { width: 100%; height: 90px; display: block; cursor: crosshair; }
svg.chart .area { opacity: 0.12; }
svg.chart .marker { display: none; }
.note { color: var(--muted); font-size: 0.9rem; }
.report table { border-collapse: collapse; }
.report td, .report th { border: 1px solid var(--line); padding: 4px 8px; }
"""

# Shows the price under the mouse on each chart. The points come from the chart's data-points.
SCRIPT = """
for (const card of document.querySelectorAll(".card[data-points]")) {
  const svg = card.querySelector("svg");
  const marker = svg.querySelector(".marker");
  const readout = card.querySelector(".readout");
  const points = JSON.parse(card.dataset.points);
  const resting = readout.textContent;
  svg.addEventListener("mousemove", (event) => {
    const box = svg.getBoundingClientRect();
    const share = (event.clientX - box.left) / box.width;
    const index = Math.max(0, Math.min(points.length - 1, Math.round(share * (points.length - 1))));
    const [date, value, x, y] = points[index];
    marker.setAttribute("cx", x);
    marker.setAttribute("cy", y);
    marker.style.display = "block";
    readout.textContent = date + ": " + value;
  });
  svg.addEventListener("mouseleave", () => {
    marker.style.display = "none";
    readout.textContent = resting;
  });
}
"""


def percent_change(old: float, new: float) -> float | None:
    """ Return the change from old to new in percent, or None when old is zero """
    if old == 0:
        return None
    return (new - old) / old * 100


def series_changes(points: list[list]) -> dict:
    """ Return the newest value and its changes over one day and the whole period """
    newest_date, newest = points[-1]
    first_date, first = points[0]
    changes = {"newest": newest, "newest_date": newest_date, "first_date": first_date,
               "day": None, "period": percent_change(first, newest)}
    if len(points) > 1:
        changes["day"] = percent_change(points[-2][1], newest)
    return changes


def format_number(value: float) -> str:
    """ Show a price with a sensible number of decimals """
    size = abs(value)
    if size >= 1000:
        return f"{value:,.0f}"
    if size >= 10:
        return f"{value:,.2f}"
    return f"{value:.4f}"


def format_change(change: float | None, label: str) -> str:
    """ Return a colored change such as "+1.25% today" as HTML """
    if change is None:
        return ""
    direction = "up" if change >= 0 else "down"
    return f'<span class="{direction}">{change:+.2f}% {escape(label)}</span>'


def chart_points(points: list[list]) -> list[list]:
    """ Place each (date, value) inside the chart, and return [date, shown value, x, y] """
    values = [value for _, value in points]
    low = min(values)
    high = max(values)
    # A flat line still needs a height to divide by
    if high == low:
        high = low + 1
    inner_width = CHART_WIDTH - 2 * CHART_PADDING
    inner_height = CHART_HEIGHT - 2 * CHART_PADDING
    placed = []
    for index, (date, value) in enumerate(points):
        if len(points) == 1:
            x = CHART_WIDTH / 2
        else:
            x = CHART_PADDING + index * inner_width / (len(points) - 1)
        y = CHART_PADDING + (high - value) / (high - low) * inner_height
        placed.append([date, format_number(value), round(x, 1), round(y, 1)])
    return placed


def chart_svg(placed: list[list], rising: bool) -> str:
    """ Draw one price line with a light area under it """
    color = "var(--up)" if rising else "var(--down)"
    line = " ".join(f"{x},{y}" for _, _, x, y in placed)
    first_x = placed[0][2]
    last_x = placed[-1][2]
    bottom = CHART_HEIGHT - CHART_PADDING
    area = f"{first_x},{bottom} {line} {last_x},{bottom}"
    return (
        f'<svg class="chart" viewBox="0 0 {CHART_WIDTH} {CHART_HEIGHT}" preserveAspectRatio="none" role="img">'
        f'<polygon class="area" points="{area}" fill="{color}"/>'
        f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" vector-effect="non-scaling-stroke"/>'
        f'<circle class="marker" r="3.5" fill="{color}"/>'
        "</svg>"
    )


def chart_card(label: str, source: str, points: list[list]) -> str:
    """ Return one card with the newest value, its changes and a hover chart """
    changes = series_changes(points)
    placed = chart_points(points)
    rising = changes["period"] is None or changes["period"] >= 0
    days = len(points)
    change_lines = " · ".join(part for part in (
        format_change(changes["day"], "1d"),
        format_change(changes["period"], f"{days}d"),
    ) if part)
    resting = f"Newest: {changes['newest_date']}"
    data = escape(json.dumps(placed), quote=True)
    return (
        f'<div class="card" data-points="{data}">'
        f'<div class="label">{escape(label)}</div>'
        f'<div class="source">{escape(source)}</div>'
        f'<div class="value">{escape(format_number(changes["newest"]))}</div>'
        f'<div class="change">{change_lines}</div>'
        f"{chart_svg(placed, rising)}"
        f'<div class="readout">{escape(resting)}</div>'
        "</div>"
    )


def value_card(label: str, source: str, value: str, change_html: str) -> str:
    """ Return a card with a value and no chart, for data without a history """
    return (
        '<div class="card">'
        f'<div class="label">{escape(label)}</div>'
        f'<div class="source">{escape(source)}</div>'
        f'<div class="value">{escape(value)}</div>'
        f'<div class="change">{change_html}</div>'
        "</div>"
    )


def build_cards(snapshot: dict) -> tuple[list[str], list[str]]:
    """ Return the chart cards and notes about data that's missing """
    cards = []
    notes = []

    watchlist = snapshot.get("watchlist")
    if watchlist is not None:
        if watchlist["status"] == "skipped":
            notes.append(f"Watchlist charts skipped: {watchlist['error']}.")
        for entry in watchlist.get("series", []):
            if entry["status"] == "ok":
                cards.append(chart_card(entry["label"], f"{entry['symbol']} · Twelve Data", entry["points"]))
            else:
                notes.append(f"{entry['label']}: no prices today ({entry['error']}).")

    rates = snapshot.get("exchange_rates")
    if rates is not None and rates["status"] == "ok":
        # The ECB lists the newest day first, and the charts go left to right in time
        days = list(reversed(rates["days"]))
        for pair in rates["days"][0]["rates"]:
            points = [[day["date"], day["rates"][pair]] for day in days if pair in day["rates"]]
            if points:
                cards.append(chart_card(pair, "ECB reference rate", points))

    crypto = snapshot.get("crypto")
    if crypto is not None and crypto["status"] == "ok":
        for coin in crypto["prices"]:
            if coin.get("missing") or "usd" not in coin["price"]:
                continue
            change = coin["change_24h_percent"].get("usd")
            cards.append(value_card(
                coin["coin"].capitalize(), "CoinGecko, USD",
                format_number(coin["price"]["usd"]), format_change(change, "24h"),
            ))
    return cards, notes


def mention_cards(mentions: dict | None) -> tuple[list[str], list[str]]:
    """ Return cards for what the report mentions, and notes about symbols left out """
    if mentions is None:
        return [], []
    cards = []
    for entry in mentions["series"]:
        cards.append(chart_card(entry["label"], f"{entry['symbol']} · Twelve Data", entry["points"]))
    return cards, list(mentions["notes"])


def render_report_body(report_markdown: str) -> str:
    """ Turn the report's Markdown into HTML, with links that open in a new tab """
    # Bare web addresses stay plain text. Only [text](address) links were checked
    # against the collected news, so only those become clickable.
    parser, tokens, environment = parse_report_markdown(report_markdown, linkify=False)

    def mark_links(items) -> None:
        for token in items:
            if token.type == "link_open":
                token.attrSet("target", "_blank")
                # The opened page can't reach back into this one
                token.attrSet("rel", "noopener noreferrer")
            if token.children:
                mark_links(token.children)

    mark_links(tokens)
    return parser.renderer.render(tokens, parser.options, environment)


def build_page(report_markdown: str, snapshot: dict, mentions: dict | None = None) -> str:
    """ Return the whole web page for one report """
    # mentions holds charts for what the report talks about, or None when they're off
    lines = report_markdown.splitlines()
    title = snapshot["title"]
    # The Markdown starts with the title, which the page shows in its own header
    if lines and lines[0].startswith("# "):
        title = lines[0][2:].strip()
        lines = lines[1:]
    body = render_report_body("\n".join(lines))
    cards, notes = build_cards(snapshot)
    mentioned, mention_notes = mention_cards(mentions)

    mention_section = ""
    if mentioned or mention_notes:
        mention_note_html = "".join(f'<p class="note">{escape(note)}</p>' for note in mention_notes)
        mention_section = (
            "<h3>Mentioned in the report</h3>"
            f'<div class="cards">{"".join(mentioned)}</div>{mention_note_html}'
        )

    chart_section = ""
    if cards or notes or mention_section:
        note_html = "".join(f'<p class="note">{escape(note)}</p>' for note in notes)
        chart_section = (
            "<h2>At a glance</h2>"
            f'<div class="cards">{"".join(cards)}</div>{note_html}{mention_section}'
            '<p class="note">Hover over a chart to see each day. 1d is the change from the day before. '
            "A number of days such as 30d is the change over the whole chart. Stock and fund prices "
            "come from Twelve Data, exchange rates from the European Central Bank.</p>"
        )

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{CONTENT_POLICY}">'
        '<meta name="referrer" content="no-referrer">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title><style>{STYLE}</style></head><body><main>"
        f"<h1>{escape(title)}</h1>"
        f'<p class="subtitle">Data collected {escape(snapshot["collected_at"][:16].replace("T", " "))}</p>'
        f'{chart_section}<div class="report">{body}</div>'
        f"</main><script>{SCRIPT}</script></body></html>\n"
    )
