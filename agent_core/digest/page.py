""" Turn a digest's report and its data into one web page with charts """

# The page is a single HTML file that loads nothing from the internet.
# The report text comes from the model's Markdown, with raw HTML switched off.
# The charts come from the snapshot's numbers, drawn here as SVG, never by the model.
# The fonts are named, not downloaded. A computer without them uses the fallbacks.
from html import escape
import json
import math

from agent_core.report_markdown import parse_report_markdown


SPARK_WIDTH = 84
SPARK_HEIGHT = 28
DETAIL_WIDTH = 320
DETAIL_HEIGHT = 120
CHART_PADDING = 4
# A move smaller than this still draws a short bar, so a quiet day doesn't look dramatic
MIN_BAR_SCALE_PERCENT = 1.0
MINUS = "−"

# The browser may load nothing from other addresses. Inline styles and the one inline
# script below are allowed, so the page works offline and can't be used to track reading.
CONTENT_POLICY = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:"

# The colors are the Nord palette: Polar Night, Snow Storm, Frost and Aurora.
# Bars and chart lines use the palette's own green and red.
# Small text uses lighter or darker shades of the same colors where the originals are too faint to read.
STYLE = """
:root {
  color-scheme: light dark;
  --page: #ECEFF4; --raised: #E5E9F0; --text: #2E3440; --strong: #2E3440; --muted: #4C566A; --rule: #D8DEE9;
  --up: #5A7343; --down: #A8505A; --up-fill: #A3BE8C; --down-fill: #BF616A;
  --link: #526E91; --focus: #5E81AC;
  --display: "Noto Serif Display", "Noto Serif", Georgia, serif;
  --reading: "Noto Serif", Georgia, serif;
  --data: "Adwaita Sans", "Cantarell", "Noto Sans", system-ui, sans-serif;
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #2E3440; --raised: #3B4252; --text: #D8DEE9; --strong: #ECEFF4; --muted: rgb(216 222 233 / 0.64);
    --rule: #434C5E; --up: #A3BE8C; --down: #CF939A; --up-fill: #A3BE8C; --down-fill: #BF616A;
    --link: #88C0D0; --focus: #88C0D0;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--text); font: 17px/1.7 var(--reading); }
:focus-visible { outline: 2px solid var(--focus); outline-offset: 3px; border-radius: 2px; }
a { color: var(--link); text-decoration-thickness: 1px; text-underline-offset: 0.18em; }
a:hover { text-decoration-thickness: 2px; }

.page { max-width: 1160px; margin: 0 auto; padding: 56px 32px 72px; }

.masthead { margin-bottom: 40px; }
.masthead h1 {
  font: 300 clamp(2.2rem, 5vw, 3.4rem)/1.05 var(--display);
  letter-spacing: -0.01em; margin: 0 0 12px; color: var(--strong);
}
.masthead p { font: 400 1rem/1.5 var(--data); color: var(--muted); margin: 0; }

.moves { margin-bottom: 56px; }
.moves h2, .rail h2 { font: 600 0.95rem/1.4 var(--data); margin: 0 0 14px; color: var(--strong); }
.moves .caption { font: 400 0.85rem/1.4 var(--data); color: var(--muted); margin: -10px 0 16px; }
.bars { list-style: none; margin: 0; padding: 0; max-width: 60rem; font-family: var(--data); font-variant-numeric: tabular-nums; }
.bars li {
  display: grid; grid-template-columns: minmax(8rem, 13rem) 1fr 4.5rem;
  align-items: center; gap: 16px; min-height: 30px; color: var(--text);
}
.bars .bar-label { text-align: right; font-size: 0.9rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.bars .bar-track { position: relative; height: 14px; }
.bars .bar-track::before {
  content: ""; position: absolute; left: 50%; top: -8px; bottom: -8px; width: 1px; background: var(--rule);
}
.bars .bar-fill {
  position: absolute; top: 0; height: 100%; width: calc(var(--size) * 50%); border-radius: 1px;
  animation: grow 700ms cubic-bezier(0.2, 0.7, 0.2, 1) both;
}
.bars .up .bar-fill { left: 50%; background: var(--up-fill); transform-origin: left; }
.bars .down .bar-fill { right: 50%; background: var(--down-fill); transform-origin: right; }
.bars .bar-value { font-size: 0.9rem; text-align: right; }
@keyframes grow { from { transform: scaleX(0); } }
@media (prefers-reduced-motion: reduce) { .bars .bar-fill { animation: none; } }

.layout { display: grid; grid-template-columns: minmax(0, 40rem) 23rem; justify-content: space-between; gap: 48px; }
.report { grid-column: 1; grid-row: 1; }
.rail {
  grid-column: 2; grid-row: 1; align-self: start; position: sticky; top: 24px;
  max-height: calc(100vh - 48px); overflow-y: auto; padding-right: 4px;
  font-family: var(--data); font-variant-numeric: tabular-nums;
}

.report h2 { font: 500 1.6rem/1.25 var(--display); margin: 48px 0 14px; color: var(--strong); }
.report > h2:first-child { margin-top: 0; }
.report h3 { font: 600 1.1rem/1.35 var(--reading); margin: 28px 0 8px; }
.report p { margin: 0 0 1em; }
.report ul, .report ol { padding-left: 1.2em; margin: 0 0 1.2em; }
.report li { margin-bottom: 0.85em; padding-left: 0.2em; }
.report li::marker { color: var(--muted); }
.report strong { font-weight: 600; }
.report table { border-collapse: collapse; font: 0.9rem/1.5 var(--data); margin: 0 0 1.2em; }
.report td, .report th { border-bottom: 1px solid var(--rule); padding: 6px 12px 6px 0; text-align: left; }
.report hr { border: 0; border-top: 1px solid var(--rule); margin: 48px 0 16px; }
.report hr ~ p { font: 0.8rem/1.6 var(--data); color: var(--muted); }

.group { margin-bottom: 32px; }
.quotes { list-style: none; margin: 0; padding: 0; }
.quotes > li { border-top: 1px solid var(--rule); }
.quotes > li:last-child { border-bottom: 1px solid var(--rule); }
.quote summary, .quote-row {
  display: grid; grid-template-columns: minmax(0, 1fr) 84px 4.8rem; align-items: center; gap: 12px;
  padding: 9px 6px; list-style: none;
}
.quote summary { cursor: pointer; border-radius: 3px; }
.quote summary::-webkit-details-marker { display: none; }
.quote summary:hover, .quote[open] summary { background: var(--raised); }
.quote .name { min-width: 0; }
.quote .label { display: block; font-size: 0.88rem; line-height: 1.3; overflow-wrap: anywhere; }
.quote .symbol { display: block; font-size: 0.75rem; color: var(--muted); }
.quote .last { text-align: right; line-height: 1.3; }
.quote .price { display: block; font-size: 0.9rem; }
.quote .change { display: block; font-size: 0.78rem; }
.spark { width: 84px; height: 28px; display: block; }
.spark polyline { stroke: var(--muted); }
.detail { padding: 8px 6px 14px; }
.detail svg { width: 100%; height: 120px; display: block; cursor: crosshair; touch-action: none; }
.detail .marker { visibility: hidden; }
.detail .readout { font-size: 0.85rem; margin: 6px 0 2px; min-height: 1.4em; }
.detail .facts { font-size: 0.78rem; color: var(--muted); margin: 0; }
.up { color: var(--up); }
.down { color: var(--down); }
.note { font-size: 0.78rem; line-height: 1.5; color: var(--muted); margin: 10px 0 0; }

@media (max-width: 900px) {
  .page { padding: 32px 18px 56px; }
  .layout { display: block; }
  .rail { position: static; max-height: none; overflow: visible; margin-bottom: 48px; }
  .bars li { grid-template-columns: minmax(6rem, 9rem) 1fr 4.5rem; gap: 10px; }
}
"""

# Shows the price under the pointer on each opened chart.
# The points come from the chart's data-points: [date, shown value, x, y].
SCRIPT = """
for (const detail of document.querySelectorAll(".detail[data-points]")) {
  const svg = detail.querySelector("svg");
  const marker = svg.querySelector(".marker");
  const readout = detail.querySelector(".readout");
  const points = JSON.parse(detail.dataset.points);
  const resting = readout.textContent;
  svg.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect();
    const share = (event.clientX - box.left) / box.width;
    const index = Math.max(0, Math.min(points.length - 1, Math.round(share * (points.length - 1))));
    const [date, value, x, y] = points[index];
    marker.setAttribute("cx", x);
    marker.setAttribute("cy", y);
    marker.style.visibility = "visible";
    readout.textContent = date + ": " + value;
  });
  svg.addEventListener("pointerleave", () => {
    marker.style.visibility = "hidden";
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
    if size == 0 or size >= 0.01:
        return f"{value:.4f}"
    # A tiny price, such as 0.00001230, keeps four digits after its leading zeros
    leading_zeros = -math.floor(math.log10(size))
    return f"{value:.{leading_zeros + 3}f}"


def format_percent(change: float) -> str:
    """ Show a change such as +1.25% or −0.95%, with a real minus sign """
    text = f"{change:+.2f}%"
    return text.replace("-", MINUS)


def change_html(change: float | None) -> str:
    """ Return a colored change as HTML, or nothing when there's no change """
    if change is None:
        return ""
    direction = "up" if change >= 0 else "down"
    return f'<span class="change {direction}">{escape(format_percent(change))}</span>'


def chart_points(
        points: list[list], width: float = DETAIL_WIDTH, height: float = DETAIL_HEIGHT,
) -> list[list]:
    """ Place each (date, value) inside a chart, and return [date, shown value, x, y] """
    values = [value for _, value in points]
    low = min(values)
    high = max(values)
    # A flat line still needs a height to divide by
    if high == low:
        high = low + 1
    inner_width = width - 2 * CHART_PADDING
    inner_height = height - 2 * CHART_PADDING
    placed = []
    for index, (date, value) in enumerate(points):
        if len(points) == 1:
            x = width / 2
        else:
            x = CHART_PADDING + index * inner_width / (len(points) - 1)
        y = CHART_PADDING + (high - value) / (high - low) * inner_height
        placed.append([date, format_number(value), round(x, 1), round(y, 1)])
    return placed


def line_svg(placed: list[list], *, width: float, height: float, rising: bool, css_class: str, area: bool) -> str:
    """ Draw one price line, and for the larger chart a light area and a pointer marker """
    color = "var(--up-fill)" if rising else "var(--down-fill)"
    line = " ".join(f"{x},{y}" for _, _, x, y in placed)
    parts = [f'<svg class="{css_class}" viewBox="0 0 {width} {height}" preserveAspectRatio="none" aria-hidden="true">']
    if area:
        bottom = height - CHART_PADDING
        first_x = placed[0][2]
        last_x = placed[-1][2]
        parts.append(f'<polygon points="{first_x},{bottom} {line} {last_x},{bottom}" fill="{color}" opacity="0.12"/>')
    parts.append(
        f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="1.6" '
        'stroke-linejoin="round" vector-effect="non-scaling-stroke"/>'
    )
    if area:
        parts.append(f'<circle class="marker" r="3.5" fill="{color}"/>')
    parts.append("</svg>")
    return "".join(parts)


def series_row(label: str, symbol: str, points: list[list]) -> dict:
    """ Return one instrument with a price history, ready for the rail and the moves chart """
    return {"label": label, "symbol": symbol, "points": points, "changes": series_changes(points)}


def quote_html(row: dict) -> str:
    """ Return one rail row that opens to a larger chart """
    points = row["points"]
    changes = row["changes"]
    rising = changes["period"] is None or changes["period"] >= 0
    spark = chart_points(points, SPARK_WIDTH, SPARK_HEIGHT)
    detail = chart_points(points)
    values = [value for _, value in points]
    facts = f"Low {format_number(min(values))}, high {format_number(max(values))}."
    if changes["period"] is not None:
        facts = f"{len(points)} days: {format_percent(changes['period'])}. " + facts
    data = escape(json.dumps(detail), quote=True)
    # A label such as "S&P 500 (via SPY)" already names its symbol
    symbol_line = ""
    if row["symbol"] not in row["label"]:
        symbol_line = f'<span class="symbol">{escape(row["symbol"])}</span>'
    return (
        '<li><details class="quote"><summary>'
        f'<span class="name"><span class="label">{escape(row["label"])}</span>{symbol_line}</span>'
        f'{line_svg(spark, width=SPARK_WIDTH, height=SPARK_HEIGHT, rising=rising, css_class="spark", area=False)}'
        f'<span class="last"><span class="price">{escape(format_number(changes["newest"]))}</span>'
        f'{change_html(changes["day"])}</span>'
        f'</summary><div class="detail" data-points="{data}">'
        f'{line_svg(detail, width=DETAIL_WIDTH, height=DETAIL_HEIGHT, rising=rising, css_class="big", area=True)}'
        f'<p class="readout">{escape(changes["first_date"])} to {escape(changes["newest_date"])}</p>'
        f'<p class="facts">{escape(facts)}</p>'
        "</div></details></li>"
    )


def coin_html(name: str, price: float, change: float | None) -> str:
    """ Return a rail row for a coin price without a history """
    return (
        '<li><div class="quote quote-row">'
        f'<span class="name"><span class="label">{escape(name)}</span>'
        '<span class="symbol">USD, 24 hours</span></span><span></span>'
        f'<span class="last"><span class="price">{escape(format_number(price))}</span>{change_html(change)}</span>'
        "</div></li>"
    )


def rail_groups(snapshot: dict, mentions: dict | None) -> tuple[list[dict], list[dict]]:
    """ Return the rail's groups, and the rows that belong in the moves chart """
    groups = []
    moving_rows = []

    watchlist = snapshot.get("watchlist")
    if watchlist is not None:
        rows = []
        notes = []
        if watchlist["status"] == "skipped":
            notes.append(f"Watchlist charts skipped: {watchlist['error']}.")
        for entry in watchlist.get("series", []):
            if entry["status"] == "ok":
                rows.append(series_row(entry["label"], entry["symbol"], entry["points"]))
            else:
                notes.append(f"{entry['label']}: no prices today ({entry['error']}).")
        moving_rows.extend(rows)
        groups.append({"title": "Markets", "items": [quote_html(row) for row in rows], "notes": notes})

    if mentions is not None and (mentions["series"] or mentions["notes"]):
        rows = []
        for entry in mentions["series"]:
            rows.append(series_row(entry["label"], entry["symbol"], entry["points"]))
        moving_rows.extend(rows)
        groups.append({
            "title": "Mentioned in the report", "items": [quote_html(row) for row in rows],
            "notes": list(mentions["notes"]),
        })

    rates = snapshot.get("exchange_rates")
    if rates is not None and rates["status"] == "ok":
        # The ECB lists the newest day first, and the charts go left to right in time
        days = list(reversed(rates["days"]))
        items = []
        for pair in rates["days"][0]["rates"]:
            points = [[day["date"], day["rates"][pair]] for day in days if pair in day["rates"]]
            if points:
                items.append(quote_html(series_row(pair, "ECB reference rate", points)))
        groups.append({"title": "Currencies", "items": items, "notes": []})

    crypto = snapshot.get("crypto")
    if crypto is not None and crypto["status"] == "ok":
        items = []
        for coin in crypto["prices"]:
            if coin.get("missing") or "usd" not in coin["price"]:
                continue
            change = coin["change_24h_percent"].get("usd")
            items.append(coin_html(coin["coin"].capitalize(), coin["price"]["usd"], change))
        groups.append({"title": "Coins, from CoinGecko", "items": items, "notes": []})
    return groups, moving_rows


def day_change(row: dict) -> float:
    """ Return a row's change from the day before, for sorting the moves chart """
    return row["changes"]["day"]


def moves_html(rows: list[dict]) -> str:
    """ Return the moves chart: each asset's last daily change as a bar from a center line """
    rows = [row for row in rows if row["changes"]["day"] is not None]
    if not rows:
        return ""
    # Biggest gain at the top, biggest loss at the bottom
    rows.sort(key=day_change, reverse=True)
    largest = max(abs(day_change(row)) for row in rows)
    scale = max(largest, MIN_BAR_SCALE_PERCENT)
    bars = []
    for row in rows:
        change = day_change(row)
        direction = "up" if change >= 0 else "down"
        # The longest bar fills half the track, from the center line to one edge
        size = abs(change) / scale
        bars.append(
            f'<li class="{direction}" style="--size: {size:.3f}">'
            f'<span class="bar-label">{escape(row["label"])}</span>'
            '<span class="bar-track"><span class="bar-fill"></span></span>'
            f'<span class="bar-value {direction}">{escape(format_percent(change))}</span></li>'
        )
    return (
        '<section class="moves" aria-labelledby="moves-title">'
        '<h2 id="moves-title">Moves on the latest trading day</h2>'
        '<p class="caption">The change from the day before. Stocks and funds may still be trading.</p>'
        f'<ul class="bars">{"".join(bars)}</ul></section>'
    )


def rail_html(groups: list[dict]) -> str:
    """ Return the side rail with each group of instruments """
    if not groups:
        return ""
    parts = ['<aside class="rail" aria-label="Prices">']
    for group in groups:
        parts.append(f'<section class="group"><h2>{escape(group["title"])}</h2>')
        if group["items"]:
            parts.append(f'<ul class="quotes">{"".join(group["items"])}</ul>')
        for note in group["notes"]:
            parts.append(f'<p class="note">{escape(note)}</p>')
        parts.append("</section>")
    parts.append(
        '<p class="note">Open a row for its larger chart, and point at the chart to see each day. '
        "Stock, fund and coin prices come from Twelve Data, exchange rates from the European Central Bank.</p>"
    )
    parts.append("</aside>")
    return "".join(parts)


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


def split_title(markdown_title: str) -> tuple[str, str]:
    """ Split "Evening digest, Tuesday December 08 2026" into the name and the date """
    # The date comes after the last comma, so a title may hold commas of its own
    name, separator, date = markdown_title.rpartition(", ")
    if not separator:
        return markdown_title, ""
    return name, date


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
    name, date = split_title(title)
    # collected_at looks like 2026-12-08T17:45:00+02:00, so 11:16 is the hour and minute
    subtitle = f"Data collected at {snapshot['collected_at'][11:16]}."
    if date:
        subtitle = f"{date}. {subtitle}"

    groups, moving_rows = rail_groups(snapshot, mentions)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{CONTENT_POLICY}">'
        '<meta name="referrer" content="no-referrer">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{escape(title)}</title><style>{STYLE}</style></head><body><div class="page">'
        f'<header class="masthead"><h1>{escape(name)}</h1><p>{escape(subtitle)}</p></header>'
        f"{moves_html(moving_rows)}"
        f'<div class="layout"><main class="report">{body}</main>{rail_html(groups)}</div>'
        f"</div><script>{SCRIPT}</script></body></html>\n"
    )
