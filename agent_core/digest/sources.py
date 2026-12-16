""" Download and read news feeds, exchange rates and crypto prices """

# Everything read here is untrusted text from other sites.
# It is only stored in the snapshot, and the report writer treats it as data.
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
import json
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from xml.etree import ElementTree

import httpx


# The European Central Bank's official reference rates for the last 90 days.
# Each rate is the price of one euro. They're published around 16:00 Central European Time.
ECB_RATES_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist-90d.xml"
# CoinGecko's free price endpoint. It works without a key for a few calls a minute.
COINGECKO_PRICE_URL = "https://api.coingecko.com/api/v3/simple/price"
# Twelve Data's daily prices. The free plan covers US stocks and ETFs, currencies and crypto.
TWELVE_DATA_SERIES_URL = "https://api.twelvedata.com/time_series"
# Finds a symbol's listings with their names. One request, like a price series.
TWELVE_DATA_SEARCH_URL = "https://api.twelvedata.com/symbol_search"
TWELVE_DATA_KEY_VARIABLE = "TWELVE_DATA_API_KEY"
# The free plan allows 8 requests a minute
TWELVE_DATA_REQUESTS_PER_MINUTE = 8

# A plain feed-reader name that says nothing about the user. Some sites refuse browser-like names.
USER_AGENT = "Oceanus-digest/0.1 (feed reader)"
DOWNLOAD_TIMEOUT_SECONDS = 20
MAX_DOWNLOAD_BYTES = 3_000_000
MAX_TITLE_CHARS = 300
MAX_SUMMARY_CHARS = 600
# A newsletter is kept whole up to this length. Lyn Alden's December 2026 issue had 28,000.
MAX_NEWSLETTER_CHARS = 60_000
# How many of a WordPress site's newest pages are read. The site allows at most 100.
WORDPRESS_PAGE_COUNT = 30


def download(
        url: str, *, client: httpx.Client | None = None, headers: dict | None = None,
        keep_error_answers: bool = False,
) -> bytes:
    """ Fetch one address over HTTPS and return at most MAX_DOWNLOAD_BYTES """
    # Keys go in headers, never in the address, so error messages can't reveal them.
    # keep_error_answers returns the answer even with an error status, for services that
    # explain a refusal in the answer, such as Twelve Data.
    own_client = client is None
    if own_client:
        client = httpx.Client(
            timeout=DOWNLOAD_TIMEOUT_SECONDS, follow_redirects=True, max_redirects=5,
            headers={"User-Agent": USER_AGENT},
        )
    try:
        with client.stream("GET", url, headers=headers) as response:
            # A redirect could lead to a plain-HTTP address, which is refused
            if response.url.scheme != "https":
                raise ValueError(f"{url} redirected to a non-HTTPS address")
            if response.status_code != 200 and not keep_error_answers:
                raise ValueError(f"{url} answered with HTTP {response.status_code}")
            received = bytearray()
            for chunk in response.iter_bytes():
                received.extend(chunk)
                if len(received) > MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"{url} sent more than {MAX_DOWNLOAD_BYTES:,} bytes")
            return bytes(received)
    except httpx.HTTPError as error:
        raise ValueError(f"{url} couldn't be fetched: {error}") from None
    finally:
        if own_client:
            client.close()


# Tags that start a new block of text, so the words on each side get a space between them
BLOCK_TAGS = frozenset({"p", "br", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "td"})


class TextExtractor(HTMLParser):
    """ Collect the visible text of an HTML snippet """

    def __init__(self, block_separator: str = " "):
        super().__init__(convert_charrefs=True)
        self.pieces = []
        self.skipping = 0
        # What goes between blocks such as paragraphs: a space, or a line break to keep them apart
        self.block_separator = block_separator

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skipping += 1
        elif tag in BLOCK_TAGS:
            self.pieces.append(self.block_separator)

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skipping:
            self.skipping -= 1
        elif tag in BLOCK_TAGS:
            self.pieces.append(self.block_separator)

    def handle_data(self, data):
        if not self.skipping:
            self.pieces.append(data)


def plain_text(text: str, limit: int) -> str:
    """ Turn a feed's HTML snippet into one line of plain text, cut at limit characters """
    extractor = TextExtractor()
    extractor.feed(text)
    extractor.close()
    joined = "".join(extractor.pieces)
    # Collapse line breaks and repeated spaces into single spaces
    single_line = re.sub(r"\s+", " ", joined).strip()
    if len(single_line) > limit:
        single_line = single_line[:limit].rstrip() + "…"
    return single_line


def article_text(text: str, limit: int) -> str:
    """ Turn a long HTML page into plain text that keeps one line per paragraph """
    extractor = TextExtractor(block_separator="\n")
    extractor.feed(text)
    extractor.close()
    lines = []
    for line in "".join(extractor.pieces).split("\n"):
        # Collapse repeated spaces inside the line, and skip lines left empty
        single_spaced = re.sub(r"\s+", " ", line).strip()
        if single_spaced:
            lines.append(single_spaced)
    joined = "\n".join(lines)
    if len(joined) > limit:
        joined = joined[:limit].rstrip() + "…"
    return joined


def local_name(tag: str) -> str:
    """ Return an XML tag without its namespace, such as "entry" for "{...Atom}entry" """
    return tag.rsplit("}", 1)[-1]


def child_text(element, *names: str) -> str:
    """ Return the text of the first child with one of these names """
    for name in names:
        for child in element:
            if local_name(child.tag) == name and child.text and child.text.strip():
                return child.text.strip()
    return ""


def drop_tracking(address: str) -> str:
    """ Remove tracking codes such as utm_source=rss from a web address """
    # They only tell the site where the click came from, and they make links long
    parts = urlsplit(address)
    kept = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if not key.lower().startswith("utm_"):
            kept.append((key, value))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(kept), parts.fragment))


def item_link(element) -> str | None:
    """ Return a feed item's web address, or None when it has no usable one """
    # RSS puts the address inside <link>. Atom puts it in <link href="..." rel="alternate">.
    for child in element:
        if local_name(child.tag) != "link":
            continue
        address = child.attrib.get("href") or (child.text or "")
        relation = child.attrib.get("rel", "alternate")
        address = address.strip()
        if relation == "alternate" and address.startswith(("https://", "http://")):
            return drop_tracking(address)
    return None


def parse_date(text: str) -> datetime | None:
    """ Read an RSS or Atom date, or return None if it can't be read """
    if not text:
        return None
    parsed = None
    try:
        # RSS uses dates such as "Mon, 08 Dec 2026 14:05:00 GMT"
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        try:
            # Atom uses dates such as "2026-12-08T14:05:00Z"
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
    # A date without a time zone is taken as UTC
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def parse_feed(data: bytes, *, max_items: int, newer_than: datetime) -> list[dict]:
    """ Read the newest items of an RSS or Atom feed """
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError as error:
        raise ValueError(f"the feed isn't valid XML: {error}") from None

    dated_items = []
    undated_items = []
    for element in root.iter():
        # RSS calls each story an item, Atom calls it an entry
        if local_name(element.tag) not in ("item", "entry"):
            continue
        title = plain_text(child_text(element, "title"), MAX_TITLE_CHARS)
        if not title:
            continue
        published = parse_date(child_text(element, "pubDate", "published", "updated", "date"))
        if published is not None and published < newer_than:
            continue
        summary_html = child_text(element, "description", "summary", "content")
        item = {
            "title": title,
            "link": item_link(element),
            "published": None,
            "summary": plain_text(summary_html, MAX_SUMMARY_CHARS),
        }
        if published is None:
            undated_items.append(item)
        else:
            item["published"] = published.astimezone(timezone.utc).isoformat(timespec="minutes")
            dated_items.append((published, item))

    # Newest first, then the items without a date in the feed's own order
    dated_items.sort(key=lambda pair: pair[0], reverse=True)
    items = [item for _, item in dated_items] + undated_items
    return items[:max_items]


def wordpress_pages_url(site: str) -> str:
    """ Return the address that lists a WordPress site's newest pages with their text """
    query = urlencode({
        "orderby": "date",
        "order": "desc",
        "per_page": WORDPRESS_PAGE_COUNT,
        # Only the parts the digest uses, so the answer stays small
        "_fields": "date_gmt,slug,link,title,content",
    })
    return f"{site}/wp-json/wp/v2/pages?{query}"


def read_newsletter_page(page: dict, page_ending: str) -> dict | None:
    """ Return one WordPress page as a newsletter, or None if it isn't one """
    slug = page.get("slug")
    if not isinstance(slug, str) or not slug.endswith(page_ending):
        return None
    content = page.get("content")
    title = page.get("title")
    link = page.get("link")
    if not isinstance(content, dict) or not isinstance(title, dict):
        return None
    if not isinstance(link, str) or not link.startswith("https://"):
        return None
    text = article_text(str(content.get("rendered", "")), MAX_NEWSLETTER_CHARS)
    # A paywalled page shows no text, and a page without text has nothing to report
    if not text:
        return None
    # WordPress gives date_gmt in UTC without a time zone, which parse_date takes as UTC
    published = parse_date(str(page.get("date_gmt", "")))
    if published is None:
        return None
    return {
        "title": plain_text(str(title.get("rendered", "")), MAX_TITLE_CHARS) or slug,
        "link": drop_tracking(link),
        "published": published.astimezone(timezone.utc).isoformat(timespec="minutes"),
        "text": text,
    }


def parse_newest_newsletter(data: bytes, page_ending: str) -> dict | None:
    """ Return the newest page whose address ends with page_ending, or None when there is none """
    try:
        pages = json.loads(data)
    except json.JSONDecodeError as error:
        raise ValueError(f"the page list isn't JSON: {error}") from None
    if not isinstance(pages, list):
        raise ValueError("the page list isn't a JSON list")

    newest = None
    for page in pages:
        if not isinstance(page, dict):
            continue
        newsletter = read_newsletter_page(page, page_ending)
        if newsletter is None:
            continue
        # The times are all in UTC and written the same way, so they sort as text
        if newest is None or newsletter["published"] > newest["published"]:
            newest = newsletter
    return newest


def pair_rate(euro_rates: dict[str, float], pair: str) -> float | None:
    """ Work out one pair's rate from the euro rates of one day """
    # The ECB gives the price of one euro in each currency, such as EUR/USD and EUR/JPY.
    # USD/JPY is then EUR/JPY divided by EUR/USD.
    base, quote = pair.split("/")
    base_per_euro = 1.0 if base == "EUR" else euro_rates.get(base)
    quote_per_euro = 1.0 if quote == "EUR" else euro_rates.get(quote)
    if base_per_euro is None or quote_per_euro is None:
        return None
    rate = quote_per_euro / base_per_euro
    # Six significant digits, the same precision the ECB publishes
    return float(f"{rate:.6g}")


def parse_exchange_rates(data: bytes, *, pairs: list[str], days: int) -> list[dict]:
    """ Read the ECB's rates and work out each pair, newest day first """
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError as error:
        raise ValueError(f"the ECB rates aren't valid XML: {error}") from None

    rate_days = []
    # The file holds one <Cube time="..."> per working day, with one <Cube currency=... rate=...> per currency
    for element in root.iter():
        if local_name(element.tag) != "Cube" or "time" not in element.attrib:
            continue
        euro_rates = {}
        for child in element:
            currency = child.attrib.get("currency")
            try:
                euro_rates[currency] = float(child.attrib.get("rate", ""))
            except ValueError:
                # A missing or broken rate leaves that currency out for the day
                continue
        rates = {}
        for pair in pairs:
            rate = pair_rate(euro_rates, pair)
            if rate is not None:
                rates[pair] = rate
        rate_days.append({"date": element.attrib["time"], "rates": rates})

    if not rate_days:
        raise ValueError("the ECB file held no rates")
    rate_days.sort(key=lambda day: day["date"], reverse=True)
    return rate_days[:days]


def crypto_price_url(coins: list[str], vs_currencies: list[str]) -> str:
    """ Return the CoinGecko address that prices these coins """
    query = urlencode({
        "ids": ",".join(coins),
        "vs_currencies": ",".join(vs_currencies),
        "include_24hr_change": "true",
        "include_last_updated_at": "true",
    })
    return f"{COINGECKO_PRICE_URL}?{query}"


def parse_crypto_prices(data: bytes, *, coins: list[str], vs_currencies: list[str]) -> list[dict]:
    """ Read CoinGecko's prices and 24-hour changes for each coin """
    try:
        values = json.loads(data)
    except json.JSONDecodeError as error:
        raise ValueError(f"CoinGecko's answer isn't JSON: {error}") from None
    if not isinstance(values, dict):
        raise ValueError("CoinGecko's answer isn't a JSON object")

    prices = []
    for coin in coins:
        coin_values = values.get(coin)
        if not isinstance(coin_values, dict):
            # An unknown coin id is simply missing from the answer
            prices.append({"coin": coin, "missing": True})
            continue
        entry = {"coin": coin, "price": {}, "change_24h_percent": {}}
        for currency in vs_currencies:
            price = coin_values.get(currency)
            change = coin_values.get(f"{currency}_24h_change")
            if isinstance(price, (int, float)):
                entry["price"][currency] = price
            if isinstance(change, (int, float)):
                entry["change_24h_percent"][currency] = round(change, 2)
        updated = coin_values.get("last_updated_at")
        if isinstance(updated, int):
            entry["updated"] = datetime.fromtimestamp(updated, timezone.utc).isoformat(timespec="minutes")
        prices.append(entry)
    return prices


def time_series_url(symbol: str, days: int) -> str:
    """ Return the Twelve Data address for a symbol's daily prices """
    query = urlencode({"symbol": symbol, "interval": "1day", "outputsize": days})
    return f"{TWELVE_DATA_SERIES_URL}?{query}"


def twelve_data_headers(key: str) -> dict:
    """ Return the header that carries the Twelve Data key """
    return {"Authorization": f"apikey {key}"}


def parse_time_series(data: bytes) -> dict:
    """ Read Twelve Data's daily prices, oldest day first """
    try:
        values = json.loads(data)
    except json.JSONDecodeError as error:
        raise ValueError(f"Twelve Data's answer isn't JSON: {error}") from None
    if not isinstance(values, dict):
        raise ValueError("Twelve Data's answer isn't a JSON object")
    if values.get("status") != "ok":
        # Twelve Data explains refusals, such as an unknown symbol or the minute's limit
        message = str(values.get("message", "no reason given"))[:200]
        raise ValueError(f"Twelve Data refused: {message}")

    meta = values.get("meta") or {}
    currency = meta.get("currency")
    # A pair such as BTC/USD has no "currency". Its price is in the second half of the symbol.
    symbol = str(meta.get("symbol", ""))
    if not currency and "/" in symbol:
        currency = symbol.split("/")[1]
    points = []
    # Twelve Data lists the newest day first, and gives prices as text
    for row in reversed(values.get("values") or []):
        try:
            points.append([str(row["datetime"])[:10], float(row["close"])])
        except (KeyError, TypeError, ValueError):
            continue
    if not points:
        raise ValueError("Twelve Data returned no prices")
    return {
        "currency": currency,
        "exchange": meta.get("exchange"),
        "type": meta.get("type"),
        "points": points,
    }


def symbol_search_url(symbol: str) -> str:
    """ Return the Twelve Data address that lists a symbol's listings """
    return f"{TWELVE_DATA_SEARCH_URL}?{urlencode({'symbol': symbol, 'outputsize': 30})}"


def parse_us_listing(data: bytes, symbol: str) -> dict:
    """ Return the name and type of a symbol's US listing, from Twelve Data's search answer """
    try:
        answer = json.loads(data)
    except json.JSONDecodeError as error:
        raise ValueError(f"Twelve Data's answer isn't JSON: {error}") from None
    if not isinstance(answer, dict) or answer.get("status") == "error":
        message = str(answer.get("message", "no reason given") if isinstance(answer, dict) else "")[:200]
        raise ValueError(f"Twelve Data refused: {message}")
    # The search is loose, so only an exact symbol counts.
    # Coins such as SOL/USD have no country, and the rest must be listed in the US.
    for listing in answer.get("data") or []:
        if not isinstance(listing, dict) or listing.get("symbol") != symbol:
            continue
        kind = str(listing.get("instrument_type", ""))
        if listing.get("country") == "United States" or kind == "Digital Currency":
            return {"name": str(listing.get("instrument_name", symbol)), "type": kind}
    raise ValueError(f"{symbol} has no US listing at Twelve Data")
