""" Read and check a digest's settings file """

# Each digest has one TOML file in ~/.oceanus/digests/, such as market.toml.
# The file holds everything personal: the feeds, the coins, the output folder.
# The code only follows it, so nothing personal needs to be in the repository.
from pathlib import Path
import re
import tomllib

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


DIGEST_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
CURRENCY_PAIR_PATTERN = re.compile(r"^[A-Z]{3}/[A-Z]{3}$")
# Ticker symbols such as "SPY", "BRK.B" or "BTC/USD"
SYMBOL_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9./-]{0,19}$")


def settings_folder() -> Path:
    """ Return the folder that holds the digests' settings files """
    return Path.home() / ".oceanus" / "digests"


class StrictSettings(BaseModel):
    """ Shared rules: unknown keys and wrong types are refused """
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class FeedSettings(StrictSettings):
    name: str = Field(min_length=1, max_length=80)
    url: str = Field(max_length=500)
    # A free word that tells the report writer what the feed is for, such as "crypto"
    group: str = Field(min_length=1, max_length=40)
    max_items: int = Field(15, ge=1, le=50)

    @field_validator("url")
    @classmethod
    def require_https(cls, url: str) -> str:
        if not url.startswith("https://"):
            raise ValueError("feed addresses must start with https://")
        return url


class CryptoSettings(StrictSettings):
    # CoinGecko's own ids, as shown on each coin's CoinGecko page
    coins: list[str] = Field(min_length=1, max_length=20)
    # Currencies to price the coins in, such as "usd"
    vs_currencies: list[str] = Field(["usd"], min_length=1, max_length=5)


class ExchangeRateSettings(StrictSettings):
    # Pairs such as "EUR/USD" or "USD/JPY". Each rate is the price of one unit of the
    # first currency in the second. The codes must be on the ECB's list, or EUR.
    pairs: list[str] = Field(min_length=1, max_length=30)
    # How many recent working days to keep, so the writer can see the trend
    days: int = Field(10, ge=1, le=60)

    @field_validator("pairs")
    @classmethod
    def check_pairs(cls, pairs: list[str]) -> list[str]:
        for pair in pairs:
            if not CURRENCY_PAIR_PATTERN.match(pair):
                raise ValueError(f"{pair!r} isn't a pair such as \"EUR/USD\"")
            base, quote = pair.split("/")
            if base == quote:
                raise ValueError(f"{pair!r} has the same currency on both sides")
        return pairs


class WatchSettings(StrictSettings):
    # The symbol as Twelve Data knows it, such as "SPY" or "BTC/USD"
    symbol: str
    # The name shown on the chart, such as "S&P 500 (via SPY)"
    label: str = Field(min_length=1, max_length=60)

    @field_validator("symbol")
    @classmethod
    def check_symbol(cls, symbol: str) -> str:
        if not SYMBOL_PATTERN.match(symbol):
            raise ValueError(f"{symbol!r} isn't a ticker symbol such as \"SPY\" or \"BTC/USD\"")
        return symbol


class DigestSettings(StrictSettings):
    title: str = Field(min_length=1, max_length=100)
    output_folder: str = Field(min_length=1)
    # News older than this is left out. On Mondays the limit reaches back over the weekend.
    max_age_hours: int = Field(24, ge=1, le=168)
    feeds: list[FeedSettings] = Field(default_factory=list, max_length=40)
    crypto: CryptoSettings | None = None
    exchange_rates: ExchangeRateSettings | None = None
    # Prices charted every day, from Twelve Data. They need the TWELVE_DATA_API_KEY variable.
    watchlist: list[WatchSettings] = Field(default_factory=list, max_length=20)
    # How many trading days each watchlist chart shows
    chart_days: int = Field(30, ge=5, le=120)
    # Charts for companies and funds the report mentions, at most this many. 0 turns them off.
    # They need the TWELVE_DATA_API_KEY variable too.
    mention_charts: int = Field(6, ge=0, le=10)
    # The model that writes the report, such as "ollama_chat/<name>".
    # Without it, the local model marked as preferred writes it.
    model: str | None = Field(None, min_length=1)

    def output_path(self) -> Path:
        """ Return the output folder with ~ expanded """
        return Path(self.output_folder).expanduser()


def load_digest_settings(name: str, path: Path | None = None) -> DigestSettings:
    """ Read one digest's settings, by name or from a given file """
    if not DIGEST_NAME_PATTERN.match(name):
        raise ValueError("Digest names use lowercase letters, digits and dashes, such as market")
    if path is None:
        path = settings_folder() / f"{name}.toml"

    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ValueError(f"No settings file for the {name} digest at {path}") from None

    try:
        values = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"{path} isn't valid TOML: {error}") from None

    try:
        return DigestSettings.model_validate(values)
    except ValidationError as error:
        # Name each wrong key, so the file is easy to fix
        problems = []
        for detail in error.errors():
            place = ".".join(str(part) for part in detail["loc"])
            problems.append(f"{place}: {detail['msg']}")
        raise ValueError(f"{path} has problems: " + "; ".join(problems)) from None
