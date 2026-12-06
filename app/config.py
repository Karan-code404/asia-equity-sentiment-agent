"""Application configuration, ticker registry, and Stage 2 scraping/cache constants."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, Tuple

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent.parent
ENV_PATH: Path = BASE_DIR / ".env"

# Load environment variables from .env if present
load_dotenv(dotenv_path=ENV_PATH)

# Documented Apify Actor IDs for Stage 2 reproducibility
APIFY_GOOGLE_SEARCH_ACTOR_ID: str = "apify/google-search-scraper"
APIFY_CHEERIO_SCRAPER_ACTOR_ID: str = "apify/cheerio-scraper"

# Gemini LLM model for Stage 3 sentiment extraction
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Social & News ingestion defaults
SOCIAL_LOOKBACK_DAYS: int = 10
SOCIAL_MAX_RESULTS_PER_SOURCE: int = 12
NEWS_LOOKBACK_DAYS: int = 10
NEWS_RESULTS_PER_TICKER: int = 5

# Market close offset from local midnight (yfinance daily bars are stamped 00:00 local time)
EXCHANGE_CLOSE_OFFSETS_HOURS: Dict[str, float] = {
    "HKEX": 16.0,   # 16:00 HKT = 08:00 UTC
    "KRX": 15.5,    # 15:30 KST = 06:30 UTC
}

EXCHANGE_SOURCES: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "HKEX": (
        ("LIHKG", "lihkg.com"),
        ("AAStocks", "aastocks.com"),
    ),
    "KRX": (
        ("Naver Finance", "finance.naver.com"),
        ("Daum Finance", "finance.daum.net"),
    ),
}


@dataclass(frozen=True)
class TickerInfo:
    """Metadata and search keywords for a tracked equity ticker."""

    symbol: str
    name: str
    local_name: str
    exchange: str
    currency: str
    keywords: Tuple[str, ...]


TICKERS: Tuple[TickerInfo, ...] = (
    # HKEX (Hang Seng)
    TickerInfo(
        symbol="0700.HK",
        name="Tencent",
        local_name="騰訊",
        exchange="HKEX",
        currency="HKD",
        keywords=("0700.HK", "0700", "$0700.HK", "Tencent", "騰訊"),
    ),
    TickerInfo(
        symbol="9988.HK",
        name="Alibaba",
        local_name="阿里巴巴",
        exchange="HKEX",
        currency="HKD",
        keywords=("9988.HK", "9988", "$9988.HK", "Alibaba", "阿里巴巴"),
    ),
    TickerInfo(
        symbol="3690.HK",
        name="Meituan",
        local_name="美團",
        exchange="HKEX",
        currency="HKD",
        keywords=("3690.HK", "3690", "$3690.HK", "Meituan", "美團"),
    ),
    TickerInfo(
        symbol="1810.HK",
        name="Xiaomi",
        local_name="小米",
        exchange="HKEX",
        currency="HKD",
        keywords=("1810.HK", "1810", "$1810.HK", "Xiaomi", "小米"),
    ),
    TickerInfo(
        symbol="1211.HK",
        name="BYD",
        local_name="比亞迪",
        exchange="HKEX",
        currency="HKD",
        keywords=("1211.HK", "1211", "$1211.HK", "BYD", "比亞迪"),
    ),
    # KRX (South Korea)
    TickerInfo(
        symbol="005930.KS",
        name="Samsung Electronics",
        local_name="삼성전자",
        exchange="KRX",
        currency="KRW",
        keywords=("005930.KS", "005930", "$005930.KS", "Samsung Electronics", "삼성전자"),
    ),
    TickerInfo(
        symbol="000660.KS",
        name="SK Hynix",
        local_name="SK하이닉스",
        exchange="KRX",
        currency="KRW",
        keywords=("000660.KS", "000660", "$000660.KS", "SK Hynix", "SK하이닉스"),
    ),
    TickerInfo(
        symbol="035420.KS",
        name="Naver",
        local_name="네이버",
        exchange="KRX",
        currency="KRW",
        keywords=("035420.KS", "035420", "$035420.KS", "Naver", "네이버"),
    ),
    TickerInfo(
        symbol="035720.KS",
        name="Kakao",
        local_name="카카오",
        exchange="KRX",
        currency="KRW",
        keywords=("035720.KS", "035720", "$035720.KS", "Kakao", "카카오"),
    ),
    TickerInfo(
        symbol="005380.KS",
        name="Hyundai Motor",
        local_name="현대차",
        exchange="KRX",
        currency="KRW",
        keywords=("005380.KS", "005380", "$005380.KS", "Hyundai Motor", "현대차"),
    ),
)

TICKER_MAP: Dict[str, TickerInfo] = {t.symbol: t for t in TICKERS}

EXCHANGES: Dict[str, Tuple[TickerInfo, ...]] = {
    "HKEX": tuple(t for t in TICKERS if t.exchange == "HKEX"),
    "KRX": tuple(t for t in TICKERS if t.exchange == "KRX"),
}


class Settings:
    """Runtime settings loaded from environment variables."""

    EXA_API_KEY: str = os.getenv("EXA_API_KEY", "")
    APIFY_API_TOKEN: str = os.getenv("APIFY_API_TOKEN", "")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    MARKET_DATA_LOOKBACK_DAYS: int = int(os.getenv("MARKET_DATA_LOOKBACK_DAYS", "60"))
    SOCIAL_LOOKBACK_DAYS: int = int(os.getenv("SOCIAL_LOOKBACK_DAYS", str(SOCIAL_LOOKBACK_DAYS)))
    NEWS_LOOKBACK_DAYS: int = int(os.getenv("NEWS_LOOKBACK_DAYS", str(NEWS_LOOKBACK_DAYS)))
    CACHE_TTL_MINUTES: int = int(os.getenv("CACHE_TTL_MINUTES", "60"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    DATA_DIR: Path = BASE_DIR / "data"
    CACHE_DIR: Path = DATA_DIR / "cache"
    MARKET_DATA_CACHE_FILE: Path = CACHE_DIR / "market_data.json"
    SOCIAL_POSTS_CACHE_FILE: Path = CACHE_DIR / "social_posts.json"
    NEWS_ARTICLES_CACHE_FILE: Path = CACHE_DIR / "news_articles.json"
    ALIGNED_DATA_CACHE_FILE: Path = CACHE_DIR / "aligned_data.json"
    SENTIMENT_SIGNALS_CACHE_FILE: Path = CACHE_DIR / "sentiment_signals.json"
    DAILY_SENTIMENT_CACHE_FILE: Path = CACHE_DIR / "daily_sentiment_features.json"
    PREDICTIONS_CACHE_FILE: Path = CACHE_DIR / "predictions.json"

    REPORTS_DIR: Path = BASE_DIR / "reports"
    SENTIMENT_REPORT_FILE: Path = REPORTS_DIR / "sentiment_report.html"


settings = Settings()
