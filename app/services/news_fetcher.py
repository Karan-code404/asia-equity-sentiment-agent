"""Financial news ingestion service via Exa.ai with UTC normalization and caching."""

from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from exa_py import Exa

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.config import (
    NEWS_LOOKBACK_DAYS,
    NEWS_RESULTS_PER_TICKER,
    TICKERS,
    TickerInfo,
    settings,
)

logger = logging.getLogger(__name__)


def _normalize_published_date(raw_date: Optional[str], fallback_utc: datetime) -> str:
    """Parse Exa published_date into a UTC ISO-8601 string."""
    if not raw_date or not isinstance(raw_date, str):
        return fallback_utc.isoformat()
    cleaned = raw_date.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        return fallback_utc.isoformat()


def _extract_text_snippet(result: Any, max_chars: int = 800) -> str:
    """Build a concise snippet preferring Exa highlights, falling back to full text."""
    highlights = getattr(result, "highlights", None) or []
    if highlights:
        joined = " ... ".join(h.strip() for h in highlights if isinstance(h, str) and h.strip())
        if joined:
            return joined[:max_chars]

    text = getattr(result, "text", None) or ""
    if isinstance(text, str) and text.strip():
        collapsed = " ".join(text.split())
        return collapsed[:max_chars]

    return ""


def fetch_ticker_news(
    client: Exa,
    ticker_info: TickerInfo,
    lookback_days: int = NEWS_LOOKBACK_DAYS,
    num_results: int = NEWS_RESULTS_PER_TICKER,
) -> List[Dict[str, Any]]:
    """Fetch up to num_results recent financial news articles for a single ticker via Exa."""
    now_utc = datetime.now(timezone.utc)
    start_iso = (now_utc - timedelta(days=lookback_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    query = f"{ticker_info.name} ({ticker_info.symbol}) stock financial news earnings market"

    contents_opts = {
        "text": {"max_characters": 1500},
        "highlights": True,
    }

    response = client.search(
        query=query,
        num_results=num_results,
        start_published_date=start_iso,
        category="news",
        type="auto",
        contents=contents_opts,
    )
    results = list(getattr(response, "results", None) or [])

    # Fallback top-up without category constraint if fewer than num_results news items returned
    if len(results) < num_results:
        seen_urls = {getattr(r, "url", "") for r in results}
        fallback_resp = client.search(
            query=query,
            num_results=num_results,
            start_published_date=start_iso,
            type="auto",
            contents=contents_opts,
        )
        for item in getattr(fallback_resp, "results", None) or []:
            item_url = getattr(item, "url", "")
            if item_url and item_url not in seen_urls:
                results.append(item)
                seen_urls.add(item_url)
            if len(results) >= num_results:
                break

    articles: List[Dict[str, Any]] = []
    for item in results[:num_results]:
        url = (getattr(item, "url", None) or "").strip()
        title = (getattr(item, "title", None) or "").strip()
        if not url:
            continue
        articles.append(
            {
                "ticker": ticker_info.symbol,
                "exchange": ticker_info.exchange,
                "title": title or url,
                "url": url,
                "published_date_utc": _normalize_published_date(
                    getattr(item, "published_date", None),
                    fallback_utc=now_utc,
                ),
                "text_snippet": _extract_text_snippet(item),
            }
        )

    return articles


def fetch_all_news(
    lookback_days: int = settings.NEWS_LOOKBACK_DAYS,
    num_results_per_ticker: int = NEWS_RESULTS_PER_TICKER,
    cache_file: Path = settings.NEWS_ARTICLES_CACHE_FILE,
) -> Dict[str, Any]:
    """Fetch financial news for all 10 tickers via Exa and persist to cache."""
    if not settings.EXA_API_KEY:
        raise ValueError("EXA_API_KEY is not set in environment/.env.")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    client = Exa(api_key=settings.EXA_API_KEY)
    now_utc = datetime.now(timezone.utc)

    all_articles: List[Dict[str, Any]] = []
    counts_by_ticker: Dict[str, int] = {}
    errors: Dict[str, str] = {}

    for ticker_info in TICKERS:
        try:
            logger.info("Fetching %d Exa news articles for %s (%s)", num_results_per_ticker, ticker_info.symbol, ticker_info.name)
            items = fetch_ticker_news(
                client=client,
                ticker_info=ticker_info,
                lookback_days=lookback_days,
                num_results=num_results_per_ticker,
            )
            all_articles.extend(items)
            counts_by_ticker[ticker_info.symbol] = len(items)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed fetching Exa news for %s: %s", ticker_info.symbol, exc)
            counts_by_ticker[ticker_info.symbol] = 0
            errors[ticker_info.symbol] = str(exc)

    all_articles.sort(key=lambda a: a["published_date_utc"], reverse=True)

    payload: Dict[str, Any] = {
        "generated_at_utc": now_utc.isoformat(),
        "lookback_days": lookback_days,
        "article_count": len(all_articles),
        "counts_by_ticker": counts_by_ticker,
        "articles": all_articles,
        "errors": errors,
    }

    if all_articles:
        with cache_file.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        logger.info("Saved %d news articles to %s", len(all_articles), cache_file)
    else:
        logger.error("No news articles fetched; skipping cache overwrite at %s", cache_file)

    return payload


def load_cached_news(cache_file: Path = settings.NEWS_ARTICLES_CACHE_FILE) -> Optional[Dict[str, Any]]:
    """Load cached Exa news articles JSON if present."""
    if not cache_file.exists():
        return None
    try:
        with cache_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("articles"), list):
            return data
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read news cache %s: %s", cache_file, exc)
    return None


def get_news_articles(
    force_refresh: bool = False,
    lookback_days: int = settings.NEWS_LOOKBACK_DAYS,
    num_results_per_ticker: int = NEWS_RESULTS_PER_TICKER,
    cache_file: Path = settings.NEWS_ARTICLES_CACHE_FILE,
) -> Dict[str, Any]:
    """Return cached news articles when available unless force_refresh is True."""
    if not force_refresh:
        cached = load_cached_news(cache_file=cache_file)
        if cached is not None:
            return {**cached, "source": "cache"}

    fresh = fetch_all_news(
        lookback_days=lookback_days,
        num_results_per_ticker=num_results_per_ticker,
        cache_file=cache_file,
    )
    return {**fresh, "source": "exa"}


if __name__ == "__main__":
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    result = get_news_articles(force_refresh=True)
    print(f"Fetched {result['article_count']} news articles -> {settings.NEWS_ARTICLES_CACHE_FILE}")
    for sym, count in result["counts_by_ticker"].items():
        print(f"  {sym:<10} | {count} articles")
    if result.get("errors"):
        print(f"Errors: {result['errors']}")
