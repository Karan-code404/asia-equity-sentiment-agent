"""UTC alignment of social posts and news articles to OHLCV trading bars without lookahead bias."""

from bisect import bisect_left
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.config import EXCHANGE_CLOSE_OFFSETS_HOURS, TICKERS, settings
from app.services.market_data import get_market_data
from app.services.news_fetcher import get_news_articles
from app.services.social_scraper import get_social_posts

logger = logging.getLogger(__name__)


def _parse_utc(ts_str: str) -> datetime:
    """Parse an ISO-8601 string into an aware UTC datetime."""
    dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _next_weekday_start(dt_utc: datetime, exchange: str) -> datetime:
    """Return the next Monday-Friday local-exchange bar start timestamp in UTC."""
    local_offset = timedelta(hours=8 if exchange == "HKEX" else 9)
    candidate_utc = dt_utc + timedelta(days=1)
    while (candidate_utc + local_offset).weekday() >= 5:  # Saturday=5, Sunday=6 in exchange local time
        candidate_utc += timedelta(days=1)
    return candidate_utc


def _build_session_schedule(
    ohlcv: List[Dict[str, Any]],
    exchange: str,
) -> Tuple[List[Dict[str, Any]], List[datetime]]:
    """Precompute sorted bars and their UTC market-close cutoffs."""
    close_offset = timedelta(hours=EXCHANGE_CLOSE_OFFSETS_HOURS.get(exchange, 16.0))
    enriched_bars: List[Tuple[datetime, Dict[str, Any]]] = []

    for bar in ohlcv:
        bar_start_utc = _parse_utc(bar["timestamp"])
        session_close_utc = bar_start_utc + close_offset
        enriched_bars.append(
            (
                session_close_utc,
                {
                    **bar,
                    "session_close_utc": session_close_utc.isoformat(),
                },
            )
        )

    enriched_bars.sort(key=lambda pair: pair[0])
    sorted_closes = [pair[0] for pair in enriched_bars]
    sorted_bars = [pair[1] for pair in enriched_bars]
    return sorted_bars, sorted_closes


def align_event_to_bar(
    event_ts_utc: str,
    sorted_bars: List[Dict[str, Any]],
    sorted_closes: List[datetime],
    exchange: str = "HKEX",
) -> Dict[str, Any]:
    """
    Map an event UTC timestamp to a trading bar without lookahead bias.

    - If event_utc <= session_close_utc[i] (and > session_close_utc[i-1]), it maps to bar[i].
      Events arriving after close[i-1] or on a weekend/holiday automatically align to the next
      trading session bar[i].
    - If event_utc > session_close_utc[-1], the next trading session is not in historical bars
      yet, so it is tagged 'pending_next_session' for live n+1 inference.
    """
    if not sorted_bars:
        return {
            "alignment_status": "no_market_data",
            "aligned_bar_timestamp_utc": None,
            "aligned_session_close_utc": None,
            "aligned_bar_close": None,
            "next_session_bar_timestamp_utc": None,
        }

    event_dt = _parse_utc(event_ts_utc)
    idx = bisect_left(sorted_closes, event_dt)

    if idx < len(sorted_bars):
        target_bar = sorted_bars[idx]
        next_bar = sorted_bars[idx + 1] if (idx + 1) < len(sorted_bars) else None
        prev_close = sorted_closes[idx - 1] if idx > 0 else None
        bar_start = _parse_utc(target_bar["timestamp"])

        if prev_close is not None and prev_close < event_dt < bar_start:
            status = "aligned_next_session"
        else:
            status = "aligned_in_session"

        return {
            "alignment_status": status,
            "aligned_bar_timestamp_utc": target_bar["timestamp"],
            "aligned_session_close_utc": target_bar["session_close_utc"],
            "aligned_bar_close": target_bar["close"],
            "next_session_bar_timestamp_utc": next_bar["timestamp"] if next_bar else None,
        }

    last_bar = sorted_bars[-1]
    expected_next = _next_weekday_start(_parse_utc(last_bar["timestamp"]), exchange=exchange)
    return {
        "alignment_status": "pending_next_session",
        "aligned_bar_timestamp_utc": None,
        "aligned_session_close_utc": None,
        "aligned_bar_close": None,
        "reference_last_bar_timestamp_utc": last_bar["timestamp"],
        "reference_last_bar_close": last_bar["close"],
        "expected_next_session_utc": expected_next.isoformat(),
    }


def build_aligned_dataset(
    force_refresh: bool = False,
    cache_file: Path = settings.ALIGNED_DATA_CACHE_FILE,
) -> Dict[str, Any]:
    """Align all cached social posts and news articles to OHLCV bars and save to cache."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    market_data = get_market_data(force_refresh=force_refresh)
    social_data = get_social_posts(force_refresh=force_refresh)
    news_data = get_news_articles(force_refresh=force_refresh)

    tickers_market = market_data.get("tickers", {})
    social_posts = social_data.get("posts", [])
    news_articles = news_data.get("articles", [])

    aligned_by_ticker: Dict[str, Any] = {}
    total_aligned_social = 0
    total_pending_social = 0
    total_aligned_news = 0
    total_pending_news = 0

    for ticker_info in TICKERS:
        sym = ticker_info.symbol
        market_entry = tickers_market.get(sym, {})
        ohlcv = market_entry.get("ohlcv", [])
        sorted_bars, sorted_closes = _build_session_schedule(ohlcv, exchange=ticker_info.exchange)

        ticker_social = [p for p in social_posts if p.get("ticker") == sym]
        ticker_news = [a for a in news_articles if a.get("ticker") == sym]

        aligned_social_items: List[Dict[str, Any]] = []
        for post in ticker_social:
            alignment = align_event_to_bar(
                post["timestamp_utc"],
                sorted_bars,
                sorted_closes,
                exchange=ticker_info.exchange,
            )
            if alignment["alignment_status"] == "pending_next_session":
                total_pending_social += 1
            elif alignment["alignment_status"].startswith("aligned"):
                total_aligned_social += 1
            aligned_social_items.append({**post, "alignment": alignment})

        aligned_news_items: List[Dict[str, Any]] = []
        for article in ticker_news:
            alignment = align_event_to_bar(
                article["published_date_utc"],
                sorted_bars,
                sorted_closes,
                exchange=ticker_info.exchange,
            )
            if alignment["alignment_status"] == "pending_next_session":
                total_pending_news += 1
            elif alignment["alignment_status"].startswith("aligned"):
                total_aligned_news += 1
            aligned_news_items.append({**article, "alignment": alignment})

        aligned_by_ticker[sym] = {
            "symbol": sym,
            "name": ticker_info.name,
            "exchange": ticker_info.exchange,
            "currency": ticker_info.currency,
            "current_price": market_entry.get("current_price"),
            "latest_bar_timestamp_utc": sorted_bars[-1]["timestamp"] if sorted_bars else None,
            "latest_session_close_utc": sorted_bars[-1]["session_close_utc"] if sorted_bars else None,
            "social_post_count": len(aligned_social_items),
            "news_article_count": len(aligned_news_items),
            "social_posts": aligned_social_items,
            "news_articles": aligned_news_items,
        }

    payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "ticker_count": len(aligned_by_ticker),
            "total_social_posts": len(social_posts),
            "aligned_social_posts": total_aligned_social,
            "pending_next_session_social_posts": total_pending_social,
            "total_news_articles": len(news_articles),
            "aligned_news_articles": total_aligned_news,
            "pending_next_session_news_articles": total_pending_news,
        },
        "tickers": aligned_by_ticker,
    }

    with cache_file.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    logger.info("Saved aligned dataset to %s", cache_file)
    return payload


def load_cached_aligned_data(cache_file: Path = settings.ALIGNED_DATA_CACHE_FILE) -> Optional[Dict[str, Any]]:
    """Load cached aligned dataset JSON if present."""
    if not cache_file.exists():
        return None
    try:
        with cache_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("tickers"), dict):
            return data
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read aligned data cache %s: %s", cache_file, exc)
    return None


def get_aligned_data(
    force_refresh: bool = False,
    cache_file: Path = settings.ALIGNED_DATA_CACHE_FILE,
) -> Dict[str, Any]:
    """Return cached aligned data unless force_refresh is True or cache is missing."""
    if not force_refresh:
        cached = load_cached_aligned_data(cache_file=cache_file)
        if cached is not None:
            return {**cached, "source": "cache"}

    fresh = build_aligned_dataset(force_refresh=force_refresh, cache_file=cache_file)
    return {**fresh, "source": "computed"}


if __name__ == "__main__":
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    aligned = build_aligned_dataset(force_refresh=False)
    print(f"Aligned dataset saved -> {settings.ALIGNED_DATA_CACHE_FILE}")
    print(f"Summary: {aligned['summary']}")
