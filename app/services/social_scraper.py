"""Social media scraping service via Apify with normalization and local caching."""

from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from apify_client import ApifyClient

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.config import (
    APIFY_CHEERIO_SCRAPER_ACTOR_ID,
    APIFY_GOOGLE_SEARCH_ACTOR_ID,
    EXCHANGE_SOURCES,
    SOCIAL_LOOKBACK_DAYS,
    SOCIAL_MAX_RESULTS_PER_SOURCE,
    TICKERS,
    TickerInfo,
    settings,
)

logger = logging.getLogger(__name__)

_EXCHANGE_TIMEZONES: Dict[str, timezone] = {
    "HKEX": timezone(timedelta(hours=8)),
    "KRX": timezone(timedelta(hours=9)),
}

_NAVER_BOARD_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { $, request } = context;
    const { ticker, exchange, source, baseUrl } = request.userData;
    const rows = [];
    $('table.type2 tbody tr, table.type2 tr').each((_, el) => {
        const titleAnchor = $(el).find('td.title a').first();
        if (!titleAnchor.length) return;
        const title = titleAnchor.text().replace(/\\s+/g, ' ').trim();
        if (!title) return;
        const href = titleAnchor.attr('href') || '';
        const url = href.startsWith('http') ? href : `${baseUrl}${href}`;
        const cells = $(el).find('td');
        const dateText = $(cells[0]).text().replace(/\\s+/g, ' ').trim();
        const viewsText = $(cells[3]).text().replace(/[^0-9]/g, '');
        const likesText = $(cells[4]).text().replace(/[^0-9]/g, '');
        rows.push({
            ticker,
            exchange,
            source,
            title,
            url,
            dateText,
            views: viewsText ? parseInt(viewsText, 10) : 0,
            likes: likesText ? parseInt(likesText, 10) : 0,
        });
    });
    return rows.slice(0, 12);
}
""".strip()


def _parse_int(value: Any, default: int = 0) -> int:
    """Safely parse integer metrics."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return max(0, int(value))
    if isinstance(value, str):
        digits = re.sub(r"[^0-9]", "", value)
        return int(digits) if digits else default
    return default


def _parse_to_utc_iso(
    raw_date: Optional[str],
    exchange: str,
    now_utc: Optional[datetime] = None,
) -> str:
    """Parse absolute or relative date strings into UTC ISO-8601 strings."""
    reference = now_utc or datetime.now(timezone.utc)
    local_tz = _EXCHANGE_TIMEZONES.get(exchange, timezone.utc)

    if not raw_date or not isinstance(raw_date, str):
        return reference.isoformat()

    cleaned = raw_date.strip()
    if not cleaned:
        return reference.isoformat()

    # Relative time expressions (English, Korean, Traditional Chinese)
    rel_patterns: Tuple[Tuple[str, str], ...] = (
        (r"(\d+)\s*(?:minute|min|mins|minutes)s?\s*ago", "minutes"),
        (r"(\d+)\s*(?:hour|hr|hrs|hours)s?\s*ago", "hours"),
        (r"(\d+)\s*(?:day|days)\s*ago", "days"),
        (r"(\d+)\s*(?:week|weeks)\s*ago", "weeks"),
        (r"(\d+)\s*분\s*전", "minutes"),
        (r"(\d+)\s*시간\s*전", "hours"),
        (r"(\d+)\s*일\s*전", "days"),
        (r"(\d+)\s*分鐘前", "minutes"),
        (r"(\d+)\s*小時前", "hours"),
        (r"(\d+)\s*日前", "days"),
    )
    lowered = cleaned.lower()
    if lowered in {"just now", "today", "오늘", "今天"}:
        return reference.isoformat()
    if lowered in {"yesterday", "어제", "昨天"}:
        return (reference - timedelta(days=1)).isoformat()

    for pattern, unit in rel_patterns:
        match = re.search(pattern, lowered)
        if match:
            amount = int(match.group(1))
            if unit == "weeks":
                delta = timedelta(weeks=amount)
            else:
                delta = timedelta(**{unit: amount})
            return (reference - delta).isoformat()

    # ISO-8601 strings
    iso_candidate = cleaned.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=local_tz)
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        pass

    # Common date/datetime formats from Google snippets and Naver/HK forums
    date_formats = (
        "%Y.%m.%d %H:%M:%S",
        "%Y.%m.%d %H:%M",
        "%Y.%m.%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d",
        "%b %d, %Y",
        "%B %d, %Y",
        "%d %b %Y",
        "%d %B %Y",
    )
    for fmt in date_formats:
        try:
            dt = datetime.strptime(cleaned, fmt)
            dt = dt.replace(tzinfo=local_tz)
            return dt.astimezone(timezone.utc).isoformat()
        except ValueError:
            continue

    return reference.isoformat()


def _build_google_search_queries(
    lookback_days: int,
    tickers: Tuple[TickerInfo, ...] = TICKERS,
) -> Tuple[List[str], Dict[str, Tuple[TickerInfo, str]]]:
    """Build targeted site: + after: queries for all tickers and their exchange sources."""
    cutoff_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    queries: List[str] = []
    query_lookup: Dict[str, Tuple[TickerInfo, str]] = {}

    for ticker_info in tickers:
        code = ticker_info.symbol.split(".")[0]
        term_list = [ticker_info.symbol, code, ticker_info.name, ticker_info.local_name]
        if ticker_info.exchange == "HKEX" and code.isdigit() and len(code) == 4:
            term_list.append(code.zfill(5))
        terms = "(" + " OR ".join(f'"{t}"' for t in dict.fromkeys(term_list)) + ")"

        for source_name, domain in EXCHANGE_SOURCES[ticker_info.exchange]:
            if domain == "finance.naver.com":
                site_clause = "(site:finance.naver.com OR site:m.stock.naver.com)"
            else:
                site_clause = f"site:{domain}"
            query = f"{site_clause} {terms} after:{cutoff_date}"
            queries.append(query)
            query_lookup[query] = (ticker_info, source_name)

    return queries, query_lookup


def _normalize_post(
    ticker: str,
    exchange: str,
    source: str,
    timestamp_utc: str,
    text: str,
    url: str,
    likes: int = 0,
    reposts: int = 0,
    views: int = 0,
    author_followers: int = 0,
) -> Dict[str, Any]:
    """Build a normalized social post dictionary matching the unified schema."""
    return {
        "ticker": ticker,
        "exchange": exchange,
        "source": source,
        "timestamp_utc": timestamp_utc,
        "text": text.strip(),
        "engagement": {
            "likes": _parse_int(likes),
            "reposts": _parse_int(reposts),
            "views": _parse_int(views),
        },
        "author_followers": _parse_int(author_followers),
        "url": url.strip(),
    }


def _extract_dataset_id(run: Any) -> Optional[str]:
    """Extract defaultDatasetId from either an Apify Run Pydantic model or a dict."""
    if run is None:
        return None
    if isinstance(run, dict):
        return run.get("defaultDatasetId") or run.get("default_dataset_id")
    return getattr(run, "default_dataset_id", None) or getattr(run, "defaultDatasetId", None)


def _normalize_google_search_items(
    dataset_items: List[Dict[str, Any]],
    query_lookup: Dict[str, Tuple[TickerInfo, str]],
    now_utc: datetime,
) -> List[Dict[str, Any]]:
    """Normalize apify/google-search-scraper dataset items into unified social posts."""
    normalized: List[Dict[str, Any]] = []

    for page_item in dataset_items:
        term = (page_item.get("searchQuery") or {}).get("term", "")
        meta = query_lookup.get(term)
        if meta is None:
            stripped_term = " ".join(term.split())
            for q_str, q_meta in query_lookup.items():
                if " ".join(q_str.split()) == stripped_term:
                    meta = q_meta
                    break
        if meta is None:
            continue

        ticker_info, source_name = meta
        for res in page_item.get("organicResults") or []:
            url = res.get("url") or ""
            title = (res.get("title") or "").strip()
            description = (res.get("description") or "").strip()
            if description == "No information is available for this page.":
                description = ""
            combined_text = f"{title} — {description}" if title and description else (title or description)
            if not combined_text or not url:
                continue

            raw_date = res.get("date")
            if not raw_date and description:
                prefix_match = re.match(
                    r"^([A-Z][a-z]{2}\s+\d{1,2},\s+\d{4}|\d+\s+(?:hour|hours|day|days|minute|minutes)\s+ago)\s*[—\-·]",
                    description,
                )
                if prefix_match:
                    raw_date = prefix_match.group(1)

            likes = 0
            if source_name == "LIHKG" and description:
                like_match = re.search(r"(\d+)\s*Like", description, re.IGNORECASE)
                if like_match:
                    likes = int(like_match.group(1))

            timestamp_utc = _parse_to_utc_iso(raw_date, exchange=ticker_info.exchange, now_utc=now_utc)
            normalized.append(
                _normalize_post(
                    ticker=ticker_info.symbol,
                    exchange=ticker_info.exchange,
                    source=source_name,
                    timestamp_utc=timestamp_utc,
                    text=combined_text,
                    url=url,
                    likes=likes,
                )
            )

    return normalized


def _scrape_via_google_search(
    client: ApifyClient,
    lookback_days: int,
    max_results_per_source: int,
    now_utc: datetime,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run batched apify/google-search-scraper across all 10 tickers and 4 forum domains."""
    queries, query_lookup = _build_google_search_queries(lookback_days=lookback_days)
    run_input = {
        "queries": "\n".join(queries),
        "resultsPerPage": max_results_per_source,
        "maxPagesPerQuery": 1,
        "saveHtml": False,
        "saveHtmlToKeyValueStore": False,
    }

    logger.info(
        "Running Apify Actor %s for %d queries (max %d results/query)",
        APIFY_GOOGLE_SEARCH_ACTOR_ID,
        len(queries),
        max_results_per_source,
    )
    run = client.actor(APIFY_GOOGLE_SEARCH_ACTOR_ID).call(run_input=run_input, logger=None)
    dataset_id = _extract_dataset_id(run)
    if not dataset_id:
        raise RuntimeError(f"Apify actor {APIFY_GOOGLE_SEARCH_ACTOR_ID} did not return a dataset.")

    dataset_items = list(client.dataset(dataset_id).iterate_items())
    normalized = _normalize_google_search_items(dataset_items, query_lookup, now_utc)

    # Targeted single retry only for queries that returned 0 results due to transient Google blocks
    returned_terms = {
        " ".join(((item.get("searchQuery") or {}).get("term", "")).split())
        for item in dataset_items
        if item.get("organicResults")
    }
    missing_queries = [q for q in queries if " ".join(q.split()) not in returned_terms]
    if missing_queries and len(missing_queries) < len(queries):
        logger.info("Retrying %d empty Google Search queries once", len(missing_queries))
        retry_run = client.actor(APIFY_GOOGLE_SEARCH_ACTOR_ID).call(
            run_input={**run_input, "queries": "\n".join(missing_queries)},
            logger=None,
        )
        retry_dataset_id = _extract_dataset_id(retry_run)
        if retry_dataset_id:
            retry_items = list(client.dataset(retry_dataset_id).iterate_items())
            dataset_items.extend(retry_items)
            normalized.extend(_normalize_google_search_items(retry_items, query_lookup, now_utc))

    return normalized, dataset_items


def _scrape_naver_boards_cheerio(
    client: ApifyClient,
    max_results_per_ticker: int,
    now_utc: datetime,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Scrape live Naver Finance stock discussion boards for KRX tickers via apify/cheerio-scraper."""
    krx_tickers = [t for t in TICKERS if t.exchange == "KRX"]
    start_urls = [
        {
            "url": f"https://finance.naver.com/item/board.naver?code={t.symbol.split('.')[0]}",
            "userData": {
                "ticker": t.symbol,
                "exchange": t.exchange,
                "source": "Naver Finance",
                "baseUrl": "https://finance.naver.com",
            },
        }
        for t in krx_tickers
    ]

    run_input = {
        "startUrls": start_urls,
        "maxRequestsPerCrawl": len(start_urls),
        "maxConcurrency": 3,
        "pageFunction": _NAVER_BOARD_PAGE_FUNCTION,
    }

    logger.info(
        "Running Apify Actor %s for %d KRX Naver Finance boards",
        APIFY_CHEERIO_SCRAPER_ACTOR_ID,
        len(start_urls),
    )
    run = client.actor(APIFY_CHEERIO_SCRAPER_ACTOR_ID).call(run_input=run_input)
    dataset_id = _extract_dataset_id(run)
    if not dataset_id:
        return [], []

    dataset_items = list(client.dataset(dataset_id).iterate_items())
    normalized: List[Dict[str, Any]] = []
    cutoff_utc = now_utc - timedelta(days=SOCIAL_LOOKBACK_DAYS)

    for item in dataset_items:
        ticker = item.get("ticker")
        url = item.get("url") or ""
        title = (item.get("title") or "").strip()
        if not ticker or not title or not url:
            continue

        ts_iso = _parse_to_utc_iso(item.get("dateText"), exchange="KRX", now_utc=now_utc)
        ts_dt = datetime.fromisoformat(ts_iso)
        if ts_dt < cutoff_utc:
            continue

        normalized.append(
            _normalize_post(
                ticker=ticker,
                exchange="KRX",
                source="Naver Finance",
                timestamp_utc=ts_iso,
                text=title,
                url=url,
                likes=item.get("likes", 0),
                views=item.get("views", 0),
            )
        )

    # Cap per ticker
    per_ticker_counts: Dict[str, int] = {}
    capped: List[Dict[str, Any]] = []
    for post in normalized:
        sym = post["ticker"]
        if per_ticker_counts.get(sym, 0) < max_results_per_ticker:
            capped.append(post)
            per_ticker_counts[sym] = per_ticker_counts.get(sym, 0) + 1

    return capped, dataset_items


def _summarize_counts(posts: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """Aggregate post counts by ticker and source."""
    summary: Dict[str, Dict[str, int]] = {
        t.symbol: {src_name: 0 for src_name, _ in EXCHANGE_SOURCES[t.exchange]}
        for t in TICKERS
    }
    for post in posts:
        sym = post.get("ticker")
        src = post.get("source")
        if sym in summary and src in summary[sym]:
            summary[sym][src] += 1
    return summary


def scrape_all_social_posts(
    lookback_days: int = settings.SOCIAL_LOOKBACK_DAYS,
    max_results_per_source: int = SOCIAL_MAX_RESULTS_PER_SOURCE,
    cache_file: Path = settings.SOCIAL_POSTS_CACHE_FILE,
    use_cheerio: bool = False,
) -> Dict[str, Any]:
    """Scrape social media posts for all 10 tickers via Apify and persist to cache."""
    if not settings.APIFY_API_TOKEN:
        raise ValueError("APIFY_API_TOKEN is not set in environment/.env.")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    client = ApifyClient(token=settings.APIFY_API_TOKEN)
    now_utc = datetime.now(timezone.utc)

    all_posts: List[Dict[str, Any]] = []
    raw_records: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    # 1. Optional direct Naver Finance board extraction (requires full Apify actor permissions)
    if use_cheerio:
        try:
            naver_posts, naver_raw = _scrape_naver_boards_cheerio(
                client=client,
                max_results_per_ticker=max_results_per_source,
                now_utc=now_utc,
            )
            all_posts.extend(naver_posts)
            raw_records[APIFY_CHEERIO_SCRAPER_ACTOR_ID] = naver_raw
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cheerio Naver board scrape failed (%s); Google Search fallback will cover it.", exc)
            errors["naver_cheerio"] = str(exc)

    # 2. Google Search discovery across LIHKG, AAStocks, Naver Finance, Daum Finance
    try:
        google_posts, google_raw = _scrape_via_google_search(
            client=client,
            lookback_days=lookback_days,
            max_results_per_source=max_results_per_source,
            now_utc=now_utc,
        )
        all_posts.extend(google_posts)
        raw_records[APIFY_GOOGLE_SEARCH_ACTOR_ID] = google_raw
    except Exception as exc:  # noqa: BLE001
        logger.exception("Apify Google Search scrape failed: %s", exc)
        errors["google_search"] = str(exc)

    # Deduplicate by (ticker, source, url), preferring posts with engagement data
    deduped: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for post in all_posts:
        key = (post["ticker"], post["source"], post["url"])
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = post
        else:
            existing_eng = existing["engagement"]["views"] + existing["engagement"]["likes"]
            new_eng = post["engagement"]["views"] + post["engagement"]["likes"]
            if new_eng > existing_eng:
                deduped[key] = post

    # Sort newest first
    final_posts = sorted(deduped.values(), key=lambda p: p["timestamp_utc"], reverse=True)
    counts_by_ticker = _summarize_counts(final_posts)

    payload: Dict[str, Any] = {
        "generated_at_utc": now_utc.isoformat(),
        "lookback_days": lookback_days,
        "apify_actors": {
            "google_search": APIFY_GOOGLE_SEARCH_ACTOR_ID,
            "cheerio_scraper": APIFY_CHEERIO_SCRAPER_ACTOR_ID,
        },
        "post_count": len(final_posts),
        "counts_by_ticker": counts_by_ticker,
        "posts": final_posts,
        "raw": raw_records,
        "errors": errors,
    }

    if final_posts:
        with cache_file.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        logger.info("Saved %d normalized social posts to %s", len(final_posts), cache_file)
    else:
        logger.error("No social posts collected; skipping cache overwrite at %s", cache_file)

    return payload


def load_cached_social_posts(cache_file: Path = settings.SOCIAL_POSTS_CACHE_FILE) -> Optional[Dict[str, Any]]:
    """Load cached social posts JSON if present and non-empty."""
    if not cache_file.exists():
        return None
    try:
        with cache_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("posts"), list):
            return data
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read social posts cache %s: %s", cache_file, exc)
    return None


def get_social_posts(
    force_refresh: bool = False,
    lookback_days: int = settings.SOCIAL_LOOKBACK_DAYS,
    max_results_per_source: int = SOCIAL_MAX_RESULTS_PER_SOURCE,
    cache_file: Path = settings.SOCIAL_POSTS_CACHE_FILE,
) -> Dict[str, Any]:
    """Return cached social posts when available unless force_refresh is True."""
    if not force_refresh:
        cached = load_cached_social_posts(cache_file=cache_file)
        if cached is not None:
            return {**cached, "source": "cache"}

    fresh = scrape_all_social_posts(
        lookback_days=lookback_days,
        max_results_per_source=max_results_per_source,
        cache_file=cache_file,
    )
    return {**fresh, "source": "apify"}


if __name__ == "__main__":
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    result = get_social_posts(force_refresh=True)
    print(f"Collected {result['post_count']} social posts -> {settings.SOCIAL_POSTS_CACHE_FILE}")
    for sym, src_counts in result["counts_by_ticker"].items():
        print(f"  {sym:<10} | {src_counts}")
    if result.get("errors"):
        print(f"Warnings/Errors: {result['errors']}")
