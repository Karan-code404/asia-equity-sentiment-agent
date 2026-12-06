"""Gemini LLM multilingual sentiment & signal extraction service."""

from collections import defaultdict
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Literal, Optional, Tuple

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.config import GEMINI_MODEL, TICKERS, TickerInfo, settings
from app.services.aligner import get_aligned_data
from app.services.market_data import get_market_data
from app.services.news_fetcher import get_news_articles

logger = logging.getLogger(__name__)


class IndexedSentimentScore(BaseModel):
    """Per-item sentiment score returned by Gemini."""

    idx: int = Field(..., description="Zero-based index of the social post or news article.")
    score: float = Field(..., ge=-1.0, le=1.0, description="Sentiment score from -1.0 (bearish) to +1.0 (bullish).")


class TickerSentimentExtraction(BaseModel):
    """Structured Gemini output schema for a single ticker."""

    post_scores: List[IndexedSentimentScore] = Field(
        default_factory=list,
        description="Sentiment score for each provided social post index.",
    )
    news_scores: List[IndexedSentimentScore] = Field(
        default_factory=list,
        description="Sentiment score for each provided news article index.",
    )
    direction: Literal["Bullish", "Bearish", "Neutral"] = Field(
        ...,
        description="Overall directional market view.",
    )
    position: Literal["Long", "Short", "Hold"] = Field(
        ...,
        description="Actionable trading stance based on sentiment and technicals.",
    )
    position_rationale: str = Field(
        ...,
        description="Single concise sentence explaining the position using sentiment and S1/R1 technical levels.",
    )
    mentioned_support_levels: List[float] = Field(
        default_factory=list,
        description="Key support price levels explicitly mentioned in social posts or news, in local currency.",
    )
    mentioned_resistance_levels: List[float] = Field(
        default_factory=list,
        description="Key resistance price levels explicitly mentioned in social posts or news, in local currency.",
    )
    key_catalysts: List[str] = Field(
        ...,
        min_length=2,
        max_length=3,
        description="Top 2-3 concise bullet points summarizing key catalysts from traders and news.",
    )


def _clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    """Clamp float to [low, high]."""
    return max(low, min(high, value))


def _engagement_weight(engagement: Dict[str, Any]) -> float:
    """Compute smooth engagement weight (>= 1.0) from likes, reposts, and views."""
    likes = max(0, int(engagement.get("likes", 0) or 0))
    reposts = max(0, int(engagement.get("reposts", 0) or 0))
    views = max(0, int(engagement.get("views", 0) or 0))
    raw_score = likes + (2.0 * reposts) + (0.05 * views)
    return 1.0 + math.log1p(raw_score)


def _filter_plausible_levels(levels: List[float], current_price: float, is_support: bool) -> List[float]:
    """Keep extracted price levels within +/-40% of current_price and consistent with support/resistance side."""
    if current_price <= 0:
        return []
    low_bound = current_price * 0.60
    high_bound = current_price * 1.40
    cleaned: List[float] = []
    for lvl in levels:
        try:
            val = float(lvl)
        except (TypeError, ValueError):
            continue
        if not (low_bound <= val <= high_bound):
            continue
        if is_support and val <= current_price * 1.02:
            cleaned.append(round(val, 2))
        elif not is_support and val >= current_price * 0.98:
            cleaned.append(round(val, 2))
    return sorted(set(cleaned))


def _build_ticker_prompt(
    ticker_info: TickerInfo,
    market_entry: Dict[str, Any],
    social_posts: List[Dict[str, Any]],
    news_articles: List[Dict[str, Any]],
) -> str:
    """Build multilingual analysis prompt for a single ticker."""
    compact_posts = [
        {
            "idx": i,
            "source": p.get("source"),
            "timestamp_utc": p.get("timestamp_utc"),
            "engagement": p.get("engagement", {}),
            "text": (p.get("text") or "")[:400],
        }
        for i, p in enumerate(social_posts)
    ]
    compact_news = [
        {
            "idx": i,
            "published_date_utc": a.get("published_date_utc"),
            "title": a.get("title"),
            "snippet": (a.get("text_snippet") or "")[:500],
        }
        for i, a in enumerate(news_articles)
    ]

    technical_context = {
        "current_price": market_entry.get("current_price"),
        "currency": ticker_info.currency,
        "daily_change_pct": market_entry.get("daily_change_pct"),
        "pivot_point": market_entry.get("pivot_point"),
        "support_levels": market_entry.get("support_levels"),
        "resistance_levels": market_entry.get("resistance_levels"),
    }

    return (
        f"You are an institutional Asia equity quantitative analyst covering {ticker_info.exchange}.\n"
        f"Analyze retail forum sentiment and financial news for {ticker_info.symbol} "
        f"({ticker_info.name} / {ticker_info.local_name}).\n\n"
        "LANGUAGE INSTRUCTIONS:\n"
        "- Social posts may be in Traditional Chinese / Cantonese (LIHKG, AAStocks, including HK slang like "
        "'爆升', '插水', '溝貨', '蟹貨', '燈神'), Korean (Naver Finance, Daum Finance, including slang like "
        "'떡상', '떡락', '물타기', '존버', '매수', '매도'), or English.\n"
        "- Interpret cultural idioms, sarcasm, and retail tone natively without losing nuance.\n"
        "- Return ALL output fields (position_rationale, key_catalysts) in clear, concise English.\n\n"
        "SCORING RULES:\n"
        "- Score EVERY social post index in `post_scores` from -1.0 (strongly bearish) to +1.0 (strongly bullish). "
        "Use 0.0 for purely informational price listings or off-topic posts.\n"
        "- Score EVERY news article index in `news_scores` from -1.0 to +1.0 based on fundamental/price impact.\n"
        "- For `mentioned_support_levels` and `mentioned_resistance_levels`, ONLY include specific stock price targets "
        "or support/resistance levels for this stock in its trading currency "
        f"({ticker_info.currency}, current price ~{market_entry.get('current_price')}). Do NOT include index points "
        "(like Hang Seng Index 27,000 or KOSPI) or dates.\n"
        "- Provide `direction` ('Bullish', 'Bearish', or 'Neutral'), `position` ('Long', 'Short', or 'Hold'), "
        "a single-sentence `position_rationale` referencing both sentiment and S1/R1 levels, and 2-3 `key_catalysts`.\n\n"
        f"TECHNICAL CONTEXT:\n{json.dumps(technical_context, ensure_ascii=False)}\n\n"
        f"SOCIAL POSTS ({len(compact_posts)} items):\n{json.dumps(compact_posts, ensure_ascii=False)}\n\n"
        f"NEWS ARTICLES ({len(compact_news)} items):\n{json.dumps(compact_news, ensure_ascii=False)}\n"
    )


def _call_gemini_structured(
    client: genai.Client,
    prompt: str,
    model_name: str = GEMINI_MODEL,
) -> Tuple[TickerSentimentExtraction, str]:
    """Invoke Gemini with strict Pydantic JSON schema output and fallback model support."""
    models_to_try = list(dict.fromkeys([model_name, "gemini-3.5-flash-lite", "gemini-3.8-flash"]))

    last_error: Optional[Exception] = None
    for candidate_model in models_to_try:
        try:
            response = client.models.generate_content(
                model=candidate_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=TickerSentimentExtraction,
                ),
            )
            if response.parsed is not None and isinstance(response.parsed, TickerSentimentExtraction):
                return response.parsed, candidate_model
            raw_text = (response.text or "").strip()
            return TickerSentimentExtraction.model_validate_json(raw_text), candidate_model
        except Exception as exc:  # noqa: BLE001
            logger.warning("Gemini model %s failed (%s)", candidate_model, exc)
            last_error = exc

    raise RuntimeError(f"All Gemini models failed: {last_error}")


def _aggregate_ticker_scores_and_daily(
    ticker_info: TickerInfo,
    extraction: TickerSentimentExtraction,
    social_posts: List[Dict[str, Any]],
    news_articles: List[Dict[str, Any]],
) -> Tuple[float, float, float, List[Dict[str, Any]]]:
    """Compute engagement-weighted social, news, combined scores and daily time-series features."""
    post_score_map = {item.idx: _clamp(item.score) for item in extraction.post_scores}
    news_score_map = {item.idx: _clamp(item.score) for item in extraction.news_scores}

    weighted_sum = 0.0
    total_weight = 0.0
    daily_buckets: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "post_scores": [],
            "post_weights": [],
            "news_scores": [],
            "total_engagement": 0,
            "aligned_bar_timestamps": set(),
        }
    )

    for idx, post in enumerate(social_posts):
        score = post_score_map.get(idx, 0.0)
        engagement = post.get("engagement") or {}
        weight = _engagement_weight(engagement)
        weighted_sum += score * weight
        total_weight += weight

        date_utc = (post.get("timestamp_utc") or "")[:10]
        if date_utc:
            bucket = daily_buckets[date_utc]
            bucket["post_scores"].append(score)
            bucket["post_weights"].append(weight)
            bucket["total_engagement"] += (
                int(engagement.get("likes", 0) or 0)
                + int(engagement.get("reposts", 0) or 0)
                + int(engagement.get("views", 0) or 0)
            )
            aligned_ts = (post.get("alignment") or {}).get("aligned_bar_timestamp_utc")
            if aligned_ts:
                bucket["aligned_bar_timestamps"].add(aligned_ts)

    social_sentiment = _clamp(weighted_sum / total_weight) if total_weight > 0 else 0.0

    news_score_values: List[float] = []
    for idx, article in enumerate(news_articles):
        score = news_score_map.get(idx, 0.0)
        news_score_values.append(score)
        date_utc = (article.get("published_date_utc") or "")[:10]
        if date_utc:
            bucket = daily_buckets[date_utc]
            bucket["news_scores"].append(score)
            aligned_ts = (article.get("alignment") or {}).get("aligned_bar_timestamp_utc")
            if aligned_ts:
                bucket["aligned_bar_timestamps"].add(aligned_ts)

    news_sentiment = _clamp(sum(news_score_values) / len(news_score_values)) if news_score_values else 0.0

    if social_posts and news_articles:
        combined_sentiment = _clamp((0.55 * social_sentiment) + (0.45 * news_sentiment))
    elif social_posts:
        combined_sentiment = social_sentiment
    elif news_articles:
        combined_sentiment = news_sentiment
    else:
        combined_sentiment = 0.0

    daily_rows: List[Dict[str, Any]] = []
    for date_utc in sorted(daily_buckets.keys()):
        b = daily_buckets[date_utc]
        p_scores = b["post_scores"]
        p_weights = b["post_weights"]
        n_scores = b["news_scores"]

        avg_post = sum(p_scores) / len(p_scores) if p_scores else 0.0
        weighted_post = (
            sum(s * w for s, w in zip(p_scores, p_weights)) / sum(p_weights)
            if p_scores and sum(p_weights) > 0
            else 0.0
        )
        avg_news = sum(n_scores) / len(n_scores) if n_scores else 0.0

        if p_scores and n_scores:
            daily_combined = (0.55 * weighted_post) + (0.45 * avg_news)
        elif p_scores:
            daily_combined = weighted_post
        else:
            daily_combined = avg_news

        aligned_bars = sorted(b["aligned_bar_timestamps"])
        daily_rows.append(
            {
                "ticker": ticker_info.symbol,
                "exchange": ticker_info.exchange,
                "date_utc": date_utc,
                "aligned_bar_timestamp_utc": aligned_bars[-1] if aligned_bars else None,
                "daily_post_count": len(p_scores),
                "daily_news_count": len(n_scores),
                "daily_avg_sentiment": round(avg_post if p_scores else avg_news, 4),
                "daily_engagement_weighted_sentiment": round(weighted_post, 4),
                "daily_news_sentiment": round(avg_news, 4),
                "daily_combined_sentiment": round(daily_combined, 4),
                "total_engagement": b["total_engagement"],
            }
        )

    return (
        round(social_sentiment, 4),
        round(news_sentiment, 4),
        round(combined_sentiment, 4),
        daily_rows,
    )


def analyze_all_sentiment(
    force_refresh_inputs: bool = False,
    signals_cache_file: Path = settings.SENTIMENT_SIGNALS_CACHE_FILE,
    daily_cache_file: Path = settings.DAILY_SENTIMENT_CACHE_FILE,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Gemini sentiment extraction across all 10 tickers and save signals + daily features."""
    if not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set in environment/.env.")

    signals_cache_file.parent.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=settings.GEMINI_API_KEY)
    now_utc = datetime.now(timezone.utc)

    market_data = get_market_data(force_refresh=force_refresh_inputs)
    aligned_data = get_aligned_data(force_refresh=force_refresh_inputs)
    news_data = get_news_articles(force_refresh=force_refresh_inputs)

    market_tickers = market_data.get("tickers", {})
    aligned_tickers = aligned_data.get("tickers", {})
    all_news = news_data.get("articles", [])

    signals_by_ticker: Dict[str, Any] = {}
    all_daily_features: List[Dict[str, Any]] = []
    errors: Dict[str, str] = {}
    model_used: str = GEMINI_MODEL

    for ticker_info in TICKERS:
        sym = ticker_info.symbol
        market_entry = market_tickers.get(sym, {})
        aligned_entry = aligned_tickers.get(sym, {})
        social_posts = aligned_entry.get("social_posts", [])
        news_articles = aligned_entry.get("news_articles") or [
            a for a in all_news if a.get("ticker") == sym
        ]

        try:
            logger.info(
                "Analyzing sentiment for %s (%s): %d social posts, %d news articles",
                sym,
                ticker_info.name,
                len(social_posts),
                len(news_articles),
            )
            prompt = _build_ticker_prompt(
                ticker_info=ticker_info,
                market_entry=market_entry,
                social_posts=social_posts,
                news_articles=news_articles,
            )
            extraction, model_used = _call_gemini_structured(client=client, prompt=prompt)

            social_score, news_score, combined_score, daily_rows = _aggregate_ticker_scores_and_daily(
                ticker_info=ticker_info,
                extraction=extraction,
                social_posts=social_posts,
                news_articles=news_articles,
            )

            current_price = float(market_entry.get("current_price") or 0.0)
            tech_support = dict(market_entry.get("support_levels") or {})
            tech_resistance = dict(market_entry.get("resistance_levels") or {})
            tech_support["mentioned_levels"] = _filter_plausible_levels(
                extraction.mentioned_support_levels,
                current_price=current_price,
                is_support=True,
            )
            tech_resistance["mentioned_levels"] = _filter_plausible_levels(
                extraction.mentioned_resistance_levels,
                current_price=current_price,
                is_support=False,
            )

            signals_by_ticker[sym] = {
                "ticker": sym,
                "asset_name": ticker_info.name,
                "exchange": ticker_info.exchange,
                "currency": ticker_info.currency,
                "current_price": current_price,
                "daily_change_pct": market_entry.get("daily_change_pct", 0.0),
                "social_mentions_count": len(social_posts),
                "news_articles_count": len(news_articles),
                "social_sentiment_score": social_score,
                "news_sentiment_score": news_score,
                "combined_sentiment_score": combined_score,
                "direction": extraction.direction,
                "position": extraction.position,
                "position_rationale": extraction.position_rationale.strip(),
                "support_levels": tech_support,
                "resistance_levels": tech_resistance,
                "key_catalysts": [c.strip() for c in extraction.key_catalysts],
            }
            all_daily_features.extend(daily_rows)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed Gemini sentiment analysis for %s: %s", sym, exc)
            errors[sym] = str(exc)

    signals_payload: Dict[str, Any] = {
        "generated_at_utc": now_utc.isoformat(),
        "model": model_used,
        "ticker_count": len(signals_by_ticker),
        "signals": signals_by_ticker,
        "errors": errors,
    }

    daily_payload: Dict[str, Any] = {
        "generated_at_utc": now_utc.isoformat(),
        "model": model_used,
        "row_count": len(all_daily_features),
        "features": all_daily_features,
    }

    if signals_by_ticker:
        with signals_cache_file.open("w", encoding="utf-8") as fh:
            json.dump(signals_payload, fh, indent=2, ensure_ascii=False)
        with daily_cache_file.open("w", encoding="utf-8") as fh:
            json.dump(daily_payload, fh, indent=2, ensure_ascii=False)
        logger.info("Saved sentiment signals to %s and %d daily feature rows to %s", signals_cache_file, len(all_daily_features), daily_cache_file)
    else:
        logger.error("No sentiment signals produced; skipping cache writes.")

    return signals_payload, daily_payload


def load_cached_sentiment_signals(
    cache_file: Path = settings.SENTIMENT_SIGNALS_CACHE_FILE,
) -> Optional[Dict[str, Any]]:
    """Load cached sentiment signals JSON if available."""
    if not cache_file.exists():
        return None
    try:
        with cache_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("signals"), dict) and data["signals"]:
            return data
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read sentiment signals cache %s: %s", cache_file, exc)
    return None


def get_sentiment_signals(force_refresh: bool = False) -> Dict[str, Any]:
    """Return cached sentiment signals when available unless force_refresh is True."""
    if not force_refresh:
        cached = load_cached_sentiment_signals()
        if cached is not None:
            return {**cached, "source": "cache"}

    signals_payload, _ = analyze_all_sentiment(force_refresh_inputs=False)
    return {**signals_payload, "source": "gemini"}


if __name__ == "__main__":
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    signals_res, daily_res = analyze_all_sentiment(force_refresh_inputs=False)
    print(
        f"Sentiment Extraction Complete | Model: {signals_res['model']} | "
        f"Tickers: {signals_res['ticker_count']}/{len(TICKERS)} | Daily rows: {daily_res['row_count']}"
    )
    print("-" * 110)
    print(f"{'Ticker':<10} | {'Exch':<4} | {'Mentions':>8} | {'Combined':>8} | {'Direction':<8} | {'Position':<8} | {'S1':>10} | {'R1':>10}")
    print("-" * 110)
    for sym, sig in signals_res["signals"].items():
        s1 = sig["support_levels"].get("s1", 0.0)
        r1 = sig["resistance_levels"].get("r1", 0.0)
        print(
            f"{sym:<10} | {sig['exchange']:<4} | {sig['social_mentions_count']:>8} | "
            f"{sig['combined_sentiment_score']:>+8.3f} | {sig['direction']:<8} | {sig['position']:<8} | "
            f"{s1:>10.2f} | {r1:>10.2f}"
        )
    if signals_res.get("errors"):
        print(f"Errors: {signals_res['errors']}", file=sys.stderr)
        sys.exit(1)
