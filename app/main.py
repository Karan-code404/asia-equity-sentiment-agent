"""FastAPI application for the HengSeng & KRX Sentiment Price Prediction Agent."""

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from app.config import EXCHANGES, EXCHANGE_SOURCES, TICKERS, TICKER_MAP, settings
from app.services.market_data import get_market_data
from app.services.news_fetcher import get_news_articles
from app.services.predictor import get_predictions
from app.services.report_generator import generate_html_report
from app.services.sentiment_agent import get_sentiment_signals
from app.services.social_scraper import get_social_posts

app = FastAPI(
    title="HengSeng & KRX Sentiment Price Prediction Agent",
    version="1.0.0",
    description="Market data, technical levels, social/news ingestion, Gemini sentiment signals, walk-forward n+1 price prediction, and interactive dashboard for HKEX and KRX equities.",
)


@app.get("/", response_class=HTMLResponse)
def read_dashboard(
    refresh: bool = Query(default=False, description="Regenerate HTML report from cached pipeline outputs"),
) -> HTMLResponse:
    """Serve the interactive standalone HTML visual report."""
    report_path = settings.SENTIMENT_REPORT_FILE
    if refresh or not report_path.exists():
        generate_html_report(output_file=report_path)
    return HTMLResponse(content=report_path.read_text(encoding="utf-8"), status_code=200)


def _validate_ticker(ticker: str) -> str:
    """Normalize and validate ticker symbol against configured universe."""
    normalized = ticker.strip().upper()
    if normalized not in TICKER_MAP:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown ticker '{ticker}'. Configured tickers: {', '.join(TICKER_MAP.keys())}",
        )
    return normalized


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Return service health status and configured ticker/cache summary."""
    return {
        "status": "ok",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "configured_tickers": len(TICKERS),
        "exchanges": {exchange: len(items) for exchange, items in EXCHANGES.items()},
        "caches": {
            "market_data": settings.MARKET_DATA_CACHE_FILE.exists(),
            "social_posts": settings.SOCIAL_POSTS_CACHE_FILE.exists(),
            "news_articles": settings.NEWS_ARTICLES_CACHE_FILE.exists(),
            "aligned_data": settings.ALIGNED_DATA_CACHE_FILE.exists(),
            "sentiment_signals": settings.SENTIMENT_SIGNALS_CACHE_FILE.exists(),
            "daily_sentiment_features": settings.DAILY_SENTIMENT_CACHE_FILE.exists(),
            "predictions": settings.PREDICTIONS_CACHE_FILE.exists(),
        },
    }


@app.get("/api/market-data")
def read_market_data(
    refresh: bool = Query(default=False, description="Bypass local cache and fetch fresh data from yfinance"),
    exchange: Optional[str] = Query(default=None, description="Optional exchange filter: HKEX or KRX"),
    include_ohlcv: bool = Query(default=True, description="Include historical OHLCV bars in the response"),
) -> Dict[str, Any]:
    """Return market prices, daily changes, support/resistance levels, and optional OHLCV history."""
    data = get_market_data(force_refresh=refresh)

    if exchange is not None:
        normalized_exchange = exchange.strip().upper()
        if normalized_exchange not in EXCHANGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported exchange '{exchange}'. Choose from: {', '.join(EXCHANGES.keys())}",
            )
        tickers = {
            sym: item
            for sym, item in data.get("tickers", {}).items()
            if item.get("exchange") == normalized_exchange
        }
    else:
        tickers = data.get("tickers", {})

    if not include_ohlcv:
        tickers = {
            sym: {k: v for k, v in item.items() if k != "ohlcv"}
            for sym, item in tickers.items()
        }

    return {
        "generated_at_utc": data.get("generated_at_utc"),
        "source": data.get("source"),
        "lookback_days": data.get("lookback_days"),
        "ticker_count": len(tickers),
        "tickers": tickers,
        "errors": data.get("errors", {}),
    }


@app.get("/api/social-posts/{ticker}")
def read_social_posts(
    ticker: str,
    refresh: bool = Query(default=False, description="Bypass local cache and re-scrape via Apify"),
) -> Dict[str, Any]:
    """Return cached or freshly scraped social posts for a specific ticker."""
    symbol = _validate_ticker(ticker)
    ticker_info = TICKER_MAP[symbol]
    data = get_social_posts(force_refresh=refresh)
    posts = [p for p in data.get("posts", []) if p.get("ticker") == symbol]

    source_counts = {src_name: 0 for src_name, _ in EXCHANGE_SOURCES[ticker_info.exchange]}
    for post in posts:
        src = post.get("source")
        if src in source_counts:
            source_counts[src] += 1

    return {
        "ticker": symbol,
        "name": ticker_info.name,
        "exchange": ticker_info.exchange,
        "generated_at_utc": data.get("generated_at_utc"),
        "cache_source": data.get("source"),
        "post_count": len(posts),
        "counts_by_source": source_counts,
        "posts": posts,
    }


@app.get("/api/news/{ticker}")
def read_news_articles(
    ticker: str,
    refresh: bool = Query(default=False, description="Bypass local cache and re-fetch via Exa"),
) -> Dict[str, Any]:
    """Return cached or freshly fetched Exa financial news articles for a specific ticker."""
    symbol = _validate_ticker(ticker)
    ticker_info = TICKER_MAP[symbol]
    data = get_news_articles(force_refresh=refresh)
    articles = [a for a in data.get("articles", []) if a.get("ticker") == symbol]

    return {
        "ticker": symbol,
        "name": ticker_info.name,
        "exchange": ticker_info.exchange,
        "generated_at_utc": data.get("generated_at_utc"),
        "cache_source": data.get("source"),
        "article_count": len(articles),
        "articles": articles,
    }


@app.get("/api/signals")
def read_all_signals(
    refresh: bool = Query(default=False, description="Bypass local cache and re-run Gemini sentiment analysis"),
) -> Dict[str, Any]:
    """Return all ticker sentiment signals sorted by combined_sentiment_score and mentions, grouped by exchange."""
    data = get_sentiment_signals(force_refresh=refresh)
    raw_signals = list((data.get("signals") or {}).values())

    sorted_signals = sorted(
        raw_signals,
        key=lambda s: (float(s.get("combined_sentiment_score", 0.0)), int(s.get("social_mentions_count", 0))),
        reverse=True,
    )

    by_exchange: Dict[str, Any] = {exch: [] for exch in EXCHANGES}
    for sig in sorted_signals:
        exch = sig.get("exchange")
        if exch in by_exchange:
            by_exchange[exch].append(sig)

    return {
        "generated_at_utc": data.get("generated_at_utc"),
        "model": data.get("model"),
        "cache_source": data.get("source"),
        "ticker_count": len(sorted_signals),
        "by_exchange": by_exchange,
        "signals": sorted_signals,
        "errors": data.get("errors", {}),
    }


@app.get("/api/signals/{ticker}")
def read_ticker_signal(
    ticker: str,
    refresh: bool = Query(default=False, description="Bypass local cache and re-run Gemini sentiment analysis"),
) -> Dict[str, Any]:
    """Return sentiment signal and catalysts for a single ticker."""
    symbol = _validate_ticker(ticker)
    data = get_sentiment_signals(force_refresh=refresh)
    sig = (data.get("signals") or {}).get(symbol)
    if sig is None:
        raise HTTPException(status_code=404, detail=f"No sentiment signal found for {symbol}")

    return {
        "generated_at_utc": data.get("generated_at_utc"),
        "model": data.get("model"),
        "cache_source": data.get("source"),
        "signal": sig,
    }


@app.get("/api/predictions")
def read_all_predictions(
    refresh: bool = Query(default=False, description="Bypass local cache and re-run walk-forward ML validation"),
) -> Dict[str, Any]:
    """Return walk-forward out-of-sample validation metrics and n+1 forecasts for all 10 tickers."""
    data = get_predictions(force_refresh=refresh)
    return {
        "generated_at_utc": data.get("generated_at_utc"),
        "cache_source": data.get("source"),
        "walk_forward_test_days": data.get("walk_forward_test_days"),
        "feature_columns": data.get("feature_columns"),
        "ticker_count": data.get("ticker_count"),
        "predictions": data.get("predictions", {}),
        "errors": data.get("errors", {}),
    }


@app.get("/api/predictions/{ticker}")
def read_ticker_prediction(
    ticker: str,
    refresh: bool = Query(default=False, description="Bypass local cache and re-run walk-forward ML validation"),
) -> Dict[str, Any]:
    """Return walk-forward validation metrics, validation series, and n+1 forecast for one ticker."""
    symbol = _validate_ticker(ticker)
    data = get_predictions(force_refresh=refresh)
    pred = (data.get("predictions") or {}).get(symbol)
    if pred is None:
        raise HTTPException(status_code=404, detail=f"No prediction available for {symbol}")

    return {
        "generated_at_utc": data.get("generated_at_utc"),
        "cache_source": data.get("source"),
        "feature_columns": data.get("feature_columns"),
        "prediction": pred,
    }
