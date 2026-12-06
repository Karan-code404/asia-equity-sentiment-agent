"""CLI entry point for running the HengSeng & KRX Sentiment Price Prediction pipeline."""

import argparse
import logging
import sys

from app.config import EXCHANGE_SOURCES, TICKERS, settings
from app.services.aligner import build_aligned_dataset
from app.services.market_data import get_market_data
from app.services.news_fetcher import get_news_articles
from app.services.sentiment_agent import get_sentiment_signals
from app.services.social_scraper import get_social_posts


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run the HengSeng & KRX Sentiment Price Prediction pipeline."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force fresh downloads instead of reading from local JSON caches.",
    )
    parser.add_argument(
        "--refresh-social",
        action="store_true",
        help="Force fresh Apify social scrape only.",
    )
    parser.add_argument(
        "--refresh-news",
        action="store_true",
        help="Force fresh Exa news fetch only.",
    )
    parser.add_argument(
        "--refresh-sentiment",
        action="store_true",
        help="Force fresh Gemini sentiment extraction only.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute Stage 1, Stage 2, and Stage 3 pipeline and print summary tables."""
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    market_data = get_market_data(force_refresh=args.refresh)
    social_data = get_social_posts(force_refresh=args.refresh or args.refresh_social)
    news_data = get_news_articles(force_refresh=args.refresh or args.refresh_news)
    aligned_data = build_aligned_dataset(force_refresh=False)
    signals_data = get_sentiment_signals(force_refresh=args.refresh or args.refresh_sentiment)

    tickers = market_data.get("tickers", {})
    social_counts = social_data.get("counts_by_ticker", {})
    news_counts = news_data.get("counts_by_ticker", {})
    signals = signals_data.get("signals", {})

    print(
        f"Stage 1-3 Complete | Market: {market_data.get('source')} | "
        f"Social: {social_data.get('source')} ({social_data.get('post_count', 0)} posts) | "
        f"News: {news_data.get('source')} ({news_data.get('article_count', 0)} articles) | "
        f"Signals: {signals_data.get('source')} ({len(signals)} tickers)"
    )
    print("-" * 130)
    print(
        f"{'Ticker':<10} | {'Company':<20} | {'Exch':<4} | {'Close':>13} | {'Mentions':>8} | "
        f"{'News':>4} | {'Sent':>7} | {'Dir':<8} | {'Pos':<5} | {'S1 / R1'}"
    )
    print("-" * 130)

    for t in TICKERS:
        m = tickers.get(t.symbol, {})
        sig = signals.get(t.symbol, {})
        price_str = f"{m.get('current_price', 0.0):.2f} {t.currency}"
        t_social = social_counts.get(t.symbol, {})
        mentions = sum(t_social.values())
        n_count = news_counts.get(t.symbol, 0)
        sent = sig.get("combined_sentiment_score", 0.0)
        direction = sig.get("direction", "N/A")
        position = sig.get("position", "N/A")
        s1 = (sig.get("support_levels") or m.get("support_levels") or {}).get("s1", 0.0)
        r1 = (sig.get("resistance_levels") or m.get("resistance_levels") or {}).get("r1", 0.0)
        print(
            f"{t.symbol:<10} | {t.name:<20} | {t.exchange:<4} | {price_str:>13} | {mentions:>8} | "
            f"{n_count:>4} | {sent:>+7.3f} | {direction:<8} | {position:<5} | {s1:.2f} / {r1:.2f}"
        )

    print("-" * 130)
    print(f"Aligned summary: {aligned_data.get('summary')}")

    if market_data.get("errors") or news_data.get("errors") or signals_data.get("errors"):
        print(
            f"Warnings - market_errors={market_data.get('errors')}, "
            f"news_errors={news_data.get('errors')}, "
            f"sentiment_errors={signals_data.get('errors')}",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
