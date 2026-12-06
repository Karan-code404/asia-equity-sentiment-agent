"""CLI entry point for running the HengSeng & KRX Sentiment Price Prediction pipeline."""

import argparse
import logging
import sys

from app.config import APIFY_GOOGLE_SEARCH_ACTOR_ID, TICKERS, settings
from app.services.aligner import build_aligned_dataset
from app.services.market_data import get_market_data
from app.services.news_fetcher import get_news_articles
from app.services.predictor import get_predictions
from app.services.report_generator import generate_html_report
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
        help="Force fresh downloads across market, Apify social, Exa news, Gemini, ML, and report.",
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
    parser.add_argument(
        "--refresh-predictions",
        action="store_true",
        help="Force fresh ML walk-forward validation and n+1 forecasting.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute Stages 1 through 5 end-to-end and generate the HTML report."""
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    # 1. Market Data & Support/Resistance
    market_data = get_market_data(force_refresh=args.refresh)

    # 2. Apify Social Scraping & Exa Financial News
    social_data = get_social_posts(force_refresh=args.refresh or args.refresh_social)
    news_data = get_news_articles(force_refresh=args.refresh or args.refresh_news)

    # 3. UTC Alignment with Price Bars (no lookahead bias)
    aligned_data = build_aligned_dataset(
        force_refresh=False
    ) if not (args.refresh or args.refresh_social or args.refresh_news) else build_aligned_dataset(force_refresh=False)

    # 4. Gemini Multilingual Sentiment & Signal Extraction
    signals_data = get_sentiment_signals(force_refresh=args.refresh or args.refresh_sentiment)

    # 5. Walk-Forward Out-of-Sample Validation & n+1 Prediction
    predictions_data = get_predictions(
        force_refresh=args.refresh or args.refresh_sentiment or args.refresh_predictions
    )

    # 6. Interactive HTML Visual Report
    report_path = generate_html_report(output_file=settings.SENTIMENT_REPORT_FILE)

    tickers = market_data.get("tickers", {})
    social_counts = social_data.get("counts_by_ticker", {})
    news_counts = news_data.get("counts_by_ticker", {})
    signals = signals_data.get("signals", {})
    predictions = predictions_data.get("predictions", {})

    print(
        f"Pipeline Complete | Market: {market_data.get('source')} | "
        f"Social: {social_data.get('source')} ({social_data.get('post_count', 0)} posts) | "
        f"News: {news_data.get('source')} ({news_data.get('article_count', 0)} articles) | "
        f"Signals: {signals_data.get('source')} ({len(signals)}) | "
        f"Predictions: {predictions_data.get('source')} ({len(predictions)})"
    )
    print(f"Apify Actor Used: {APIFY_GOOGLE_SEARCH_ACTOR_ID} | Report: {report_path}")
    print("-" * 145)
    print(
        f"{'Ticker':<10} | {'Exch':<4} | {'Close':>13} | {'Pred n+1':>13} | {'Chg%':>7} | "
        f"{'MAPE%':>6} | {'DirAcc':>6} | {'Sent':>7} | {'Dir':<8} | {'Pos':<5} | {'Mentions':>8}"
    )
    print("-" * 145)

    for t in TICKERS:
        m = tickers.get(t.symbol, {})
        sig = signals.get(t.symbol, {})
        pred = predictions.get(t.symbol, {})
        vm = pred.get("validation_metrics", {})
        price_str = f"{m.get('current_price', 0.0):.2f} {t.currency}"
        pred_str = f"{pred.get('predicted_price_n_plus_1', 0.0):.2f}"
        chg_pct = pred.get("predicted_change_pct", 0.0)
        mape = vm.get("mape_pct", 0.0)
        dir_acc = vm.get("directional_accuracy_pct", 0.0)
        mentions = sum(social_counts.get(t.symbol, {}).values())
        sent = sig.get("combined_sentiment_score", 0.0)
        direction = sig.get("direction", "N/A")
        position = sig.get("position", "N/A")
        print(
            f"{t.symbol:<10} | {t.exchange:<4} | {price_str:>13} | {pred_str:>13} | {chg_pct:>+6.2f}% | "
            f"{mape:>5.2f}% | {dir_acc:>5.1f}% | {sent:>+7.3f} | {direction:<8} | {position:<5} | {mentions:>8}"
        )

    print("-" * 145)
    print(f"Aligned summary: {aligned_data.get('summary')}")

    if market_data.get("errors") or news_data.get("errors") or signals_data.get("errors") or predictions_data.get("errors"):
        print(
            f"Warnings - market_errors={market_data.get('errors')}, "
            f"news_errors={news_data.get('errors')}, "
            f"sentiment_errors={signals_data.get('errors')}, "
            f"prediction_errors={predictions_data.get('errors')}",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
