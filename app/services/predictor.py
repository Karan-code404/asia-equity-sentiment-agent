"""Walk-forward out-of-sample validation and n+1 price prediction service."""

from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.config import TICKERS, TickerInfo, settings
from app.services.market_data import get_market_data
from app.services.sentiment_agent import get_sentiment_signals

logger = logging.getLogger(__name__)

FEATURE_COLUMNS: Tuple[str, ...] = (
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "vol_5d",
    "vol_10d",
    "dist_sma_10",
    "vol_ratio_10",
    "rsi_14",
    "daily_post_count",
    "daily_avg_sentiment",
    "daily_engagement_weighted_sentiment",
    "sentiment_momentum_3d",
)

WALK_FORWARD_TEST_DAYS: int = 10


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute 14-day RSI without lookahead bias."""
    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = gains.rolling(window=window, min_periods=window).mean()
    avg_loss = losses.rolling(window=window, min_periods=window).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # If avg_loss == 0 and avg_gain > 0 -> RSI is 100; if both 0 -> 50
    rsi = rsi.where(avg_loss != 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))
    return rsi


def _load_daily_sentiment_rows(
    daily_cache_file: Path = settings.DAILY_SENTIMENT_CACHE_FILE,
) -> List[Dict[str, Any]]:
    """Load daily sentiment features from cache if present."""
    if not daily_cache_file.exists():
        return []
    try:
        with daily_cache_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        rows = data.get("features")
        return rows if isinstance(rows, list) else []
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed reading daily sentiment cache %s: %s", daily_cache_file, exc)
        return []


def _aggregate_sentiment_rows(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate multiple daily sentiment rows using item-count weighting."""
    if not rows:
        return {
            "daily_post_count": 0.0,
            "daily_avg_sentiment": 0.0,
            "daily_engagement_weighted_sentiment": 0.0,
        }

    total_posts = sum(int(r.get("daily_post_count", 0) or 0) for r in rows)
    total_items = sum(
        max(1, int(r.get("daily_post_count", 0) or 0) + int(r.get("daily_news_count", 0) or 0))
        for r in rows
    )
    avg_sent = (
        sum(
            float(r.get("daily_avg_sentiment", 0.0) or 0.0)
            * max(1, int(r.get("daily_post_count", 0) or 0) + int(r.get("daily_news_count", 0) or 0))
            for r in rows
        )
        / total_items
    )

    if total_posts > 0:
        eng_sent = (
            sum(
                float(r.get("daily_engagement_weighted_sentiment", 0.0) or 0.0)
                * int(r.get("daily_post_count", 0) or 0)
                for r in rows
            )
            / total_posts
        )
    else:
        eng_sent = avg_sent

    return {
        "daily_post_count": float(total_posts),
        "daily_avg_sentiment": float(avg_sent),
        "daily_engagement_weighted_sentiment": float(eng_sent),
    }


def _build_feature_dataframe(
    ohlcv: List[Dict[str, Any]],
    ticker_daily_rows: List[Dict[str, Any]],
    ticker_signal: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build strictly causal feature DataFrame and live n+1 feature row for one ticker.

    Returns:
        (labeled_df, live_feature_row)
    """
    df = pd.DataFrame(ohlcv).copy()
    if df.empty or len(df) < 25:
        raise ValueError(f"Insufficient OHLCV bars ({len(df)}) for walk-forward ML validation.")

    df = df.sort_values("timestamp").reset_index(drop=True)
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)

    df["ret_1d"] = close.pct_change(1)
    df["ret_3d"] = close.pct_change(3)
    df["ret_5d"] = close.pct_change(5)
    df["vol_5d"] = df["ret_1d"].rolling(5).std()
    df["vol_10d"] = df["ret_1d"].rolling(10).std()

    sma_10 = close.rolling(10).mean()
    df["dist_sma_10"] = (close - sma_10) / sma_10.replace(0.0, np.nan)

    vol_10_avg = volume.rolling(10).mean().replace(0.0, np.nan)
    df["vol_ratio_10"] = (volume / vol_10_avg).fillna(1.0)
    df["rsi_14"] = _compute_rsi(close, window=14)

    # Map historical sentiment strictly by aligned_bar_timestamp_utc (zero lookahead bias)
    rows_by_bar: Dict[str, List[Dict[str, Any]]] = {}
    pending_rows: List[Dict[str, Any]] = []
    for row in ticker_daily_rows:
        bar_ts = row.get("aligned_bar_timestamp_utc")
        if bar_ts:
            rows_by_bar.setdefault(bar_ts, []).append(row)
        else:
            pending_rows.append(row)

    bar_sentiments = [_aggregate_sentiment_rows(rows_by_bar.get(ts, [])) for ts in df["timestamp"]]
    sent_df = pd.DataFrame(bar_sentiments)
    df["daily_post_count"] = sent_df["daily_post_count"]
    df["daily_avg_sentiment"] = sent_df["daily_avg_sentiment"]
    df["daily_engagement_weighted_sentiment"] = sent_df["daily_engagement_weighted_sentiment"]
    df["sentiment_momentum_3d"] = (
        df["daily_engagement_weighted_sentiment"].rolling(window=3, min_periods=1).mean()
    )

    # Target: next-day return (Close_{t+1} - Close_t) / Close_t
    df["next_close"] = close.shift(-1)
    df["next_timestamp"] = df["timestamp"].shift(-1)
    df["target_return"] = (df["next_close"] - close) / close

    # Build live n+1 feature vector using latest bar n + any pending post-close/weekend sentiment
    live_row = df.iloc[-1][list(FEATURE_COLUMNS)].copy()
    if pending_rows:
        pending_agg = _aggregate_sentiment_rows(pending_rows)
        live_row["daily_post_count"] = pending_agg["daily_post_count"]
        live_row["daily_avg_sentiment"] = pending_agg["daily_avg_sentiment"]
        live_row["daily_engagement_weighted_sentiment"] = pending_agg["daily_engagement_weighted_sentiment"]
        recent_history = list(df["daily_engagement_weighted_sentiment"].tail(2)) + [
            pending_agg["daily_engagement_weighted_sentiment"]
        ]
        live_row["sentiment_momentum_3d"] = float(np.mean(recent_history))
    elif ticker_signal and float(df.iloc[-1]["daily_post_count"]) == 0.0:
        live_sent = float(ticker_signal.get("combined_sentiment_score", 0.0) or 0.0)
        live_row["daily_avg_sentiment"] = live_sent
        live_row["daily_engagement_weighted_sentiment"] = float(
            ticker_signal.get("social_sentiment_score", live_sent) or live_sent
        )
        live_row["sentiment_momentum_3d"] = live_sent

    labeled = df.dropna(subset=list(FEATURE_COLUMNS) + ["target_return", "next_close"]).reset_index(drop=True)
    return labeled, live_row


def _candidate_model_factories() -> Dict[str, Callable[[], Any]]:
    """Return candidate scikit-learn regressors for walk-forward comparison."""
    return {
        "Ridge": lambda: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=5.0))]),
        "RandomForestRegressor": lambda: RandomForestRegressor(
            n_estimators=100,
            max_depth=3,
            min_samples_leaf=4,
            random_state=42,
        ),
        "HistGradientBoostingRegressor": lambda: HistGradientBoostingRegressor(
            max_depth=3,
            max_iter=50,
            learning_rate=0.05,
            min_samples_leaf=5,
            random_state=42,
        ),
    }


def _evaluate_model_walk_forward(
    labeled_df: pd.DataFrame,
    model_factory: Callable[[], Any],
    test_days: int = WALK_FORWARD_TEST_DAYS,
) -> Dict[str, Any]:
    """Run expanding-window walk-forward validation over the last `test_days` labeled bars."""
    n_rows = len(labeled_df)
    actual_test_days = min(test_days, max(5, n_rows // 3))
    start_idx = n_rows - actual_test_days
    if start_idx < 10:
        raise ValueError(f"Not enough training history ({start_idx} rows) for walk-forward validation.")

    X_all = labeled_df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    y_all = labeled_df["target_return"].to_numpy(dtype=float)
    close_all = labeled_df["close"].to_numpy(dtype=float)
    next_close_all = labeled_df["next_close"].to_numpy(dtype=float)
    next_ts_all = labeled_df["next_timestamp"].tolist()

    actual_prices: List[float] = []
    predicted_prices: List[float] = []
    naive_prices: List[float] = []
    actual_returns: List[float] = []
    predicted_returns: List[float] = []
    validation_series: List[Dict[str, Any]] = []

    for idx in range(start_idx, n_rows):
        X_train = X_all[:idx]
        y_train = y_all[:idx]
        X_test = X_all[idx : idx + 1]

        model = model_factory()
        model.fit(X_train, y_train)
        pred_ret = float(np.clip(model.predict(X_test)[0], -0.15, 0.15))

        base_price = float(close_all[idx])
        actual_price = float(next_close_all[idx])
        pred_price = base_price * (1.0 + pred_ret)
        actual_ret = float(y_all[idx])

        actual_prices.append(actual_price)
        predicted_prices.append(pred_price)
        naive_prices.append(base_price)
        actual_returns.append(actual_ret)
        predicted_returns.append(pred_ret)

        validation_series.append(
            {
                "date_utc": next_ts_all[idx],
                "actual_price": round(actual_price, 2),
                "predicted_price": round(pred_price, 2),
                "actual_return_pct": round(actual_ret * 100.0, 2),
                "predicted_return_pct": round(pred_ret * 100.0, 2),
            }
        )

    actual_arr = np.array(actual_prices, dtype=float)
    pred_arr = np.array(predicted_prices, dtype=float)
    naive_arr = np.array(naive_prices, dtype=float)
    actual_ret_arr = np.array(actual_returns, dtype=float)
    pred_ret_arr = np.array(predicted_returns, dtype=float)

    mae = float(np.mean(np.abs(actual_arr - pred_arr)))
    rmse = float(np.sqrt(np.mean((actual_arr - pred_arr) ** 2)))
    naive_rmse = float(np.sqrt(np.mean((actual_arr - naive_arr) ** 2)))
    mape_pct = float(np.mean(np.abs(actual_arr - pred_arr) / np.maximum(actual_arr, 1e-8)) * 100.0)

    # Directional accuracy: compare sign of predicted return vs actual return
    correct_dirs = sum(
        1
        for a_r, p_r in zip(actual_ret_arr, pred_ret_arr)
        if (a_r > 0 and p_r > 0) or (a_r < 0 and p_r < 0) or (a_r == 0 and abs(p_r) <= 1e-4)
    )
    dir_acc_pct = (correct_dirs / len(actual_ret_arr)) * 100.0

    return {
        "test_days": actual_test_days,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape_pct, 2),
        "directional_accuracy_pct": round(dir_acc_pct, 1),
        "naive_baseline_rmse": round(naive_rmse, 2),
        "beats_naive_baseline": bool(rmse < naive_rmse),
        "validation_series": validation_series,
    }


def predict_for_ticker(
    ticker_info: TickerInfo,
    market_entry: Dict[str, Any],
    ticker_daily_rows: List[Dict[str, Any]],
    ticker_signal: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run walk-forward model selection and produce live n+1 forecast for one ticker."""
    ohlcv = market_entry.get("ohlcv") or []
    labeled_df, live_row = _build_feature_dataframe(
        ohlcv=ohlcv,
        ticker_daily_rows=ticker_daily_rows,
        ticker_signal=ticker_signal,
    )

    factories = _candidate_model_factories()
    candidate_results: Dict[str, Dict[str, Any]] = {}
    for model_name, factory in factories.items():
        candidate_results[model_name] = _evaluate_model_walk_forward(labeled_df, factory)

    best_model_name = min(candidate_results, key=lambda name: candidate_results[name]["rmse"])
    best_metrics = candidate_results[best_model_name]

    # Fit winning model on ALL available labeled historical bars up to day n
    X_full = labeled_df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    y_full = labeled_df["target_return"].to_numpy(dtype=float)
    X_live = live_row.to_numpy(dtype=float).reshape(1, -1)

    final_model = factories[best_model_name]()
    final_model.fit(X_full, y_full)
    pred_ret = float(np.clip(final_model.predict(X_live)[0], -0.15, 0.15))

    current_price = float(market_entry.get("current_price") or ohlcv[-1]["close"])
    pred_price = current_price * (1.0 + pred_ret)
    pred_change_pct = pred_ret * 100.0

    if pred_ret > 0.0005:
        pred_direction = "Up"
    elif pred_ret < -0.0005:
        pred_direction = "Down"
    else:
        pred_direction = "Flat"

    rmse_margin = float(best_metrics["rmse"])
    lower_band = max(0.01, pred_price - rmse_margin)
    upper_band = pred_price + rmse_margin

    return {
        "ticker": ticker_info.symbol,
        "asset_name": ticker_info.name,
        "exchange": ticker_info.exchange,
        "currency": ticker_info.currency,
        "latest_bar_timestamp_utc": ohlcv[-1]["timestamp"],
        "current_price": round(current_price, 2),
        "predicted_price_n_plus_1": round(pred_price, 2),
        "predicted_change_pct": round(pred_change_pct, 2),
        "predicted_direction": pred_direction,
        "confidence_band": {
            "lower": round(lower_band, 2),
            "upper": round(upper_band, 2),
            "rmse_margin": round(rmse_margin, 2),
        },
        "best_model": best_model_name,
        "training_samples": len(labeled_df),
        "validation_metrics": {
            "test_days": best_metrics["test_days"],
            "mae": best_metrics["mae"],
            "rmse": best_metrics["rmse"],
            "mape_pct": best_metrics["mape_pct"],
            "directional_accuracy_pct": best_metrics["directional_accuracy_pct"],
            "naive_baseline_rmse": best_metrics["naive_baseline_rmse"],
            "beats_naive_baseline": best_metrics["beats_naive_baseline"],
        },
        "model_comparison_rmse": {
            name: res["rmse"] for name, res in candidate_results.items()
        },
        "validation_series": best_metrics["validation_series"],
    }


def generate_all_predictions(
    cache_file: Path = settings.PREDICTIONS_CACHE_FILE,
) -> Dict[str, Any]:
    """Generate walk-forward validation and n+1 forecasts for all 10 tickers and cache results."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc)

    market_data = get_market_data(force_refresh=False)
    signals_data = get_sentiment_signals(force_refresh=False)
    daily_rows = _load_daily_sentiment_rows()

    market_tickers = market_data.get("tickers", {})
    signals_map = signals_data.get("signals", {})

    predictions_by_ticker: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    for ticker_info in TICKERS:
        sym = ticker_info.symbol
        try:
            ticker_daily = [r for r in daily_rows if r.get("ticker") == sym]
            predictions_by_ticker[sym] = predict_for_ticker(
                ticker_info=ticker_info,
                market_entry=market_tickers.get(sym, {}),
                ticker_daily_rows=ticker_daily,
                ticker_signal=signals_map.get(sym),
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Prediction failed for %s: %s", sym, exc)
            errors[sym] = str(exc)

    payload: Dict[str, Any] = {
        "generated_at_utc": now_utc.isoformat(),
        "feature_columns": list(FEATURE_COLUMNS),
        "walk_forward_test_days": WALK_FORWARD_TEST_DAYS,
        "ticker_count": len(predictions_by_ticker),
        "predictions": predictions_by_ticker,
        "errors": errors,
    }

    if predictions_by_ticker:
        with cache_file.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        logger.info("Saved predictions for %d/%d tickers to %s", len(predictions_by_ticker), len(TICKERS), cache_file)
    else:
        logger.error("No predictions generated; skipping cache write to %s", cache_file)

    return payload


def load_cached_predictions(
    cache_file: Path = settings.PREDICTIONS_CACHE_FILE,
) -> Optional[Dict[str, Any]]:
    """Load cached predictions JSON if present and non-empty."""
    if not cache_file.exists():
        return None
    try:
        with cache_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("predictions"), dict) and data["predictions"]:
            return data
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read predictions cache %s: %s", cache_file, exc)
    return None


def get_predictions(force_refresh: bool = False) -> Dict[str, Any]:
    """Return cached predictions when available unless force_refresh is True."""
    if not force_refresh:
        cached = load_cached_predictions()
        if cached is not None:
            return {**cached, "source": "cache"}

    fresh = generate_all_predictions()
    return {**fresh, "source": "computed"}


if __name__ == "__main__":
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    res = generate_all_predictions()
    print(f"Walk-Forward Validation & n+1 Forecast | Tickers: {res['ticker_count']}/{len(TICKERS)}")
    print("-" * 120)
    print(
        f"{'Ticker':<10} | {'Exch':<4} | {'Current':>13} | {'Pred n+1':>13} | {'Chg %':>7} | "
        f"{'MAPE %':>7} | {'Dir Acc %':>9} | {'Model':<26} | {'Beat Naive'}"
    )
    print("-" * 120)
    for sym, p in res["predictions"].items():
        vm = p["validation_metrics"]
        print(
            f"{sym:<10} | {p['exchange']:<4} | {p['current_price']:>13.2f} | "
            f"{p['predicted_price_n_plus_1']:>13.2f} | {p['predicted_change_pct']:>+6.2f}% | "
            f"{vm['mape_pct']:>6.2f}% | {vm['directional_accuracy_pct']:>8.1f}% | "
            f"{p['best_model']:<26} | {vm['beats_naive_baseline']}"
        )
    if res.get("errors"):
        print(f"Errors: {res['errors']}", file=sys.stderr)
        sys.exit(1)
