"""Market data ingestion, UTC alignment, technical support/resistance, and caching."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import pandas as pd
import yfinance as yf

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.config import TICKERS, TickerInfo, settings

logger = logging.getLogger(__name__)


def _to_utc_iso_index(index: pd.Index) -> List[str]:
    """Convert a pandas DatetimeIndex to UTC ISO-8601 strings."""
    dt_index = pd.to_datetime(index)
    if dt_index.tz is None:
        dt_index = dt_index.tz_localize("UTC")
    else:
        dt_index = dt_index.tz_convert("UTC")
    return [ts.isoformat() for ts in dt_index]


def compute_support_resistance(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute classic Pivot Points (S1, S2, R1, R2) and 20-day rolling high/low."""
    if df.empty:
        raise ValueError("Cannot compute support/resistance on an empty DataFrame.")

    latest = df.iloc[-1]
    high = float(latest["High"])
    low = float(latest["Low"])
    close = float(latest["Close"])

    pivot = (high + low + close) / 3.0
    s1 = (2.0 * pivot) - high
    s2 = pivot - (high - low)
    r1 = (2.0 * pivot) - low
    r2 = pivot + (high - low)

    window = df.tail(20)
    rolling_20d_low = float(window["Low"].min())
    rolling_20d_high = float(window["High"].max())

    return {
        "pivot_point": round(pivot, 2),
        "support_levels": {
            "s1": round(s1, 2),
            "s2": round(s2, 2),
            "rolling_20d_low": round(rolling_20d_low, 2),
        },
        "resistance_levels": {
            "r1": round(r1, 2),
            "r2": round(r2, 2),
            "rolling_20d_high": round(rolling_20d_high, 2),
        },
    }


def _serialize_ohlcv(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert OHLCV DataFrame rows into JSON-serializable dicts with UTC timestamps."""
    utc_timestamps = _to_utc_iso_index(df.index)
    records: List[Dict[str, Any]] = []
    for ts_iso, (_, row) in zip(utc_timestamps, df.iterrows()):
        records.append(
            {
                "timestamp": ts_iso,
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": int(row["Volume"]) if pd.notna(row["Volume"]) else 0,
            }
        )
    return records


def fetch_ticker_market_data(
    ticker_info: TickerInfo,
    lookback_days: int = settings.MARKET_DATA_LOOKBACK_DAYS,
) -> Dict[str, Any]:
    """Fetch daily OHLCV bars from yfinance and compute technical levels for one ticker."""
    ticker = yf.Ticker(ticker_info.symbol)
    df = ticker.history(period=f"{lookback_days}d", interval="1d", auto_adjust=True)

    if df is None or df.empty:
        raise ValueError(f"No OHLCV data returned by yfinance for {ticker_info.symbol}")

    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.empty:
        raise ValueError(f"All OHLCV rows contained NaNs for {ticker_info.symbol}")

    df = df.sort_index()
    ohlcv = _serialize_ohlcv(df)

    current_price = float(df["Close"].iloc[-1])
    if len(df) >= 2 and float(df["Close"].iloc[-2]) != 0.0:
        prev_close = float(df["Close"].iloc[-2])
        daily_change_pct = ((current_price - prev_close) / prev_close) * 100.0
    else:
        daily_change_pct = 0.0

    levels = compute_support_resistance(df)

    return {
        "symbol": ticker_info.symbol,
        "name": ticker_info.name,
        "exchange": ticker_info.exchange,
        "currency": ticker_info.currency,
        "last_updated_utc": ohlcv[-1]["timestamp"],
        "bars_count": len(ohlcv),
        "current_price": round(current_price, 2),
        "daily_change_pct": round(daily_change_pct, 2),
        "pivot_point": levels["pivot_point"],
        "support_levels": levels["support_levels"],
        "resistance_levels": levels["resistance_levels"],
        "ohlcv": ohlcv,
    }


def fetch_all_market_data(
    lookback_days: int = settings.MARKET_DATA_LOOKBACK_DAYS,
    cache_file: Path = settings.MARKET_DATA_CACHE_FILE,
) -> Dict[str, Any]:
    """Fetch OHLCV data and support/resistance for all configured tickers and save to cache."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    tickers_payload: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    for ticker_info in TICKERS:
        try:
            logger.info("Fetching %dd daily OHLCV for %s (%s)", lookback_days, ticker_info.symbol, ticker_info.name)
            tickers_payload[ticker_info.symbol] = fetch_ticker_market_data(
                ticker_info=ticker_info,
                lookback_days=lookback_days,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed fetching market data for %s: %s", ticker_info.symbol, exc)
            errors[ticker_info.symbol] = str(exc)

    payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "lookback_days": lookback_days,
        "ticker_count": len(tickers_payload),
        "tickers": tickers_payload,
        "errors": errors,
    }

    if tickers_payload:
        with cache_file.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        logger.info("Saved market data for %d/%d tickers to %s", len(tickers_payload), len(TICKERS), cache_file)
    else:
        logger.error("No ticker data fetched; skipping cache write to %s", cache_file)
    return payload


def load_cached_market_data(cache_file: Path = settings.MARKET_DATA_CACHE_FILE) -> Optional[Dict[str, Any]]:
    """Load market data from local JSON cache if available and valid."""
    if not cache_file.exists():
        return None
    try:
        with cache_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("tickers"), dict) and data["tickers"]:
            return data
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read market data cache %s: %s", cache_file, exc)
    return None


def get_market_data(
    force_refresh: bool = False,
    lookback_days: int = settings.MARKET_DATA_LOOKBACK_DAYS,
    cache_file: Path = settings.MARKET_DATA_CACHE_FILE,
) -> Dict[str, Any]:
    """Return cached market data when available unless force_refresh is True."""
    if not force_refresh:
        cached = load_cached_market_data(cache_file=cache_file)
        if cached is not None:
            return {**cached, "source": "cache"}

    fresh = fetch_all_market_data(lookback_days=lookback_days, cache_file=cache_file)
    return {**fresh, "source": "yfinance"}


if __name__ == "__main__":
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    result = fetch_all_market_data()
    print(f"Fetched {result['ticker_count']}/{len(TICKERS)} tickers -> {settings.MARKET_DATA_CACHE_FILE}")
    for sym, info in result["tickers"].items():
        sup = info["support_levels"]
        res = info["resistance_levels"]
        print(
            f"  {sym:<10} | {info['name']:<20} | "
            f"Price: {info['current_price']:>10.2f} {info['currency']} ({info['daily_change_pct']:+.2f}%) | "
            f"S1={sup['s1']:.2f}, S2={sup['s2']:.2f}, 20dL={sup['rolling_20d_low']:.2f} | "
            f"R1={res['r1']:.2f}, R2={res['r2']:.2f}, 20dH={res['rolling_20d_high']:.2f}"
        )
    if result["errors"]:
        print(f"Errors: {result['errors']}", file=sys.stderr)
        sys.exit(1)
