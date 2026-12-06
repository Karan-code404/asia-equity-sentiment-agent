# HengSeng & KRX Sentiment Price Prediction Agent

An end-to-end Python + FastAPI quantitative sentiment intelligence and `n+1` price prediction pipeline covering **10 major Asian equities across Hong Kong (HKEX / Hang Seng) and South Korea (KRX)**. It ingests 60 days of OHLCV market data, scrapes multilingual retail social discussions (Traditional Chinese / Cantonese and Korean) via Apify, fetches recent financial news via Exa.ai, aligns all events to exchange-close UTC cutoffs without lookahead bias, scores sentiment and trading catalysts with Gemini, validates `n+1` return forecasts via expanding-window walk-forward ML backtesting, and renders a standalone interactive Plotly HTML terminal at `GET /` and `reports/sentiment_report.html`.

---

## Architecture Flow

```text
1. Market Data & Technicals (app/services/market_data.py)
   └─ yfinance 60d daily OHLCV -> UTC alignment + Pivot S1/S2, R1/R2, 20d High/Low
2. Social & News Ingestion (app/services/social_scraper.py, app/services/news_fetcher.py)
   ├─ Apify Actors -> 10-day forum threads (LIHKG, AAStocks, Naver Finance, Daum Finance)
   └─ Exa.ai -> 5 most recent financial news articles per ticker (last 10 days)
3. Strict No-Lookahead UTC Alignment (app/services/aligner.py)
   └─ Maps each post/article to its trading bar using HKEX (08:00 UTC) / KRX (06:30 UTC) close cutoffs
4. Multilingual LLM Sentiment Extraction (app/services/sentiment_agent.py)
   └─ Gemini structured JSON -> per-item scores, engagement-weighted scores, catalysts, S/R levels, daily features
5. Walk-Forward ML Validation & n+1 Forecast (app/services/predictor.py)
   └─ 10-day expanding-window OOS validation (Ridge vs. RandomForestRegressor vs. HistGradientBoostingRegressor)
6. Interactive Report & FastAPI Serving (app/services/report_generator.py, app/main.py)
   └─ Standalone Plotly + Jinja2 dark terminal at reports/sentiment_report.html & GET /
```

---

## Tracked Universe & Data Sources

| Exchange | Tickers | Social Sources (Apify) | Financial News |
| :--- | :--- | :--- | :--- |
| **HKEX (Hang Seng)** | `0700.HK` (Tencent), `9988.HK` (Alibaba), `3690.HK` (Meituan), `1810.HK` (Xiaomi), `1211.HK` (BYD) | **LIHKG** (`lihkg.com`), **AAStocks** (`aastocks.com`) | Exa.ai (`exa-py`, top 5 / 10d) |
| **KRX (South Korea)** | `005930.KS` (Samsung Electronics), `000660.KS` (SK Hynix), `035420.KS` (Naver), `035720.KS` (Kakao), `005380.KS` (Hyundai Motor) | **Naver Finance** (`finance.naver.com` / `m.stock.naver.com`), **Daum Finance** (`finance.daum.net`) | Exa.ai (`exa-py`, top 5 / 10d) |

### Apify Actor IDs (`app/config.py`)
- Primary batched social discovery & thread extraction: **`apify/google-search-scraper`** (`APIFY_GOOGLE_SEARCH_ACTOR_ID`)
- Optional direct Naver Finance discussion board scraper (requires full Apify actor permissions): **`apify/cheerio-scraper`** (`APIFY_CHEERIO_SCRAPER_ACTOR_ID`)

---

## Setup Instructions

1. **Clone the repository and create a virtual environment**:
   ```bash
   git clone https://github.com/Karan-code404/asia-equity-sentiment-agent.git
   cd asia-equity-sentiment-agent
   python -m venv .venv
   ```
   Activate `.venv`:
   - Windows (PowerShell): `.\.venv\Scripts\Activate.ps1`
   - macOS / Linux: `source .venv/bin/activate`

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API keys in `.env`**:
   ```bash
   cp .env.example .env
   ```
   Populate `.env` with your keys:
   - `EXA_API_KEY`
   - `APIFY_API_TOKEN`
   - `GEMINI_API_KEY`

---

## How to Run

### End-to-End CLI Pipeline
Run using cached data (or fetches missing caches automatically):
```bash
python run_pipeline.py
```

Force a fresh live run across yfinance, Apify, Exa, Gemini, ML validation, and HTML report generation:
```bash
python run_pipeline.py --refresh
```
Granular refresh flags are also supported: `--refresh-social`, `--refresh-news`, `--refresh-sentiment`, `--refresh-predictions`.

### FastAPI Server & Interactive Dashboard
```bash
uvicorn app.main:app --reload
```
- **Interactive Dashboard**: `http://127.0.0.1:8000/` (also saved statically at `reports/sentiment_report.html`)
- **API Endpoints**:
  - `GET /health`
  - `GET /api/market-data` (`?refresh=false&exchange=HKEX|KRX&include_ohlcv=true`)
  - `GET /api/social-posts/{ticker}`
  - `GET /api/news/{ticker}`
  - `GET /api/signals` (sorted by `combined_sentiment_score` & `social_mentions_count`, grouped by exchange)
  - `GET /api/signals/{ticker}`
  - `GET /api/predictions`
  - `GET /api/predictions/{ticker}`

---

## Out-of-Sample Validation Methodology & Results

- **Zero Lookahead Bias**:
  - Social posts and news articles are aligned strictly to trading sessions using exchange close cutoffs (`16:00 HKT` = `08:00 UTC` for HKEX; `15:30 KST` = `06:30 UTC` for KRX). Post-close and weekend items route to the next trading session (or `pending_next_session` for live `n+1` forecasting).
  - Features at day `t` use only `<= t` prices/volumes (`ret_1d`, `ret_3d`, `ret_5d`, `vol_5d`, `vol_10d`, `dist_sma_10`, `vol_ratio_10`, `rsi_14`) and `<= t` bar-aligned daily sentiment (`daily_post_count`, `daily_avg_sentiment`, `daily_engagement_weighted_sentiment`, `sentiment_momentum_3d`).
- **Expanding-Window Walk-Forward Split**:
  - Over the last **10 trading days**, for each test day `t`, models train strictly on rows `< t` to predict next-day return `(Close_{t+1} - Close_t) / Close_t` and reconstruct `Close_t * (1 + predicted_return)`.
  - Compares `Ridge` (with `StandardScaler`), `RandomForestRegressor`, and `HistGradientBoostingRegressor` per ticker and selects the lowest out-of-sample RMSE model, benchmarked against a naive `P_{t+1} = P_t` baseline.

### Latest Run Summary (`151` Social Posts, `50` Exa News Articles, `82` Daily Sentiment Rows)

| Ticker | Exchange | Current Close | Pred `n+1` | Pred Chg % | OOS MAPE % | OOS Dir Acc % | Best Model | Sentiment | Direction | Position |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- |
| `0700.HK` | HKEX | `334.40 HKD` | `332.74` | `-0.50%` | `1.47%` | `60.0%` | `RandomForestRegressor` | `-0.021` | Neutral | Hold |
| `9988.HK` | HKEX | `83.75 HKD` | `83.96` | `+0.25%` | `1.69%` | `50.0%` | `HistGradientBoostingRegressor` | `+0.093` | Bearish | Hold |
| `3690.HK` | HKEX | `63.95 HKD` | `63.59` | `-0.57%` | `2.97%` | `30.0%` | `RandomForestRegressor` | `+0.105` | Neutral | Hold |
| `1810.HK` | HKEX | `24.02 HKD` | `21.98` | `-8.49%` | `2.73%` | `50.0%` | `Ridge` | `+0.009` | Neutral | Hold |
| `1211.HK` | HKEX | `54.75 HKD` | `54.17` | `-1.07%` | `2.41%` | `50.0%` | `RandomForestRegressor` | `-0.246` | Bearish | Short |
| `005930.KS` | KRX | `188800.00 KRW` | `188899.03` | `+0.05%` | `4.46%` | `40.0%` | `HistGradientBoostingRegressor` | `-0.047` | Neutral | Hold |
| `000660.KS` | KRX | `1253000.00 KRW` | `1242192.02` | `-0.86%` | `6.58%` | `20.0%` | `RandomForestRegressor` | `+0.355` | Neutral | Hold |
| `035420.KS` | KRX | `162200.00 KRW` | `157796.97` | `-2.71%` | `2.54%` | `70.0%` | `HistGradientBoostingRegressor` | `-0.262` | Bearish | Hold |
| `035720.KS` | KRX | `30450.00 KRW` | `30337.57` | `-0.37%` | `2.71%` | `60.0%` | `HistGradientBoostingRegressor` | `-0.054` | Bearish | Hold |
| `005380.KS` | KRX | `269500.00 KRW` | `270608.91` | `+0.41%` | `3.82%` | `50.0%` | `RandomForestRegressor` | `+0.059` | Neutral | Hold |
