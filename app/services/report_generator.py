"""Interactive standalone HTML visual report generator using Plotly and Jinja2."""

from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List

from jinja2 import Template
import plotly.graph_objects as go
from plotly.io import to_html

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.config import (
    APIFY_CHEERIO_SCRAPER_ACTOR_ID,
    APIFY_GOOGLE_SEARCH_ACTOR_ID,
    EXCHANGES,
    settings,
)
from app.services.market_data import get_market_data
from app.services.predictor import get_predictions
from app.services.sentiment_agent import get_sentiment_signals

logger = logging.getLogger(__name__)

_DIRECTION_COLORS: Dict[str, str] = {
    "Bullish": "#10b981",
    "Bearish": "#f43f5e",
    "Neutral": "#f59e0b",
}

_HTML_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>HengSeng &amp; KRX Sentiment Price Prediction Terminal</title>
  <style>
    :root {
      --bg: #0b111b;
      --panel: #111827;
      --panel-alt: #161f30;
      --border: #1f2937;
      --text: #e5e7eb;
      --muted: #9ca3af;
      --accent: #38bdf8;
      --bull: #10b981;
      --bear: #f43f5e;
      --neut: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px 28px 48px;
      background: radial-gradient(circle at top right, #132038 0%, var(--bg) 52%);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      line-height: 1.5;
    }
    .container { max-width: 1460px; margin: 0 auto; }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 16px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 22px;
    }
    h1 {
      margin: 0;
      font-size: 1.65rem;
      letter-spacing: -0.02em;
      color: #f9fafb;
    }
    .subtitle {
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 0.9rem;
    }
    .nav-pills {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    .pill {
      display: inline-block;
      padding: 7px 14px;
      border-radius: 999px;
      background: var(--panel-alt);
      border: 1px solid #2b384e;
      color: var(--accent);
      text-decoration: none;
      font-size: 0.85rem;
      font-weight: 600;
    }
    .pill:hover { background: #1e2b42; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-bottom: 26px;
    }
    .kpi-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
    }
    .kpi-label {
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-bottom: 6px;
    }
    .kpi-value {
      font-size: 1.55rem;
      font-weight: 700;
      color: #f9fafb;
    }
    .kpi-sub {
      margin-top: 4px;
      font-size: 0.82rem;
      color: var(--muted);
    }
    section.exchange-section {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px 22px 24px;
      margin-bottom: 28px;
      box-shadow: 0 8px 26px rgba(0, 0, 0, 0.3);
    }
    .section-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 16px;
    }
    .section-title {
      margin: 0;
      font-size: 1.25rem;
      color: #f3f4f6;
    }
    .section-meta {
      font-size: 0.84rem;
      color: var(--muted);
    }
    .table-wrap {
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 10px;
      margin-bottom: 20px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.87rem;
      min-width: 1120px;
    }
    thead th {
      background: var(--panel-alt);
      color: #cbd5e1;
      text-align: left;
      padding: 11px 12px;
      font-weight: 600;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }
    tbody td {
      padding: 11px 12px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    tbody tr:hover { background: rgba(56, 189, 248, 0.04); }
    .ticker-code {
      font-weight: 700;
      color: var(--accent);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .asset-name { color: var(--muted); font-size: 0.8rem; }
    .num {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      white-space: nowrap;
    }
    .badge {
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 700;
      letter-spacing: 0.02em;
    }
    .badge-bullish, .badge-long, .badge-up {
      background: rgba(16, 185, 129, 0.16);
      color: #34d399;
      border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .badge-bearish, .badge-short, .badge-down {
      background: rgba(244, 63, 94, 0.16);
      color: #fb7185;
      border: 1px solid rgba(244, 63, 94, 0.35);
    }
    .badge-neutral, .badge-hold, .badge-flat {
      background: rgba(245, 158, 11, 0.16);
      color: #fbbf24;
      border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .pos-text { color: #34d399; }
    .neg-text { color: #fb7185; }
    .rationale {
      font-size: 0.8rem;
      color: #cbd5e1;
      margin-top: 5px;
      max-width: 300px;
    }
    .catalysts {
      margin: 6px 0 0 14px;
      padding: 0;
      font-size: 0.76rem;
      color: var(--muted);
    }
    .catalysts li { margin-bottom: 2px; }
    .charts-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
      gap: 18px;
    }
    .chart-card {
      background: #0d1421;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      overflow: hidden;
    }
    footer {
      margin-top: 16px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 0.8rem;
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
    }
    code {
      background: var(--panel-alt);
      padding: 2px 6px;
      border-radius: 5px;
      color: var(--accent);
      font-size: 0.82em;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>HengSeng &amp; KRX Sentiment Price Prediction Terminal</h1>
        <p class="subtitle">
          Multilingual Social &amp; News Intelligence (Apify + Exa + {{ model_name }}) &bull;
          Strict No-Lookahead Walk-Forward Validation &amp; <code>n+1</code> Forecast
        </p>
      </div>
      <div class="nav-pills">
        <a class="pill" href="#hkex">HKEX (Hang Seng)</a>
        <a class="pill" href="#krx">KRX (South Korea)</a>
        <a class="pill" href="/api/signals" target="_blank">Signals JSON</a>
        <a class="pill" href="/api/predictions" target="_blank">Predictions JSON</a>
      </div>
    </header>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Total Social Posts Scraped</div>
        <div class="kpi-value">{{ kpis.total_posts }}</div>
        <div class="kpi-sub">LIHKG, AAStocks, Naver Finance, Daum Finance</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Total Exa News Articles</div>
        <div class="kpi-value">{{ kpis.total_news }}</div>
        <div class="kpi-sub">Last 10 days across {{ kpis.ticker_count }} equities</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Avg OOS Directional Accuracy</div>
        <div class="kpi-value">{{ "%.1f"|format(kpis.avg_dir_accuracy) }}%</div>
        <div class="kpi-sub">Avg OOS MAPE: {{ "%.2f"|format(kpis.avg_mape) }}% (10-day walk-forward)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Best Out-of-Sample Ticker</div>
        <div class="kpi-value">{{ kpis.best_ticker }}</div>
        <div class="kpi-sub">{{ kpis.best_ticker_detail }}</div>
      </div>
    </div>

    {% for section in exchange_sections %}
    <section id="{{ section.anchor }}" class="exchange-section">
      <div class="section-head">
        <div>
          <h2 class="section-title">{{ section.title }}</h2>
          <div class="section-meta">{{ section.subtitle }}</div>
        </div>
        <div class="section-meta">Sorted by Combined Sentiment &amp; Social Mentions</div>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Ticker</th>
              <th>Price ({{ section.currency }})</th>
              <th>Mentions</th>
              <th>Sentiment (Soc / News / Comb)</th>
              <th>Direction</th>
              <th>Position &amp; Rationale</th>
              <th>Support (S1 / S2)</th>
              <th>Resistance (R1 / R2)</th>
              <th>Pred n+1</th>
              <th>OOS Validation</th>
            </tr>
          </thead>
          <tbody>
            {% for row in section.rows %}
            <tr>
              <td>
                <div class="ticker-code">{{ row.ticker }}</div>
                <div class="asset-name">{{ row.asset_name }}</div>
              </td>
              <td class="num">
                <div>{{ "%.2f"|format(row.current_price) }}</div>
                <div class="{{ 'pos-text' if row.daily_change_pct >= 0 else 'neg-text' }}">
                  {{ "%+.2f"|format(row.daily_change_pct) }}%
                </div>
              </td>
              <td class="num">{{ row.social_mentions_count }}</td>
              <td class="num">
                <div>Soc: <span class="{{ 'pos-text' if row.social_sentiment_score >= 0 else 'neg-text' }}">{{ "%+.3f"|format(row.social_sentiment_score) }}</span></div>
                <div>News: <span class="{{ 'pos-text' if row.news_sentiment_score >= 0 else 'neg-text' }}">{{ "%+.3f"|format(row.news_sentiment_score) }}</span></div>
                <div><strong>Comb: {{ "%+.3f"|format(row.combined_sentiment_score) }}</strong></div>
              </td>
              <td>
                <span class="badge badge-{{ row.direction|lower }}">{{ row.direction }}</span>
              </td>
              <td>
                <span class="badge badge-{{ row.position|lower }}">{{ row.position }}</span>
                <div class="rationale">{{ row.position_rationale }}</div>
                <ul class="catalysts">
                  {% for cat in row.key_catalysts %}
                  <li>{{ cat }}</li>
                  {% endfor %}
                </ul>
              </td>
              <td class="num">
                <div>S1: {{ "%.2f"|format(row.s1) }}</div>
                <div>S2: {{ "%.2f"|format(row.s2) }}</div>
                <div class="asset-name">20dL: {{ "%.2f"|format(row.rolling_20d_low) }}</div>
              </td>
              <td class="num">
                <div>R1: {{ "%.2f"|format(row.r1) }}</div>
                <div>R2: {{ "%.2f"|format(row.r2) }}</div>
                <div class="asset-name">20dH: {{ "%.2f"|format(row.rolling_20d_high) }}</div>
              </td>
              <td class="num">
                <div><strong>{{ "%.2f"|format(row.predicted_price_n_plus_1) }}</strong></div>
                <div class="{{ 'pos-text' if row.predicted_change_pct >= 0 else 'neg-text' }}">
                  {{ "%+.2f"|format(row.predicted_change_pct) }}% ({{ row.predicted_direction }})
                </div>
                <div class="asset-name">[{{ "%.2f"|format(row.band_low) }} - {{ "%.2f"|format(row.band_high) }}]</div>
              </td>
              <td class="num">
                <div>Dir Acc: <strong>{{ "%.1f"|format(row.directional_accuracy_pct) }}%</strong></div>
                <div>MAPE: {{ "%.2f"|format(row.mape_pct) }}%</div>
                <div class="asset-name">{{ row.best_model }}</div>
              </td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>

      <div class="charts-grid">
        <div class="chart-card">{{ section.bubble_chart_html | safe }}</div>
        <div class="chart-card">{{ section.validation_chart_html | safe }}</div>
      </div>
    </section>
    {% endfor %}

    <footer>
      <div>Generated UTC: <code>{{ generated_at_utc }}</code></div>
      <div>Apify Actors: <code>{{ apify_actors }}</code></div>
    </footer>
  </div>
</body>
</html>
"""
)


def _build_bubble_chart(rows: List[Dict[str, Any]], exchange_label: str, include_js: bool) -> str:
    """Create Plotly bubble chart of Social Mentions vs Combined Sentiment Score."""
    fig = go.Figure()

    for direction in ("Bullish", "Neutral", "Bearish"):
        subset = [r for r in rows if r["direction"] == direction]
        if not subset:
            continue
        fig.add_trace(
            go.Scatter(
                x=[r["social_mentions_count"] for r in subset],
                y=[r["combined_sentiment_score"] for r in subset],
                mode="markers+text",
                name=direction,
                text=[r["ticker"] for r in subset],
                textposition="top center",
                textfont=dict(color="#e5e7eb", size=11),
                marker=dict(
                    size=[max(18, min(46, 18 + abs(r["predicted_change_pct"]) * 5.0)) for r in subset],
                    color=_DIRECTION_COLORS[direction],
                    opacity=0.88,
                    line=dict(color="#0b111b", width=1.5),
                ),
                customdata=[
                    [
                        r["asset_name"],
                        r["social_sentiment_score"],
                        r["news_sentiment_score"],
                        r["position"],
                        r["predicted_change_pct"],
                    ]
                    for r in subset
                ],
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]})<br>"
                    "Mentions: %{x}<br>"
                    "Combined Sentiment: %{y:+.3f}<br>"
                    "Social: %{customdata[1]:+.3f} | News: %{customdata[2]:+.3f}<br>"
                    "Position: %{customdata[3]} | Pred n+1: %{customdata[4]:+.2f}%<extra></extra>"
                ),
            )
        )

    fig.add_hline(y=0, line_dash="dot", line_color="#64748b", opacity=0.7)
    fig.update_layout(
        title=f"{exchange_label}: Social Mentions vs. Combined Sentiment",
        xaxis_title="Social Mentions Count",
        yaxis_title="Combined Sentiment Score (-1 to +1)",
        yaxis=dict(range=[-0.65, 0.65], gridcolor="#1f2937", zeroline=False),
        xaxis=dict(gridcolor="#1f2937", dtick=2),
        template="plotly_dark",
        paper_bgcolor="#0d1421",
        plot_bgcolor="#0d1421",
        height=400,
        margin=dict(l=52, r=24, t=52, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return to_html(fig, full_html=False, include_plotlyjs=include_js, config={"displayModeBar": False})


def _build_validation_chart(rows: List[Dict[str, Any]], exchange_label: str) -> str:
    """Create interactive dropdown Plotly chart showing OOS Actual vs Predicted + n+1 + S1/R1."""
    fig = go.Figure()
    traces_per_ticker = 5
    buttons: List[Dict[str, Any]] = []

    for i, row in enumerate(rows):
        series = row["validation_series"]
        dates = [pt["date_utc"][:10] for pt in series]
        actuals = [pt["actual_price"] for pt in series]
        preds = [pt["predicted_price"] for pt in series]

        # Estimate next trading date label cleanly for the n+1 point
        last_dt = datetime.fromisoformat(series[-1]["date_utc"].replace("Z", "+00:00"))
        next_dt = last_dt + timedelta(days=3 if last_dt.weekday() >= 3 else 1)
        next_date_str = next_dt.strftime("%Y-%m-%d (n+1)")

        visible = i == 0
        # 1. Actual Price
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=actuals,
                mode="lines+markers",
                name="Actual Price",
                line=dict(color="#38bdf8", width=2.5),
                marker=dict(size=7),
                visible=visible,
            )
        )
        # 2. Walk-Forward Predicted Price
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=preds,
                mode="lines+markers",
                name="Walk-Forward Predicted",
                line=dict(color="#f59e0b", width=2.2, dash="dash"),
                marker=dict(size=6, symbol="diamond"),
                visible=visible,
            )
        )
        # 3. Live n+1 Forecast with RMSE band
        fig.add_trace(
            go.Scatter(
                x=[next_date_str],
                y=[row["predicted_price_n_plus_1"]],
                mode="markers",
                name="Live n+1 Forecast",
                marker=dict(color="#10b981", size=13, symbol="star"),
                error_y=dict(
                    type="data",
                    array=[row["rmse_margin"]],
                    visible=True,
                    color="rgba(16, 185, 129, 0.55)",
                ),
                visible=visible,
            )
        )
        # 4. S1 Support Line
        all_x = dates + [next_date_str]
        fig.add_trace(
            go.Scatter(
                x=all_x,
                y=[row["s1"]] * len(all_x),
                mode="lines",
                name="Support S1",
                line=dict(color="#22c55e", width=1.3, dash="dot"),
                visible=visible,
            )
        )
        # 5. R1 Resistance Line
        fig.add_trace(
            go.Scatter(
                x=all_x,
                y=[row["r1"]] * len(all_x),
                mode="lines",
                name="Resistance R1",
                line=dict(color="#ef4444", width=1.3, dash="dot"),
                visible=visible,
            )
        )

        vis_mask = [False] * (len(rows) * traces_per_ticker)
        for j in range(traces_per_ticker):
            vis_mask[(i * traces_per_ticker) + j] = True

        buttons.append(
            dict(
                label=f"{row['ticker']} ({row['asset_name']})",
                method="update",
                args=[
                    {"visible": vis_mask},
                    {
                        "title": (
                            f"{row['ticker']} ({row['asset_name']}) — OOS Validation & n+1 Forecast "
                            f"(MAPE {row['mape_pct']:.2f}%, Dir Acc {row['directional_accuracy_pct']:.1f}%)"
                        )
                    },
                ],
            )
        )

    first = rows[0]
    fig.update_layout(
        title=(
            f"{first['ticker']} ({first['asset_name']}) — OOS Validation & n+1 Forecast "
            f"(MAPE {first['mape_pct']:.2f}%, Dir Acc {first['directional_accuracy_pct']:.1f}%)"
        ),
        xaxis_title="Session Date (UTC)",
        yaxis_title=f"Price ({first['currency']})",
        xaxis=dict(gridcolor="#1f2937"),
        yaxis=dict(gridcolor="#1f2937"),
        template="plotly_dark",
        paper_bgcolor="#0d1421",
        plot_bgcolor="#0d1421",
        height=400,
        margin=dict(l=60, r=24, t=88, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        updatemenus=[
            dict(
                active=0,
                buttons=buttons,
                x=0.0,
                xanchor="left",
                y=1.18,
                yanchor="top",
                bgcolor="#161f30",
                bordercolor="#334155",
                font=dict(color="#e5e7eb", size=11),
            )
        ],
    )
    return to_html(fig, full_html=False, include_plotlyjs=False, config={"displayModeBar": False})


def generate_html_report(
    output_file: Path = settings.SENTIMENT_REPORT_FILE,
) -> Path:
    """Generate the standalone interactive HTML report from cached pipeline outputs."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    market_data = get_market_data(force_refresh=False)
    signals_data = get_sentiment_signals(force_refresh=False)
    predictions_data = get_predictions(force_refresh=False)

    market_map = market_data.get("tickers", {})
    signals_map = signals_data.get("signals", {})
    preds_map = predictions_data.get("predictions", {})

    combined_rows: List[Dict[str, Any]] = []
    for sym, sig in signals_map.items():
        mkt = market_map.get(sym, {})
        pred = preds_map.get(sym, {})
        vm = pred.get("validation_metrics", {})
        sup = sig.get("support_levels") or mkt.get("support_levels") or {}
        res = sig.get("resistance_levels") or mkt.get("resistance_levels") or {}
        band = pred.get("confidence_band", {})

        combined_rows.append(
            {
                "ticker": sym,
                "asset_name": sig.get("asset_name", mkt.get("name", sym)),
                "exchange": sig.get("exchange", mkt.get("exchange", "")),
                "currency": sig.get("currency", mkt.get("currency", "")),
                "current_price": float(sig.get("current_price", mkt.get("current_price", 0.0))),
                "daily_change_pct": float(sig.get("daily_change_pct", mkt.get("daily_change_pct", 0.0))),
                "social_mentions_count": int(sig.get("social_mentions_count", 0)),
                "news_articles_count": int(sig.get("news_articles_count", 0)),
                "social_sentiment_score": float(sig.get("social_sentiment_score", 0.0)),
                "news_sentiment_score": float(sig.get("news_sentiment_score", 0.0)),
                "combined_sentiment_score": float(sig.get("combined_sentiment_score", 0.0)),
                "direction": sig.get("direction", "Neutral"),
                "position": sig.get("position", "Hold"),
                "position_rationale": sig.get("position_rationale", ""),
                "key_catalysts": sig.get("key_catalysts", []),
                "s1": float(sup.get("s1", 0.0)),
                "s2": float(sup.get("s2", 0.0)),
                "rolling_20d_low": float(sup.get("rolling_20d_low", 0.0)),
                "r1": float(res.get("r1", 0.0)),
                "r2": float(res.get("r2", 0.0)),
                "rolling_20d_high": float(res.get("rolling_20d_high", 0.0)),
                "predicted_price_n_plus_1": float(pred.get("predicted_price_n_plus_1", 0.0)),
                "predicted_change_pct": float(pred.get("predicted_change_pct", 0.0)),
                "predicted_direction": pred.get("predicted_direction", "Flat"),
                "band_low": float(band.get("lower", 0.0)),
                "band_high": float(band.get("upper", 0.0)),
                "rmse_margin": float(band.get("rmse_margin", 0.0)),
                "best_model": pred.get("best_model", "N/A"),
                "directional_accuracy_pct": float(vm.get("directional_accuracy_pct", 0.0)),
                "mape_pct": float(vm.get("mape_pct", 0.0)),
                "validation_series": pred.get("validation_series", []),
            }
        )

    if not combined_rows:
        raise RuntimeError("Cannot generate report: no signals/predictions data found.")

    total_posts = sum(r["social_mentions_count"] for r in combined_rows)
    total_news = sum(r["news_articles_count"] for r in combined_rows)
    avg_dir_acc = sum(r["directional_accuracy_pct"] for r in combined_rows) / len(combined_rows)
    avg_mape = sum(r["mape_pct"] for r in combined_rows) / len(combined_rows)
    best_row = max(
        combined_rows,
        key=lambda r: (r["directional_accuracy_pct"], -r["mape_pct"]),
    )

    exchange_meta = {
        "HKEX": {
            "anchor": "hkex",
            "title": "Hong Kong Equities (HKEX / Hang Seng)",
            "subtitle": "Sources: LIHKG & AAStocks + Exa Financial News",
            "currency": "HKD",
        },
        "KRX": {
            "anchor": "krx",
            "title": "South Korea Equities (KRX)",
            "subtitle": "Sources: Naver Finance & Daum Finance + Exa Financial News",
            "currency": "KRW",
        },
    }

    exchange_sections: List[Dict[str, Any]] = []
    include_plotly_js = True
    for exch_key in EXCHANGES:
        exch_rows = sorted(
            [r for r in combined_rows if r["exchange"] == exch_key],
            key=lambda r: (r["combined_sentiment_score"], r["social_mentions_count"]),
            reverse=True,
        )
        if not exch_rows:
            continue
        meta = exchange_meta[exch_key]
        bubble_html = _build_bubble_chart(exch_rows, exch_key, include_js=include_plotly_js)
        include_plotly_js = False
        val_html = _build_validation_chart(exch_rows, exch_key)
        exchange_sections.append(
            {
                **meta,
                "rows": exch_rows,
                "bubble_chart_html": bubble_html,
                "validation_chart_html": val_html,
            }
        )

    html = _HTML_TEMPLATE.render(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        model_name=signals_data.get("model", "gemini-3.5-flash-lite"),
        apify_actors=f"{APIFY_GOOGLE_SEARCH_ACTOR_ID}, {APIFY_CHEERIO_SCRAPER_ACTOR_ID}",
        kpis={
            "total_posts": total_posts,
            "total_news": total_news,
            "ticker_count": len(combined_rows),
            "avg_dir_accuracy": avg_dir_acc,
            "avg_mape": avg_mape,
            "best_ticker": best_row["ticker"],
            "best_ticker_detail": (
                f"{best_row['asset_name']} — {best_row['directional_accuracy_pct']:.1f}% Dir Acc, "
                f"{best_row['mape_pct']:.2f}% MAPE"
            ),
        },
        exchange_sections=exchange_sections,
    )

    with output_file.open("w", encoding="utf-8") as fh:
        fh.write(html)

    logger.info("Generated interactive HTML report at %s (%d bytes)", output_file, len(html))
    return output_file


if __name__ == "__main__":
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    out = generate_html_report()
    print(f"Interactive report generated -> {out}")
