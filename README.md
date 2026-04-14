# CryptoVision — Real-Time Cryptocurrency Analytics Dashboard

A full-stack quantitative analytics dashboard for cryptocurrency markets, built with **FastAPI**, **Plotly**, and **SQLite**. Features real-time streaming (SSE), Monte Carlo simulations, technical analysis, NLP sentiment scoring, and anomaly detection.

## Features

### Real-Time Market Data
- **Live price streaming** via Server-Sent Events (SSE) — prices update on the dashboard every 30 seconds without page reload
- **Scrolling ticker bar** with live prices and 24h changes
- **Top 10 cryptocurrencies** by market cap from CoinGecko API (free tier, no API key required)
- **Auto-refresh** with 5-minute countdown + manual refresh

### Quantitative Finance
- **Monte Carlo Simulation (GBM)** — Geometric Brownian Motion price path simulation with configurable horizon (7–90 days) and up to 5,000 paths
- **Value at Risk (VaR)** — VaR at 95% and 99% confidence levels
- **Conditional VaR (CVaR / Expected Shortfall)** — tail risk metric
- **Risk vs Return scatter plot** — 30-day returns vs annualized volatility, color-coded by Sharpe ratio
- **Annualized volatility ranking** — bar chart of all assets sorted by risk
- **Sharpe ratio** — risk-adjusted return for each asset

### Technical Analysis
- **Simple Moving Average (SMA-7)** — short-term trend indicator
- **Bollinger Bands (20, 2σ)** — volatility envelope with upper/lower bands
- Per-coin subplot charts with trend coloring (green = bullish, red = bearish)

### Sentiment Analysis (NLP)
- **RSS feed scraping** from CoinDesk and CoinTelegraph
- **Keyword-based sentiment scoring** with weighted dictionaries (~80 terms)
- Per-coin and overall market sentiment aggregation
- Top headlines ranked by impact score
- Sentiment badges on price cards

### Anomaly Detection
- **Z-Score volume anomaly detection** — flags coins with |Z| ≥ 2.0 (current volume vs 30-day mean)
- Visual alerts as colored pills and card highlights
- Z-Score bar chart with threshold markers

### Correlation Analysis
- **Dual Pearson correlation heatmaps** — price returns and volume returns
- Computed from 30-day daily return series
- Pure Python implementation (no NumPy/pandas dependency)

### Market Overview
- **BTC Dominance donut chart** — market cap share of top 10
- **Fear & Greed Index** — real-time gauge + historical chart (alternative.me API)
- **1h / 24h / 7d variation** charts with grouped bars
- **CSV export** — one-click download of current market data

## Architecture

```
┌─────────────────────────────────────────────────┐
│                   Browser                        │
│  ┌──────────┐  ┌─────────┐  ┌────────────────┐ │
│  │  Plotly   │  │  SSE    │  │  Monte Carlo   │ │
│  │  Charts   │  │ Stream  │  │  Interactive   │ │
│  └──────────┘  └─────────┘  └────────────────┘ │
└──────────────────────┬──────────────────────────┘
                       │ HTTP / SSE
┌──────────────────────┴──────────────────────────┐
│              FastAPI Backend                     │
│  ┌──────────────────────────────────────────┐   │
│  │  Routes: /, /api/prices, /api/stream,    │   │
│  │          /api/monte-carlo/{coin_id},      │   │
│  │          /api/sentiment, /api/anomalies   │   │
│  └──────────────────────────────────────────┘   │
│  ┌─────────────┐  ┌────────────┐  ┌─────────┐  │
│  │  Fetcher    │  │  Sentiment │  │ Charts  │  │
│  │  (httpx +   │  │  (RSS +    │  │ Builder │  │
│  │  rate limit │  │  NLP)      │  │ (Plotly)│  │
│  │  + backoff) │  │            │  │         │  │
│  └──────┬──────┘  └──────┬─────┘  └─────────┘  │
│         │                │                       │
│  ┌──────┴────────────────┴──────────────────┐   │
│  │           APScheduler                     │   │
│  │  prices: 5min │ sentiment: 15min │ hist: 1h│  │
│  └──────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────┐   │
│  │              SQLite Database              │   │
│  │  Tables: prices, fear_greed, history_30d  │   │
│  └──────────────────────────────────────────┘   │
└─────────────────────────────────────────────────┘
         ▲              ▲              ▲
         │              │              │
    CoinGecko     alternative.me   RSS Feeds
    (free API)    (Fear & Greed)   (CoinDesk,
                                   CoinTelegraph)
```

## Algorithms Implemented

| Algorithm | Purpose | Implementation |
|-----------|---------|----------------|
| Geometric Brownian Motion | Monte Carlo price simulation | `main.py: _monte_carlo_simulation()` |
| Value at Risk (VaR) | Quantile-based risk metric | 95th/99th percentile of simulated losses |
| Conditional VaR (CVaR) | Expected Shortfall beyond VaR | Mean of tail losses below VaR |
| Sharpe Ratio | Risk-adjusted return | Annualized excess return / volatility |
| Annualized Volatility | Risk measurement | σ_daily × √365 × 100 |
| Bollinger Bands | Volatility envelope | SMA(20) ± 2 × σ(20) |
| Simple Moving Average | Trend smoothing | Rolling mean over 7 periods |
| Relative Strength Index | Momentum oscillator | Wilder's smoothing (14-period) |
| Pearson Correlation | Asset co-movement | Pure Python pairwise computation |
| Z-Score Anomaly Detection | Outlier identification | (x − μ) / σ with threshold |Z| ≥ 2 |
| Keyword Sentiment Scoring | NLP headline analysis | Weighted dictionary (~80 terms) |

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | Python 3.11+, FastAPI, Uvicorn |
| Database | SQLite3 (zero-config, file-based) |
| HTTP Client | httpx (async) |
| Visualization | Plotly.js (interactive, dark theme) |
| Scheduling | APScheduler (AsyncIOScheduler) |
| Streaming | Server-Sent Events (SSE) |
| Templates | Jinja2 |
| Frontend | Vanilla JS, CSS (glassmorphism, Inter font) |

## Installation

```bash
git clone https://github.com/barrustatheo-cpu/crypto-dashboard.git
cd crypto-dashboard
pip install -r requirements.txt
```

## Usage

```bash
uvicorn app.main:app --reload
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

## API Endpoints

| Route | Method | Description |
|-------|--------|-------------|
| `/` | GET | Full interactive dashboard |
| `/api/prices` | GET | Current prices (JSON) |
| `/api/fear-greed` | GET | Latest Fear & Greed Index |
| `/api/sentiment` | GET | Sentiment analysis results |
| `/api/anomalies` | GET | Volume anomaly detections |
| `/api/stream` | GET | SSE real-time price stream |
| `/api/monte-carlo/{coin_id}` | GET | Monte Carlo VaR simulation |
| `/api/refresh` | POST | Force data refresh |
| `/docs` | GET | Interactive API documentation (Swagger) |

## Project Structure

```
crypto-dashboard/
├── app/
│   ├── main.py          # FastAPI app, routes, chart builders, Monte Carlo
│   ├── database.py      # SQLite schema and queries
│   ├── fetcher.py       # CoinGecko API client with rate limiting
│   ├── sentiment.py     # RSS scraper + NLP sentiment scoring
│   └── templates/
│       └── dashboard.html  # Jinja2 template with Plotly + SSE
├── requirements.txt
├── .gitignore
└── README.md
```

## License

MIT
