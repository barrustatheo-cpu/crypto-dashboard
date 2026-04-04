import asyncio
import json
import math
from contextlib import asynccontextmanager
from datetime import datetime

import plotly
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pathlib import Path

from app.database import (
    init_db, get_latest_prices, get_all_history,
    get_latest_fear_greed, get_fear_greed_history,
    get_history_30d_all,
)
from app.fetcher import fetch_and_store, fetch_fear_greed, fetch_history_30d
from app.sentiment import fetch_news_sentiment, sentiment_color

templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

scheduler = AsyncIOScheduler()


_cached_sentiment: dict = {}


async def _fetch_all():
    try:
        await fetch_and_store()
    except Exception as e:
        print(f"Price fetch failed: {e}")
    try:
        await fetch_fear_greed()
    except Exception as e:
        print(f"Fear & Greed fetch failed: {e}")


async def _fetch_sentiment():
    global _cached_sentiment
    try:
        _cached_sentiment = await fetch_news_sentiment()
        print(f"[Sentiment] Fetched {_cached_sentiment['overall']['count']} articles")
    except Exception as e:
        print(f"Sentiment fetch failed: {e}")


async def _fetch_history():
    try:
        await fetch_history_30d()
    except Exception as e:
        print(f"30d history fetch failed: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # Launch initial fetches as background tasks so the server starts immediately
    asyncio.create_task(_fetch_all())
    asyncio.create_task(_fetch_sentiment())
    asyncio.create_task(_fetch_history())
    scheduler.add_job(_fetch_all, "interval", minutes=5, id="fetch_all")
    scheduler.add_job(_fetch_sentiment, "interval", minutes=15, id="fetch_sentiment")
    scheduler.add_job(_fetch_history, "interval", hours=1, id="fetch_history")
    scheduler.start()
    yield
    scheduler.shutdown()


app = FastAPI(title="Crypto Dashboard", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fg_color(value: int) -> str:
    if value <= 25:
        return "#ff1744"
    if value <= 45:
        return "#ff6d00"
    if value <= 55:
        return "#ffd600"
    if value <= 75:
        return "#aeea00"
    return "#00c853"


# ---------------------------------------------------------------------------
# Z-score volume anomaly detection
# ---------------------------------------------------------------------------

ZSCORE_THRESHOLD = 2.0


def detect_volume_anomalies(
    latest: list[dict],
    history_30d: dict[str, list[dict]],
) -> list[dict]:
    """
    For each coin, compute z-score of current volume vs 30-day volume history.
    Returns list of anomaly dicts: {coin_id, name, symbol, current_vol, mean_vol, std_vol, zscore, direction}.
    """
    anomalies = []
    for coin in latest:
        cid = coin["coin_id"]
        current_vol = coin.get("volume_24h") or 0
        points = history_30d.get(cid, [])

        # Aggregate volumes to daily (take last value per day)
        daily_vols: dict[str, float] = {}
        for p in points:
            vol = p.get("volume")
            if vol is None:
                continue
            day = datetime.utcfromtimestamp(p["ts"] / 1000).strftime("%Y-%m-%d")
            daily_vols[day] = vol

        vols = list(daily_vols.values())
        if len(vols) < 5:
            continue

        mean_v = sum(vols) / len(vols)
        std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vols) / len(vols))
        if std_v == 0:
            continue

        zscore = (current_vol - mean_v) / std_v

        if abs(zscore) >= ZSCORE_THRESHOLD:
            anomalies.append({
                "coin_id": cid,
                "name": coin["name"],
                "symbol": coin["symbol"],
                "current_vol": current_vol,
                "mean_vol": mean_v,
                "std_vol": std_v,
                "zscore": round(zscore, 2),
                "direction": "high" if zscore > 0 else "low",
            })

    anomalies.sort(key=lambda a: abs(a["zscore"]), reverse=True)
    return anomalies


def _build_volume_zscore_chart(
    latest: list[dict],
    history_30d: dict[str, list[dict]],
) -> tuple[go.Figure | None, list[dict]]:
    """Build volume z-score bar chart + return all z-score data for every coin."""
    all_zscores = []
    for coin in latest:
        cid = coin["coin_id"]
        current_vol = coin.get("volume_24h") or 0
        points = history_30d.get(cid, [])

        daily_vols: dict[str, float] = {}
        for p in points:
            vol = p.get("volume")
            if vol is None:
                continue
            day = datetime.utcfromtimestamp(p["ts"] / 1000).strftime("%Y-%m-%d")
            daily_vols[day] = vol

        vols = list(daily_vols.values())
        if len(vols) < 5:
            all_zscores.append({"name": coin["name"], "zscore": 0.0, "anomaly": False})
            continue

        mean_v = sum(vols) / len(vols)
        std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vols) / len(vols))
        if std_v == 0:
            all_zscores.append({"name": coin["name"], "zscore": 0.0, "anomaly": False})
            continue

        z = (current_vol - mean_v) / std_v
        all_zscores.append({
            "name": coin["name"],
            "zscore": round(z, 2),
            "anomaly": abs(z) >= ZSCORE_THRESHOLD,
        })

    if not all_zscores:
        return None, []

    names = [d["name"] for d in all_zscores]
    zscores = [d["zscore"] for d in all_zscores]
    colors = []
    for d in all_zscores:
        z = d["zscore"]
        if abs(z) >= ZSCORE_THRESHOLD:
            colors.append("#ff1744" if z > 0 else "#ffa726")
        else:
            colors.append("#26c6da")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names, y=zscores,
        marker_color=colors,
        text=[f"{z:+.2f}" for z in zscores],
        textposition="outside",
    ))
    fig.add_hline(y=ZSCORE_THRESHOLD, line_dash="dash", line_color="#ff1744",
                  annotation_text=f"Seuil +{ZSCORE_THRESHOLD}")
    fig.add_hline(y=-ZSCORE_THRESHOLD, line_dash="dash", line_color="#ffa726",
                  annotation_text=f"Seuil -{ZSCORE_THRESHOLD}")
    fig.add_hline(y=0, line_color="#444")
    fig.update_layout(
        title="Z-Score du volume actuel vs moyenne 30j",
        yaxis_title="Z-Score",
        template="plotly_dark",
    )
    return fig, all_zscores


def _build_volume_history_chart(history_30d: dict[str, list[dict]]) -> go.Figure | None:
    """Build a volume history chart with mean + std bands per coin (subplots)."""
    coins_with_vol = {
        cid: pts for cid, pts in history_30d.items()
        if any(p.get("volume") is not None for p in pts)
    }
    if not coins_with_vol:
        return None

    coin_ids = list(coins_with_vol.keys())
    n = len(coin_ids)
    cols = 2
    rows = math.ceil(n / cols)

    names = [coins_with_vol[cid][0]["name"] for cid in coin_ids]
    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=names,
        vertical_spacing=0.06,
        horizontal_spacing=0.08,
    )

    for idx, cid in enumerate(coin_ids):
        points = coins_with_vol[cid]
        # Aggregate to daily
        daily: dict[str, float] = {}
        for p in points:
            vol = p.get("volume")
            if vol is None:
                continue
            day = datetime.utcfromtimestamp(p["ts"] / 1000).strftime("%Y-%m-%d")
            daily[day] = vol

        days = sorted(daily.keys())
        vols = [daily[d] for d in days]
        if len(vols) < 3:
            continue

        mean_v = sum(vols) / len(vols)
        std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vols) / len(vols))

        r = idx // cols + 1
        c = idx % cols + 1

        # Volume bars — color anomalous days
        bar_colors = [
            "#ff1744" if abs((v - mean_v) / std_v) >= ZSCORE_THRESHOLD and std_v > 0 else "#26c6da"
            for v in vols
        ]

        fig.add_trace(go.Bar(
            x=days, y=vols,
            marker_color=bar_colors,
            showlegend=False,
        ), row=r, col=c)

        # Mean line
        fig.add_trace(go.Scatter(
            x=days, y=[mean_v] * len(days),
            mode="lines", line=dict(color="#ffa726", dash="dash", width=1),
            showlegend=False,
        ), row=r, col=c)

        # +2 std band
        fig.add_trace(go.Scatter(
            x=days, y=[mean_v + ZSCORE_THRESHOLD * std_v] * len(days),
            mode="lines", line=dict(color="#ff1744", dash="dot", width=1),
            showlegend=False,
        ), row=r, col=c)

    fig.update_layout(
        title="Volumes 30j par crypto (rouge = anomalie, tirets = moyenne / seuil +2σ)",
        template="plotly_dark",
        height=280 * rows,
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Correlation math (no numpy/pandas dependency)
# ---------------------------------------------------------------------------

def _daily_returns(prices: list[float]) -> list[float]:
    return [(prices[i] - prices[i - 1]) / prices[i - 1] for i in range(1, len(prices))]


def _pearson(x: list[float], y: list[float]) -> float:
    n = min(len(x), len(y))
    if n < 2:
        return 0.0
    x, y = x[:n], y[:n]
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    dx = math.sqrt(sum((xi - mx) ** 2 for xi in x))
    dy = math.sqrt(sum((yi - my) ** 2 for yi in y))
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)


def _align_daily_series(
    history_30d: dict[str, list[dict]],
    field: str,
) -> tuple[list[str], dict[str, dict[str, float]], dict[str, str]]:
    """Align all coins to common daily dates for a given field (price_usd or volume)."""
    coin_daily: dict[str, dict[str, float]] = {}
    coin_names: dict[str, str] = {}
    for cid, points in history_30d.items():
        daily: dict[str, float] = {}
        for p in points:
            val = p.get(field)
            if val is None:
                continue
            day = datetime.utcfromtimestamp(p["ts"] / 1000).strftime("%Y-%m-%d")
            daily[day] = val
        if daily:
            coin_daily[cid] = daily
            coin_names[cid] = points[0]["name"]

    if len(coin_daily) < 2:
        return [], {}, {}

    all_dates = set.intersection(*(set(d.keys()) for d in coin_daily.values()))
    sorted_dates = sorted(all_dates)
    return sorted_dates, coin_daily, coin_names


def _compute_correlation_matrix(
    sorted_dates: list[str],
    coin_daily: dict[str, dict[str, float]],
    coin_names: dict[str, str],
) -> tuple[list[list[float]], list[str], list[str]]:
    coin_ids = list(coin_daily.keys())
    returns: dict[str, list[float]] = {}
    for cid in coin_ids:
        prices = [coin_daily[cid][d] for d in sorted_dates]
        returns[cid] = _daily_returns(prices)

    n = len(coin_ids)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            matrix[i][j] = _pearson(returns[coin_ids[i]], returns[coin_ids[j]])

    labels = [coin_names[cid] for cid in coin_ids]
    return matrix, labels, coin_ids


def _build_correlation_heatmap(history_30d: dict[str, list[dict]]) -> go.Figure | None:
    """Build dual correlation heatmap: price returns + volume returns side by side."""
    # Price correlation
    p_dates, p_daily, p_names = _align_daily_series(history_30d, "price_usd")
    # Volume correlation
    v_dates, v_daily, v_names = _align_daily_series(history_30d, "volume")

    has_price = len(p_dates) >= 3 and len(p_daily) >= 2
    has_volume = len(v_dates) >= 3 and len(v_daily) >= 2

    if not has_price and not has_volume:
        return None

    if has_price and has_volume:
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=["Correlation des prix (rendements 30j)", "Correlation des volumes (rendements 30j)"],
            horizontal_spacing=0.12,
        )

        p_matrix, p_labels, _ = _compute_correlation_matrix(p_dates, p_daily, p_names)
        v_matrix, v_labels, _ = _compute_correlation_matrix(v_dates, v_daily, v_names)

        n_p = len(p_labels)
        p_text = [[f"{p_matrix[i][j]:.2f}" for j in range(n_p)] for i in range(n_p)]

        n_v = len(v_labels)
        v_text = [[f"{v_matrix[i][j]:.2f}" for j in range(n_v)] for i in range(n_v)]

        fig.add_trace(go.Heatmap(
            z=p_matrix, x=p_labels, y=p_labels,
            text=p_text, texttemplate="%{text}",
            colorscale=[[0, "#ff1744"], [0.5, "#1a1a2e"], [1, "#00c853"]],
            zmin=-1, zmax=1,
            colorbar=dict(title="Corr.", x=0.44, len=0.9),
            showscale=True,
        ), row=1, col=1)

        fig.add_trace(go.Heatmap(
            z=v_matrix, x=v_labels, y=v_labels,
            text=v_text, texttemplate="%{text}",
            colorscale=[[0, "#e6007a"], [0.5, "#1a1a2e"], [1, "#42a5f5"]],
            zmin=-1, zmax=1,
            colorbar=dict(title="Corr.", x=1.0, len=0.9),
            showscale=True,
        ), row=1, col=2)

        fig.update_yaxes(autorange="reversed", row=1, col=1)
        fig.update_yaxes(autorange="reversed", row=1, col=2)
        fig.update_layout(
            template="plotly_dark",
            height=550,
        )
        return fig

    # Fallback: only price
    if has_price:
        p_matrix, p_labels, _ = _compute_correlation_matrix(p_dates, p_daily, p_names)
        n_p = len(p_labels)
        p_text = [[f"{p_matrix[i][j]:.2f}" for j in range(n_p)] for i in range(n_p)]
        fig = go.Figure(go.Heatmap(
            z=p_matrix, x=p_labels, y=p_labels,
            text=p_text, texttemplate="%{text}",
            colorscale=[[0, "#ff1744"], [0.5, "#1a1a2e"], [1, "#00c853"]],
            zmin=-1, zmax=1,
            colorbar=dict(title="Corr."),
        ))
        fig.update_layout(
            title="Correlation des prix (rendements 30j)",
            template="plotly_dark",
            yaxis=dict(autorange="reversed"),
        )
        return fig

    return None


def _build_history_30d_chart(history_30d: dict[str, list[dict]]) -> go.Figure | None:
    if not history_30d:
        return None

    coin_ids = list(history_30d.keys())
    n = len(coin_ids)
    cols = 2
    rows = math.ceil(n / cols)
    names = [history_30d[cid][0]["name"] for cid in coin_ids]

    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=names,
        vertical_spacing=0.06,
        horizontal_spacing=0.06,
    )

    for idx, cid in enumerate(coin_ids):
        points = history_30d[cid]
        times = [datetime.utcfromtimestamp(p["ts"] / 1000).strftime("%Y-%m-%d") for p in points]
        prices = [p["price_usd"] for p in points]
        r = idx // cols + 1
        c = idx % cols + 1

        trend_up = prices[-1] >= prices[0] if prices else True
        fill_color = "rgba(0,200,83,0.1)" if trend_up else "rgba(255,23,68,0.1)"
        line_color = "#00c853" if trend_up else "#ff1744"

        fig.add_trace(go.Scatter(
            x=times, y=prices,
            mode="lines",
            line=dict(color=line_color, width=2),
            fill="tozeroy",
            fillcolor=fill_color,
            name=history_30d[cid][0]["name"],
            showlegend=False,
        ), row=r, col=c)

    fig.update_layout(
        title="Evolution des prix sur 30 jours",
        template="plotly_dark",
        height=300 * rows,
    )
    return fig


# ---------------------------------------------------------------------------
# Sentiment chart
# ---------------------------------------------------------------------------

def _build_sentiment_chart(sentiment_data: dict, latest: list[dict]) -> go.Figure | None:
    """Build a bar chart of sentiment score per crypto."""
    by_coin = sentiment_data.get("by_coin", {})
    if not by_coin:
        return None

    # Use latest coins order, only show those with sentiment data
    entries = []
    for coin in latest:
        cid = coin["coin_id"]
        if cid in by_coin:
            entries.append({
                "name": coin["name"],
                "score": by_coin[cid]["score"],
                "count": by_coin[cid]["count"],
                "label": by_coin[cid]["label"],
            })

    if not entries:
        return None

    names = [e["name"] for e in entries]
    scores = [e["score"] for e in entries]
    counts = [e["count"] for e in entries]
    colors = [sentiment_color(s) for s in scores]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names, y=scores,
        marker_color=colors,
        text=[f"{s:+.2f} ({c} art.)" for s, c in zip(scores, counts)],
        textposition="outside",
    ))
    fig.add_hline(y=0, line_color="#444")
    fig.add_hline(y=0.15, line_dash="dot", line_color="rgba(174,234,0,0.4)")
    fig.add_hline(y=-0.15, line_dash="dot", line_color="rgba(255,109,0,0.4)")
    fig.update_layout(
        title="Sentiment des actualites par crypto (RSS CoinDesk + CoinTelegraph)",
        yaxis=dict(title="Score sentiment", range=[-1.1, 1.1]),
        template="plotly_dark",
    )
    return fig


# ---------------------------------------------------------------------------
# Build all charts
# ---------------------------------------------------------------------------

def build_charts(
    history: list[dict],
    latest: list[dict],
    history_30d: dict[str, list[dict]],
    sentiment_data: dict,
) -> dict:
    empty = {
        "price_chart": "{}",
        "market_cap_chart": "{}",
        "change_chart": "{}",
        "volume_chart": "{}",
        "fg_chart": "{}",
        "correlation_chart": "{}",
        "history_30d_chart": "{}",
        "zscore_chart": "{}",
        "vol_history_chart": "{}",
        "sentiment_chart": "{}",
    }
    if not history:
        return empty

    # Group by coin
    coins: dict[str, dict] = {}
    for row in history:
        cid = row["coin_id"]
        if cid not in coins:
            coins[cid] = {"name": row["name"], "times": [], "prices": [], "mcaps": [], "volumes": []}
        coins[cid]["times"].append(row["fetched_at"])
        coins[cid]["prices"].append(row["price_usd"])
        coins[cid]["mcaps"].append(row["market_cap"])
        coins[cid]["volumes"].append(row["volume_24h"])

    # --- Price evolution chart ---
    price_fig = go.Figure()
    for cid, d in coins.items():
        price_fig.add_trace(go.Scatter(
            x=d["times"], y=d["prices"], mode="lines+markers", name=d["name"],
        ))
    price_fig.update_layout(
        title="Prix (USD) au fil du temps",
        xaxis_title="Date", yaxis_title="Prix (USD)",
        template="plotly_dark", hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )

    # --- Market cap bar chart ---
    mcap_fig = go.Figure(go.Bar(
        x=[c["name"] for c in latest],
        y=[c["market_cap"] for c in latest],
        marker_color=[
            "#f7931a", "#627eea", "#26a17b", "#2775ca", "#e6007a",
            "#23292f", "#e84142", "#3c3c3d", "#845ec2", "#345d9d",
        ][:len(latest)],
    ))
    mcap_fig.update_layout(
        title="Capitalisation de marche (USD)",
        yaxis_title="Market Cap (USD)",
        template="plotly_dark",
    )

    # --- Multi-timeframe change chart ---
    names = [c["name"] for c in latest]
    change_fig = go.Figure()
    for label, key, color in [
        ("1h", "change_1h", "#42a5f5"),
        ("24h", "change_24h", "#ffa726"),
        ("7j", "change_7d", "#ab47bc"),
    ]:
        change_fig.add_trace(go.Bar(
            x=names,
            y=[c.get(key) or 0 for c in latest],
            name=label,
            marker_color=color,
        ))
    change_fig.update_layout(
        title="Variations 1h / 24h / 7j (%)",
        yaxis_title="Changement (%)",
        barmode="group",
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )

    # --- Volume 24h bar chart ---
    volume_fig = go.Figure(go.Bar(
        x=[c["name"] for c in latest],
        y=[c["volume_24h"] or 0 for c in latest],
        marker_color="#26c6da",
    ))
    volume_fig.update_layout(
        title="Volume 24h (USD)",
        yaxis_title="Volume (USD)",
        template="plotly_dark",
    )

    # --- Fear & Greed history ---
    fg_history = get_fear_greed_history(50)
    if fg_history:
        fg_fig = go.Figure()
        fg_fig.add_trace(go.Scatter(
            x=[r["fetched_at"] for r in fg_history],
            y=[r["value"] for r in fg_history],
            mode="lines+markers",
            fill="tozeroy",
            line=dict(color="#ffa726", width=2),
            marker=dict(
                color=[_fg_color(r["value"]) for r in fg_history],
                size=8,
            ),
        ))
        fg_fig.add_hline(y=50, line_dash="dash", line_color="#555", annotation_text="Neutre")
        fg_fig.add_hline(y=25, line_dash="dot", line_color="#ff1744", annotation_text="Peur extreme")
        fg_fig.add_hline(y=75, line_dash="dot", line_color="#00c853", annotation_text="Avidite extreme")
        fg_fig.update_layout(
            title="Fear & Greed Index (historique)",
            yaxis=dict(title="Indice", range=[0, 100]),
            xaxis_title="Date",
            template="plotly_dark",
        )
    else:
        fg_fig = go.Figure()

    # --- Volume z-score chart ---
    zscore_fig, _ = _build_volume_zscore_chart(latest, history_30d)

    # --- Volume history with anomalies ---
    vol_hist_fig = _build_volume_history_chart(history_30d)

    # --- Correlation heatmaps (price + volume) ---
    corr_fig = _build_correlation_heatmap(history_30d)

    # --- 30-day individual history ---
    hist_fig = _build_history_30d_chart(history_30d)

    # --- Sentiment chart ---
    sent_fig = _build_sentiment_chart(sentiment_data, latest)

    def to_json(fig):
        if fig is None:
            return "{}"
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    return {
        "price_chart": to_json(price_fig),
        "market_cap_chart": to_json(mcap_fig),
        "change_chart": to_json(change_fig),
        "volume_chart": to_json(volume_fig),
        "fg_chart": to_json(fg_fig),
        "correlation_chart": to_json(corr_fig),
        "history_30d_chart": to_json(hist_fig),
        "zscore_chart": to_json(zscore_fig),
        "vol_history_chart": to_json(vol_hist_fig),
        "sentiment_chart": to_json(sent_fig),
    }


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    latest = get_latest_prices()
    history = get_all_history()
    history_30d = get_history_30d_all()
    sentiment = _cached_sentiment
    charts = build_charts(history, latest, history_30d, sentiment)
    fg = get_latest_fear_greed()
    anomalies = detect_volume_anomalies(latest, history_30d)

    # Enrich coins with sentiment for card display
    by_coin = sentiment.get("by_coin", {})
    coin_sentiments = {}
    for coin in latest:
        cid = coin["coin_id"]
        if cid in by_coin:
            s = by_coin[cid]
            coin_sentiments[cid] = {
                "score": s["score"],
                "label": s["label"],
                "count": s["count"],
                "color": sentiment_color(s["score"]),
            }

    # Top headlines (most impactful)
    top_headlines = sentiment.get("articles", [])[:12]

    return templates.TemplateResponse("dashboard.html", {
        "request": request,
        "coins": latest,
        "fear_greed": fg,
        "fg_color": _fg_color(fg["value"]) if fg else "#888",
        "anomalies": anomalies,
        "coin_sentiments": coin_sentiments,
        "overall_sentiment": sentiment.get("overall", {}),
        "top_headlines": top_headlines,
        "sentiment_color_fn": sentiment_color,
        **charts,
    })


@app.get("/api/prices")
async def api_prices():
    return get_latest_prices()


@app.get("/api/fear-greed")
async def api_fear_greed():
    return get_latest_fear_greed()


@app.get("/api/anomalies")
async def api_anomalies():
    latest = get_latest_prices()
    history_30d = get_history_30d_all()
    return detect_volume_anomalies(latest, history_30d)


@app.get("/api/sentiment")
async def api_sentiment():
    return _cached_sentiment


@app.post("/api/refresh")
async def api_refresh():
    coins = await fetch_and_store()
    await fetch_fear_greed()
    await _fetch_sentiment()
    return {"status": "ok", "count": len(coins)}
