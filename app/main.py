import asyncio
import json
import math
import random
from contextlib import asynccontextmanager
from datetime import datetime

import plotly
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.responses import StreamingResponse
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


ZSCORE_THRESHOLD = 2.0


# ---------------------------------------------------------------------------
# Technical Analysis helpers
# ---------------------------------------------------------------------------

def _sma(data: list[float], period: int) -> list[float | None]:
    result = [None] * len(data)
    for i in range(period - 1, len(data)):
        result[i] = sum(data[i - period + 1:i + 1]) / period
    return result


def _bollinger_bands(data: list[float], period: int = 20, num_std: float = 2.0):
    sma = _sma(data, period)
    upper = [None] * len(data)
    lower = [None] * len(data)
    for i in range(period - 1, len(data)):
        window = data[i - period + 1:i + 1]
        m = sma[i]
        std = math.sqrt(sum((x - m) ** 2 for x in window) / period)
        upper[i] = m + num_std * std
        lower[i] = m - num_std * std
    return sma, upper, lower


def _rsi(data: list[float], period: int = 14) -> list[float | None]:
    result = [None] * len(data)
    if len(data) < period + 1:
        return result
    gains = []
    losses = []
    for i in range(1, len(data)):
        diff = data[i] - data[i - 1]
        gains.append(max(diff, 0))
        losses.append(max(-diff, 0))
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    if avg_loss == 0:
        result[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        result[period] = 100 - 100 / (1 + rs)
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            result[i + 1] = 100.0
        else:
            rs = avg_gain / avg_loss
            result[i + 1] = 100 - 100 / (1 + rs)
    return result


def _annualized_volatility(daily_returns: list[float]) -> float:
    if len(daily_returns) < 2:
        return 0.0
    mean = sum(daily_returns) / len(daily_returns)
    var = sum((r - mean) ** 2 for r in daily_returns) / len(daily_returns)
    return math.sqrt(var) * math.sqrt(365) * 100


def _sharpe_ratio(daily_returns: list[float], risk_free_daily: float = 0.0) -> float:
    if len(daily_returns) < 2:
        return 0.0
    excess = [r - risk_free_daily for r in daily_returns]
    mean_excess = sum(excess) / len(excess)
    var = sum((r - mean_excess) ** 2 for r in excess) / len(excess)
    std = math.sqrt(var)
    if std == 0:
        return 0.0
    return (mean_excess / std) * math.sqrt(365)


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


# ---------------------------------------------------------------------------
# Volume anomaly detection
# ---------------------------------------------------------------------------

def detect_volume_anomalies(latest, history_30d):
    anomalies = []
    for coin in latest:
        cid = coin["coin_id"]
        current_vol = coin.get("volume_24h") or 0
        points = history_30d.get(cid, [])
        daily_vols = {}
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
                "coin_id": cid, "name": coin["name"], "symbol": coin["symbol"],
                "current_vol": current_vol, "mean_vol": mean_v, "std_vol": std_v,
                "zscore": round(zscore, 2),
                "direction": "high" if zscore > 0 else "low",
            })
    anomalies.sort(key=lambda a: abs(a["zscore"]), reverse=True)
    return anomalies


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def _build_dominance_chart(latest):
    if not latest:
        return None
    names = [c["name"] for c in latest]
    mcaps = [c["market_cap"] or 0 for c in latest]
    colors = [
        "#f7931a", "#627eea", "#26a17b", "#2775ca", "#e6007a",
        "#26c6da", "#e84142", "#ab47bc", "#845ec2", "#345d9d",
    ][:len(latest)]
    fig = go.Figure(go.Pie(
        labels=names, values=mcaps,
        hole=0.55,
        marker=dict(colors=colors, line=dict(color="#0f0f1a", width=2)),
        textinfo="label+percent",
        textfont=dict(size=11),
    ))
    fig.update_layout(
        title="Dominance — Parts de marche (Top 10)",
        template="plotly_dark",
        showlegend=False,
        annotations=[dict(text="Market<br>Share", x=0.5, y=0.5, font_size=14, showarrow=False, font_color="#888")],
    )
    return fig


def _build_risk_return_scatter(history_30d, latest):
    if len(history_30d) < 2:
        return None
    points = []
    for coin in latest:
        cid = coin["coin_id"]
        pts = history_30d.get(cid, [])
        daily = {}
        for p in pts:
            day = datetime.utcfromtimestamp(p["ts"] / 1000).strftime("%Y-%m-%d")
            daily[day] = p["price_usd"]
        if len(daily) < 5:
            continue
        prices = [daily[d] for d in sorted(daily.keys())]
        rets = _daily_returns(prices)
        vol = _annualized_volatility(rets)
        total_ret = (prices[-1] - prices[0]) / prices[0] * 100
        sharpe = _sharpe_ratio(rets)
        points.append({
            "name": coin["name"], "symbol": coin["symbol"],
            "volatility": round(vol, 1), "return_30d": round(total_ret, 2),
            "sharpe": round(sharpe, 2),
        })
    if not points:
        return None
    fig = go.Figure()
    colors_map = {"#00c853": [], "#ffd600": [], "#ff1744": []}
    for p in points:
        if p["sharpe"] >= 0.5:
            color = "#00c853"
        elif p["sharpe"] >= -0.5:
            color = "#ffd600"
        else:
            color = "#ff1744"
        fig.add_trace(go.Scatter(
            x=[p["volatility"]], y=[p["return_30d"]],
            mode="markers+text",
            marker=dict(size=18, color=color, line=dict(color="#fff", width=1)),
            text=[p["symbol"]],
            textposition="top center",
            textfont=dict(size=10, color="#ccc"),
            name=f"{p['name']} (Sharpe: {p['sharpe']})",
            hovertemplate=f"<b>{p['name']}</b><br>Volatilite: {p['volatility']}%<br>Rendement 30j: {p['return_30d']}%<br>Sharpe: {p['sharpe']}<extra></extra>",
        ))
    fig.add_hline(y=0, line_dash="dash", line_color="#444")
    fig.update_layout(
        title="Risque vs Rendement (30j) — Taille = Sharpe Ratio",
        xaxis_title="Volatilite annualisee (%)",
        yaxis_title="Rendement 30j (%)",
        template="plotly_dark",
        showlegend=False,
    )
    return fig, points


def _build_volatility_chart(history_30d, latest):
    if not history_30d:
        return None
    vols = []
    for coin in latest:
        cid = coin["coin_id"]
        pts = history_30d.get(cid, [])
        daily = {}
        for p in pts:
            day = datetime.utcfromtimestamp(p["ts"] / 1000).strftime("%Y-%m-%d")
            daily[day] = p["price_usd"]
        if len(daily) < 5:
            continue
        prices = [daily[d] for d in sorted(daily.keys())]
        rets = _daily_returns(prices)
        vol = _annualized_volatility(rets)
        vols.append({"name": coin["name"], "vol": round(vol, 1)})
    if not vols:
        return None
    vols.sort(key=lambda v: v["vol"], reverse=True)
    colors = ["#ff1744" if v["vol"] > 80 else "#ffa726" if v["vol"] > 50 else "#26c6da" for v in vols]
    fig = go.Figure(go.Bar(
        x=[v["name"] for v in vols],
        y=[v["vol"] for v in vols],
        marker_color=colors,
        text=[f"{v['vol']}%" for v in vols],
        textposition="outside",
    ))
    fig.update_layout(
        title="Volatilite annualisee (%) — Classement",
        yaxis_title="Volatilite (%)",
        template="plotly_dark",
    )
    return fig


def _build_ta_chart(history_30d):
    """Price + SMA7 + Bollinger Bands(20) + RSI subplots per coin."""
    if not history_30d:
        return None
    coin_ids = list(history_30d.keys())
    n = len(coin_ids)
    fig = make_subplots(
        rows=n, cols=1,
        subplot_titles=[history_30d[cid][0]["name"] for cid in coin_ids],
        vertical_spacing=0.03,
        row_heights=[1] * n,
    )
    for idx, cid in enumerate(coin_ids):
        points = history_30d[cid]
        daily_prices = {}
        for p in points:
            day = datetime.utcfromtimestamp(p["ts"] / 1000).strftime("%Y-%m-%d")
            daily_prices[day] = p["price_usd"]
        days = sorted(daily_prices.keys())
        prices = [daily_prices[d] for d in days]
        if len(prices) < 5:
            continue
        r = idx + 1
        sma7 = _sma(prices, 7)
        bb_mid, bb_up, bb_low = _bollinger_bands(prices, 20, 2.0)
        # Bollinger band fill
        valid_days_bb = [days[i] for i in range(len(days)) if bb_up[i] is not None]
        valid_up = [bb_up[i] for i in range(len(days)) if bb_up[i] is not None]
        valid_low = [bb_low[i] for i in range(len(days)) if bb_low[i] is not None]
        if valid_days_bb:
            fig.add_trace(go.Scatter(
                x=valid_days_bb, y=valid_up, mode="lines",
                line=dict(width=0), showlegend=False, hoverinfo="skip",
            ), row=r, col=1)
            fig.add_trace(go.Scatter(
                x=valid_days_bb, y=valid_low, mode="lines",
                line=dict(width=0), fill="tonexty",
                fillcolor="rgba(66,165,245,0.1)", showlegend=False, hoverinfo="skip",
            ), row=r, col=1)
        # Price line
        trend_up = prices[-1] >= prices[0]
        fig.add_trace(go.Scatter(
            x=days, y=prices, mode="lines",
            line=dict(color="#00c853" if trend_up else "#ff1744", width=2),
            name="Prix", showlegend=(idx == 0),
        ), row=r, col=1)
        # SMA 7
        valid_days_sma = [days[i] for i in range(len(days)) if sma7[i] is not None]
        valid_sma = [sma7[i] for i in range(len(days)) if sma7[i] is not None]
        fig.add_trace(go.Scatter(
            x=valid_days_sma, y=valid_sma, mode="lines",
            line=dict(color="#ffa726", width=1, dash="dot"),
            name="SMA 7", showlegend=(idx == 0),
        ), row=r, col=1)
        # BB mid
        valid_days_mid = [days[i] for i in range(len(days)) if bb_mid[i] is not None]
        valid_mid = [bb_mid[i] for i in range(len(days)) if bb_mid[i] is not None]
        fig.add_trace(go.Scatter(
            x=valid_days_mid, y=valid_mid, mode="lines",
            line=dict(color="#42a5f5", width=1, dash="dash"),
            name="BB Mid (SMA20)", showlegend=(idx == 0),
        ), row=r, col=1)

    fig.update_layout(
        title="Analyse Technique 30j — Prix + SMA(7) + Bollinger Bands(20, 2σ)",
        template="plotly_dark",
        height=220 * n,
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
    )
    return fig


def _build_volume_zscore_chart(latest, history_30d):
    all_zscores = []
    for coin in latest:
        cid = coin["coin_id"]
        current_vol = coin.get("volume_24h") or 0
        points = history_30d.get(cid, [])
        daily_vols = {}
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
        all_zscores.append({"name": coin["name"], "zscore": round(z, 2), "anomaly": abs(z) >= ZSCORE_THRESHOLD})
    if not all_zscores:
        return None
    colors = []
    for d in all_zscores:
        z = d["zscore"]
        colors.append("#ff1744" if z >= ZSCORE_THRESHOLD else "#ffa726" if z <= -ZSCORE_THRESHOLD else "#26c6da")
    fig = go.Figure(go.Bar(
        x=[d["name"] for d in all_zscores], y=[d["zscore"] for d in all_zscores],
        marker_color=colors,
        text=[f"{d['zscore']:+.2f}" for d in all_zscores], textposition="outside",
    ))
    fig.add_hline(y=ZSCORE_THRESHOLD, line_dash="dash", line_color="#ff1744", annotation_text=f"+{ZSCORE_THRESHOLD}")
    fig.add_hline(y=-ZSCORE_THRESHOLD, line_dash="dash", line_color="#ffa726", annotation_text=f"-{ZSCORE_THRESHOLD}")
    fig.add_hline(y=0, line_color="#444")
    fig.update_layout(title="Z-Score volume actuel vs moyenne 30j", yaxis_title="Z-Score", template="plotly_dark")
    return fig


def _align_daily_series(history_30d, field):
    coin_daily = {}
    coin_names = {}
    for cid, points in history_30d.items():
        daily = {}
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
    return sorted(all_dates), coin_daily, coin_names


def _compute_correlation_matrix(sorted_dates, coin_daily, coin_names):
    coin_ids = list(coin_daily.keys())
    returns = {}
    for cid in coin_ids:
        prices = [coin_daily[cid][d] for d in sorted_dates]
        returns[cid] = _daily_returns(prices)
    n = len(coin_ids)
    matrix = [[_pearson(returns[coin_ids[i]], returns[coin_ids[j]]) for j in range(n)] for i in range(n)]
    labels = [coin_names[cid] for cid in coin_ids]
    return matrix, labels, coin_ids


def _build_correlation_heatmap(history_30d):
    p_dates, p_daily, p_names = _align_daily_series(history_30d, "price_usd")
    v_dates, v_daily, v_names = _align_daily_series(history_30d, "volume")
    has_price = len(p_dates) >= 3 and len(p_daily) >= 2
    has_volume = len(v_dates) >= 3 and len(v_daily) >= 2
    if not has_price and not has_volume:
        return None
    if has_price and has_volume:
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Correlation Prix", "Correlation Volumes"], horizontal_spacing=0.12)
        p_matrix, p_labels, _ = _compute_correlation_matrix(p_dates, p_daily, p_names)
        v_matrix, v_labels, _ = _compute_correlation_matrix(v_dates, v_daily, v_names)
        n_p = len(p_labels)
        n_v = len(v_labels)
        fig.add_trace(go.Heatmap(
            z=p_matrix, x=p_labels, y=p_labels,
            text=[[f"{p_matrix[i][j]:.2f}" for j in range(n_p)] for i in range(n_p)], texttemplate="%{text}",
            colorscale=[[0, "#ff1744"], [0.5, "#1a1a2e"], [1, "#00c853"]], zmin=-1, zmax=1,
            colorbar=dict(title="r", x=0.44, len=0.9),
        ), row=1, col=1)
        fig.add_trace(go.Heatmap(
            z=v_matrix, x=v_labels, y=v_labels,
            text=[[f"{v_matrix[i][j]:.2f}" for j in range(n_v)] for i in range(n_v)], texttemplate="%{text}",
            colorscale=[[0, "#e6007a"], [0.5, "#1a1a2e"], [1, "#42a5f5"]], zmin=-1, zmax=1,
            colorbar=dict(title="r", x=1.0, len=0.9),
        ), row=1, col=2)
        fig.update_yaxes(autorange="reversed", row=1, col=1)
        fig.update_yaxes(autorange="reversed", row=1, col=2)
        fig.update_layout(template="plotly_dark", height=550)
        return fig
    if has_price:
        p_matrix, p_labels, _ = _compute_correlation_matrix(p_dates, p_daily, p_names)
        n_p = len(p_labels)
        fig = go.Figure(go.Heatmap(
            z=p_matrix, x=p_labels, y=p_labels,
            text=[[f"{p_matrix[i][j]:.2f}" for j in range(n_p)] for i in range(n_p)], texttemplate="%{text}",
            colorscale=[[0, "#ff1744"], [0.5, "#1a1a2e"], [1, "#00c853"]], zmin=-1, zmax=1,
        ))
        fig.update_layout(title="Correlation des prix (rendements 30j)", template="plotly_dark", yaxis=dict(autorange="reversed"))
        return fig
    return None


def _build_sentiment_chart(sentiment_data, latest):
    by_coin = sentiment_data.get("by_coin", {})
    if not by_coin:
        return None
    entries = [{"name": c["name"], **by_coin[c["coin_id"]]} for c in latest if c["coin_id"] in by_coin]
    if not entries:
        return None
    fig = go.Figure(go.Bar(
        x=[e["name"] for e in entries], y=[e["score"] for e in entries],
        marker_color=[sentiment_color(e["score"]) for e in entries],
        text=[f"{e['score']:+.2f} ({e['count']})" for e in entries], textposition="outside",
    ))
    fig.add_hline(y=0, line_color="#444")
    fig.add_hline(y=0.15, line_dash="dot", line_color="rgba(174,234,0,0.4)")
    fig.add_hline(y=-0.15, line_dash="dot", line_color="rgba(255,109,0,0.4)")
    fig.update_layout(title="Sentiment par crypto", yaxis=dict(title="Score", range=[-1.1, 1.1]), template="plotly_dark")
    return fig


# ---------------------------------------------------------------------------
# Build all charts
# ---------------------------------------------------------------------------

def build_charts(history, latest, history_30d, sentiment_data):
    empty_keys = [
        "price_chart", "market_cap_chart", "change_chart", "volume_chart",
        "fg_chart", "correlation_chart", "ta_chart", "zscore_chart",
        "sentiment_chart", "dominance_chart", "risk_return_chart", "volatility_chart",
    ]
    empty = {k: "{}" for k in empty_keys}
    if not history:
        return empty

    coins = {}
    for row in history:
        cid = row["coin_id"]
        if cid not in coins:
            coins[cid] = {"name": row["name"], "times": [], "prices": [], "mcaps": [], "volumes": []}
        coins[cid]["times"].append(row["fetched_at"])
        coins[cid]["prices"].append(row["price_usd"])
        coins[cid]["mcaps"].append(row["market_cap"])
        coins[cid]["volumes"].append(row["volume_24h"])

    # Price evolution
    price_fig = go.Figure()
    for cid, d in coins.items():
        price_fig.add_trace(go.Scatter(x=d["times"], y=d["prices"], mode="lines+markers", name=d["name"]))
    price_fig.update_layout(title="Prix (USD)", xaxis_title="Date", yaxis_title="USD", template="plotly_dark",
                            hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02))

    # Market cap
    mcap_colors = ["#f7931a", "#627eea", "#26a17b", "#2775ca", "#e6007a", "#26c6da", "#e84142", "#ab47bc", "#845ec2", "#345d9d"]
    mcap_fig = go.Figure(go.Bar(
        x=[c["name"] for c in latest], y=[c["market_cap"] for c in latest],
        marker_color=mcap_colors[:len(latest)],
    ))
    mcap_fig.update_layout(title="Capitalisation (USD)", yaxis_title="Market Cap", template="plotly_dark")

    # Changes
    names = [c["name"] for c in latest]
    change_fig = go.Figure()
    for label, key, color in [("1h", "change_1h", "#42a5f5"), ("24h", "change_24h", "#ffa726"), ("7j", "change_7d", "#ab47bc")]:
        change_fig.add_trace(go.Bar(x=names, y=[c.get(key) or 0 for c in latest], name=label, marker_color=color))
    change_fig.update_layout(title="Variations 1h / 24h / 7j (%)", yaxis_title="%", barmode="group", template="plotly_dark",
                             legend=dict(orientation="h", yanchor="bottom", y=1.02))

    # Volume
    volume_fig = go.Figure(go.Bar(x=[c["name"] for c in latest], y=[c["volume_24h"] or 0 for c in latest], marker_color="#26c6da"))
    volume_fig.update_layout(title="Volume 24h (USD)", yaxis_title="Volume", template="plotly_dark")

    # Fear & Greed
    fg_history = get_fear_greed_history(50)
    fg_fig = go.Figure()
    if fg_history:
        fg_fig.add_trace(go.Scatter(
            x=[r["fetched_at"] for r in fg_history], y=[r["value"] for r in fg_history],
            mode="lines+markers", fill="tozeroy", line=dict(color="#ffa726", width=2),
            marker=dict(color=[_fg_color(r["value"]) for r in fg_history], size=8),
        ))
        fg_fig.add_hline(y=50, line_dash="dash", line_color="#555", annotation_text="Neutre")
        fg_fig.add_hline(y=25, line_dash="dot", line_color="#ff1744", annotation_text="Peur extreme")
        fg_fig.add_hline(y=75, line_dash="dot", line_color="#00c853", annotation_text="Avidite extreme")
        fg_fig.update_layout(title="Fear & Greed (historique)", yaxis=dict(title="Indice", range=[0, 100]), template="plotly_dark")

    # New charts
    dominance_fig = _build_dominance_chart(latest)
    rr_result = _build_risk_return_scatter(history_30d, latest)
    rr_fig = rr_result[0] if rr_result else None
    volatility_fig = _build_volatility_chart(history_30d, latest)
    ta_fig = _build_ta_chart(history_30d)
    zscore_fig = _build_volume_zscore_chart(latest, history_30d)
    corr_fig = _build_correlation_heatmap(history_30d)
    sent_fig = _build_sentiment_chart(sentiment_data, latest)

    def to_json(fig):
        return "{}" if fig is None else json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    # Risk metrics for template
    risk_data = rr_result[1] if rr_result else []

    return {
        "price_chart": to_json(price_fig),
        "market_cap_chart": to_json(mcap_fig),
        "change_chart": to_json(change_fig),
        "volume_chart": to_json(volume_fig),
        "fg_chart": to_json(fg_fig),
        "correlation_chart": to_json(corr_fig),
        "ta_chart": to_json(ta_fig),
        "zscore_chart": to_json(zscore_fig),
        "sentiment_chart": to_json(sent_fig),
        "dominance_chart": to_json(dominance_fig),
        "risk_return_chart": to_json(rr_fig),
        "volatility_chart": to_json(volatility_fig),
        "_risk_data": risk_data,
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

    by_coin = sentiment.get("by_coin", {})
    coin_sentiments = {}
    for coin in latest:
        cid = coin["coin_id"]
        if cid in by_coin:
            s = by_coin[cid]
            coin_sentiments[cid] = {"score": s["score"], "label": s["label"], "count": s["count"], "color": sentiment_color(s["score"])}

    top_headlines = sentiment.get("articles", [])[:10]
    risk_data = charts.pop("_risk_data", [])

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
        "risk_data": risk_data,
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


# ---------------------------------------------------------------------------
# Server-Sent Events — real-time price stream
# ---------------------------------------------------------------------------

async def _sse_generator():
    """Push latest prices as SSE events every 30 seconds."""
    while True:
        try:
            latest = get_latest_prices()
            if latest:
                payload = json.dumps([
                    {
                        "coin_id": c["coin_id"],
                        "symbol": c["symbol"],
                        "name": c["name"],
                        "price_usd": c["price_usd"],
                        "change_24h": c.get("change_24h") or 0,
                        "volume_24h": c.get("volume_24h") or 0,
                        "market_cap": c.get("market_cap") or 0,
                    }
                    for c in latest
                ])
                yield f"data: {payload}\n\n"
        except Exception:
            pass
        await asyncio.sleep(30)


@app.get("/api/stream")
async def sse_stream():
    """SSE endpoint for real-time price updates."""
    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Monte Carlo Simulation — Value at Risk (VaR)
# ---------------------------------------------------------------------------

def _monte_carlo_simulation(
    daily_returns: list[float],
    current_price: float,
    days: int = 30,
    simulations: int = 1000,
) -> dict:
    """
    Geometric Brownian Motion Monte Carlo simulation.
    Returns simulated paths and VaR metrics.
    """
    if len(daily_returns) < 5:
        return {}

    mu = sum(daily_returns) / len(daily_returns)
    var = sum((r - mu) ** 2 for r in daily_returns) / len(daily_returns)
    sigma = math.sqrt(var)

    rng = random.Random(42)  # reproducible seed
    all_paths = []
    final_prices = []

    for _ in range(simulations):
        path = [current_price]
        price = current_price
        for _ in range(days):
            z = rng.gauss(0, 1)
            daily_ret = (mu - 0.5 * sigma**2) + sigma * z
            price *= math.exp(daily_ret)
            path.append(round(price, 2))
        all_paths.append(path)
        final_prices.append(price)

    final_prices.sort()
    n = len(final_prices)

    # VaR at different confidence levels
    var_95 = current_price - final_prices[int(n * 0.05)]
    var_99 = current_price - final_prices[int(n * 0.01)]

    # CVaR (Expected Shortfall)
    tail_5 = final_prices[: int(n * 0.05)]
    cvar_95 = current_price - (sum(tail_5) / len(tail_5)) if tail_5 else 0

    # Percentiles for fan chart
    percentiles = {}
    for pct in [5, 25, 50, 75, 95]:
        idx_row = int(n * pct / 100)
        path = all_paths[idx_row]
        percentiles[f"p{pct}"] = path

    return {
        "current_price": current_price,
        "days": days,
        "simulations": simulations,
        "mu": round(mu * 100, 4),
        "sigma": round(sigma * 100, 4),
        "var_95": round(var_95, 2),
        "var_99": round(var_99, 2),
        "cvar_95": round(cvar_95, 2),
        "median_final": round(final_prices[n // 2], 2),
        "best_case": round(final_prices[-1], 2),
        "worst_case": round(final_prices[0], 2),
        "percentiles": percentiles,
        "final_prices": final_prices,
    }


def _build_monte_carlo_chart(mc_data: dict, coin_name: str) -> str:
    """Build a Plotly fan chart from Monte Carlo percentiles."""
    if not mc_data or "percentiles" not in mc_data:
        return "{}"

    days_range = list(range(mc_data["days"] + 1))
    p = mc_data["percentiles"]

    fig = go.Figure()

    # 5-95% confidence band
    fig.add_trace(go.Scatter(
        x=days_range, y=p["p95"], mode="lines",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=days_range, y=p["p5"], mode="lines",
        line=dict(width=0), fill="tonexty",
        fillcolor="rgba(38,198,218,0.08)",
        name="90% Confidence",
    ))

    # 25-75% confidence band
    fig.add_trace(go.Scatter(
        x=days_range, y=p["p75"], mode="lines",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=days_range, y=p["p25"], mode="lines",
        line=dict(width=0), fill="tonexty",
        fillcolor="rgba(38,198,218,0.18)",
        name="50% Confidence",
    ))

    # Median path
    fig.add_trace(go.Scatter(
        x=days_range, y=p["p50"], mode="lines",
        line=dict(color="#26c6da", width=2),
        name="Median Path",
    ))

    # Current price line
    fig.add_hline(
        y=mc_data["current_price"],
        line_dash="dash", line_color="#ffa726",
        annotation_text=f"Current: ${mc_data['current_price']:,.2f}",
    )

    fig.update_layout(
        title=f"Monte Carlo Simulation — {coin_name} ({mc_data['simulations']} paths, {mc_data['days']}d)",
        xaxis_title="Days",
        yaxis_title="Price (USD)",
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )

    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


def _build_var_histogram(mc_data: dict, coin_name: str) -> str:
    """Build a histogram of final simulated prices with VaR markers."""
    if not mc_data or "final_prices" not in mc_data:
        return "{}"

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=mc_data["final_prices"],
        nbinsx=60,
        marker_color="rgba(38,198,218,0.6)",
        name="Distribution",
    ))

    # VaR lines
    var_95_price = mc_data["current_price"] - mc_data["var_95"]
    var_99_price = mc_data["current_price"] - mc_data["var_99"]

    fig.add_vline(x=mc_data["current_price"], line_dash="solid", line_color="#ffa726",
                  annotation_text="Current Price")
    fig.add_vline(x=var_95_price, line_dash="dash", line_color="#ff1744",
                  annotation_text=f"VaR 95% (${mc_data['var_95']:,.0f})")
    fig.add_vline(x=var_99_price, line_dash="dash", line_color="#e6007a",
                  annotation_text=f"VaR 99% (${mc_data['var_99']:,.0f})")

    fig.update_layout(
        title=f"Price Distribution at Day {mc_data['days']} — {coin_name}",
        xaxis_title="Simulated Price (USD)",
        yaxis_title="Frequency",
        template="plotly_dark",
        showlegend=False,
    )

    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


@app.get("/api/monte-carlo/{coin_id}")
async def api_monte_carlo(coin_id: str, days: int = 30, simulations: int = 1000):
    """Run Monte Carlo simulation for a specific coin."""
    history_30d = get_history_30d_all()
    pts = history_30d.get(coin_id, [])
    latest = get_latest_prices()

    coin_info = next((c for c in latest if c["coin_id"] == coin_id), None)
    if not coin_info or len(pts) < 10:
        return {"error": "Not enough data"}

    daily = {}
    for p in pts:
        day = datetime.utcfromtimestamp(p["ts"] / 1000).strftime("%Y-%m-%d")
        daily[day] = p["price_usd"]

    prices = [daily[d] for d in sorted(daily.keys())]
    rets = _daily_returns(prices)

    mc = _monte_carlo_simulation(rets, coin_info["price_usd"], days, min(simulations, 5000))
    mc_chart = _build_monte_carlo_chart(mc, coin_info["name"])
    var_chart = _build_var_histogram(mc, coin_info["name"])

    return {
        "coin_id": coin_id,
        "name": coin_info["name"],
        "symbol": coin_info["symbol"],
        "mc_chart": json.loads(mc_chart) if mc_chart != "{}" else None,
        "var_chart": json.loads(var_chart) if var_chart != "{}" else None,
        "metrics": {
            "current_price": mc.get("current_price"),
            "var_95": mc.get("var_95"),
            "var_99": mc.get("var_99"),
            "cvar_95": mc.get("cvar_95"),
            "median_final": mc.get("median_final"),
            "best_case": mc.get("best_case"),
            "worst_case": mc.get("worst_case"),
            "daily_mu": mc.get("mu"),
            "daily_sigma": mc.get("sigma"),
        },
    }
