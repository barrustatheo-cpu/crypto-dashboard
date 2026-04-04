"""
Basic keyword-based sentiment analysis on crypto news RSS feeds.

Scores each headline from -1 (very negative) to +1 (very positive)
then aggregates per crypto by matching coin names/symbols in titles.
"""

import re
import xml.etree.ElementTree as ET
from datetime import datetime

import httpx

# ---------------------------------------------------------------------------
# RSS feeds (public, no auth)
# ---------------------------------------------------------------------------

RSS_FEEDS = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("CoinTelegraph", "https://cointelegraph.com/rss"),
]

# ---------------------------------------------------------------------------
# Sentiment keyword dictionaries (finance / crypto oriented)
# ---------------------------------------------------------------------------

POSITIVE_WORDS = {
    # strong positive
    "surge": 1.5, "soar": 1.5, "skyrocket": 1.5, "breakout": 1.5, "moon": 1.5,
    "all-time high": 2.0, "ath": 1.5, "record high": 2.0,
    # moderate positive
    "rally": 1.0, "bullish": 1.2, "gain": 0.8, "gains": 0.8, "rise": 0.7,
    "rises": 0.7, "rising": 0.7, "jump": 1.0, "jumps": 1.0, "pump": 1.0,
    "boom": 1.2, "recover": 0.8, "recovery": 0.8, "rebound": 0.9,
    "upgrade": 0.7, "adoption": 0.8, "partnership": 0.7, "launch": 0.6,
    "milestone": 0.8, "breakthrough": 0.9, "growth": 0.7, "profit": 0.7,
    "optimism": 0.8, "optimistic": 0.8, "confidence": 0.7, "support": 0.5,
    "approval": 0.9, "approved": 0.9, "etf": 0.6, "inflow": 0.7, "inflows": 0.7,
    "accumulate": 0.6, "accumulation": 0.6, "buy": 0.5, "buying": 0.5,
    "outperform": 0.8, "highs": 0.7, "positive": 0.6, "win": 0.7, "wins": 0.7,
}

NEGATIVE_WORDS = {
    # strong negative
    "crash": -1.5, "plunge": -1.5, "plunges": -1.5, "collapse": -1.5,
    "hack": -1.5, "hacked": -1.5, "exploit": -1.3, "scam": -1.5,
    "fraud": -1.5, "rug pull": -2.0, "rugpull": -2.0, "ponzi": -1.5,
    # moderate negative
    "bearish": -1.2, "drop": -0.8, "drops": -0.8, "fall": -0.7,
    "falls": -0.7, "falling": -0.7, "decline": -0.8, "declining": -0.8,
    "dump": -1.0, "sell-off": -1.0, "selloff": -1.0, "selling": -0.6,
    "fear": -0.8, "panic": -1.0, "risk": -0.5, "risky": -0.6,
    "warning": -0.7, "warn": -0.7, "warns": -0.7, "ban": -1.0, "banned": -1.0,
    "regulation": -0.5, "crackdown": -1.0, "lawsuit": -1.0, "sue": -0.9,
    "sued": -0.9, "investigation": -0.8, "penalty": -0.9, "fine": -0.7,
    "loss": -0.8, "losses": -0.8, "low": -0.5, "lows": -0.6,
    "outflow": -0.7, "outflows": -0.7, "liquidation": -1.0, "liquidated": -1.0,
    "vulnerability": -0.8, "bug": -0.6, "delay": -0.5, "delayed": -0.5,
    "negative": -0.6, "concern": -0.5, "concerns": -0.5, "trouble": -0.7,
    "uncertain": -0.5, "uncertainty": -0.5, "volatile": -0.4, "volatility": -0.4,
}

# Top crypto aliases: coin_id -> set of keywords to match in headlines
CRYPTO_ALIASES = {
    "bitcoin": {"bitcoin", "btc"},
    "ethereum": {"ethereum", "eth", "ether"},
    "tether": {"tether", "usdt"},
    "binancecoin": {"bnb", "binance coin", "binance"},
    "ripple": {"xrp", "ripple"},
    "solana": {"solana", "sol"},
    "cardano": {"cardano", "ada"},
    "dogecoin": {"dogecoin", "doge"},
    "tron": {"tron", "trx"},
    "avalanche-2": {"avalanche", "avax"},
    "polkadot": {"polkadot", "dot"},
    "chainlink": {"chainlink", "link"},
    "polygon": {"polygon", "matic"},
    "litecoin": {"litecoin", "ltc"},
    "usd-coin": {"usdc", "usd coin"},
    "staked-ether": {"steth", "staked ether", "lido"},
}


def score_headline(title: str) -> float:
    """Return a sentiment score for a single headline (-1.0 to +1.0)."""
    lower = title.lower()
    total = 0.0
    hits = 0

    for phrase, weight in POSITIVE_WORDS.items():
        if phrase in lower:
            total += weight
            hits += 1

    for phrase, weight in NEGATIVE_WORDS.items():
        if phrase in lower:
            total += weight  # weight is already negative
            hits += 1

    if hits == 0:
        return 0.0

    # Average and clamp to [-1, 1]
    raw = total / hits
    return max(-1.0, min(1.0, raw))


def match_coins(title: str) -> list[str]:
    """Return list of coin_ids mentioned in a headline."""
    lower = title.lower()
    matched = []
    for coin_id, aliases in CRYPTO_ALIASES.items():
        for alias in aliases:
            # Word-boundary check to avoid partial matches
            if re.search(r'\b' + re.escape(alias) + r'\b', lower):
                matched.append(coin_id)
                break
    return matched


def _parse_rss_xml(xml_text: str) -> list[dict]:
    """Parse RSS XML and extract title + pubDate from each item."""
    items = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return items

    # Standard RSS 2.0: channel > item
    for item in root.iter("item"):
        title_el = item.find("title")
        pub_el = item.find("pubDate")
        if title_el is not None and title_el.text:
            items.append({
                "title": title_el.text.strip(),
                "pub_date": pub_el.text.strip() if pub_el is not None and pub_el.text else "",
            })
    return items


async def fetch_news_sentiment() -> dict:
    """
    Fetch RSS feeds, score headlines, and return:
    {
        "articles": [{title, source, score, coins, pub_date}, ...],
        "by_coin": {coin_id: {score, count, label}, ...},
        "overall": {score, label, count},
    }
    """
    all_articles = []

    async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
        for source_name, url in RSS_FEEDS:
            try:
                resp = await client.get(url)
                resp.raise_for_status()
                items = _parse_rss_xml(resp.text)
                for item in items:
                    score = score_headline(item["title"])
                    coins = match_coins(item["title"])
                    all_articles.append({
                        "title": item["title"],
                        "source": source_name,
                        "score": round(score, 3),
                        "coins": coins,
                        "pub_date": item["pub_date"],
                    })
            except Exception as e:
                print(f"[Sentiment] Failed to fetch {source_name}: {e}")

    # Aggregate per coin
    coin_scores: dict[str, list[float]] = {}
    for art in all_articles:
        for cid in art["coins"]:
            coin_scores.setdefault(cid, []).append(art["score"])

    by_coin = {}
    for cid, scores in coin_scores.items():
        avg = sum(scores) / len(scores) if scores else 0.0
        by_coin[cid] = {
            "score": round(avg, 3),
            "count": len(scores),
            "label": _sentiment_label(avg),
        }

    # Overall market sentiment from all scored articles
    all_scores = [a["score"] for a in all_articles if a["score"] != 0]
    overall_avg = sum(all_scores) / len(all_scores) if all_scores else 0.0

    return {
        "articles": sorted(all_articles, key=lambda a: abs(a["score"]), reverse=True),
        "by_coin": by_coin,
        "overall": {
            "score": round(overall_avg, 3),
            "label": _sentiment_label(overall_avg),
            "count": len(all_articles),
        },
    }


def _sentiment_label(score: float) -> str:
    if score >= 0.4:
        return "Tres positif"
    if score >= 0.15:
        return "Positif"
    if score > -0.15:
        return "Neutre"
    if score > -0.4:
        return "Negatif"
    return "Tres negatif"


def sentiment_color(score: float) -> str:
    if score >= 0.4:
        return "#00c853"
    if score >= 0.15:
        return "#aeea00"
    if score > -0.15:
        return "#ffd600"
    if score > -0.4:
        return "#ff6d00"
    return "#ff1744"
