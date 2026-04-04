import asyncio
import httpx
from app.database import insert_prices, insert_fear_greed, replace_history_30d, get_latest_prices

COINGECKO_URL = "https://api.coingecko.com/api/v3/coins/markets"
COINGECKO_CHART_URL = "https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
FEAR_GREED_URL = "https://api.alternative.me/fng/"

PARAMS = {
    "vs_currency": "usd",
    "order": "market_cap_desc",
    "per_page": 10,
    "page": 1,
    "sparkline": "false",
    "price_change_percentage": "1h,24h,7d",
}

# Rate limiting: minimum delay between CoinGecko calls
API_DELAY = 2.0
# Retry config
MAX_RETRIES = 3
INITIAL_BACKOFF = 3.0  # seconds

# Shared timestamp of last CoinGecko call to enforce global rate limit
_last_cg_call: float = 0.0


async def _rate_limit():
    """Wait if needed to respect the minimum delay between CoinGecko calls."""
    global _last_cg_call
    now = asyncio.get_event_loop().time()
    elapsed = now - _last_cg_call
    if elapsed < API_DELAY:
        await asyncio.sleep(API_DELAY - elapsed)
    _last_cg_call = asyncio.get_event_loop().time()


async def _get_with_retry(client: httpx.AsyncClient, url: str, params: dict) -> httpx.Response:
    """
    GET request with rate limiting + exponential backoff on 429/5xx errors.
    Retries up to MAX_RETRIES times with doubling wait: 4s, 8s, 16s, 32s.
    """
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        await _rate_limit()
        try:
            resp = await client.get(url, params=params)
            if resp.status_code == 429:
                retry_after = _parse_retry_after(resp)
                wait = max(retry_after, INITIAL_BACKOFF * (2 ** attempt))
                print(f"[429] Rate limited on {url} — retry {attempt + 1}/{MAX_RETRIES} in {wait:.0f}s")
                await asyncio.sleep(wait)
                continue
            if resp.status_code >= 500:
                wait = INITIAL_BACKOFF * (2 ** attempt)
                print(f"[{resp.status_code}] Server error on {url} — retry {attempt + 1}/{MAX_RETRIES} in {wait:.0f}s")
                await asyncio.sleep(wait)
                continue
            resp.raise_for_status()
            return resp
        except httpx.TimeoutException as e:
            last_exc = e
            wait = INITIAL_BACKOFF * (2 ** attempt)
            print(f"[Timeout] {url} — retry {attempt + 1}/{MAX_RETRIES} in {wait:.0f}s")
            await asyncio.sleep(wait)
        except httpx.HTTPStatusError:
            raise
        except httpx.HTTPError as e:
            last_exc = e
            wait = INITIAL_BACKOFF * (2 ** attempt)
            print(f"[Error] {e} on {url} — retry {attempt + 1}/{MAX_RETRIES} in {wait:.0f}s")
            await asyncio.sleep(wait)

    raise last_exc or Exception(f"Failed after {MAX_RETRIES} retries: {url}")


def _parse_retry_after(resp: httpx.Response) -> float:
    """Extract Retry-After header value in seconds, default 0."""
    val = resp.headers.get("Retry-After", "0")
    try:
        return float(val)
    except ValueError:
        return 0.0


async def fetch_and_store():
    """Fetch top 10 crypto prices from CoinGecko and store in SQLite."""
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await _get_with_retry(client, COINGECKO_URL, PARAMS)
        data = resp.json()

    coins = [
        {
            "coin_id": c["id"],
            "symbol": c["symbol"].upper(),
            "name": c["name"],
            "price_usd": c["current_price"],
            "market_cap": c["market_cap"],
            "volume_24h": c["total_volume"],
            "change_1h": c.get("price_change_percentage_1h_in_currency"),
            "change_24h": c.get("price_change_percentage_24h_in_currency") or c.get("price_change_percentage_24h"),
            "change_7d": c.get("price_change_percentage_7d_in_currency"),
        }
        for c in data
    ]
    insert_prices(coins)
    return coins


async def fetch_fear_greed() -> dict | None:
    """Fetch Fear & Greed Index from alternative.me (not CoinGecko, no rate limit needed)."""
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(FEAR_GREED_URL, params={"limit": 1})
        resp.raise_for_status()
        result = resp.json()

    if result.get("data"):
        entry = result["data"][0]
        value = int(entry["value"])
        label = entry["value_classification"]
        timestamp = entry["timestamp"]
        insert_fear_greed(value, label, timestamp)
        return {"value": value, "label": label}
    return None


async def fetch_history_30d():
    """Fetch 30-day price + volume history for each top 10 coin from CoinGecko."""
    latest = get_latest_prices()
    if not latest:
        return

    async with httpx.AsyncClient(timeout=30) as client:
        for coin in latest:
            coin_id = coin["coin_id"]
            try:
                resp = await _get_with_retry(
                    client,
                    COINGECKO_CHART_URL.format(coin_id=coin_id),
                    {"vs_currency": "usd", "days": 30},
                )
                data = resp.json()
                prices = data.get("prices", [])
                volumes = data.get("total_volumes", [])
                if prices:
                    replace_history_30d(coin_id, coin["name"], coin["symbol"], prices, volumes)
            except Exception as e:
                print(f"Failed to fetch 30d history for {coin_id}: {e}")
