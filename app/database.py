import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).parent.parent / "crypto.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            coin_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            name TEXT NOT NULL,
            price_usd REAL NOT NULL,
            market_cap REAL,
            volume_24h REAL,
            change_1h REAL,
            change_24h REAL,
            change_7d REAL,
            fetched_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_prices_coin_time
        ON prices (coin_id, fetched_at)
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS fear_greed (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            value INTEGER NOT NULL,
            label TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            fetched_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history_30d (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            coin_id TEXT NOT NULL,
            name TEXT NOT NULL,
            symbol TEXT NOT NULL,
            ts INTEGER NOT NULL,
            price_usd REAL NOT NULL,
            volume REAL,
            fetched_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_history_30d_coin
        ON history_30d (coin_id, ts)
    """)
    conn.commit()
    conn.close()


def insert_prices(coins: list[dict]):
    conn = get_connection()
    now = datetime.utcnow().isoformat()
    conn.executemany(
        """
        INSERT INTO prices (coin_id, symbol, name, price_usd, market_cap, volume_24h, change_1h, change_24h, change_7d, fetched_at)
        VALUES (:coin_id, :symbol, :name, :price_usd, :market_cap, :volume_24h, :change_1h, :change_24h, :change_7d, :fetched_at)
        """,
        [{**c, "fetched_at": now} for c in coins],
    )
    conn.commit()
    conn.close()


def insert_fear_greed(value: int, label: str, timestamp: str):
    conn = get_connection()
    now = datetime.utcnow().isoformat()
    conn.execute(
        "INSERT INTO fear_greed (value, label, timestamp, fetched_at) VALUES (?, ?, ?, ?)",
        (value, label, timestamp, now),
    )
    conn.commit()
    conn.close()


def replace_history_30d(coin_id: str, name: str, symbol: str, prices: list[list], volumes: list[list]):
    """Replace all 30d history for a coin with fresh data from CoinGecko."""
    conn = get_connection()
    now = datetime.utcnow().isoformat()
    conn.execute("DELETE FROM history_30d WHERE coin_id = ?", (coin_id,))

    # Build a ts->volume lookup from the volumes list
    vol_map: dict[int, float] = {}
    for v in volumes:
        vol_map[int(v[0])] = v[1]

    rows = []
    for p in prices:
        ts = int(p[0])
        # Find closest volume timestamp (within 1h tolerance)
        vol = vol_map.get(ts)
        if vol is None:
            for vts, vval in vol_map.items():
                if abs(vts - ts) < 3_600_000:
                    vol = vval
                    break
        rows.append((coin_id, name, symbol, ts, p[1], vol, now))

    conn.executemany(
        "INSERT INTO history_30d (coin_id, name, symbol, ts, price_usd, volume, fetched_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()


def get_history_30d_all() -> dict[str, list[dict]]:
    """Return {coin_id: [{ts, price_usd, volume, name, symbol}, ...]} sorted by ts."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT coin_id, name, symbol, ts, price_usd, volume FROM history_30d ORDER BY ts ASC"
    ).fetchall()
    conn.close()
    result: dict[str, list[dict]] = {}
    for r in rows:
        d = dict(r)
        cid = d["coin_id"]
        if cid not in result:
            result[cid] = []
        result[cid].append(d)
    return result


def get_latest_fear_greed() -> dict | None:
    conn = get_connection()
    row = conn.execute(
        "SELECT value, label, timestamp FROM fear_greed ORDER BY fetched_at DESC LIMIT 1"
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_fear_greed_history(limit: int = 50) -> list[dict]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT value, label, fetched_at FROM fear_greed ORDER BY fetched_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in reversed(rows)]


def get_latest_prices() -> list[dict]:
    conn = get_connection()
    rows = conn.execute("""
        SELECT p.*
        FROM prices p
        INNER JOIN (
            SELECT coin_id, MAX(fetched_at) AS max_time
            FROM prices
            GROUP BY coin_id
        ) latest ON p.coin_id = latest.coin_id AND p.fetched_at = latest.max_time
        ORDER BY p.market_cap DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_price_history(coin_id: str, limit: int = 100) -> list[dict]:
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT price_usd, fetched_at
        FROM prices
        WHERE coin_id = ?
        ORDER BY fetched_at DESC
        LIMIT ?
        """,
        (coin_id, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in reversed(rows)]


def get_all_history() -> list[dict]:
    conn = get_connection()
    rows = conn.execute("""
        SELECT coin_id, name, symbol, price_usd, market_cap, volume_24h, change_24h, fetched_at
        FROM prices
        ORDER BY fetched_at ASC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]
