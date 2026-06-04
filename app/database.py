"""
Database layer — SQLite with WAL mode for concurrent reads.
Schema setup, connection management, and query helpers.
"""

import logging
import os
import sqlite3
from contextlib import contextmanager
from typing import Generator

logger = logging.getLogger(__name__)

DB_PATH = os.environ.get(
    "DB_PATH",
    "data/store_intelligence.db"
)


def get_db_path() -> str:
    return DB_PATH


def init_db(db_path: str = None) -> None:
    """Create all tables if they don't exist."""
    path = db_path or get_db_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                event_id     TEXT PRIMARY KEY,
                store_id     TEXT NOT NULL,
                camera_id    TEXT NOT NULL,
                visitor_id   TEXT NOT NULL,
                event_type   TEXT NOT NULL,
                timestamp    TEXT NOT NULL,
                zone_id      TEXT,
                dwell_ms     INTEGER DEFAULT 0,
                is_staff     INTEGER DEFAULT 0,
                confidence   REAL,
                queue_depth  INTEGER,
                sku_zone     TEXT,
                session_seq  INTEGER,
                ingested_at  TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_events_store_ts
                ON events(store_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_events_visitor
                ON events(visitor_id, store_id);
            CREATE INDEX IF NOT EXISTS idx_events_type
                ON events(event_type, store_id);
            CREATE INDEX IF NOT EXISTS idx_events_zone
                ON events(zone_id, store_id);

            CREATE TABLE IF NOT EXISTS pos_transactions (
                transaction_id   TEXT PRIMARY KEY,
                store_id         TEXT NOT NULL,
                timestamp        TEXT NOT NULL,
                basket_value_inr REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_pos_store_ts
                ON pos_transactions(store_id, timestamp);
        """)
        conn.commit()
    logger.info(f"Database initialized at {path}")


@contextmanager
def get_connection(db_path: str = None) -> Generator[sqlite3.Connection, None, None]:
    """Context manager for database connections with row_factory."""
    path = db_path or get_db_path()
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
    finally:
        conn.close()


def load_pos_transactions(csv_path: str, db_path: str = None) -> int:
    """Load POS transactions from CSV into the database."""
    import csv
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((
                row["transaction_id"],
                row["store_id"],
                row["timestamp"].replace("Z", ""),
                float(row["basket_value_inr"])
            ))

    path = db_path or get_db_path()
    with sqlite3.connect(path) as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO pos_transactions VALUES (?,?,?,?)",
            rows
        )
        conn.commit()
    logger.info(f"Loaded {len(rows)} POS transactions")
    return len(rows)
