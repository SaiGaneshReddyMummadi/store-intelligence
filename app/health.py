"""
Health endpoint — service status, last event per store, STALE_FEED detection.
This is what an on-call engineer checks first.
"""

import logging
import time
from datetime import datetime, timezone

from app.database import get_connection

logger = logging.getLogger(__name__)

# Module-level start time
_start_time = time.time()

VERSION = "1.0.0"
STALE_FEED_SECONDS = 600  # 10 minutes


def get_health(db_path: str = None) -> dict:
    """Return service health status."""
    now = datetime.now(timezone.utc)
    uptime = time.time() - _start_time

    db_status = "connected"
    stores = []

    try:
        with get_connection(db_path) as conn:
            # Get all store IDs we have data for
            store_rows = conn.execute(
                "SELECT DISTINCT store_id FROM events"
            ).fetchall()

            store_ids = [r["store_id"] for r in store_rows]

            for store_id in store_ids:
                row = conn.execute("""
                    SELECT MAX(timestamp) AS last_ts, COUNT(*) AS total
                    FROM events WHERE store_id=?
                """, (store_id,)).fetchone()

                last_ts = row["last_ts"] if row else None
                total = row["total"] if row else 0

                if last_ts:
                    last_event_dt = datetime.fromisoformat(
                        last_ts
                    ).replace(tzinfo=timezone.utc)

                    lag = (now - last_event_dt).total_seconds()

                    feed_status = (
                        "STALE_FEED"
                        if lag > STALE_FEED_SECONDS
                        else "OK"
                    )

                    last_ts_str = (
                        last_ts + "Z"
                        if not last_ts.endswith("Z")
                        else last_ts
                    )
                else:
                    feed_status = "NO_DATA"
                    last_ts_str = None

                # Get today's event count
                today = now.strftime("%Y-%m-%d")

                row2 = conn.execute("""
                    SELECT COUNT(*) AS cnt
                    FROM events
                    WHERE store_id=? AND timestamp LIKE ?
                """, (store_id, f"{today}%")).fetchone()

                today_count = row2["cnt"] if row2 else 0

                stores.append({
                    "store_id": store_id,
                    "last_event_timestamp": last_ts_str,
                    "event_count_today": today_count,
                    "feed_status": feed_status,
                })

    except Exception as e:
        logger.error(f"Health check DB error: {e}")
        db_status = "unavailable"
        stores = []

    overall_status = "ok"

    if db_status == "unavailable":
        overall_status = "degraded"
    elif any(
        s["feed_status"] == "STALE_FEED"
        for s in stores
    ):
        overall_status = "degraded"

    return {
        "status": overall_status,
        "version": VERSION,
        "uptime_seconds": round(uptime, 1),
        "stores": stores,
        "database": db_status,
    }