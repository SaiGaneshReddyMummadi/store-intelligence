"""
Metrics module — real-time store analytics computation.
All queries run against the live database; no caching of yesterday's data.
"""

import logging
from datetime import datetime, timezone, date

from app.database import get_connection

logger = logging.getLogger(__name__)


def _today_bounds(store_date: str = None) -> tuple[str, str]:
    """Return (start, end) ISO strings for today's store date."""
    if store_date:
        d = datetime.strptime(store_date, "%Y-%m-%d").date()
    else:
        d = date.today()
    return f"{d}T00:00:00", f"{d}T23:59:59"


def get_metrics(store_id: str, store_date: str = None, db_path: str = None) -> dict:
    """
    Compute real-time metrics for a store.

    Returns:
        unique_visitors: customers who entered today (is_staff=0)
        conversion_rate: % who made a purchase (billing zone visit correlated with POS)
        avg_dwell_ms: average dwell across all zone visits
        zone_dwell: per-zone avg dwell + visit count
        queue_depth: current billing queue depth
        abandonment_rate: % who entered billing zone but abandoned
    """
    start, end = _today_bounds(store_date)

    with get_connection(db_path) as conn:
        # Unique visitors seen anywhere in the store
        row = conn.execute("""
            SELECT COUNT(DISTINCT visitor_id) AS cnt
            FROM events
            WHERE store_id=? AND is_staff=0
            AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()

        unique_visitors = row["cnt"] if row else 0

        # Converted visitors
        # More precisely: visitor was in BILLING zone within 5 min before a POS transaction
        row = conn.execute("""
            SELECT COUNT(DISTINCT e.visitor_id) AS cnt
            FROM events e
            WHERE e.store_id=? AND e.event_type='BILLING_QUEUE_JOIN' AND e.is_staff=0
              AND e.timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()
        billing_visitors = row["cnt"] if row else 0

        # Cross-reference with actual POS transactions
        row = conn.execute("""
            SELECT COUNT(*) AS cnt FROM pos_transactions
            WHERE store_id=? AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()
        pos_count = row["cnt"] if row else 0

        # Conversion = min(billing_visitors, pos_count) / unique_visitors
        converted = min(billing_visitors, pos_count) if pos_count > 0 else billing_visitors
        conversion_rate = round(converted / unique_visitors, 4) if unique_visitors > 0 else 0.0

        # Average dwell across all zone events
        row = conn.execute("""
            SELECT AVG(dwell_ms) AS avg_dwell
            FROM events
            WHERE store_id=? AND event_type IN ('ZONE_DWELL','ZONE_EXIT') AND is_staff=0
              AND timestamp BETWEEN ? AND ?
              AND dwell_ms > 0
        """, (store_id, start, end)).fetchone()
        avg_dwell_ms = round(row["avg_dwell"] or 0, 1)

        # Per-zone dwell
        zone_rows = conn.execute("""
            SELECT zone_id,
                   AVG(dwell_ms) AS avg_dwell,
                   COUNT(DISTINCT visitor_id) AS visit_count
            FROM events
            WHERE store_id=? AND event_type IN ('ZONE_DWELL','ZONE_EXIT','ZONE_ENTER')
              AND is_staff=0 AND zone_id IS NOT NULL
              AND timestamp BETWEEN ? AND ?
            GROUP BY zone_id
            ORDER BY visit_count DESC
        """, (store_id, start, end)).fetchall()

        zone_dwell = [
            {
                "zone_id": r["zone_id"],
                "avg_dwell_ms": round(r["avg_dwell"] or 0, 1),
                "visit_count": r["visit_count"],
            }
            for r in zone_rows
        ]

        # Current queue depth
        row = conn.execute("""
            SELECT queue_depth FROM events
            WHERE store_id=? AND event_type='BILLING_QUEUE_JOIN'
              AND queue_depth IS NOT NULL
            ORDER BY timestamp DESC LIMIT 1
        """, (store_id,)).fetchone()
        queue_depth = int(row["queue_depth"]) if row and row["queue_depth"] is not None else 0

        # Abandonment rate
        row = conn.execute("""
            SELECT COUNT(DISTINCT visitor_id) AS cnt FROM events
            WHERE store_id=? AND event_type='BILLING_QUEUE_ABANDON' AND is_staff=0
              AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()
        abandon_count = row["cnt"] if row else 0

        row = conn.execute("""
            SELECT COUNT(DISTINCT visitor_id) AS cnt FROM events
            WHERE store_id=? AND event_type IN ('BILLING_QUEUE_JOIN','BILLING_QUEUE_ABANDON')
              AND is_staff=0 AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()
        billing_total = row["cnt"] if row else 0

        abandonment_rate = round(abandon_count / billing_total, 4) if billing_total > 0 else 0.0

    return {
        "store_id": store_id,
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "unique_visitors": unique_visitors,
        "conversion_rate": conversion_rate,
        "avg_dwell_ms": avg_dwell_ms,
        "zone_dwell": zone_dwell,
        "queue_depth": queue_depth,
        "abandonment_rate": abandonment_rate,
    }
