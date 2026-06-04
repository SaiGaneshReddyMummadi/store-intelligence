"""
Funnel + heatmap computation.
Session is the unit of analysis. Re-entries do NOT double-count a visitor.
"""

import logging
from datetime import datetime, timezone, date

from app.database import get_connection

logger = logging.getLogger(__name__)


def _today_bounds(store_date: str = None) -> tuple[str, str]:
    if store_date:
        d = datetime.strptime(store_date, "%Y-%m-%d").date()
    else:
        d = date.today()
    return f"{d}T00:00:00", f"{d}T23:59:59"


def get_funnel(store_id: str, store_date: str = None, db_path: str = None) -> dict:
    """
    Conversion funnel: Entry → Zone Visit → Billing Queue → Purchase
    with counts and drop-off %.

    Session deduplication: REENTRY events are NOT counted as new entries.
    """
    start, end = _today_bounds(store_date)
    print("DEBUG FUNNEL:", store_id, start, end)
    with get_connection(db_path) as conn:
        # Stage 1: Unique customer entries (exclude REENTRY, exclude staff)
        row = conn.execute("""
            SELECT COUNT(DISTINCT visitor_id) AS cnt
            FROM events
            WHERE store_id=? AND is_staff=0
            AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()

        entries = row["cnt"] if row else 0

        # Stage 2: Unique visitors who visited at least one zone
        row = conn.execute("""
            SELECT COUNT(DISTINCT visitor_id) AS cnt
            FROM events
            WHERE store_id=? AND event_type IN ('ZONE_ENTER','ZONE_DWELL') AND is_staff=0
              AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()
        zone_visitors = row["cnt"] if row else 0

        if entries > 0:
            zone_visitors = min(zone_visitors, entries)

        # Stage 3: Unique visitors who reached billing queue
        row = conn.execute("""
            SELECT COUNT(DISTINCT visitor_id) AS cnt
            FROM events
            WHERE store_id=? AND event_type='BILLING_QUEUE_JOIN' AND is_staff=0
              AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()
        billing_visitors = row["cnt"] if row else 0

        # Stage 4: POS transaction count (proxy for purchases)
        row = conn.execute("""
            SELECT COUNT(*) AS cnt FROM pos_transactions
            WHERE store_id=? AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()
        purchases = row["cnt"] if row else 0
        # Cap at billing visitors for logical consistency
        purchases = min(purchases, billing_visitors) if billing_visitors > 0 else purchases
        # Keep funnel logically consistent
        if entries > 0:
            zone_visitors = min(zone_visitors, entries)

        if zone_visitors > 0:
            billing_visitors = min(billing_visitors, zone_visitors)

        if billing_visitors > 0:
            purchases = min(purchases, billing_visitors)
    def drop_off(prev: int, curr: int) -> float:
        if prev == 0:
            return 0.0
        return round((prev - curr) / prev * 100, 1)

    stages = [
        {
            "stage": "Entry",
            "count": entries,
            "drop_off_pct": 0.0
        },
        {
            "stage": "Zone Visit",
            "count": zone_visitors,
            "drop_off_pct": drop_off(entries, zone_visitors)
        },
        {
            "stage": "Billing Queue",
            "count": billing_visitors,
            "drop_off_pct": drop_off(zone_visitors, billing_visitors)
        },
        {
            "stage": "Purchase",
            "count": purchases,
            "drop_off_pct": drop_off(billing_visitors, purchases)
        },
    ]

    return {
        "store_id": store_id,
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stages": stages,
        "total_sessions": entries,
    }


def get_heatmap(store_id: str, store_date: str = None, db_path: str = None) -> dict:
    """
    Zone visit frequency + avg dwell, normalised 0–100.
    data_confidence=False if fewer than 20 sessions in the window.
    """
    start, end = _today_bounds(store_date)

    with get_connection(db_path) as conn:
        # Total sessions for confidence check
        row = conn.execute("""
            SELECT COUNT(DISTINCT visitor_id) AS cnt
            FROM events
            WHERE store_id=? AND is_staff=0
              AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()
        total_sessions = row["cnt"] if row else 0

        rows = conn.execute("""
            SELECT zone_id,
                   COUNT(DISTINCT visitor_id) AS visit_frequency,
                   AVG(CASE WHEN dwell_ms > 0 THEN dwell_ms ELSE NULL END) AS avg_dwell_ms
            FROM events
            WHERE store_id=? AND event_type IN ('ZONE_ENTER','ZONE_DWELL','ZONE_EXIT')
              AND is_staff=0 AND zone_id IS NOT NULL
              AND timestamp BETWEEN ? AND ?
            GROUP BY zone_id
        """, (store_id, start, end)).fetchall()

    if not rows:
        return {
            "store_id": store_id,
            "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "zones": []
        }

    max_freq = max(r["visit_frequency"] for r in rows) or 1
    data_confidence = total_sessions >= 20

    zones = [
        {
            "zone_id": r["zone_id"],
            "visit_frequency": r["visit_frequency"],
            "avg_dwell_ms": round(r["avg_dwell_ms"] or 0, 1),
            "normalized_score": round(r["visit_frequency"] / max_freq * 100, 1),
            "data_confidence": data_confidence,
        }
        for r in rows
    ]

    zones.sort(key=lambda z: z["normalized_score"], reverse=True)

    return {
        "store_id": store_id,
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zones": zones,
    }
