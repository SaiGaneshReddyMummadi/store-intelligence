"""
Anomaly detection module.
Detects: queue spikes, conversion drops vs 7-day avg, dead zones, stale feeds, high abandonment.
"""

import logging
import uuid
from datetime import datetime, timezone, date, timedelta

from app.database import get_connection

logger = logging.getLogger(__name__)

QUEUE_SPIKE_THRESHOLD = 5       # queue depth > 5 = WARN; > 8 = CRITICAL
DEAD_ZONE_MINUTES = 30          # no zone visits in 30 min = dead zone
CONVERSION_DROP_THRESHOLD = 0.3 # > 30% drop vs 7-day avg
STALE_FEED_MINUTES = 10         # no events for > 10 min = STALE_FEED
ABANDONMENT_CRITICAL = 0.5      # > 50% abandonment rate


def _today_bounds(store_date: str = None) -> tuple[str, str]:
    if store_date:
        d = datetime.strptime(store_date, "%Y-%m-%d").date()
    else:
        d = date.today()
    return f"{d}T00:00:00", f"{d}T23:59:59"


def detect_anomalies(store_id: str, store_date: str = None, db_path: str = None) -> dict:
    now = datetime.now(timezone.utc)
    start, end = _today_bounds(store_date)
    anomalies = []

    with get_connection(db_path) as conn:
        # Queue spike detection
        row = conn.execute("""
            SELECT MAX(queue_depth) AS max_q, AVG(queue_depth) AS avg_q
            FROM events
            WHERE store_id=? AND event_type='BILLING_QUEUE_JOIN'
              AND queue_depth IS NOT NULL
              AND timestamp >= datetime('now', '-30 minutes')
        """, (store_id,)).fetchone()

        if row and row["max_q"] is not None:
            max_q = int(row["max_q"])
            if max_q >= QUEUE_SPIKE_THRESHOLD:
                severity = "CRITICAL" if max_q >= 8 else "WARN"
                anomalies.append({
                    "anomaly_id": str(uuid.uuid4()),
                    "anomaly_type": "BILLING_QUEUE_SPIKE",
                    "severity": severity,
                    "description": f"Billing queue depth reached {max_q} in the last 30 minutes.",
                    "suggested_action": "Open additional billing counter or redirect customers to self-checkout.",
                    "detected_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "zone_id": "BILLING",
                    "value": float(max_q),
                    "threshold": float(QUEUE_SPIKE_THRESHOLD),
                })

        # Conversion drop detection
        row = conn.execute("""
            SELECT COUNT(DISTINCT visitor_id) AS entries
            FROM events WHERE store_id=? AND event_type='ENTRY' AND is_staff=0
            AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()
        today_entries = row["entries"] if row else 0

        row = conn.execute("""
            SELECT COUNT(*) AS txns FROM pos_transactions
            WHERE store_id=? AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()
        today_txns = row["txns"] if row else 0

        today_conv = today_txns / today_entries if today_entries > 0 else 0

        row = conn.execute("""
            SELECT COUNT(*) AS txns FROM pos_transactions
            WHERE store_id=? AND timestamp < ?
            AND timestamp >= datetime(?, '-7 days')
        """, (store_id, start, start)).fetchone()
        hist_txns = row["txns"] if row else 0

        row = conn.execute("""
            SELECT COUNT(DISTINCT visitor_id) AS entries
            FROM events WHERE store_id=? AND event_type='ENTRY' AND is_staff=0
            AND timestamp < ? AND timestamp >= datetime(?, '-7 days')
        """, (store_id, start, start)).fetchone()
        hist_entries = row["entries"] if row else 0

        hist_conv = hist_txns / hist_entries if hist_entries > 0 else 0

        if hist_conv > 0 and today_entries >= 5:
            drop = (hist_conv - today_conv) / hist_conv
            if drop > CONVERSION_DROP_THRESHOLD:
                severity = "CRITICAL" if drop > 0.5 else "WARN"
                anomalies.append({
                    "anomaly_id": str(uuid.uuid4()),
                    "anomaly_type": "CONVERSION_DROP",
                    "severity": severity,
                    "description": f"Conversion rate is {today_conv:.1%} vs 7-day avg of {hist_conv:.1%} ({drop:.0%} drop).",
                    "suggested_action": "Check for pricing changes, staff coverage issues, or product availability problems.",
                    "detected_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "zone_id": None,
                    "value": round(today_conv, 4),
                    "threshold": round(hist_conv, 4),
                })

        # Dead zone detection
        active_zones_row = conn.execute("""
            SELECT DISTINCT zone_id FROM events
            WHERE store_id=? AND zone_id IS NOT NULL
              AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchall()

        all_zones = {r["zone_id"] for r in active_zones_row}

        for zone_id in all_zones:
            row = conn.execute("""
                SELECT MAX(timestamp) AS last_visit
                FROM events
                WHERE store_id=? AND zone_id=? AND is_staff=0
                  AND event_type IN ('ZONE_ENTER','ZONE_DWELL')
            """, (store_id, zone_id)).fetchone()

            if row and row["last_visit"]:
                last_visit = datetime.fromisoformat(row["last_visit"]).replace(tzinfo=timezone.utc)
                gap_minutes = (now - last_visit).total_seconds() / 60
                if gap_minutes >= DEAD_ZONE_MINUTES:
                    anomalies.append({
                        "anomaly_id": str(uuid.uuid4()),
                        "anomaly_type": "DEAD_ZONE",
                        "severity": "INFO",
                        "description": f"Zone '{zone_id}' has had no customer visits for {gap_minutes:.0f} minutes.",
                        "suggested_action": f"Consider placing promotional material or repositioning staff near {zone_id} to drive traffic.",
                        "detected_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "zone_id": zone_id,
                        "value": round(gap_minutes, 1),
                        "threshold": float(DEAD_ZONE_MINUTES),
                    })

        # ── 4. High abandonment rate ──────────────────────────────────────
        row = conn.execute("""
            SELECT COUNT(DISTINCT visitor_id) AS cnt FROM events
            WHERE store_id=? AND event_type='BILLING_QUEUE_ABANDON' AND is_staff=0
            AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()
        abandons = row["cnt"] if row else 0

        row = conn.execute("""
            SELECT COUNT(DISTINCT visitor_id) AS cnt FROM events
            WHERE store_id=? AND event_type IN ('BILLING_QUEUE_JOIN','BILLING_QUEUE_ABANDON')
            AND is_staff=0 AND timestamp BETWEEN ? AND ?
        """, (store_id, start, end)).fetchone()
        billing_total = row["cnt"] if row else 0

        if billing_total > 0:
            abandon_rate = abandons / billing_total
            if abandon_rate >= ABANDONMENT_CRITICAL:
                anomalies.append({
                    "anomaly_id": str(uuid.uuid4()),
                    "anomaly_type": "HIGH_ABANDONMENT",
                    "severity": "CRITICAL",
                    "description": f"Billing queue abandonment rate is {abandon_rate:.0%} ({abandons}/{billing_total} visitors).",
                    "suggested_action": "Reduce billing queue wait time — add staff or a mobile POS unit.",
                    "detected_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "zone_id": "BILLING",
                    "value": round(abandon_rate, 4),
                    "threshold": ABANDONMENT_CRITICAL,
                })

        # Stale feed detection
        row = conn.execute("""
            SELECT MAX(timestamp) AS last_event FROM events WHERE store_id=?
        """, (store_id,)).fetchone()

        if row and row["last_event"]:
            last_event = datetime.fromisoformat(row["last_event"]).replace(tzinfo=timezone.utc)
            lag_minutes = (now - last_event).total_seconds() / 60
            if lag_minutes > STALE_FEED_MINUTES:
                anomalies.append({
                    "anomaly_id": str(uuid.uuid4()),
                    "anomaly_type": "STALE_FEED",
                    "severity": "WARN",
                    "description": f"No events received from {store_id} for {lag_minutes:.0f} minutes.",
                    "suggested_action": "Check camera feeds and pipeline health. Last event at: " + row["last_event"],
                    "detected_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "zone_id": None,
                    "value": round(lag_minutes, 1),
                    "threshold": float(STALE_FEED_MINUTES),
                })

    return {
        "store_id": store_id,
        "as_of": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "anomalies": anomalies,
    }
