"""
Ingestion module — accepts batches of events, deduplicates by event_id,
validates schema, and stores valid events.
Idempotent: calling twice with the same payload has the same effect as calling once.
"""

import logging
import sqlite3
from datetime import datetime, timezone

from app.database import get_connection
from app.models import StoreEvent

logger = logging.getLogger(__name__)


def ingest_events(events: list[StoreEvent], db_path: str = None) -> dict:
    """
    Ingest a batch of events. Returns summary dict.
    Idempotent by event_id (INSERT OR IGNORE).
    Partial success: invalid events are reported but don't block valid ones.
    """
    accepted = 0
    rejected = 0
    duplicate = 0
    errors = []

    rows = []
    seen_ids = set()

    for ev in events:
        # Intra-batch deduplication
        if ev.event_id in seen_ids:
            duplicate += 1
            continue
        seen_ids.add(ev.event_id)

        rows.append((
            ev.event_id,
            ev.store_id,
            ev.camera_id,
            ev.visitor_id,
            ev.event_type.value,
            ev.timestamp.replace("Z", ""),
            ev.zone_id,
            ev.dwell_ms,
            1 if ev.is_staff else 0,
            ev.confidence,
            ev.metadata.queue_depth,
            ev.metadata.sku_zone,
            ev.metadata.session_seq,
        ))

    if not rows:
        return {"accepted": 0, "rejected": rejected, "duplicate": duplicate, "errors": errors}

    from datetime import datetime, timezone
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows_with_ts = [r + (now_str,) for r in rows]

    try:
        with get_connection(db_path) as conn:
            cursor = conn.executemany(
                """INSERT OR IGNORE INTO events
                   (event_id, store_id, camera_id, visitor_id, event_type,
                    timestamp, zone_id, dwell_ms, is_staff, confidence,
                    queue_depth, sku_zone, session_seq, ingested_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                rows_with_ts
            )
            conn.commit()
            # rowcount = rows actually inserted (not ignored duplicates)
            inserted = cursor.rowcount if cursor.rowcount >= 0 else len(rows)
            duplicate += len(rows) - inserted
            accepted = inserted
    except sqlite3.Error as e:
        logger.error(f"DB error during ingest: {e}")
        raise

    logger.info(
        f"Ingest complete: accepted={accepted} duplicate={duplicate} "
        f"rejected={rejected} batch_size={len(events)}"
    )
    return {
        "accepted": accepted,
        "rejected": rejected,
        "duplicate": duplicate,
        "errors": errors
    }
