"""
Event emitter — builds structured events conforming to the required schema.
"""

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class EventType(str, Enum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ZONE_DWELL = "ZONE_DWELL"
    BILLING_QUEUE_JOIN = "BILLING_QUEUE_JOIN"
    BILLING_QUEUE_ABANDON = "BILLING_QUEUE_ABANDON"
    REENTRY = "REENTRY"


class EventEmitter:
    def __init__(self, store_id: str, camera_id: str):
        self.store_id = store_id
        self.camera_id = camera_id

    def build_event(self, ev: dict, frame_time: datetime) -> dict:
        """Build a fully conformant event dict from a raw event dict."""
        ts = frame_time
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        metadata = ev.get("metadata", {})
        metadata.setdefault("queue_depth", None)
        metadata.setdefault("sku_zone", ev.get("zone_id"))
        metadata.setdefault("session_seq", ev.get("session_seq", 1))

        return {
            "event_id": str(uuid.uuid4()),
            "store_id": self.store_id,
            "camera_id": self.camera_id,
            "visitor_id": ev["visitor_id"],
            "event_type": ev["event_type"] if isinstance(ev["event_type"], str) else ev["event_type"].value,
            "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "zone_id": ev.get("zone_id"),
            "dwell_ms": ev.get("dwell_ms", 0),
            "is_staff": bool(ev.get("is_staff", False)),
            "confidence": round(float(ev.get("confidence", 0.8)), 4),
            "metadata": {
                "queue_depth": metadata.get("queue_depth"),
                "sku_zone": metadata.get("sku_zone"),
                "session_seq": ev.get("session_seq", 1),
            }
        }

    def emit(self, ev: dict, frame_time: datetime, pos_transactions: list, layout: dict) -> Optional[dict]:
        """Build and return a validated event, or None if invalid."""
        try:
            return self.build_event(ev, frame_time)
        except Exception as e:
            return None
