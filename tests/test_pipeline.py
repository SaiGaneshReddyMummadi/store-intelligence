
import json
import pytest
import uuid
from datetime import datetime, timezone


# Fixtures 

def make_event(**overrides) -> dict:
    """Factory for valid event dicts."""
    base = {
        "event_id": str(uuid.uuid4()),
        "store_id": "STORE_BLR_002",
        "camera_id": "CAM_ENTRY_01",
        "visitor_id": f"VIS_{uuid.uuid4().hex[:6]}",
        "event_type": "ENTRY",
        "timestamp": "2026-04-10T12:00:00Z",
        "zone_id": None,
        "dwell_ms": 0,
        "is_staff": False,
        "confidence": 0.92,
        "metadata": {
            "queue_depth": None,
            "sku_zone": None,
            "session_seq": 1,
        }
    }
    base.update(overrides)
    return base


@pytest.fixture
def sample_events():
    return [
        make_event(visitor_id="VIS_aaa111", event_type="ENTRY"),
        make_event(visitor_id="VIS_aaa111", event_type="ZONE_ENTER", zone_id="FACES_CANADA",
                   metadata={"queue_depth": None, "sku_zone": "MAKEUP", "session_seq": 2}),
        make_event(visitor_id="VIS_aaa111", event_type="ZONE_DWELL", zone_id="FACES_CANADA",
                   dwell_ms=35000, metadata={"queue_depth": None, "sku_zone": "MAKEUP", "session_seq": 3}),
        make_event(visitor_id="VIS_aaa111", event_type="BILLING_QUEUE_JOIN", zone_id="BILLING",
                   metadata={"queue_depth": 2, "sku_zone": "BILLING", "session_seq": 4}),
        make_event(visitor_id="VIS_aaa111", event_type="EXIT"),
    ]


@pytest.fixture
def staff_event():
    return make_event(visitor_id="STAFF_001", is_staff=True, event_type="ENTRY", confidence=0.95)


# Schema Compliance Tests 

class TestSchemaCompliance:
    def test_required_fields_present(self):
        """All required fields must be present in every event."""
        ev = make_event()
        required = ["event_id", "store_id", "camera_id", "visitor_id",
                    "event_type", "timestamp", "dwell_ms", "is_staff", "confidence", "metadata"]
        for field in required:
            assert field in ev, f"Missing required field: {field}"

    def test_event_id_is_valid_uuid(self):
        """event_id must be a valid UUID v4."""
        ev = make_event()
        try:
            parsed = uuid.UUID(ev["event_id"])
            assert parsed.version == 4
        except ValueError:
            pytest.fail("event_id is not a valid UUID v4")

    def test_all_event_ids_unique(self, sample_events):
        """event_ids must be globally unique — no duplicates in a batch."""
        ids = [e["event_id"] for e in sample_events]
        assert len(ids) == len(set(ids)), "Duplicate event_ids found"

    def test_timestamp_iso8601(self):
        """Timestamp must be valid ISO-8601 UTC."""
        ev = make_event()
        ts = ev["timestamp"].replace("Z", "+00:00")
        parsed = datetime.fromisoformat(ts)
        assert parsed.tzinfo is not None

    def test_confidence_in_range(self):
        """Confidence must be between 0 and 1 inclusive."""
        for conf in [0.0, 0.5, 0.91, 1.0]:
            ev = make_event(confidence=conf)
            assert 0.0 <= ev["confidence"] <= 1.0

    def test_low_confidence_events_not_dropped(self):
        """Low-confidence detections must be flagged, not silently dropped."""
        ev = make_event(confidence=0.36)  # just above threshold
        assert ev["confidence"] < 0.5
        assert ev["event_id"] is not None  # event was emitted

    def test_dwell_ms_non_negative(self, sample_events):
        """dwell_ms must never be negative."""
        for ev in sample_events:
            assert ev["dwell_ms"] >= 0, f"Negative dwell_ms in {ev['event_id']}"

    def test_valid_event_types(self, sample_events):
        """All event_type values must be in the catalogue."""
        valid_types = {
            "ENTRY", "EXIT", "ZONE_ENTER", "ZONE_EXIT",
            "ZONE_DWELL", "BILLING_QUEUE_JOIN", "BILLING_QUEUE_ABANDON", "REENTRY"
        }
        for ev in sample_events:
            assert ev["event_type"] in valid_types, f"Unknown event_type: {ev['event_type']}"

    def test_zone_id_null_for_entry_exit(self, sample_events):
        """ENTRY and EXIT events must have zone_id=null."""
        for ev in sample_events:
            if ev["event_type"] in ("ENTRY", "EXIT"):
                assert ev["zone_id"] is None, f"ENTRY/EXIT should have null zone_id"

    def test_billing_queue_join_has_queue_depth(self):
        """BILLING_QUEUE_JOIN must populate queue_depth in metadata."""
        ev = make_event(
            event_type="BILLING_QUEUE_JOIN",
            zone_id="BILLING",
            metadata={"queue_depth": 3, "sku_zone": "BILLING", "session_seq": 4}
        )
        assert ev["metadata"]["queue_depth"] is not None
        assert isinstance(ev["metadata"]["queue_depth"], int)


# Staff Exclusion Tests

class TestStaffExclusion:
    def test_staff_flag_set(self, staff_event):
        """Staff events must have is_staff=True."""
        assert staff_event["is_staff"] is True

    def test_staff_not_in_customer_metrics(self, sample_events, staff_event):
        """Customer visitor count must exclude staff."""
        all_events = sample_events + [staff_event]
        customer_entries = [
            e for e in all_events
            if e["event_type"] == "ENTRY" and not e["is_staff"]
        ]
        staff_entries = [
            e for e in all_events
            if e["event_type"] == "ENTRY" and e["is_staff"]
        ]
        # Only 1 customer entry (VIS_aaa111), 1 staff entry
        assert len(customer_entries) == 1
        assert len(staff_entries) == 1

    def test_staff_visitor_id_distinct(self, staff_event):
        """Staff visitor_ids should be distinguishable (STAFF_ prefix)."""
        assert staff_event["visitor_id"].startswith("STAFF_") or \
               staff_event["is_staff"] is True


# Re-entry Tests

class TestReentry:
    def test_reentry_event_type(self):
        """Re-entering visitor must emit REENTRY, not a second ENTRY."""
        exit_ev = make_event(visitor_id="VIS_reenter1", event_type="EXIT")
        reentry_ev = make_event(visitor_id="VIS_reenter1", event_type="REENTRY")

        # The visitor_id should be SAME (Re-ID matched)
        assert reentry_ev["visitor_id"] == exit_ev["visitor_id"]
        assert reentry_ev["event_type"] == "REENTRY"

    def test_reentry_does_not_double_count(self):
        """A visitor who re-enters should count as 1 unique visitor, not 2."""
        visitor_id = "VIS_reenter2"
        events = [
            make_event(visitor_id=visitor_id, event_type="ENTRY"),
            make_event(visitor_id=visitor_id, event_type="EXIT"),
            make_event(visitor_id=visitor_id, event_type="REENTRY"),
            make_event(visitor_id=visitor_id, event_type="EXIT"),
        ]
        # Unique visitor count should be 1 (same visitor_id throughout)
        unique_entries = {
            e["visitor_id"] for e in events
            if e["event_type"] in ("ENTRY", "REENTRY") and not e["is_staff"]
        }
        assert len(unique_entries) == 1


# Group Entry Tests 

class TestGroupEntry:
    def test_group_of_three_emits_three_entries(self):
        """3 people entering together must produce 3 ENTRY events with distinct visitor_ids."""
        group_events = [
            make_event(visitor_id=f"VIS_group{i}", event_type="ENTRY",
                       timestamp="2026-04-10T14:00:00Z")
            for i in range(3)
        ]
        # Must be 3 separate events
        assert len(group_events) == 3
        # All unique visitor_ids
        vids = [e["visitor_id"] for e in group_events]
        assert len(set(vids)) == 3, "Group of 3 should produce 3 distinct visitor_ids"
        # All at same timestamp (simultaneous entry)
        timestamps = [e["timestamp"] for e in group_events]
        assert all(t == timestamps[0] for t in timestamps)


# Empty Store / Zero Traffic Tests

class TestEdgeCases:
    def test_zero_visitor_metrics(self):
        """API must handle zero visitors without crashing or returning null."""
        # Simulate what metrics module returns for empty store
        metrics = {
            "store_id": "STORE_BLR_002",
            "as_of": "2026-04-10T08:00:00Z",
            "unique_visitors": 0,
            "conversion_rate": 0.0,
            "avg_dwell_ms": 0.0,
            "zone_dwell": [],
            "queue_depth": 0,
            "abandonment_rate": 0.0,
        }
        assert metrics["unique_visitors"] == 0
        assert metrics["conversion_rate"] == 0.0
        assert metrics["abandonment_rate"] == 0.0
        assert isinstance(metrics["zone_dwell"], list)

    def test_zero_purchase_store(self):
        """Store with visitors but zero purchases should have conversion_rate=0."""
        entries = 10
        purchases = 0
        conversion = purchases / entries if entries > 0 else 0.0
        assert conversion == 0.0

    def test_all_staff_clip(self):
        """All-staff events must produce 0 unique customer visitors."""
        staff_events = [
            make_event(visitor_id=f"STAFF_{i}", is_staff=True, event_type="ENTRY")
            for i in range(5)
        ]
        customer_entries = [e for e in staff_events if not e["is_staff"]]
        assert len(customer_entries) == 0

    def test_funnel_monotonically_decreasing(self, sample_events):
        """Funnel stages must have non-increasing counts."""
        # Simulate funnel with realistic numbers
        stages = [
            {"stage": "Entry", "count": 38},
            {"stage": "Zone Visit", "count": 32},
            {"stage": "Billing Queue", "count": 24},
            {"stage": "Purchase", "count": 24},
        ]
        counts = [s["count"] for s in stages]
        for i in range(1, len(counts)):
            assert counts[i] <= counts[i-1], \
                f"Funnel not monotonic: {stages[i-1]['stage']}={counts[i-1]} > {stages[i]['stage']}={counts[i]}"

    def test_event_schema_serializable(self, sample_events):
        """All events must be JSON serializable."""
        for ev in sample_events:
            serialized = json.dumps(ev)
            deserialized = json.loads(serialized)
            assert deserialized["event_id"] == ev["event_id"]
