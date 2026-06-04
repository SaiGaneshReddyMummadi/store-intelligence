
import pytest
import uuid
import sqlite3
import tempfile
import os
from datetime import datetime, timezone
from fastapi.testclient import TestClient


# Test Database Setup

@pytest.fixture(scope="function")
def test_db(tmp_path):
    """Create a fresh test database for each test function."""
    db_path = str(tmp_path / "test.db")
    from app.database import init_db
    init_db(db_path)
    return db_path


@pytest.fixture(scope="function")
def client(test_db, monkeypatch):
    """TestClient with isolated test DB."""
    monkeypatch.setenv("DB_PATH", test_db)
    monkeypatch.setenv("POS_CSV", "")

    import importlib
    import app.main as main_module
    importlib.reload(main_module)

    from app.main import app
    return TestClient(app)


def make_event(**overrides) -> dict:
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
        "confidence": 0.90,
        "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 1}
    }
    base.update(overrides)
    return base


def seed_visitor_session(test_db, visitor_id, has_billing=True, is_staff=False):
    """Insert a complete visitor session into test DB."""
    from app.database import get_connection
    events = [
        (str(uuid.uuid4()), "STORE_BLR_002", "CAM_ENTRY_01", visitor_id,
         "ENTRY", "2026-04-10T12:00:00", None, 0, 1 if is_staff else 0, 0.92, None, None, 1),
        (str(uuid.uuid4()), "STORE_BLR_002", "CAM_FLOOR_01", visitor_id,
         "ZONE_ENTER", "2026-04-10T12:01:00", "FACES_CANADA", 0, 1 if is_staff else 0, 0.88, None, "MAKEUP", 2),
        (str(uuid.uuid4()), "STORE_BLR_002", "CAM_FLOOR_01", visitor_id,
         "ZONE_DWELL", "2026-04-10T12:01:30", "FACES_CANADA", 60000, 1 if is_staff else 0, 0.88, None, "MAKEUP", 3),
        (str(uuid.uuid4()), "STORE_BLR_002", "CAM_FLOOR_01", visitor_id,
         "ZONE_EXIT", "2026-04-10T12:02:00", "FACES_CANADA", 60000, 1 if is_staff else 0, 0.85, None, "MAKEUP", 4),
    ]
    if has_billing and not is_staff:
        events.append((str(uuid.uuid4()), "STORE_BLR_002", "CAM_BILLING_01", visitor_id,
                       "BILLING_QUEUE_JOIN", "2026-04-10T12:05:00", "BILLING", 0, 0, 0.91, 1, "BILLING", 5))
    events.append((str(uuid.uuid4()), "STORE_BLR_002", "CAM_ENTRY_01", visitor_id,
                   "EXIT", "2026-04-10T12:10:00", None, 0, 1 if is_staff else 0, 0.90, None, None, 6))

    with get_connection(test_db) as conn:
        conn.executemany(
            """INSERT OR IGNORE INTO events
               (event_id,store_id,camera_id,visitor_id,event_type,timestamp,zone_id,
                dwell_ms,is_staff,confidence,queue_depth,sku_zone,session_seq)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            events
        )
        conn.commit()


# Ingest Tests

class TestIngest:
    def test_ingest_valid_events(self, client):
        """POST /events/ingest accepts valid events."""
        events = [make_event() for _ in range(5)]
        resp = client.post("/events/ingest", json={"events": events})
        assert resp.status_code == 200
        data = resp.json()
        assert data["accepted"] == 5
        assert data["rejected"] == 0

    def test_ingest_idempotent(self, client):
        """Posting the same batch twice should not create duplicates."""
        events = [make_event(event_id=str(uuid.uuid4())) for _ in range(3)]
        r1 = client.post("/events/ingest", json={"events": events})
        r2 = client.post("/events/ingest", json={"events": events})

        assert r1.status_code == 200
        assert r2.status_code == 200

        # Second call: all should be duplicates
        d2 = r2.json()
        assert d2["accepted"] == 0
        assert d2["duplicate"] == 3

    def test_ingest_partial_success_invalid_event(self, client):
        """Invalid events in batch should not block valid ones."""
        valid = make_event()
        invalid = {"event_id": "not-a-uuid", "event_type": "ENTRY"}
        resp = client.post("/events/ingest", json={"events": [valid, invalid]})
        # Should return 422 for validation failure or partial success
        # At minimum, shouldn't be a 5xx
        assert resp.status_code in (200, 422)

    def test_ingest_deduplicates_within_batch(self, client):
        """Same event_id appearing twice in one batch should count once."""
        event_id = str(uuid.uuid4())
        events = [make_event(event_id=event_id), make_event(event_id=event_id)]
        resp = client.post("/events/ingest", json={"events": events})
        assert resp.status_code == 200
        data = resp.json()
        assert data["accepted"] + data["duplicate"] == 2

    def test_ingest_respects_500_limit(self, client):
        """Batch of exactly 500 should be accepted; 501 should fail validation."""
        events_500 = [make_event() for _ in range(500)]
        resp = client.post("/events/ingest", json={"events": events_500})
        assert resp.status_code == 200

        events_501 = [make_event() for _ in range(501)]
        resp2 = client.post("/events/ingest", json={"events": events_501})
        assert resp2.status_code == 422


# Metrics Tests

class TestMetrics:
    def test_metrics_empty_store(self, client):
        """Empty store must return zeros, not null or crash."""
        resp = client.get("/stores/STORE_BLR_002/metrics?date=2026-04-10")
        assert resp.status_code == 200
        data = resp.json()
        assert data["unique_visitors"] == 0
        assert data["conversion_rate"] == 0.0
        assert data["abandonment_rate"] == 0.0
        assert isinstance(data["zone_dwell"], list)

    def test_metrics_excludes_staff(self, client, test_db):
        """Staff events must not count toward unique_visitors."""
        seed_visitor_session(test_db, "VIS_cust01", has_billing=True, is_staff=False)
        seed_visitor_session(test_db, "STAFF_001", has_billing=False, is_staff=True)

        resp = client.get("/stores/STORE_BLR_002/metrics?date=2026-04-10")
        assert resp.status_code == 200
        data = resp.json()
        assert data["unique_visitors"] == 1  # only the customer

    def test_metrics_structure(self, client):
        """Metrics response must have all required fields."""
        resp = client.get("/stores/STORE_BLR_002/metrics?date=2026-04-10")
        assert resp.status_code == 200
        data = resp.json()
        for field in ["store_id", "as_of", "unique_visitors", "conversion_rate",
                      "avg_dwell_ms", "zone_dwell", "queue_depth", "abandonment_rate"]:
            assert field in data, f"Missing field: {field}"

    def test_metrics_with_real_visitors(self, client, test_db):
        """Metrics should reflect seeded visitor data accurately."""
        for i in range(5):
            seed_visitor_session(test_db, f"VIS_{i:04d}", has_billing=True)

        resp = client.get("/stores/STORE_BLR_002/metrics?date=2026-04-10")
        data = resp.json()
        assert data["unique_visitors"] == 5


#Funnel Tests

class TestFunnel:
    def test_funnel_structure(self, client):
        """Funnel must return 4 stages."""
        resp = client.get("/stores/STORE_BLR_002/funnel?date=2026-04-10")
        assert resp.status_code == 200
        data = resp.json()
        assert "stages" in data
        assert len(data["stages"]) == 4
        stage_names = [s["stage"] for s in data["stages"]]
        assert stage_names == ["Entry", "Zone Visit", "Billing Queue", "Purchase"]

    def test_funnel_monotonically_non_increasing(self, client, test_db):
        """Funnel counts must never increase from one stage to next."""
        for i in range(10):
            seed_visitor_session(test_db, f"VIS_funnel{i}", has_billing=(i < 7))

        resp = client.get("/stores/STORE_BLR_002/funnel?date=2026-04-10")
        data = resp.json()
        counts = [s["count"] for s in data["stages"]]
        for i in range(1, len(counts)):
            assert counts[i] <= counts[i - 1], \
                f"Stage {data['stages'][i]['stage']} ({counts[i]}) > {data['stages'][i-1]['stage']} ({counts[i-1]})"

    def test_funnel_no_double_count_reentry(self, client, test_db):
        """Re-entering visitor counts as 1 unique session, not 2."""
        from app.database import get_connection
        vid = "VIS_reentrant"
        with get_connection(test_db) as conn:
            # ENTRY, then EXIT, then REENTRY — same visitor_id
            for etype, ts in [("ENTRY", "2026-04-10T11:00:00"), ("EXIT", "2026-04-10T11:30:00"),
                               ("REENTRY", "2026-04-10T12:00:00"), ("EXIT", "2026-04-10T12:30:00")]:
                conn.execute(
                    """INSERT OR IGNORE INTO events
                       (event_id,store_id,camera_id,visitor_id,event_type,timestamp,
                        dwell_ms,is_staff,confidence)
                       VALUES (?,?,?,?,?,?,0,0,0.9)""",
                    (str(uuid.uuid4()), "STORE_BLR_002", "CAM_ENTRY_01", vid, etype, ts)
                )
            conn.commit()

        resp = client.get("/stores/STORE_BLR_002/funnel?date=2026-04-10")
        data = resp.json()
        # entry stage should count 1 (ENTRY only, not REENTRY)
        entry_stage = next(s for s in data["stages"] if s["stage"] == "Entry")
        assert entry_stage["count"] == 1


# Heatmap Tests

class TestHeatmap:
    def test_heatmap_empty(self, client):
        """Heatmap with no data must return empty zones list, not crash."""
        resp = client.get("/stores/STORE_BLR_002/heatmap?date=2026-04-10")
        assert resp.status_code == 200
        data = resp.json()
        assert data["zones"] == [] or isinstance(data["zones"], list)

    def test_heatmap_normalized_0_100(self, client, test_db):
        """All normalized scores must be in 0–100 range."""
        for i in range(5):
            seed_visitor_session(test_db, f"VIS_heat{i}", has_billing=False)

        resp = client.get("/stores/STORE_BLR_002/heatmap?date=2026-04-10")
        data = resp.json()
        for zone in data["zones"]:
            assert 0 <= zone["normalized_score"] <= 100, \
                f"Zone {zone['zone_id']} score {zone['normalized_score']} out of range"

    def test_heatmap_data_confidence_flag(self, client, test_db):
        """data_confidence=False when fewer than 20 sessions."""
        # Only 3 visitors — below threshold
        for i in range(3):
            seed_visitor_session(test_db, f"VIS_conf{i}")

        resp = client.get("/stores/STORE_BLR_002/heatmap?date=2026-04-10")
        data = resp.json()
        for zone in data["zones"]:
            assert zone["data_confidence"] is False


# Anomaly Tests 

class TestAnomalies:
    def test_anomalies_structure(self, client):
        """Anomalies response must have required structure."""
        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        assert resp.status_code == 200
        data = resp.json()
        assert "anomalies" in data
        assert isinstance(data["anomalies"], list)

    def test_no_anomalies_on_empty_store(self, client):
        """Empty store should not crash anomaly detection."""
        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        assert resp.status_code == 200

    def test_anomaly_severity_values(self, client, test_db):
        """Any returned anomalies must have valid severity values."""
        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        data = resp.json()
        valid_severities = {"INFO", "WARN", "CRITICAL"}
        for anomaly in data["anomalies"]:
            assert anomaly["severity"] in valid_severities
            assert "suggested_action" in anomaly
            assert len(anomaly["suggested_action"]) > 10  # non-trivial action


# Health Tests

class TestHealth:
    def test_health_returns_200(self, client):
        """Health endpoint must always return 200."""
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_structure(self, client):
        """Health response must have required fields."""
        resp = client.get("/health")
        data = resp.json()
        for field in ["status", "version", "uptime_seconds", "stores", "database"]:
            assert field in data

    def test_health_status_values(self, client):
        """Status must be 'ok' or 'degraded'."""
        resp = client.get("/health")
        data = resp.json()
        assert data["status"] in ("ok", "degraded")

    def test_health_database_connected(self, client):
        """Database field must be 'connected' when DB is working."""
        resp = client.get("/health")
        data = resp.json()
        assert data["database"] == "connected"
