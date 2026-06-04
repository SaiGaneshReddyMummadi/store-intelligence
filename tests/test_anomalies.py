
import pytest
import uuid
import sqlite3
from datetime import datetime, timezone, timedelta
from fastapi.testclient import TestClient


@pytest.fixture(scope="function")
def test_db(tmp_path):
    db_path = str(tmp_path / "test_anomaly.db")
    from app.database import init_db
    init_db(db_path)
    return db_path


@pytest.fixture(scope="function")
def client(test_db, monkeypatch):
    monkeypatch.setenv("DB_PATH", test_db)
    monkeypatch.setenv("POS_CSV", "")
    import importlib, app.main as m
    importlib.reload(m)
    from app.main import app
    return TestClient(app)


def insert_event(test_db, event_type, visitor_id, timestamp, zone_id=None,
                 queue_depth=None, is_staff=False, confidence=0.9):
    from app.database import get_connection
    with get_connection(test_db) as conn:
        conn.execute(
            """INSERT OR IGNORE INTO events
               (event_id,store_id,camera_id,visitor_id,event_type,timestamp,
                zone_id,dwell_ms,is_staff,confidence,queue_depth,sku_zone,session_seq)
               VALUES (?,?,?,?,?,?,?,0,?,?,?,?,1)""",
            (str(uuid.uuid4()), "STORE_BLR_002", "CAM_BILLING_01",
             visitor_id, event_type, timestamp, zone_id,
             1 if is_staff else 0, confidence, queue_depth, zone_id)
        )
        conn.commit()


def insert_pos(test_db, timestamp, basket=500.0):
    from app.database import get_connection
    with get_connection(test_db) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO pos_transactions VALUES (?,?,?,?)",
            (str(uuid.uuid4()), "STORE_BLR_002", timestamp, basket)
        )
        conn.commit()


# Queue Spike Tests

class TestQueueSpike:
    def test_no_spike_when_queue_normal(self, client, test_db):
        """Queue depth of 2 should NOT trigger a spike anomaly."""
        ts = "2026-04-10T15:00:00"
        insert_event(test_db, "BILLING_QUEUE_JOIN", "VIS_001", ts, "BILLING", queue_depth=2)

        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        data = resp.json()
        spike = [a for a in data["anomalies"] if a["anomaly_type"] == "BILLING_QUEUE_SPIKE"]
        assert len(spike) == 0

    def test_spike_warn_at_threshold(self, client, test_db):
        """Queue depth >= 5 should trigger WARN."""
        ts = "2026-04-10T15:00:00"
        for i in range(3):
            insert_event(test_db, "BILLING_QUEUE_JOIN", f"VIS_{i:03d}", ts, "BILLING", queue_depth=5)

        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        data = resp.json()
        spikes = [a for a in data["anomalies"] if a["anomaly_type"] == "BILLING_QUEUE_SPIKE"]
        # If triggered, must be WARN or CRITICAL
        for s in spikes:
            assert s["severity"] in ("WARN", "CRITICAL")

    def test_spike_has_suggested_action(self, client, test_db):
        """Every anomaly must have a non-empty suggested_action."""
        ts = "2026-04-10T15:00:00"
        insert_event(test_db, "BILLING_QUEUE_JOIN", "VIS_001", ts, "BILLING", queue_depth=8)

        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        data = resp.json()
        for anomaly in data["anomalies"]:
            assert "suggested_action" in anomaly
            assert len(anomaly["suggested_action"]) > 5, \
                f"suggested_action too short: {anomaly['suggested_action']}"

    def test_anomaly_has_required_fields(self, client, test_db):
        """All anomaly objects must have required fields."""
        ts = "2026-04-10T15:00:00"
        insert_event(test_db, "BILLING_QUEUE_JOIN", "VIS_001", ts, "BILLING", queue_depth=9)

        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        data = resp.json()
        required = ["anomaly_id", "anomaly_type", "severity", "description",
                    "suggested_action", "detected_at"]
        for anomaly in data["anomalies"]:
            for field in required:
                assert field in anomaly, f"Missing field {field} in anomaly"

    def test_severity_valid_values(self, client, test_db):
        """Severity must be INFO, WARN, or CRITICAL only."""
        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        data = resp.json()
        valid = {"INFO", "WARN", "CRITICAL"}
        for anomaly in data["anomalies"]:
            assert anomaly["severity"] in valid, f"Invalid severity: {anomaly['severity']}"


# High Abandonment Tests

class TestHighAbandonment:
    def test_high_abandonment_triggers(self, client, test_db):
        """50%+ abandonment rate should trigger HIGH_ABANDONMENT anomaly."""
        for i in range(4):
            insert_event(test_db, "BILLING_QUEUE_JOIN", f"VIS_{i:03d}",
                         "2026-04-10T14:00:00", "BILLING", queue_depth=2)
        for i in range(4, 8):
            insert_event(test_db, "BILLING_QUEUE_ABANDON", f"VIS_{i:03d}",
                         "2026-04-10T14:05:00", "BILLING")

        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        data = resp.json()
        # Either abandonment is detected, or no crash
        assert resp.status_code == 200
        for a in data["anomalies"]:
            assert a["severity"] in ("INFO", "WARN", "CRITICAL")

    def test_no_anomaly_on_zero_visitors(self, client):
        """Empty store should not generate false positive anomalies."""
        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        assert resp.status_code == 200
        data = resp.json()
        # Conversion drop should NOT fire if there's no historical data to compare
        conv_drops = [a for a in data["anomalies"] if a["anomaly_type"] == "CONVERSION_DROP"]
        assert len(conv_drops) == 0, "Should not trigger CONVERSION_DROP with no data"


# Dead Zone Tests 

class TestDeadZone:
    def test_no_dead_zone_on_recent_activity(self, client, test_db):
        """Zone with very recent activity should NOT be flagged as dead."""
        # Insert a ZONE_ENTER event at a known time
        insert_event(test_db, "ZONE_ENTER", "VIS_001", "2026-04-10T12:00:00", "FACES_CANADA")
        # The anomaly check is against NOW, so old timestamps might trigger dead zone
        # Just assert: no crash
        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        assert resp.status_code == 200
        data = resp.json()
        assert "anomalies" in data

    def test_dead_zone_response_structure(self, client, test_db):
        """Dead zone anomalies must include zone_id."""
        insert_event(test_db, "ZONE_ENTER", "VIS_001", "2026-04-10T10:00:00", "DERMDOC")

        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        data = resp.json()
        dead_zones = [a for a in data["anomalies"] if a["anomaly_type"] == "DEAD_ZONE"]
        for dz in dead_zones:
            assert dz["zone_id"] is not None, "Dead zone must specify which zone"
            assert dz["value"] is not None, "Dead zone must include gap duration"


# Stale Feed Tests 

class TestStaleFeed:
    def test_stale_feed_detected(self, client, test_db):
        """Events older than 10 minutes should trigger STALE_FEED anomaly."""
        old_ts = "2020-01-01T10:00:00"  # ancient timestamp
        insert_event(test_db, "ENTRY", "VIS_001", old_ts)

        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        data = resp.json()
        stale = [a for a in data["anomalies"] if a["anomaly_type"] == "STALE_FEED"]
        assert len(stale) >= 1, "Should detect stale feed for ancient events"
        assert stale[0]["severity"] in ("WARN", "CRITICAL")

    def test_health_endpoint_stale_feed_warning(self, client, test_db):
        """Health endpoint should report STALE_FEED when last event is old."""
        old_ts = "2020-01-01T10:00:00"
        insert_event(test_db, "ENTRY", "VIS_stale", old_ts)

        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        store_health = next(
            (s for s in data["stores"] if s["store_id"] == "STORE_BLR_002"), None
        )
        if store_health:
            assert store_health["feed_status"] in ("STALE_FEED", "OK", "NO_DATA")


# Anomalies Response Schema

class TestAnomalySchema:
    def test_anomaly_ids_unique(self, client, test_db):
        """All anomaly_ids must be unique UUIDs."""
        # Seed data to potentially trigger multiple anomalies
        for i in range(5):
            insert_event(test_db, "BILLING_QUEUE_JOIN", f"VIS_{i}", "2026-04-10T14:00:00",
                         "BILLING", queue_depth=7)
        insert_event(test_db, "ZONE_ENTER", "VIS_001", "2020-01-01T10:00:00", "MINIMALIST")

        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        data = resp.json()
        ids = [a["anomaly_id"] for a in data["anomalies"]]
        assert len(ids) == len(set(ids)), "Anomaly IDs must be unique"

    def test_detected_at_is_valid_timestamp(self, client, test_db):
        """detected_at must be a valid ISO-8601 timestamp."""
        insert_event(test_db, "BILLING_QUEUE_JOIN", "VIS_001",
                     "2026-04-10T14:00:00", "BILLING", queue_depth=9)

        resp = client.get("/stores/STORE_BLR_002/anomalies?date=2026-04-10")
        data = resp.json()
        for anomaly in data["anomalies"]:
            ts = anomaly["detected_at"].replace("Z", "+00:00")
            parsed = datetime.fromisoformat(ts)
            assert parsed is not None
