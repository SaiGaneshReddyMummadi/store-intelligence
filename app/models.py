"""
Pydantic models for event schema validation and API responses.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional, Any
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator


class EventType(str, Enum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ZONE_DWELL = "ZONE_DWELL"
    BILLING_QUEUE_JOIN = "BILLING_QUEUE_JOIN"
    BILLING_QUEUE_ABANDON = "BILLING_QUEUE_ABANDON"
    REENTRY = "REENTRY"


class EventMetadata(BaseModel):
    queue_depth: Optional[int] = None
    sku_zone: Optional[str] = None
    session_seq: Optional[int] = None

    model_config = {"extra": "allow"}


class StoreEvent(BaseModel):
    event_id: str = Field(..., description="UUID v4 — globally unique")
    store_id: str = Field(..., description="Store identifier")
    camera_id: str = Field(..., description="Camera that produced this event")
    visitor_id: str = Field(..., description="Re-ID token per visit session")
    event_type: EventType
    timestamp: str = Field(..., description="ISO-8601 UTC timestamp")
    zone_id: Optional[str] = None
    dwell_ms: int = Field(default=0, ge=0)
    is_staff: bool = False
    confidence: float = Field(..., ge=0.0, le=1.0)
    metadata: EventMetadata = Field(default_factory=EventMetadata)

    @field_validator("event_id")
    @classmethod
    def validate_event_id(cls, v: str) -> str:
        try:
            UUID(v)
        except ValueError:
            raise ValueError(f"event_id must be a valid UUID v4, got: {v}")
        return v

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v: str) -> str:
        # Accept both Z and +00:00
        ts = v.replace("Z", "+00:00")
        try:
            datetime.fromisoformat(ts)
        except ValueError:
            raise ValueError(f"timestamp must be ISO-8601, got: {v}")
        return v


class IngestRequest(BaseModel):
    events: list[StoreEvent] = Field(..., max_length=500)


class IngestResponse(BaseModel):
    accepted: int
    rejected: int
    duplicate: int
    errors: list[dict] = Field(default_factory=list)


# Metrics Models

class ZoneDwellMetric(BaseModel):
    zone_id: str
    avg_dwell_ms: float
    visit_count: int


class MetricsResponse(BaseModel):
    store_id: str
    as_of: str
    unique_visitors: int
    conversion_rate: float
    avg_dwell_ms: float
    zone_dwell: list[ZoneDwellMetric]
    queue_depth: int
    abandonment_rate: float


# Funnel Models

class FunnelStage(BaseModel):
    stage: str
    count: int
    drop_off_pct: float


class FunnelResponse(BaseModel):
    store_id: str
    as_of: str
    stages: list[FunnelStage]
    total_sessions: int


#Heatmap Models

class HeatmapZone(BaseModel):
    zone_id: str
    visit_frequency: int
    avg_dwell_ms: float
    normalized_score: float   # 0–100
    data_confidence: bool     # False if < 20 sessions


class HeatmapResponse(BaseModel):
    store_id: str
    as_of: str
    zones: list[HeatmapZone]


# Anomaly Models

class AnomalySeverity(str, Enum):
    INFO = "INFO"
    WARN = "WARN"
    CRITICAL = "CRITICAL"


class AnomalyType(str, Enum):
    BILLING_QUEUE_SPIKE = "BILLING_QUEUE_SPIKE"
    CONVERSION_DROP = "CONVERSION_DROP"
    DEAD_ZONE = "DEAD_ZONE"
    STALE_FEED = "STALE_FEED"
    HIGH_ABANDONMENT = "HIGH_ABANDONMENT"


class Anomaly(BaseModel):
    anomaly_id: str
    anomaly_type: AnomalyType
    severity: AnomalySeverity
    description: str
    suggested_action: str
    detected_at: str
    zone_id: Optional[str] = None
    value: Optional[float] = None
    threshold: Optional[float] = None


class AnomaliesResponse(BaseModel):
    store_id: str
    as_of: str
    anomalies: list[Anomaly]


#Health Models

class StoreHealth(BaseModel):
    store_id: str
    last_event_timestamp: Optional[str]
    event_count_today: int
    feed_status: str   # "OK" | "STALE_FEED" | "NO_DATA"


class HealthResponse(BaseModel):
    status: str     # "ok" | "degraded"
    version: str
    uptime_seconds: float
    stores: list[StoreHealth]
    database: str   # "connected" | "unavailable"
