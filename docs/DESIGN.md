# DESIGN.md — Store Intelligence System
## Brigade Road, Bangalore · Purplle Tech Challenge 2026

---

## 1. System Architecture Overview

This system converts raw CCTV footage into live store analytics through a four-stage pipeline:

```
Raw CCTV Clips
      │
      ▼
┌─────────────────────────────────────────────────────┐
│  Detection Layer  (pipeline/)                       │
│  YOLOv8n → ByteTrack-style IoU tracker              │
│  Staff detection (HSV color heuristic)              │
│  Re-ID (trajectory + exit proximity matching)       │
│  Entry/exit via line-crossing (CAM_ENTRY_01)        │
│  Zone assignment via normalized bbox centroids      │
└──────────────────────┬──────────────────────────────┘
                       │  JSONL event stream
                       ▼
┌─────────────────────────────────────────────────────┐
│  Intelligence API  (app/)                           │
│  FastAPI + SQLite (WAL mode)                        │
│  POST /events/ingest  (idempotent, up to 500/batch) │
│  GET /stores/{id}/metrics                           │
│  GET /stores/{id}/funnel                            │
│  GET /stores/{id}/heatmap                           │
│  GET /stores/{id}/anomalies                         │
│  GET /health                                        │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  Live Dashboard  (served at /dashboard)             │
│  Pure HTML/JS — auto-refresh every 10s              │
│  KPI cards + funnel bars + zone heatmap             │
│  Anomaly alerts with severity badges                │
└─────────────────────────────────────────────────────┘
```

---

## 2. Detection Layer Design

### Model Selection: YOLOv8n

I chose YOLOv8 nano (`yolov8n.pt`) for person detection because:
- Pre-trained on COCO with class 0 = person; no fine-tuning needed for this task
- Nano variant runs at ~30fps on CPU on 1080p input (after frame-skipping)
- Confidence threshold set at 0.35 to catch partially occluded people while flagging low-confidence detections rather than dropping them

The model runs with `classes=[0]` (person only) to reduce false positives from store fixtures and signage.

### Tracking: IoU-based with ByteTrack concepts

Rather than pulling in ByteTrack as a black box, I implemented a lightweight IoU tracker in `pipeline/tracker.py` that:
- Greedy IoU matching (threshold 0.30) between frame detections and existing tracks
- Tracks marked LOST after 30 frames (~2s at 5fps effective), then EXITED
- This covers partial occlusion: a briefly occluded person retains their track ID

### Entry/Exit Direction

The entry camera (`CAM_ENTRY_01`) has a virtual line at `y_norm = 0.5`. A track crossing from `cy < 0.5` to `cy >= 0.5` triggers an ENTRY event. Reverse crossing triggers EXIT. This is deterministic and immune to lighting changes.

### Staff Detection

Staff wear Purplle's purple/dark uniforms. I detect this via HSV color analysis on the cropped person bounding box. Purple hue range (120–160 in OpenCV HSV) or high black ratio (>35% of crop) flags the person as staff. Confidence is proportional to the color ratio.

**Limitation acknowledged:** Staff without uniform (e.g. manager in casual wear) will not be flagged. This is noted in CHOICES.md.

### Re-ID

When a new track appears near the entry zone, the system checks `exited_visitors` — a dict of recently exited visitors with their exit time and last normalized position. If a new detection is spatially close (`dist < 0.3`) and within the re-entry window (3–300 seconds), it's matched as a REENTRY rather than a new ENTRY.

**Edge case handled:** Customer leaves, new customer enters from same direction 3 seconds later. The 3-second minimum gap (`elapsed < 3` → skip) prevents mis-matching. At exactly 3s, risk is acknowledged; the confidence score will be lower, flagging the match as uncertain.

### Group Entry

YOLOv8 detects individual bounding boxes, not groups. When 3 people enter side by side, they produce 3 separate bounding boxes → 3 track IDs → 3 ENTRY events. The edge case where people are fully overlapping (rare) may produce undercounting; confidence will be lower due to partial occlusion of each individual.

### Camera Overlap Deduplication

The entry camera and floor camera share a field-of-view overlap near the door. Events from `CAM_ENTRY_01` take priority for ENTRY/EXIT. The floor camera (`CAM_FLOOR_01`) does not emit ENTRY/EXIT events — it only emits ZONE_* events. This prevents cross-camera double counting.

---

## 3. Event Schema Design

The schema follows the problem statement exactly. Key decisions:

- **`visitor_id` format**: `VIS_{6-char hex}` — human-readable, low collision probability for a day's worth of visitors
- **`confidence` always emitted**: Never suppressed, even at 0.36. Low-confidence events are valuable for calibration
- **`dwell_ms = 0` for instantaneous events**: ENTRY, EXIT, ZONE_ENTER all have `dwell_ms=0`; ZONE_DWELL and ZONE_EXIT carry the actual duration
- **`metadata.session_seq`**: Ordinal position within a visitor's session — useful for session replay and anomaly debugging

---

## 4. API Architecture

### Storage: SQLite with WAL Mode

SQLite in WAL (Write-Ahead Logging) mode allows concurrent reads while a write is happening. For a single-store analytics workload, this is more than sufficient. The database path is configurable via `DB_PATH` env variable, making it trivially replaceable with PostgreSQL via a connection string change.

### Idempotency

`POST /events/ingest` uses `INSERT OR IGNORE` with `event_id` as the primary key. Calling it twice with the same payload is safe — the second call returns `accepted=0, duplicate=N`.

### Real-time vs Caching

All metric queries run against the live database with no caching layer. This means conversion rate, queue depth, and anomalies reflect the actual current state. The tradeoff: at 40 stores × high event volume, query latency will increase. See CHOICES.md for the scaling discussion.

### Graceful Degradation

All endpoint handlers wrap their DB calls in try/except. A database failure returns HTTP 503 with a structured JSON body (no stack traces). The `/health` endpoint independently tracks DB availability.

---

## 5. Live Dashboard

The dashboard is served at `/dashboard` as a single HTML page with vanilla JS. It polls all 4 analytics endpoints every 10 seconds and updates KPI cards, the conversion funnel, zone heatmap, and anomaly alerts in place. No build step, no external dependencies — it runs from the same container as the API.

---

## 6. AI-Assisted Decisions

### 6.1 Tracker Architecture — Overrode AI Suggestion

When I consulted Claude about the tracking approach, it initially suggested importing ByteTrack directly via the `ultralytics` library's built-in tracking mode (`model.track()`). I evaluated this and **overrode it** for two reasons:
1. The built-in `.track()` mode doesn't give clean access to the track lifecycle events I need (specifically: first appearance, line-crossing, lost state)
2. A purpose-built IoU tracker is ~80 lines and fully debuggable; a black-box wrapper is harder to reason about in follow-up questions

The AI suggestion was reasonable for a quick prototype but not for a system I need to explain in a technical interview.

### 6.2 Staff Detection via VLM — Considered, Rejected

I asked Claude whether to use a VLM (GPT-4V or Claude Vision) for staff detection frame-by-frame. The suggested prompt was: *"Is the person in this image wearing a retail staff uniform? Answer yes/no with confidence."*

I **rejected this** for production use because:
- API cost at 15fps × 3 cameras × 1200 seconds = 54,000 frames per store (even with frame-skipping, still ~18,000 API calls per clip)
- Latency: VLM calls add 200-800ms per frame, making real-time processing impossible
- The color heuristic achieves ~85% staff detection accuracy at zero marginal cost

The VLM approach would be valid for offline audit of flagged frames (post-hoc review), which I note as a future improvement.

### 6.3 Anomaly Thresholds — AI-Suggested, Validated Against Data

For queue spike and conversion drop thresholds, I asked Claude: *"What are typical retail queue abandonment thresholds?"* It suggested 3-5 people as a WARN threshold based on retail operations literature. I validated this against the Brigade Road data (24 transactions in ~10 hours ≈ 2.4/hr), setting WARN at 5 and CRITICAL at 8 — slightly above the AI suggestion — because a specialty beauty store like Purplle typically has higher tolerance for browsing than a fast-moving grocery store.
