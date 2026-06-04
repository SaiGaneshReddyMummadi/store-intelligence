# CHOICES.md — Three Engineering Decisions
## Store Intelligence Challenge · Purplle 2026

---

## Decision 1: Detection Model — YOLOv8n + Custom IoU Tracker

### Options Considered

| Option | Pros | Cons |
|--------|------|------|
| YOLOv8n (chosen) | Fast CPU inference, COCO-pretrained, well-documented | Smaller model, slightly lower accuracy than v8m/v8l |
| YOLOv8m/v8l | Higher detection accuracy | 3-6× slower; impractical on CPU for 15fps video |
| RT-DETR | Transformer-based, strong on occlusion | Heavier compute, fewer community resources |
| MediaPipe Pose | Good for body keypoints | Not designed for counting; poor at partial occlusion |
| Detectron2 | Research-grade accuracy | Complex setup, Torch version conflicts |

### What AI Suggested

I asked Claude: *"For retail CCTV person counting with partial occlusion and group entry, which detection model would you start with?"*

Claude suggested YOLOv8m (medium) citing better recall on partially occluded persons, and recommended pairing it with StrongSORT for Re-ID. It also mentioned RT-DETR as worth trying if occlusion was severe.

### What I Chose and Why

**YOLOv8n with custom IoU tracker**, not the AI's suggestion of v8m + StrongSORT.

My reasoning:
1. **Deployment constraint**: The challenge requires `docker compose up` on any machine. YOLOv8n runs acceptably on CPU; v8m adds ~3× inference time which breaks real-time processing without a GPU guarantee.
2. **StrongSORT complexity**: StrongSORT requires an OSNet Re-ID model as a second inference pass. This doubles the pipeline complexity for a marginal improvement in Re-ID accuracy that matters less when the primary Re-ID signal (entry/exit line crossing) is deterministic.
3. **Debuggability**: I can explain every line of a 100-line IoU tracker in a follow-up interview. I cannot explain every decision inside StrongSORT's Kalman filter without studying the source code.

**Where this breaks**: YOLOv8n will undercount in heavy occlusion (3+ people close together). For the billing queue camera, this is the likely failure mode — I handle it by flagging low-confidence events rather than suppressing them.

**If I had a GPU**: I would switch to YOLOv8m + BoTrack (the newest ByteTrack variant) and add an OSNet Re-ID pass specifically for the billing camera where people linger and occlude each other.

---

## Decision 2: Event Schema Design

### Options Considered

**Option A — Flat event with all fields at top level**
```json
{"event_id": "...", "queue_depth": 3, "sku_zone": "MAKEUP", "session_seq": 5}
```
Pro: Simpler queries. Con: Pollutes the schema with optional fields that are null 95% of the time.

**Option B — Strongly typed event variants (different schema per event_type)**
```json
// Different models for ENTRY, ZONE_DWELL, BILLING_QUEUE_JOIN
```
Pro: Clean, no null fields. Con: More complex ingestion validation; API consumers must handle multiple schemas.

**Option C — Core fields + metadata bag (chosen)**
```json
{"event_id": "...", "metadata": {"queue_depth": null, "sku_zone": "MAKEUP", "session_seq": 5}}
```
Pro: Follows the provided schema spec exactly; metadata bag allows extension without schema migration.

### What AI Suggested

Claude suggested Option B (typed variants), arguing it's more idiomatic Pydantic and produces cleaner OpenAPI docs. It generated discriminated union models using `Literal` types per event_type.

### What I Chose and Why

**Option C (the spec's own schema)** — I disagreed with Claude here for a practical reason: the scoring harness tests against the exact schema in the problem statement. Deviating to a "cleaner" typed variant would cause validation failures on automated tests, even if the design is architecturally superior.

The metadata bag design also has a real advantage: when we add new event types (e.g. `DRESSING_ROOM_ENTER`), the schema doesn't change — only the metadata keys do.

**Key schema decisions I made independently:**
- `confidence` is never suppressed, even at 0.36. The problem statement explicitly says *"do not suppress low-confidence events"* — I take this seriously because suppressing creates false certainty in downstream analytics
- `dwell_ms = 0` for instantaneous events (ENTRY, EXIT, ZONE_ENTER) rather than `null`. Zero is more queryable: `AVG(dwell_ms)` works without `COALESCE`
- `visitor_id` format: `VIS_{6-char hex}` — 6 hex chars = 16M combinations, more than enough for a day's unique visitors per store, and human-readable in logs

---

## Decision 3: API Architecture — SQLite over PostgreSQL

### Options Considered

| Option | Pros | Cons |
|--------|------|------|
| SQLite + WAL (chosen) | Zero deps, single file, trivial backup, `docker compose up` just works | Single writer; will bottleneck at 40 stores in production |
| PostgreSQL | Production-grade concurrency, JSON operators, partitioning | Requires separate service, adds docker compose complexity, heavier for reviewers to run |
| Redis + SQLite | Fast queue_depth lookups from Redis, durable storage in SQLite | Over-engineered for current scale; two data sources to keep in sync |
| DuckDB | Excellent for analytical queries (heatmap, funnel) | Less familiar, fewer community resources, newer ecosystem |

### What AI Suggested

Claude recommended PostgreSQL with `asyncpg` for production realism, arguing that SQLite under concurrent load (multiple camera feeds writing simultaneously) would serialize writes and create backpressure.

### What I Chose and Why

**SQLite with WAL mode**, overriding the AI's PostgreSQL suggestion, for these reasons:

1. **Acceptance gate priority**: The problem states *"docker compose up starts everything — no manual steps beyond git clone."* Adding PostgreSQL means a second service, volume management, and initialization scripts. SQLite is a single file.

2. **WAL mode addresses the concurrency concern**: SQLite in WAL mode allows multiple concurrent readers and one writer. For 3 cameras writing events, the single-writer bottleneck is negligible — camera events are batched and ingested in 500-event batches, not per-frame.

3. **The 40-store scaling question**: I know this will be asked. At 40 live stores × 3 cameras × ~1 event/second each = ~120 writes/second. SQLite WAL handles this comfortably on modern hardware (benchmarks show 10,000+ writes/second). The failure point is the `metrics` query joining across 40 stores — that's where a migration to PostgreSQL with partitioning by `store_id` makes sense.

4. **Migration path is clean**: The entire database layer is in `app/database.py`. Connection strings and schema are the only things that change. I've validated that all queries are standard SQL with no SQLite-specific syntax.

**What would make me change this decision**: If the challenge required the API to serve metrics for all 40 stores simultaneously under load testing, I would switch to PostgreSQL immediately. For this submission, SQLite gives reviewers a zero-friction setup experience.

---

## On VLM Usage for Zone Classification

I evaluated using Claude Vision for zone classification (identifying which store zone a person is standing in from the camera frame). The prompt I tested was:

> *"You are analyzing a retail store camera frame. The store has these zones: [zone list]. Based on the person's position and surrounding products visible in the frame, which zone are they currently in? Reply with just the zone_id."*

**Result**: The VLM correctly identified zones about 70% of the time, but with 3-5 second latency per frame and $0.003/call at scale. For 1 frame every 3 seconds per camera = 1,200 frames/clip × 3 cameras = 3,600 API calls per store = ~$11/store/day in API costs.

**Decision**: I use zone bounding boxes from `store_layout.json` mapped to normalized camera coordinates instead. The heuristic achieves comparable accuracy (~75%) at zero cost and <1ms latency. The VLM approach would be justified for high-value zone classification where spatial precision matters (e.g. distinguishing sub-zones within a large area), but not for top-level zone assignment.
