# Store Intelligence API
**Purplle Tech Challenge 2026**

AI-powered multi-store retail analytics platform that processes CCTV footage and POS data to generate visitor tracking, zone analytics, conversion funnels, heatmaps, anomaly detection, and real-time operational insights.

---

## Quick Start (5 Commands)

```bash
# 1. Clone the repository
git clone <your-repo-url> store-intelligence && cd store-intelligence

# 2. Copy your data files (POS transactions, store layout)
#    pos_transactions.csv and store_layout.json are included in this repo

# 3. Start the API
docker compose up --build -d

# 4. Run the detection pipeline (generates events from clips or simulation)
SIMULATE=true docker compose --profile pipeline up pipeline

# 5. View the live dashboard
open http://localhost:8000/dashboard
```

The API is available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

---

## Running the Detection Pipeline Against Real Video Clips

If you have CCTV clips, place them in a `clips/` folder and run:

```bash
# With real video clips
VIDEO_DIR=./clips SIMULATE=false \
  docker compose --profile pipeline run pipeline

# Or directly (without Docker):
cd pipeline
python detect.py \
  --video ../clips/store_blr002_entry.mp4 \
  --camera CAM_ENTRY_01 \
  --store STORE_BLR_002 \
  --clip-start 2026-04-10T11:00:00Z \
  --output ../output/events.jsonl \
  --layout ../store_layout.json \
  --pos ../pos_transactions.csv
```

Events are written to `output/events.jsonl` (one JSON event per line).

### Processing All 3 Cameras

```bash
cd pipeline && bash run.sh
# Processes entry, floor, and billing cameras in sequence
# Automatically ingests events into the API if it's running
```

### Simulation Mode (No Video Required)

If you don't have the video clips, the pipeline generates realistic events from the POS transaction data:

```bash
python pipeline/detect.py --simulate \
  --output output/events.jsonl \
  --layout store_layout.json \
  --pos pos_transactions.csv
```

This creates ~300 events covering 38 visitors, 24 POS transactions, zone visits, and billing interactions for 2026-04-10.

---

## Ingesting Events into the API

```bash
# Ingest the generated events file
python - <<'EOF'
import json, requests

events = [json.loads(line) for line in open("output/events.jsonl") if line.strip()]
# Batch in 500s
for i in range(0, len(events), 500):
    batch = events[i:i+500]
    resp = requests.post("http://localhost:8000/events/ingest", json={"events": batch})
    print(f"Batch {i//500 + 1}: {resp.json()}")
EOF
```

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/events/ingest` | POST | Ingest up to 500 events. Idempotent by `event_id`. |
| `/stores/{id}/metrics` | GET | Unique visitors, conversion rate, avg dwell, queue depth |
| `/stores/{id}/funnel` | GET | Entry → Zone → Billing → Purchase with drop-off % |
| `/stores/{id}/heatmap` | GET | Zone visit frequency + dwell, normalised 0–100 |
| `/stores/{id}/anomalies` | GET | Queue spikes, conversion drops, dead zones, stale feeds |
| `/health` | GET | Service status, DB connection, feed lag per store |
| `/dashboard` | GET | Live web dashboard (auto-refresh 10s) |

### Example Requests

```bash
# Store metrics for April 10, 2026
curl "http://localhost:8000/stores/STORE_BLR_002/metrics?date=2026-04-10"

# Conversion funnel
curl "http://localhost:8000/stores/STORE_BLR_002/funnel?date=2026-04-10"

# Zone heatmap
curl "http://localhost:8000/stores/STORE_BLR_002/heatmap?date=2026-04-10"

# Active anomalies
curl "http://localhost:8000/stores/STORE_BLR_002/anomalies?date=2026-04-10"

# Health check
curl "http://localhost:8000/health"

# Ingest a single test event
curl -X POST "http://localhost:8000/events/ingest" \
  -H "Content-Type: application/json" \
  -d '{"events": [{
    "event_id": "550e8400-e29b-41d4-a716-446655440000",
    "store_id": "STORE_BLR_002",
    "camera_id": "CAM_ENTRY_01",
    "visitor_id": "VIS_abc123",
    "event_type": "ENTRY",
    "timestamp": "2026-04-10T12:00:00Z",
    "zone_id": null,
    "dwell_ms": 0,
    "is_staff": false,
    "confidence": 0.92,
    "metadata": {"queue_depth": null, "sku_zone": null, "session_seq": 1}
  }]}'
```

---

## Running Tests

```bash
# Install test dependencies
pip install -r requirements.txt

# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=app --cov-report=term-missing

# Run specific test files
pytest tests/test_pipeline.py -v
pytest tests/test_metrics.py -v
pytest tests/test_anomalies.py -v
```

---

## Project Structure

```
store-intelligence/
├── pipeline/
│   ├── detect.py          # Main detection + tracking (YOLOv8 + IoU tracker)
│   ├── tracker.py         # Multi-object tracker with Re-ID
│   ├── emit.py            # Event schema builder
│   └── run.sh             # One-command pipeline runner
├── app/
│   ├── main.py            # FastAPI entrypoint + live dashboard
│   ├── models.py          # Pydantic schemas (event, metrics, funnel, anomalies)
│   ├── database.py        # SQLite setup + connection management
│   ├── ingestion.py       # Event ingest + deduplication
│   ├── metrics.py         # Real-time metric computation
│   ├── funnel.py          # Conversion funnel + heatmap
│   ├── anomalies.py       # Anomaly detection
│   └── health.py          # Service health
├── tests/
│   ├── conftest.py
│   ├── test_pipeline.py   # Schema, staff, re-entry, group entry tests
│   ├── test_metrics.py    # API endpoint tests with isolated DB
│   └── test_anomalies.py  # Anomaly detection tests
├── docs/
│   ├── DESIGN.md          # Architecture + AI-Assisted Decisions
│   └── CHOICES.md         # 3 key decisions with full reasoning
├── store_layout.json      # Brigade Road zone definitions (from xlsx)
├── pos_transactions.csv   # April 10, 2026 POS data
├── Dockerfile             # API service
├── Dockerfile.pipeline    # Detection pipeline service
├── docker-compose.yml
├── requirements.txt       # API dependencies
├── requirements-pipeline.txt  # CV pipeline dependencies
└── README.md
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DB_PATH` | `/data/store_intelligence.db` | SQLite database path |
| `POS_CSV` | `/app/pos_transactions.csv` | POS transactions file |
| `YOLO_MODEL` | `yolov8n.pt` | YOLO model variant |
| `FRAME_SKIP` | `3` | Process every Nth frame (3 = 5fps from 15fps) |
| `SIMULATE` | `true` | Use simulation mode (no video clips required) |
| `API_URL` | `http://localhost:8000` | API URL for pipeline ingest |

---

## Live Dashboard

## Live Dashboard

Visit:

http://localhost:8000/dashboard

### Dashboard Features

- Multi-store support
- Dynamic store selection
- Dynamic date selection
- Auto-refresh every 10 seconds
- Real-time KPI monitoring
- Conversion funnel visualization
- Zone heatmap analytics
- Active anomaly monitoring

### Supported Stores

| Store ID | Display Name |
|-----------|-------------|
| STORE_BLR_002 | Brigade Store |
| STORE_1 | Store 1 |
| STORE_2 | Store 2 |

### Dashboard URL Examples

```bash
http://localhost:8000/dashboard

---

## Data Sources

The system is pre-loaded with real data from Brigade Road, Bangalore (April 10, 2026):
- **24 POS transactions** totalling ₹44,920 GMV
- **21 unique customers** across transactions
- **Store open**: 11:00 AM — 10:00 PM IST
- **Categories**: Sheet Masks, Lipstick, Foundation, Skincare, Makeup tools

---

## Features Implemented

### Computer Vision Pipeline

- Person detection using YOLOv8
- Multi-object tracking
- Visitor identification
- Entry detection
- Exit detection
- Zone entry and exit detection
- Dwell time computation
- Staff filtering heuristics

### Analytics Engine

- Real-time visitor analytics
- Conversion funnel computation
- Zone heatmap generation
- Queue depth monitoring
- Billing abandonment tracking
- Store-level KPI aggregation

### Monitoring & Reliability

- Structured JSON logging
- Request trace IDs
- Health monitoring
- Feed status tracking
- Graceful database degradation handling
- Idempotent event ingestion

### Dashboard

- Multi-store dashboard
- Store selector
- Date selector
- Auto-refresh every 10 seconds
- KPI visualization
- Funnel visualization
- Heatmap visualization
- Anomaly monitoring

### Deployment

- Dockerized API
- Dockerized pipeline
- SQLite persistence
- FastAPI REST services
- OpenAPI documentation

---

## Architecture Decisions

See `docs/DESIGN.md` for the full architecture overview and AI-assisted decision log.
See `docs/CHOICES.md` for the three key engineering decisions with trade-off reasoning.
