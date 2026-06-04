#!/bin/bash
# run.sh — One command to process all clips and generate events
# Usage: ./run.sh [--simulate] [--video-dir /path/to/clips]

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
VIDEO_DIR="${VIDEO_DIR:-$ROOT_DIR/clips}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/output}"
SIMULATE="${SIMULATE:-false}"

mkdir -p "$OUTPUT_DIR"

echo "=== Store Intelligence Detection Pipeline ==="
echo "Store: STORE_BLR_002 (Brigade Road, Bangalore)"
echo "Output: $OUTPUT_DIR/events.jsonl"
echo ""

# Clear previous output
> "$OUTPUT_DIR/events.jsonl"

run_camera() {
    local VIDEO="$1"
    local CAMERA="$2"
    local CLIP_START="$3"
    local FLAGS="$4"

    if [ "$SIMULATE" = "true" ] || [ ! -f "$VIDEO" ]; then
        FLAGS="$FLAGS --simulate"
        echo "  [SIM] $CAMERA"
    else
        echo "  [VID] $CAMERA <- $VIDEO"
    fi

    python3 "$SCRIPT_DIR/detect.py" \
        --video "$VIDEO" \
        --camera "$CAMERA" \
        --store "STORE_BLR_002" \
        --clip-start "$CLIP_START" \
        --output "$OUTPUT_DIR/events.jsonl" \
        --layout "$ROOT_DIR/store_layout.json" \
        --pos "$ROOT_DIR/pos_transactions.csv" \
        $FLAGS
}

echo "--- Processing Brigade Road store cameras ---"

if [ "$SIMULATE" = "true" ] || [ ! -d "$VIDEO_DIR" ]; then
    echo "Running in simulation mode (no video clips required)"
    python3 "$SCRIPT_DIR/detect.py" \
        --simulate \
        --store "STORE_BLR_002" \
        --output "$OUTPUT_DIR/events.jsonl" \
        --layout "$ROOT_DIR/store_layout.json" \
        --pos "$ROOT_DIR/pos_transactions.csv"
else
    # Entry camera
    run_camera "$VIDEO_DIR/store_blr002_entry.mp4" "CAM_ENTRY_01" "2026-04-10T11:00:00Z"
    # Main floor camera
    run_camera "$VIDEO_DIR/store_blr002_floor.mp4" "CAM_FLOOR_01" "2026-04-10T11:00:00Z"
    # Billing camera
    run_camera "$VIDEO_DIR/store_blr002_billing.mp4" "CAM_BILLING_01" "2026-04-10T11:00:00Z"
fi

echo ""
echo "--- Events generated ---"
EVENT_COUNT=$(wc -l < "$OUTPUT_DIR/events.jsonl" || echo 0)
echo "Total events: $EVENT_COUNT"
echo "Output: $OUTPUT_DIR/events.jsonl"
echo ""
echo "--- Ingesting into API ---"

API_URL="${API_URL:-http://localhost:8000}"
MAX_WAIT=30
WAIT=0
echo "Waiting for API at $API_URL..."
until curl -sf "$API_URL/health" > /dev/null 2>&1; do
    sleep 2
    WAIT=$((WAIT+2))
    if [ $WAIT -ge $MAX_WAIT ]; then
        echo "API not ready, skipping ingest. Start it with: docker compose up"
        exit 0
    fi
done

echo "API ready. Ingesting events..."
python3 - <<'PYEOF'
import json, sys, requests, os

output_dir = os.environ.get("OUTPUT_DIR", "../output")
api_url = os.environ.get("API_URL", "http://localhost:8000")
events_file = f"{output_dir}/events.jsonl"

events = []
with open(events_file) as f:
    for line in f:
        line = line.strip()
        if line:
            events.append(json.loads(line))

BATCH_SIZE = 500
ingested = 0
for i in range(0, len(events), BATCH_SIZE):
    batch = events[i:i+BATCH_SIZE]
    resp = requests.post(f"{api_url}/events/ingest", json={"events": batch}, timeout=30)
    if resp.status_code == 200:
        ingested += len(batch)
    else:
        print(f"Batch {i//BATCH_SIZE} failed: {resp.status_code} {resp.text[:200]}")

print(f"Ingested {ingested}/{len(events)} events")
PYEOF

echo ""
echo "=== Pipeline complete ==="
echo "API metrics: $API_URL/stores/STORE_BLR_002/metrics"
echo "Dashboard:   $API_URL/dashboard"
