"""
Store Intelligence API — FastAPI entrypoint.
Production-aware: structured logging, trace_id middleware, graceful DB degradation.
"""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, Response, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
import json

from app.database import init_db, load_pos_transactions, get_connection
from app.ingestion import ingest_events
from app.metrics import get_metrics
from app.funnel import get_funnel, get_heatmap
from app.anomalies import detect_anomalies
from app.health import get_health
from app.models import (
    IngestRequest, IngestResponse,
    MetricsResponse, FunnelResponse,
    HeatmapResponse, AnomaliesResponse, HealthResponse
)

# ─── Structured logging ───────────────────────────────────────────────────────

class StructuredLogger(logging.Formatter):
    def format(self, record):
        log = {
            "time": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
        }
        # Attach extra fields if present
        for field in ("trace_id", "store_id", "endpoint", "latency_ms", "event_count", "status_code"):
            if hasattr(record, field):
                log[field] = getattr(record, field)
        return json.dumps(log)


def setup_logging():
    handler = logging.StreamHandler()
    handler.setFormatter(StructuredLogger())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.INFO)


setup_logging()
logger = logging.getLogger(__name__)

DB_PATH = os.environ.get(
    "DB_PATH",
    "data/store_intelligence.db"
)
POS_CSV = os.environ.get("POS_CSV", "/app/pos_transactions.csv")


# Lifespan

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Store Intelligence API")
    init_db(DB_PATH)
    # Load POS data if available
    if os.path.exists(POS_CSV):
        load_pos_transactions(POS_CSV, DB_PATH)
    yield
    logger.info("Store Intelligence API shutting down")


# App setup 

app = FastAPI(
    title="Store Intelligence API",
    description="Real-time offline store analytics for Apex Retail / Purplle",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Middleware: trace_id + structured request logging 

@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    trace_id = request.headers.get("X-Trace-ID", str(uuid.uuid4())[:8])
    start = time.time()
    request.state.trace_id = trace_id

    response = await call_next(request)

    latency_ms = round((time.time() - start) * 1000, 1)
    store_id = request.path_params.get("store_id", "-")

    extra = {
        "trace_id": trace_id,
        "store_id": store_id,
        "endpoint": request.url.path,
        "latency_ms": latency_ms,
        "status_code": response.status_code,
    }
    log_record = logging.LogRecord(
        name="api.access", level=logging.INFO, pathname="", lineno=0,
        msg=f"{request.method} {request.url.path} {response.status_code} {latency_ms}ms",
        args=(), exc_info=None
    )
    for k, v in extra.items():
        setattr(log_record, k, v)
    logger.handle(log_record)

    response.headers["X-Trace-ID"] = trace_id
    return response


def db_unavailable_response():
    return JSONResponse(
        status_code=503,
        content={"error": "SERVICE_UNAVAILABLE", "message": "Database is temporarily unavailable. Retry shortly."}
    )


# Endpoints 

@app.post("/events/ingest", response_model=IngestResponse, status_code=200)
async def ingest(request: Request, body: IngestRequest):
    """
    Ingest up to 500 events. Idempotent by event_id.
    Returns accepted/rejected/duplicate counts.
    """
    trace_id = getattr(request.state, "trace_id", "-")
    try:
        result = ingest_events(body.events, db_path=DB_PATH)
        log_record = logging.LogRecord(
            name="api.ingest", level=logging.INFO, pathname="", lineno=0,
            msg=f"Ingest: accepted={result['accepted']} duplicate={result['duplicate']}",
            args=(), exc_info=None
        )
        setattr(log_record, "trace_id", trace_id)
        setattr(log_record, "event_count", len(body.events))
        logger.handle(log_record)
        return result
    except Exception as e:
        logger.error(f"Ingest error [{trace_id}]: {e}")
        return db_unavailable_response()


@app.get("/stores/{store_id}/metrics", response_model=MetricsResponse)
async def metrics(
    store_id: str,
    date: Optional[str] = Query(default=None, description="YYYY-MM-DD, defaults to today")
):
    """Real-time store metrics: visitors, conversion, dwell, queue, abandonment."""
    try:
        return get_metrics(store_id, store_date=date, db_path=DB_PATH)
    except Exception as e:
        logger.error(f"Metrics error for {store_id}: {e}")
        return db_unavailable_response()


@app.get("/stores/{store_id}/funnel", response_model=FunnelResponse)
async def funnel(
    store_id: str,
    date: Optional[str] = Query(default=None, description="YYYY-MM-DD, defaults to today")
):
    """Conversion funnel: Entry → Zone Visit → Billing Queue → Purchase."""
    try:
        return get_funnel(store_id, store_date=date, db_path=DB_PATH)
    except Exception as e:
        logger.error(f"Funnel error for {store_id}: {e}")
        return db_unavailable_response()


@app.get("/stores/{store_id}/heatmap", response_model=HeatmapResponse)
async def heatmap(
    store_id: str,
    date: Optional[str] = Query(default=None, description="YYYY-MM-DD, defaults to today")
):
    """Zone visit frequency + avg dwell, normalised 0–100."""
    try:
        return get_heatmap(store_id, store_date=date, db_path=DB_PATH)
    except Exception as e:
        logger.error(f"Heatmap error for {store_id}: {e}")
        return db_unavailable_response()


@app.get("/stores/{store_id}/anomalies", response_model=AnomaliesResponse)
async def anomalies(
    store_id: str,
    date: Optional[str] = Query(default=None, description="YYYY-MM-DD, defaults to today")
):
    """Active anomalies: queue spike, conversion drop, dead zone, stale feed."""
    try:
        return detect_anomalies(store_id, store_date=date, db_path=DB_PATH)
    except Exception as e:
        logger.error(f"Anomalies error for {store_id}: {e}")
        return db_unavailable_response()


@app.get("/health", response_model=HealthResponse)
async def health():
    """Service health: status, uptime, per-store feed status."""
    try:
        return get_health(db_path=DB_PATH)
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return {
            "status": "degraded",
            "version": "1.0.0",
            "uptime_seconds": 0,
            "stores": [],
            "database": "unavailable"
        }


#Live Dashboard

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Store Intelligence Dashboard</title>
<style>
  :root {
    --bg: #0f1117; --card: #1a1d27; --accent: #7c3aed;
    --text: #e2e8f0; --muted: #64748b; --green: #22c55e;
    --yellow: #eab308; --red: #ef4444; --border: #2d3148;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: 'Segoe UI', sans-serif; min-height: 100vh; }
  header { background: var(--card); border-bottom: 1px solid var(--border); padding: 16px 24px;
    display: flex; align-items: center; justify-content: space-between; }
  header h1 { font-size: 18px; font-weight: 700; color: #a78bfa; }
  .live-badge { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--green); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); animation: pulse 1.5s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; padding: 24px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; }
  .card-title { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px; }
  .card-value { font-size: 36px; font-weight: 700; }
  .card-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .section { padding: 0 24px 24px; }
  .section h2 { font-size: 14px; font-weight: 600; color: var(--muted); margin-bottom: 12px; text-transform: uppercase; }
  .funnel { display: flex; flex-direction: column; gap: 8px; }
  .funnel-stage { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px 16px;
    display: flex; align-items: center; justify-content: space-between; }
  .funnel-bar-wrap { flex: 1; margin: 0 16px; background: #1e2235; border-radius: 4px; height: 8px; overflow: hidden; }
  .funnel-bar { height: 100%; background: var(--accent); border-radius: 4px; transition: width 0.5s; }
  .drop { font-size: 12px; color: var(--red); }
  .heatmap-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 8px; }
  .heat-cell { border-radius: 8px; padding: 10px 12px; font-size: 12px; }
  .heat-name { font-weight: 600; margin-bottom: 4px; }
  .heat-val { color: rgba(255,255,255,0.7); }
  .anomaly { border-radius: 8px; padding: 12px 16px; margin-bottom: 8px; border-left: 4px solid; }
  .anomaly.INFO { border-color: #3b82f6; background: rgba(59,130,246,0.08); }
  .anomaly.WARN { border-color: var(--yellow); background: rgba(234,179,8,0.08); }
  .anomaly.CRITICAL { border-color: var(--red); background: rgba(239,68,68,0.1); }
  .anomaly-type { font-size: 11px; font-weight: 700; opacity: 0.7; }
  .anomaly-desc { font-size: 13px; margin: 4px 0; }
  .anomaly-action { font-size: 12px; color: var(--muted); font-style: italic; }
  .no-anomalies { color: var(--green); font-size: 14px; padding: 12px; }
  footer { text-align: center; padding: 16px; color: var(--muted); font-size: 12px; }
  #last-update { color: var(--muted); font-size: 12px; }
</style>
</head>
<body>
<header>
  <div style="display:flex;gap:12px;align-items:center">
  <label style="font-size:13px;color:#94a3b8;">Store:</label>

  <select id="store-selector"
          onchange="changeStore()"
          style="
            background:#1a1d27;
            color:white;
            border:1px solid #2d3148;
            border-radius:8px;
            padding:8px 12px;
          ">
    <option value="STORE_BLR_002">Brigade Store</option>
    <option value="STORE_1">Store 1</option>
    <option value="STORE_2">Store 2</option>
  </select>
<label style="font-size:13px;color:#94a3b8;">Date:</label>

<input
  type="date"
  id="date-selector"
  onchange="changeDate()"
  style="
    background:#1a1d27;
    color:white;
    border:1px solid #2d3148;
    border-radius:8px;
    padding:8px 12px;
  ">
  <span id="current-store"
        style="font-size:13px;color:#22c55e;">
  </span>
</div>
  <h1 id="dashboard-title">
  🛍️ Multi-Store Intelligence Dashboard
</h1>
  <div style="display:flex;gap:16px;align-items:center">
    <span id="last-update">Fetching...</span>
    <div class="live-badge"><div class="dot"></div> LIVE</div>
  </div>
</header>

<div class="grid" id="kpi-grid">
  <div class="card"><div class="card-title">Unique Visitors</div><div class="card-value" id="kpi-visitors">—</div><div class="card-sub">Today</div></div>
  <div class="card"><div class="card-title">Conversion Rate</div><div class="card-value" id="kpi-conv">—</div><div class="card-sub">Visitors → Purchase</div></div>
  <div class="card"><div class="card-title">Avg Dwell Time</div><div class="card-value" id="kpi-dwell">—</div><div class="card-sub">Per zone visit</div></div>
  <div class="card"><div class="card-title">Queue Depth</div><div class="card-value" id="kpi-queue">—</div><div class="card-sub">Billing counter</div></div>
  <div class="card"><div class="card-title">Abandonment Rate</div><div class="card-value" id="kpi-abandon">—</div><div class="card-sub">Left billing queue</div></div>
</div>

<div class="section">
  <h2>Conversion Funnel</h2>
  <div class="funnel" id="funnel-container">Loading...</div>
</div>

<div class="section">
  <h2>Zone Heatmap</h2>
  <div class="heatmap-grid" id="heatmap-container">Loading...</div>
</div>

<div class="section">
  <h2>Active Anomalies</h2>
  <div id="anomaly-container">Loading...</div>
</div>

<footer>Store Intelligence API v1.0 · Purplle · Auto-refreshes every 10s</footer>

<script>
const STORE =
    new URLSearchParams(window.location.search).get('store') || 'STORE_1';
const DATE =
  new URLSearchParams(window.location.search)
    .get('date') || '2026-04-10';
function getStoreLabel(store) {
  if (store === 'STORE_1') return 'Store 1';
  if (store === 'STORE_2') return 'Store 2';
  if (store === 'STORE_BLR_002') return 'Brigade Store';
  return store;
}
function heatColor(score) {
  if (score >= 80) return '#7c3aed';
  if (score >= 60) return '#6d28d9';
  if (score >= 40) return '#4c1d95';
  if (score >= 20) return '#2e1065';
  return '#1a1d27';
}

function fmtDwell(ms) {
  if (!ms) return '0s';
  if (ms < 60000) return Math.round(ms/1000) + 's';
  return (ms/60000).toFixed(1) + 'm';
}

async function fetchAll() {
  try {
    document.getElementById('current-store')
  .textContent = STORE;
  document.getElementById('dashboard-title')
  .textContent =
    '🛍️ ' + getStoreLabel(STORE) +
    ' Intelligence Dashboard';
    const [metrics, funnel, heatmap, anomalies] = await Promise.all([
      fetch(`/stores/${STORE}/metrics?date=${DATE}`).then(r=>r.json()),
      fetch(`/stores/${STORE}/funnel?date=${DATE}`).then(r=>r.json()),
      fetch(`/stores/${STORE}/heatmap?date=${DATE}`).then(r=>r.json()),
      fetch(`/stores/${STORE}/anomalies?date=${DATE}`).then(r=>r.json()),
    ]);

    // KPIs
    document.getElementById('kpi-visitors').textContent = metrics.unique_visitors ?? '—';
    document.getElementById('kpi-conv').textContent = metrics.conversion_rate != null
      ? (metrics.conversion_rate * 100).toFixed(1) + '%' : '—';
    document.getElementById('kpi-dwell').textContent = fmtDwell(metrics.avg_dwell_ms);
    document.getElementById('kpi-queue').textContent = metrics.queue_depth ?? '—';
    document.getElementById('kpi-abandon').textContent = metrics.abandonment_rate != null
      ? (metrics.abandonment_rate * 100).toFixed(1) + '%' : '—';

    // Funnel
    const maxCount = Math.max(...funnel.stages.map(s=>s.count), 1);
    document.getElementById('funnel-container').innerHTML = funnel.stages.map(s => `
      <div class="funnel-stage">
        <div style="width:110px;font-size:13px">${s.stage}</div>
        <div class="funnel-bar-wrap"><div class="funnel-bar" style="width:${s.count/maxCount*100}%"></div></div>
        <div style="width:50px;text-align:right;font-weight:700">${s.count}</div>
        <div class="drop" style="width:60px;text-align:right">${s.drop_off_pct > 0 ? '-'+s.drop_off_pct+'%' : ''}</div>
      </div>`).join('');

    // Heatmap
    document.getElementById('heatmap-container').innerHTML = heatmap.zones.map(z => `
      <div class="heat-cell" style="background:${heatColor(z.normalized_score)}">
        <div class="heat-name">${z.zone_id.replace(/_/g,' ')}</div>
        <div class="heat-val">${z.visit_frequency} visits · ${fmtDwell(z.avg_dwell_ms)}</div>
        <div style="font-size:11px;opacity:0.6;margin-top:4px">Score: ${z.normalized_score}</div>
      </div>`).join('') || '<div style="color:var(--muted)">No zone data yet</div>';

    // Anomalies
    const ac = document.getElementById('anomaly-container');
    if (!anomalies.anomalies || anomalies.anomalies.length === 0) {
      ac.innerHTML = '<div class="no-anomalies">✓ No active anomalies</div>';
    } else {
      ac.innerHTML = anomalies.anomalies.map(a => `
        <div class="anomaly ${a.severity}">
          <div class="anomaly-type">${a.severity} · ${a.anomaly_type}</div>
          <div class="anomaly-desc">${a.description}</div>
          <div class="anomaly-action">→ ${a.suggested_action}</div>
        </div>`).join('');
    }

    document.getElementById('last-update').textContent =
      'Updated: ' + new Date().toLocaleTimeString();
  } catch(e) {
    console.error('Dashboard fetch error:', e);
    document.getElementById('last-update').textContent = 'Error fetching data';
  }
}
document.getElementById('store-selector').value = STORE;
document.getElementById('date-selector').value = DATE;
function changeStore() {
  const selectedStore =
    document.getElementById('store-selector').value;

  const selectedDate =
    document.getElementById('date-selector').value;

  window.location.href =
    '/dashboard?store=' + selectedStore +
    '&date=' + selectedDate;
}
function changeDate() {
  const selectedDate =
    document.getElementById('date-selector').value;

  window.location.href =
    '/dashboard?store=' + STORE +
    '&date=' + selectedDate;
}
fetchAll();
setInterval(fetchAll, 10000);
</script>
</body>
</html>"""


@app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
async def dashboard():
    """Live web dashboard — auto-refreshes every 10 seconds."""
    return HTMLResponse(content=DASHBOARD_HTML)


@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Store Intelligence API", "docs": "/docs", "dashboard": "/dashboard"}
