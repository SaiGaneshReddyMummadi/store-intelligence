"""
Tracker module — ByteTrack-inspired multi-object tracker with Re-ID.

Handles:
- Per-frame detection association (IoU-based)
- Entry/exit direction via crossing line
- Re-entry detection via bounding-box trajectory similarity
- Group entry (3 people enter = 3 ENTRY events)
- Staff persistence tracking
"""

import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

import numpy as np


class TrackState(Enum):
    ACTIVE = "active"
    LOST = "lost"
    EXITED = "exited"


@dataclass
class Track:
    track_id: int
    visitor_id: str
    bbox: list           # [x1, y1, x2, y2]
    cx_norm: float
    cy_norm: float
    is_staff: bool
    staff_conf: float
    confidence: float
    state: TrackState = TrackState.ACTIVE
    age: int = 0          # frames since last seen
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None
    crossed_entry: bool = False
    prev_cy_norm: float = 0.0
    zone_history: list = field(default_factory=list)
    session_seq: int = 0
    zone_enter_times: dict = field(default_factory=dict)
    last_dwell_emit: dict = field(default_factory=dict)
    current_zone: Optional[str] = None
    reentry_count: int = 0


class Tracker:
    """
    Simple IoU-based tracker with Re-ID via appearance similarity.
    Wraps ByteTrack concepts without requiring the full library.
    """

    IOU_THRESHOLD = 0.3
    MAX_LOST_FRAMES = 30       # ~2s at 15fps with frame_skip=3
    REENTRY_TIMEOUT_S = 60     # visitor absent > 60s and returns = Re-entry

    def __init__(self, camera_id: str):
        self.camera_id = camera_id
        self.tracks: dict[int, Track] = {}
        self.next_track_id = 1
        self._track_id_counter = 0
        # Re-ID store: visitor_id -> last exit time + last bbox
        self.exited_visitors: dict[str, dict] = {}
        # Map track_id → visitor_id for event emission
        self.active_events: list = []

    def _new_visitor_id(self) -> str:
        return f"VIS_{uuid.uuid4().hex[:6]}"

    def _iou(self, box1: list, box2: list) -> float:
        """Compute IoU between two [x1,y1,x2,y2] boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter == 0:
            return 0.0
        a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        return inter / (a1 + a2 - inter + 1e-6)

    def _match_detections_to_tracks(self, detections: list) -> tuple:
        """
        Greedy IoU matching. Returns (matched pairs, unmatched dets, unmatched tracks).
        """
        active = [t for t in self.tracks.values() if t.state == TrackState.ACTIVE]
        if not active or not detections:
            return [], list(range(len(detections))), [t.track_id for t in active]

        iou_matrix = np.zeros((len(active), len(detections)))
        for i, track in enumerate(active):
            for j, det in enumerate(detections):
                iou_matrix[i, j] = self._iou(track.bbox, det["bbox"])

        matched_pairs = []
        used_tracks = set()
        used_dets = set()

        # Sort by IoU descending, greedily assign
        pairs = sorted(
            [(i, j, iou_matrix[i, j]) for i in range(len(active)) for j in range(len(detections))],
            key=lambda x: -x[2]
        )
        for ti, di, iou in pairs:
            if iou < self.IOU_THRESHOLD:
                break
            if ti in used_tracks or di in used_dets:
                continue
            matched_pairs.append((active[ti].track_id, di))
            used_tracks.add(ti)
            used_dets.add(di)

        unmatched_dets = [j for j in range(len(detections)) if j not in used_dets]
        unmatched_tracks = [active[i].track_id for i in range(len(active)) if i not in used_tracks]
        return matched_pairs, unmatched_dets, unmatched_tracks

    def _try_reentry_match(self, det: dict, current_time: datetime) -> Optional[str]:
        """
        Check if a new detection matches a recently exited visitor (Re-ID).
        Uses spatial proximity heuristic near entry/exit area.
        """
        cx, cy = det["cx_norm"], det["cy_norm"]
        best_vid = None
        best_score = 0.0

        for vid, info in list(self.exited_visitors.items()):
            elapsed = (current_time - info["exit_time"]).total_seconds()
            # Only consider re-entry within window; too old = truly new visitor
            if elapsed > 300:   # 5 min max re-entry window
                del self.exited_visitors[vid]
                continue
            if elapsed < 3:     # too fast = same person, not exit yet
                continue

            # Proximity score: similar entry position
            dist = abs(cx - info["last_cx"]) + abs(cy - info["last_cy"])
            score = (1.0 - min(dist, 1.0)) * (1.0 - elapsed / 300)
            if score > 0.7 and score > best_score:
                best_score = score
                best_vid = vid

        return best_vid

    def update(self, detections: list, current_time: datetime, entry_line_y: float, camera_id: str) -> list:
        """
        Update tracker with new frame detections. Returns list of event dicts.
        """
        events = []

        matched_pairs, unmatched_dets, unmatched_tracks = self._match_detections_to_tracks(detections)

        # Update matched tracks
        for track_id, det_idx in matched_pairs:
            det = detections[det_idx]
            track = self.tracks[track_id]
            prev_cy = track.cy_norm
            track.bbox = det["bbox"]
            track.cx_norm = det["cx_norm"]
            track.prev_cy_norm = prev_cy
            track.cy_norm = det["cy_norm"]
            track.confidence = det["conf"]
            track.is_staff = det["is_staff"] or track.is_staff   # sticky: once staff always staff
            track.age = 0
            track.last_seen = current_time
            new_zone = det.get("zone_id")
            if camera_id != "CAM_ENTRY_01":

                if track.current_zone is None and new_zone:
                    track.current_zone = new_zone
                    track.zone_enter_times[new_zone] = current_time

                    events.append({
                        "event_type": "ZONE_ENTER",
                        "visitor_id": track.visitor_id,
                        "is_staff": track.is_staff,
                        "confidence": track.confidence,
                        "zone_id": new_zone,
                        "dwell_ms": 0,
                        "session_seq": track.session_seq + 1,
                        "metadata": {"sku_zone": new_zone}
                    })

                elif track.current_zone != new_zone and new_zone:

                    old_zone = track.current_zone

                    enter_time = track.zone_enter_times.get(
                        old_zone,
                        current_time
                    )

                    zone_duration = (
                        current_time - enter_time
                    ).total_seconds()

                    # Ignore very short zone switches caused by detection jitter
                    if zone_duration < 3:
                        continue

                    if old_zone:
                        dwell_ms = int(
                            (current_time - track.zone_enter_times.get(
                                old_zone,
                                current_time
                            )).total_seconds() * 1000
                        )

                        events.append({
                            "event_type": "ZONE_EXIT",
                            "visitor_id": track.visitor_id,
                            "is_staff": track.is_staff,
                            "confidence": track.confidence,
                            "zone_id": old_zone,
                            "dwell_ms": dwell_ms,
                            "session_seq": track.session_seq + 1,
                            "metadata": {"sku_zone": old_zone}
                        })

                    track.current_zone = new_zone
                    track.zone_enter_times[new_zone] = current_time

                    events.append({
                        "event_type": "ZONE_ENTER",
                        "visitor_id": track.visitor_id,
                        "is_staff": track.is_staff,
                        "confidence": track.confidence,
                        "zone_id": new_zone,
                        "dwell_ms": 0,
                        "session_seq": track.session_seq + 1,
                        "metadata": {"sku_zone": new_zone}
                    })
            # Entry camera: check line crossing
            if camera_id == "CAM_ENTRY_01" and not track.crossed_entry:
                if prev_cy < entry_line_y <= det["cy_norm"]:
                    # Crossed downward = ENTRY
                    events.append(self._make_event("ENTRY", track, current_time))
                    track.crossed_entry = True
                    track.session_seq += 1
                elif prev_cy > entry_line_y >= det["cy_norm"]:
                    # Crossed upward = EXIT
                    events.append(self._make_event("EXIT", track, current_time))
                    track.state = TrackState.EXITED
                    self._register_exit(track, current_time)

            # Zone dwell check (non-entry cameras)
            if camera_id != "CAM_ENTRY_01":
                zone_events = self._check_zone_dwell(track, current_time)
                events.extend(zone_events)

        # Handle unmatched existing tracks (lost)
        for track_id in unmatched_tracks:
            track = self.tracks[track_id]
            track.age += 1
            if track.age > self.MAX_LOST_FRAMES:
                if track.state == TrackState.ACTIVE and track.crossed_entry:
                    events.append(self._make_event("EXIT", track, current_time))
                    self._register_exit(track, current_time)
                track.state = TrackState.LOST

        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            det = detections[det_idx]

            # Check for re-entry
            reentry_vid = self._try_reentry_match(det, current_time)

            track_id = self.next_track_id
            self.next_track_id += 1

            if reentry_vid:
                visitor_id = reentry_vid
                del self.exited_visitors[reentry_vid]
                is_reentry = True
            else:
                visitor_id = self._new_visitor_id()
                is_reentry = False

            track = Track(
                track_id=track_id,
                visitor_id=visitor_id,
                bbox=det["bbox"],
                cx_norm=det["cx_norm"],
                cy_norm=det["cy_norm"],
                is_staff=det["is_staff"],
                staff_conf=det["staff_conf"],
                confidence=det["conf"],
                first_seen=current_time,
                last_seen=current_time,
                prev_cy_norm=det["cy_norm"],
                session_seq=1,
            )
            self.tracks[track_id] = track

            if camera_id == "CAM_ENTRY_01":
                # New detection near entry = ENTRY event
                if det["cy_norm"] < 0.7:  # upper portion of frame
                    if is_reentry:
                        events.append(self._make_event("REENTRY", track, current_time))
                    else:
                        events.append(self._make_event("ENTRY", track, current_time))
                    track.crossed_entry = True

        return events

    def _check_zone_dwell(self, track: Track, current_time: datetime) -> list:
        """Emit ZONE_DWELL events every 30s of continuous dwell."""
        events = []
        zone_id = None  # would be set by caller based on centroid

        for zone, enter_time in track.zone_enter_times.items():
            dwell_s = (current_time - enter_time).total_seconds()
            last_emit = track.last_dwell_emit.get(zone, enter_time)
            since_last = (current_time - last_emit).total_seconds()
            if since_last >= 30 and dwell_s >= 30:
                track.session_seq += 1
                events.append({
                    "event_type": "ZONE_DWELL",
                    "visitor_id": track.visitor_id,
                    "is_staff": track.is_staff,
                    "confidence": track.confidence,
                    "zone_id": zone,
                    "dwell_ms": int(dwell_s * 1000),
                    "session_seq": track.session_seq,
                    "metadata": {"queue_depth": None, "sku_zone": zone}
                })
                track.last_dwell_emit[zone] = current_time
        return events

    def _make_event(self, event_type: str, track: Track, current_time: datetime) -> dict:
        track.session_seq += 1
        return {
            "event_type": event_type,
            "visitor_id": track.visitor_id,
            "is_staff": track.is_staff,
            "confidence": track.confidence,
            "zone_id": None,
            "dwell_ms": 0,
            "session_seq": track.session_seq,
            "metadata": {}
        }

    def _register_exit(self, track: Track, exit_time: datetime):
        """Register exited visitor for potential re-entry matching."""
        self.exited_visitors[track.visitor_id] = {
            "exit_time": exit_time,
            "last_cx": track.cx_norm,
            "last_cy": track.cy_norm,
        }

    def flush_open_sessions(self, current_time: datetime) -> list:
        """Close any sessions still active at end of clip."""
        events = []
        for track in self.tracks.values():
            if track.state == TrackState.ACTIVE and track.crossed_entry:
                track.session_seq += 1
                events.append({
                    "event_type": "EXIT",
                    "visitor_id": track.visitor_id,
                    "is_staff": track.is_staff,
                    "confidence": track.confidence,
                    "zone_id": None,
                    "dwell_ms": 0,
                    "session_seq": track.session_seq,
                    "metadata": {"session_end": "clip_end"}
                })
                self._register_exit(track, current_time)
                track.state = TrackState.EXITED
        return events
