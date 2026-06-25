from __future__ import annotations

import argparse
import csv
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Optional
from urllib.parse import quote

# Must be configured before importing cv2.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;3000000",
)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# =============================================================================
# Configuration
# =============================================================================

CHANNELS = [5, 6, 7, 8, 9, 10, 11, 13, 14, 15]
HOST = "192.168.3.11"
RTSP_PORT = 554
DEFAULT_STREAM_TYPE = "sub"

MODEL_PATH = "yolo11m.pt"
PERSON_CLASS_ID = 0
CONFIDENCE_THRESHOLD = 0.35
IMAGE_SIZE = 640
MAX_DETECTIONS_PER_CAMERA = 40

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()

OPEN_TIMEOUT_MS = 3000
READ_TIMEOUT_MS = 1500
RECONNECT_DELAY_SECONDS = 0.35

# Local per-camera tracking. These IDs are temporary and camera-specific.
LOCAL_CONFIRM_HITS = 3
LOCAL_MAX_MISSES = 7
LOCAL_TRACK_TIMEOUT_SECONDS = 1.4
LOCAL_MIN_IOU = 0.05
LOCAL_MAX_CENTER_DISTANCE = 0.22
LOCAL_MATCH_MIN_SCORE = 0.22
LOCAL_APPEARANCE_WEIGHT = 0.10

# Cross-camera matching. This baseline deliberately favors precision.
HANDOVER_MIN_GAP_SECONDS = 0.0
HANDOVER_MAX_GAP_SECONDS = 60.0
HANDOVER_SIMILARITY_THRESHOLD = 0.86
HANDOVER_MIN_SECOND_BEST_MARGIN = 0.035
SAME_CAMERA_REACQUIRE_SECONDS = 5.0
SAME_CAMERA_REACQUIRE_THRESHOLD = 0.91
DEPARTURE_RETENTION_SECONDS = 75.0

# Appearance descriptor sampling.
MIN_REID_BOX_HEIGHT = 70
MIN_REID_BOX_WIDTH = 24
DESCRIPTOR_EMA_ALPHA = 0.30

# UI layout: 10 feeds in a 4 x 3 mosaic, leaving two status tiles.
MOSAIC_COLUMNS = 4
MOSAIC_ROWS = 3
TILE_WIDTH = 384
TILE_HEIGHT = 216
WINDOW_TITLE = "YOLO11 10-Camera Person Handover"
WINDOW_WIDTH = MOSAIC_COLUMNS * TILE_WIDTH
WINDOW_HEIGHT = MOSAIC_ROWS * TILE_HEIGHT

DEFAULT_LOG_PATH = Path("multicam_handover_events.csv")
SNAPSHOT_DIR = Path("multicam_handover_snapshots")

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


# =============================================================================
# Data structures
# =============================================================================

Box = tuple[float, float, float, float]
Point = tuple[float, float]


@dataclass
class FramePacket:
    image: np.ndarray
    frame_id: int
    captured_at: float


@dataclass
class Detection:
    box: Box
    confidence: float
    descriptor: Optional[np.ndarray]

    @property
    def center(self) -> Point:
        x1, y1, x2, y2 = self.box
        return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


@dataclass
class LocalPersonTrack:
    local_id: int
    box: Box
    confidence: float
    first_seen_at: float
    last_seen_at: float
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    discovery_logged: bool = False
    global_id: Optional[int] = None
    descriptor: Optional[np.ndarray] = None

    def update_descriptor(self, descriptor: Optional[np.ndarray]) -> None:
        if descriptor is None:
            return
        descriptor = l2_normalize(descriptor)
        if self.descriptor is None:
            self.descriptor = descriptor
            return
        alpha = float(np.clip(DESCRIPTOR_EMA_ALPHA, 0.0, 1.0))
        merged = (1.0 - alpha) * self.descriptor + alpha * descriptor
        self.descriptor = l2_normalize(merged)


@dataclass(frozen=True)
class DepartureCandidate:
    global_id: int
    from_channel: int
    from_local_id: int
    departed_at: float
    descriptor: np.ndarray


@dataclass
class AssignmentResult:
    global_id: int
    event_type: str
    from_channel: Optional[int] = None
    from_local_id: Optional[int] = None
    similarity: Optional[float] = None
    gap_seconds: Optional[float] = None


@dataclass
class ChannelSnapshot:
    channel: int
    status: str
    frame: Optional[np.ndarray]
    frame_id: int
    processed_frame: Optional[np.ndarray]
    processed_frame_id: int
    visible_people: int
    confirmed_people: int
    inference_ms: float
    updated_at: float


# =============================================================================
# Thread-safe per-channel state
# =============================================================================


class ChannelState:
    def __init__(self, channel: int) -> None:
        self.channel = channel
        self.lock = threading.Lock()
        self.status = "Starting"
        self.frame_id = 0
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_frame_at = 0.0
        self.processed_frame_id = -1
        self.processed_frame: Optional[np.ndarray] = None
        self.visible_people = 0
        self.confirmed_people = 0
        self.inference_ms = 0.0
        self.updated_at = perf_counter()

    def set_status(self, status: str) -> None:
        with self.lock:
            self.status = status
            self.updated_at = perf_counter()

    def set_frame(self, frame: np.ndarray) -> None:
        with self.lock:
            self.frame_id += 1
            self.latest_frame = frame
            self.latest_frame_at = perf_counter()
            self.updated_at = self.latest_frame_at

    def get_new_frame(self, last_frame_id: int) -> Optional[FramePacket]:
        with self.lock:
            if self.latest_frame is None or self.frame_id == last_frame_id:
                return None
            return FramePacket(
                image=self.latest_frame.copy(),
                frame_id=self.frame_id,
                captured_at=self.latest_frame_at,
            )

    def set_processed(
        self,
        frame: np.ndarray,
        source_frame_id: int,
        visible_people: int,
        confirmed_people: int,
        inference_ms: float,
    ) -> None:
        with self.lock:
            # Do not replace a newer processed result with an older one.
            if source_frame_id < self.processed_frame_id:
                return
            self.processed_frame = frame
            self.processed_frame_id = source_frame_id
            self.visible_people = visible_people
            self.confirmed_people = confirmed_people
            self.inference_ms = inference_ms
            self.updated_at = perf_counter()

    def snapshot(self) -> ChannelSnapshot:
        with self.lock:
            return ChannelSnapshot(
                channel=self.channel,
                status=self.status,
                frame=None if self.latest_frame is None else self.latest_frame.copy(),
                frame_id=self.frame_id,
                processed_frame=(
                    None if self.processed_frame is None
                    else self.processed_frame.copy()
                ),
                processed_frame_id=self.processed_frame_id,
                visible_people=self.visible_people,
                confirmed_people=self.confirmed_people,
                inference_ms=self.inference_ms,
                updated_at=self.updated_at,
            )


# =============================================================================
# Logging
# =============================================================================


class EventLogger:
    FIELDNAMES = [
        "timestamp",
        "event",
        "global_id",
        "channel",
        "local_id",
        "from_channel",
        "from_local_id",
        "similarity",
        "gap_seconds",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
    ]

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not self.path.exists() or self.path.stat().st_size == 0
        if needs_header:
            with self.path.open("w", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.FIELDNAMES).writeheader()

    def log(
        self,
        event: str,
        global_id: int,
        channel: int,
        local_id: int,
        confidence: float,
        box: Box,
        from_channel: Optional[int] = None,
        from_local_id: Optional[int] = None,
        similarity: Optional[float] = None,
        gap_seconds: Optional[float] = None,
    ) -> None:
        x1, y1, x2, y2 = box
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        row = {
            "timestamp": timestamp,
            "event": event,
            "global_id": global_id,
            "channel": channel,
            "local_id": local_id,
            "from_channel": "" if from_channel is None else from_channel,
            "from_local_id": "" if from_local_id is None else from_local_id,
            "similarity": "" if similarity is None else f"{similarity:.5f}",
            "gap_seconds": "" if gap_seconds is None else f"{gap_seconds:.3f}",
            "confidence": f"{confidence:.5f}",
            "x1": f"{x1:.1f}",
            "y1": f"{y1:.1f}",
            "x2": f"{x2:.1f}",
            "y2": f"{y2:.1f}",
        }
        with self.lock:
            with self.path.open("a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.FIELDNAMES).writerow(row)

        if event == "HANDOVER":
            print(
                f"[{timestamp}] HANDOVER G{global_id}: "
                f"ch{from_channel}/L{from_local_id} -> ch{channel}/L{local_id} "
                f"similarity={similarity:.3f} gap={gap_seconds:.2f}s"
            )
        elif event == "REACQUIRED":
            print(
                f"[{timestamp}] REACQUIRED G{global_id}: "
                f"ch{channel}/L{from_local_id} -> ch{channel}/L{local_id} "
                f"similarity={similarity:.3f} gap={gap_seconds:.2f}s"
            )
        else:
            print(
                f"[{timestamp}] {event} ch{channel}/L{local_id} -> G{global_id} "
                f"conf={confidence:.3f}"
            )


# =============================================================================
# Geometry and appearance descriptors
# =============================================================================


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return vector
    return vector / norm


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    first = l2_normalize(first)
    second = l2_normalize(second)
    return float(np.clip(np.dot(first, second), -1.0, 1.0))


def box_iou(first: Box, second: Box) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih
    if intersection <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def box_center(box: Box) -> Point:
    x1, y1, x2, y2 = box
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


def normalized_center_distance(first: Box, second: Box, width: int, height: int) -> float:
    first_center = box_center(first)
    second_center = box_center(second)
    diagonal = max(1.0, math.hypot(width, height))
    return math.hypot(
        first_center[0] - second_center[0],
        first_center[1] - second_center[1],
    ) / diagonal


def clip_box(box: Box, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        int(np.clip(round(x1), 0, max(0, width - 1))),
        int(np.clip(round(y1), 0, max(0, height - 1))),
        int(np.clip(round(x2), 1, max(1, width))),
        int(np.clip(round(y2), 1, max(1, height))),
    )


def person_appearance_descriptor(frame: np.ndarray, box: Box) -> Optional[np.ndarray]:
    """Create a dependency-free clothing descriptor for the first prototype.

    The crop is divided into horizontal body bands. Each band contributes an
    HSV hue/saturation histogram and a Lab a/b histogram. This is intentionally
    lightweight so all ten channels can run in the existing environment.
    """
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = clip_box(box, frame_width, frame_height)
    if x2 - x1 < MIN_REID_BOX_WIDTH or y2 - y1 < MIN_REID_BOX_HEIGHT:
        return None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    # Remove the outer box edges, which often contain background.
    crop_width = crop.shape[1]
    horizontal_margin = max(1, int(round(0.12 * crop_width)))
    if crop_width - 2 * horizontal_margin >= 8:
        crop = crop[:, horizontal_margin:-horizontal_margin]

    crop = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)

    # Head/shoulders, upper torso, lower torso, legs.
    boundaries = (0, 24, 64, 96, 128)
    features: list[np.ndarray] = []

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        hsv_band = hsv[start:end]
        lab_band = lab[start:end]

        hsv_hist = cv2.calcHist(
            [hsv_band], [0, 1], None, [16, 8], [0, 180, 0, 256]
        ).reshape(-1)
        lab_hist = cv2.calcHist(
            [lab_band], [1, 2], None, [8, 8], [0, 256, 0, 256]
        ).reshape(-1)

        features.append(l2_normalize(hsv_hist))
        features.append(l2_normalize(lab_hist))

    descriptor = np.concatenate(features).astype(np.float32)
    return l2_normalize(descriptor)


# =============================================================================
# Local per-camera tracker
# =============================================================================


class LocalPersonTracker:
    def __init__(self, channel: int) -> None:
        self.channel = channel
        self.next_local_id = 1
        self.tracks: dict[int, LocalPersonTrack] = {}

    def _match_score(
        self,
        track: LocalPersonTrack,
        detection: Detection,
        frame_width: int,
        frame_height: int,
    ) -> Optional[float]:
        iou = box_iou(track.box, detection.box)
        center_distance = normalized_center_distance(
            track.box, detection.box, frame_width, frame_height
        )

        if iou < LOCAL_MIN_IOU and center_distance > LOCAL_MAX_CENTER_DISTANCE:
            return None

        center_score = max(0.0, 1.0 - center_distance / LOCAL_MAX_CENTER_DISTANCE)
        score = 0.66 * iou + 0.34 * center_score

        if track.descriptor is not None and detection.descriptor is not None:
            appearance = max(0.0, cosine_similarity(track.descriptor, detection.descriptor))
            score = (
                (1.0 - LOCAL_APPEARANCE_WEIGHT) * score
                + LOCAL_APPEARANCE_WEIGHT * appearance
            )

        return score

    def update(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> tuple[list[LocalPersonTrack], list[LocalPersonTrack]]:
        """Update tracks and return (newly_confirmed, ended_tracks)."""
        candidate_pairs: list[tuple[float, int, int]] = []
        track_ids = list(self.tracks)

        for track_id in track_ids:
            track = self.tracks[track_id]
            for detection_index, detection in enumerate(detections):
                score = self._match_score(
                    track, detection, frame_width, frame_height
                )
                if score is not None and score >= LOCAL_MATCH_MIN_SCORE:
                    candidate_pairs.append((score, track_id, detection_index))

        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()

        for score, track_id, detection_index in sorted(
            candidate_pairs, reverse=True
        ):
            del score
            if track_id in matched_tracks or detection_index in matched_detections:
                continue
            track = self.tracks.get(track_id)
            if track is None:
                continue
            detection = detections[detection_index]
            track.box = detection.box
            track.confidence = detection.confidence
            track.last_seen_at = now
            track.hits += 1
            track.misses = 0
            track.update_descriptor(detection.descriptor)
            matched_tracks.add(track_id)
            matched_detections.add(detection_index)

        ended_tracks: list[LocalPersonTrack] = []
        for track_id, track in list(self.tracks.items()):
            if track_id in matched_tracks:
                continue
            track.misses += 1
            if (
                track.misses > LOCAL_MAX_MISSES
                or now - track.last_seen_at > LOCAL_TRACK_TIMEOUT_SECONDS
            ):
                ended_tracks.append(track)
                del self.tracks[track_id]

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            local_id = self.next_local_id
            self.next_local_id += 1
            track = LocalPersonTrack(
                local_id=local_id,
                box=detection.box,
                confidence=detection.confidence,
                first_seen_at=now,
                last_seen_at=now,
                descriptor=detection.descriptor,
            )
            self.tracks[local_id] = track

        newly_confirmed: list[LocalPersonTrack] = []
        for track in self.tracks.values():
            if not track.confirmed and track.hits >= LOCAL_CONFIRM_HITS:
                track.confirmed = True
                newly_confirmed.append(track)

        return newly_confirmed, ended_tracks

    def visible_tracks(self) -> list[LocalPersonTrack]:
        return [track for track in self.tracks.values() if track.misses == 0]

    def confirmed_tracks(self) -> list[LocalPersonTrack]:
        return [track for track in self.tracks.values() if track.confirmed]


# =============================================================================
# Global identity and handover manager
# =============================================================================


class GlobalIdentityManager:
    def __init__(
        self,
        handover_threshold: float,
        handover_max_gap: float,
        min_margin: float,
    ) -> None:
        self.next_global_id = 1
        self.handover_threshold = handover_threshold
        self.handover_max_gap = handover_max_gap
        self.min_margin = min_margin
        self.departures: deque[DepartureCandidate] = deque()
        self.total_handovers = 0
        self.total_entities = 0

    def _prune(self, now: float) -> None:
        cutoff = now - max(DEPARTURE_RETENTION_SECONDS, self.handover_max_gap)
        while self.departures and self.departures[0].departed_at < cutoff:
            self.departures.popleft()

    def register_departure(
        self,
        channel: int,
        track: LocalPersonTrack,
        now: float,
    ) -> None:
        if track.global_id is None or track.descriptor is None:
            return

        # Keep one latest candidate per global identity.
        self.departures = deque(
            candidate
            for candidate in self.departures
            if candidate.global_id != track.global_id
        )
        self.departures.append(
            DepartureCandidate(
                global_id=track.global_id,
                from_channel=channel,
                from_local_id=track.local_id,
                departed_at=track.last_seen_at,
                descriptor=track.descriptor.copy(),
            )
        )
        self._prune(now)

    def assign(
        self,
        channel: int,
        track: LocalPersonTrack,
        now: float,
    ) -> AssignmentResult:
        self._prune(now)

        if track.descriptor is not None:
            scored: list[tuple[float, float, DepartureCandidate]] = []
            for candidate in self.departures:
                gap = max(0.0, now - candidate.departed_at)
                if candidate.from_channel == channel:
                    if gap > SAME_CAMERA_REACQUIRE_SECONDS:
                        continue
                    threshold = SAME_CAMERA_REACQUIRE_THRESHOLD
                else:
                    if not (
                        HANDOVER_MIN_GAP_SECONDS
                        <= gap
                        <= self.handover_max_gap
                    ):
                        continue
                    threshold = self.handover_threshold

                similarity = cosine_similarity(track.descriptor, candidate.descriptor)
                if similarity >= threshold:
                    # Time is only a weak tie-breaker; appearance remains primary.
                    time_prior = math.exp(-gap / max(1.0, self.handover_max_gap))
                    combined_score = 0.94 * similarity + 0.06 * time_prior
                    scored.append((combined_score, similarity, candidate))

            if scored:
                scored.sort(key=lambda item: item[0], reverse=True)
                best_score, best_similarity, best_candidate = scored[0]
                second_score = scored[1][0] if len(scored) > 1 else -1.0
                margin = best_score - second_score

                if margin >= self.min_margin or len(scored) == 1:
                    gap = max(0.0, now - best_candidate.departed_at)
                    self.departures = deque(
                        candidate
                        for candidate in self.departures
                        if candidate.global_id != best_candidate.global_id
                    )

                    if best_candidate.from_channel == channel:
                        event_type = "REACQUIRED"
                    else:
                        event_type = "HANDOVER"
                        self.total_handovers += 1

                    return AssignmentResult(
                        global_id=best_candidate.global_id,
                        event_type=event_type,
                        from_channel=best_candidate.from_channel,
                        from_local_id=best_candidate.from_local_id,
                        similarity=best_similarity,
                        gap_seconds=gap,
                    )

        global_id = self.next_global_id
        self.next_global_id += 1
        self.total_entities += 1
        return AssignmentResult(global_id=global_id, event_type="NEW_ENTITY")


# =============================================================================
# RTSP capture
# =============================================================================


def build_rtsp_url(
    username: str,
    password: str,
    channel: int,
    stream_type: str,
) -> str:
    encoded_username = quote(username, safe="")
    encoded_password = quote(password, safe="")
    return (
        f"rtsp://{encoded_username}:{encoded_password}"
        f"@{HOST}:{RTSP_PORT}/"
        f"?chID={channel}"
        f"&streamType={stream_type}"
        f"&linkType=tcp"
    )


def open_stream(
    username: str,
    password: str,
    channel: int,
    stream_type: str,
) -> cv2.VideoCapture:
    url = build_rtsp_url(username, password, channel, stream_type)
    parameters = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        OPEN_TIMEOUT_MS,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        READ_TIMEOUT_MS,
    ]
    try:
        capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG, parameters)
    except (TypeError, cv2.error):
        capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def capture_worker(
    channel_state: ChannelState,
    username: str,
    password: str,
    stream_type: str,
    stop_event: threading.Event,
) -> None:
    channel = channel_state.channel
    capture: Optional[cv2.VideoCapture] = None

    try:
        while not stop_event.is_set():
            if capture is None or not capture.isOpened():
                if capture is not None:
                    capture.release()
                channel_state.set_status(f"ch{channel}: connecting {stream_type}")
                capture = open_stream(
                    username, password, channel, stream_type
                )
                if not capture.isOpened():
                    channel_state.set_status(f"ch{channel}: unavailable")
                    capture.release()
                    capture = None
                    stop_event.wait(RECONNECT_DELAY_SECONDS)
                    continue
                channel_state.set_status(f"ch{channel}: connected")

            ok, frame = capture.read()
            if not ok or frame is None:
                channel_state.set_status(f"ch{channel}: read failed; reconnecting")
                capture.release()
                capture = None
                stop_event.wait(RECONNECT_DELAY_SECONDS)
                continue

            channel_state.set_frame(frame)
    finally:
        if capture is not None:
            capture.release()


# =============================================================================
# Inference, tracking, and rendering
# =============================================================================


def parse_person_detections(frame: np.ndarray, result: object) -> list[Detection]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.detach().cpu().numpy()
    confidences = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)

    detections: list[Detection] = []
    for raw_box, confidence, class_id in zip(xyxy, confidences, classes):
        if int(class_id) != PERSON_CLASS_ID:
            continue
        box: Box = tuple(float(value) for value in raw_box)  # type: ignore
        descriptor = person_appearance_descriptor(frame, box)
        detections.append(
            Detection(
                box=box,
                confidence=float(confidence),
                descriptor=descriptor,
            )
        )
    return detections


def global_color(global_id: Optional[int]) -> tuple[int, int, int]:
    if global_id is None:
        return (0, 200, 255)
    return (
        60 + (global_id * 53) % 196,
        60 + (global_id * 97) % 196,
        60 + (global_id * 149) % 196,
    )


def draw_channel_result(
    frame: np.ndarray,
    channel: int,
    tracker: LocalPersonTracker,
    inference_ms: float,
) -> np.ndarray:
    display = frame.copy()

    for track in tracker.visible_tracks():
        x1, y1, x2, y2 = (int(round(value)) for value in track.box)
        color = global_color(track.global_id)
        thickness = 2 if track.confirmed else 1
        cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness)

        global_text = "G?" if track.global_id is None else f"G{track.global_id}"
        state_text = "confirmed" if track.confirmed else f"tentative {track.hits}/{LOCAL_CONFIRM_HITS}"
        label = (
            f"{global_text}/L{track.local_id} {track.confidence:.2f} "
            f"{state_text}"
        )
        cv2.putText(
            display,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )

    confirmed_visible = sum(
        1 for track in tracker.visible_tracks() if track.confirmed
    )
    cv2.rectangle(display, (0, 0), (display.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(
        display,
        f"CH {channel} | people {confirmed_visible} | batch {inference_ms:.1f} ms",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return display


def inference_worker(
    channel_states: dict[int, ChannelState],
    stop_event: threading.Event,
    model: YOLO,
    trackers: dict[int, LocalPersonTracker],
    global_manager: GlobalIdentityManager,
    event_logger: EventLogger,
    image_size: int,
    confidence: float,
) -> None:
    last_processed_ids = {channel: -1 for channel in CHANNELS}

    predict_arguments = {
        "conf": confidence,
        "imgsz": image_size,
        "device": DEVICE,
        "half": USE_HALF,
        "max_det": MAX_DETECTIONS_PER_CAMERA,
        "classes": [PERSON_CLASS_ID],
        "verbose": False,
    }

    while not stop_event.is_set():
        batch_channels: list[int] = []
        batch_packets: list[FramePacket] = []

        for channel in CHANNELS:
            packet = channel_states[channel].get_new_frame(
                last_processed_ids[channel]
            )
            if packet is None:
                continue
            batch_channels.append(channel)
            batch_packets.append(packet)

        if not batch_packets:
            stop_event.wait(0.005)
            continue

        images = [packet.image for packet in batch_packets]
        inference_start = perf_counter()

        try:
            results = model.predict(source=images, **predict_arguments)
        except Exception as error:
            print(f"[INFERENCE ERROR] {error}")
            stop_event.wait(0.05)
            continue

        inference_ms = (perf_counter() - inference_start) * 1000.0

        for channel, packet, result in zip(batch_channels, batch_packets, results):
            last_processed_ids[channel] = packet.frame_id
            frame_height, frame_width = packet.image.shape[:2]
            detections = parse_person_detections(packet.image, result)
            now = perf_counter()
            tracker = trackers[channel]

            newly_confirmed, ended_tracks = tracker.update(
                detections=detections,
                frame_width=frame_width,
                frame_height=frame_height,
                now=now,
            )

            for ended_track in ended_tracks:
                if ended_track.confirmed and ended_track.global_id is not None:
                    global_manager.register_departure(
                        channel=channel,
                        track=ended_track,
                        now=now,
                    )
                    event_logger.log(
                        event="LOST",
                        global_id=ended_track.global_id,
                        channel=channel,
                        local_id=ended_track.local_id,
                        confidence=ended_track.confidence,
                        box=ended_track.box,
                    )

            for track in newly_confirmed:
                assignment = global_manager.assign(
                    channel=channel,
                    track=track,
                    now=now,
                )
                track.global_id = assignment.global_id

                # Every confirmed local discovery is recorded once.
                event_logger.log(
                    event="DISCOVERED",
                    global_id=track.global_id,
                    channel=channel,
                    local_id=track.local_id,
                    confidence=track.confidence,
                    box=track.box,
                    from_channel=assignment.from_channel,
                    from_local_id=assignment.from_local_id,
                    similarity=assignment.similarity,
                    gap_seconds=assignment.gap_seconds,
                )

                if assignment.event_type in {"HANDOVER", "REACQUIRED"}:
                    event_logger.log(
                        event=assignment.event_type,
                        global_id=track.global_id,
                        channel=channel,
                        local_id=track.local_id,
                        confidence=track.confidence,
                        box=track.box,
                        from_channel=assignment.from_channel,
                        from_local_id=assignment.from_local_id,
                        similarity=assignment.similarity,
                        gap_seconds=assignment.gap_seconds,
                    )

            annotated = draw_channel_result(
                frame=packet.image,
                channel=channel,
                tracker=tracker,
                inference_ms=inference_ms,
            )
            channel_states[channel].set_processed(
                frame=annotated,
                source_frame_id=packet.frame_id,
                visible_people=len(tracker.visible_tracks()),
                confirmed_people=len(tracker.confirmed_tracks()),
                inference_ms=inference_ms,
            )


# =============================================================================
# Mosaic UI
# =============================================================================


def letterbox_tile(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image is None or image.size == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    source_height, source_width = image.shape[:2]
    scale = min(width / max(1, source_width), height / max(1, source_height))
    target_width = max(1, int(round(source_width * scale)))
    target_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(
        image,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x_offset = (width - target_width) // 2
    y_offset = (height - target_height) // 2
    canvas[
        y_offset:y_offset + target_height,
        x_offset:x_offset + target_width,
    ] = resized
    return canvas


def make_channel_tile(snapshot: ChannelSnapshot) -> np.ndarray:
    if snapshot.processed_frame is not None:
        base = snapshot.processed_frame
    elif snapshot.frame is not None:
        base = snapshot.frame.copy()
        cv2.putText(
            base,
            "Inference pending",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        base = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)

    tile = letterbox_tile(base, TILE_WIDTH, TILE_HEIGHT)
    cv2.rectangle(tile, (0, 0), (TILE_WIDTH - 1, TILE_HEIGHT - 1), (80, 80, 80), 1)
    cv2.putText(
        tile,
        snapshot.status,
        (8, TILE_HEIGHT - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return tile


def make_status_tile(
    global_manager: GlobalIdentityManager,
    log_path: Path,
    stream_type: str,
) -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    lines = [
        "GLOBAL HANDOVER STATUS",
        f"stream: {stream_type}",
        f"new global entities: {global_manager.total_entities}",
        f"assumed handovers: {global_manager.total_handovers}",
        f"open departure candidates: {len(global_manager.departures)}",
        f"threshold: {global_manager.handover_threshold:.2f}",
        f"max gap: {global_manager.handover_max_gap:.0f}s",
        f"log: {log_path.name}",
    ]
    for index, line in enumerate(lines):
        cv2.putText(
            tile,
            line,
            (14, 28 + index * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52 if index else 0.62,
            (0, 255, 255) if index == 0 else (220, 220, 220),
            2 if index == 0 else 1,
            cv2.LINE_AA,
        )
    return tile


def make_controls_tile() -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    lines = [
        "CONTROLS",
        "Q / Esc   quit",
        "S         save mosaic snapshot",
        "",
        "Labels:",
        "G# = assumed global person ID",
        "L# = local ID inside this camera",
        "G? = local track not confirmed yet",
    ]
    for index, line in enumerate(lines):
        cv2.putText(
            tile,
            line,
            (14, 28 + index * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52 if index else 0.62,
            (0, 255, 255) if index == 0 else (220, 220, 220),
            2 if index == 0 else 1,
            cv2.LINE_AA,
        )
    return tile


def build_mosaic(
    channel_states: dict[int, ChannelState],
    global_manager: GlobalIdentityManager,
    log_path: Path,
    stream_type: str,
) -> np.ndarray:
    tiles = [
        make_channel_tile(channel_states[channel].snapshot())
        for channel in CHANNELS
    ]
    tiles.append(make_status_tile(global_manager, log_path, stream_type))
    tiles.append(make_controls_tile())

    rows: list[np.ndarray] = []
    for row_index in range(MOSAIC_ROWS):
        start = row_index * MOSAIC_COLUMNS
        row_tiles = tiles[start:start + MOSAIC_COLUMNS]
        while len(row_tiles) < MOSAIC_COLUMNS:
            row_tiles.append(np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8))
        rows.append(np.hstack(row_tiles))
    return np.vstack(rows)


# =============================================================================
# Main
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Display ten NVR channels, detect and locally track people, and "
            "log conservative appearance-based camera-to-camera handovers."
        )
    )
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument(
        "--stream-type",
        choices=("main", "sub"),
        default=DEFAULT_STREAM_TYPE,
        help="Use sub-streams by default to keep ten-channel decoding practical.",
    )
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD)
    parser.add_argument(
        "--handover-threshold",
        type=float,
        default=HANDOVER_SIMILARITY_THRESHOLD,
    )
    parser.add_argument(
        "--handover-max-gap",
        type=float,
        default=HANDOVER_MAX_GAP_SECONDS,
    )
    parser.add_argument(
        "--handover-margin",
        type=float,
        default=HANDOVER_MIN_SECOND_BEST_MARGIN,
    )
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        username = os.environ["CAMERA_LOGIN"]
        password = os.environ["CAMERA_PASSWORD"]
    except KeyError as error:
        raise RuntimeError(
            "Set CAMERA_LOGIN and CAMERA_PASSWORD before running the script."
        ) from error

    print(f"[CONFIG] channels={CHANNELS}")
    print(f"[CONFIG] stream_type={args.stream_type}")
    print(f"[CONFIG] model={args.model}")
    print(f"[CONFIG] device={DEVICE} half={USE_HALF} imgsz={args.imgsz}")
    print(f"[CONFIG] event_log={args.log.resolve()}")
    print(
        f"[CONFIG] handover threshold={args.handover_threshold:.3f} "
        f"margin={args.handover_margin:.3f} "
        f"max_gap={args.handover_max_gap:.1f}s"
    )

    model = YOLO(args.model)
    channel_states = {channel: ChannelState(channel) for channel in CHANNELS}
    trackers = {channel: LocalPersonTracker(channel) for channel in CHANNELS}
    global_manager = GlobalIdentityManager(
        handover_threshold=args.handover_threshold,
        handover_max_gap=args.handover_max_gap,
        min_margin=args.handover_margin,
    )
    event_logger = EventLogger(args.log)
    stop_event = threading.Event()

    capture_threads = [
        threading.Thread(
            target=capture_worker,
            args=(
                channel_states[channel],
                username,
                password,
                args.stream_type,
                stop_event,
            ),
            name=f"Capture-ch{channel}",
            daemon=True,
        )
        for channel in CHANNELS
    ]

    inference_thread = threading.Thread(
        target=inference_worker,
        args=(
            channel_states,
            stop_event,
            model,
            trackers,
            global_manager,
            event_logger,
            args.imgsz,
            args.conf,
        ),
        name="BatchedYOLOInference",
        daemon=True,
    )

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, WINDOW_WIDTH, WINDOW_HEIGHT)

    for thread in capture_threads:
        thread.start()
    inference_thread.start()

    last_mosaic: Optional[np.ndarray] = None

    try:
        while not stop_event.is_set():
            mosaic = build_mosaic(
                channel_states=channel_states,
                global_manager=global_manager,
                log_path=args.log,
                stream_type=args.stream_type,
            )
            last_mosaic = mosaic
            cv2.imshow(WINDOW_TITLE, mosaic)
            key = cv2.waitKeyEx(10)
            if key < 0:
                continue
            ascii_key = key & 0xFF
            if ascii_key in (ord("q"), 27):
                break
            if ascii_key == ord("s") and last_mosaic is not None:
                SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                path = SNAPSHOT_DIR / f"handover_mosaic_{timestamp}.jpg"
                ok = cv2.imwrite(str(path), last_mosaic)
                print(f"[SNAPSHOT] {'saved' if ok else 'failed'}: {path}")
    finally:
        print("[APP] stopping")
        stop_event.set()
        for thread in capture_threads:
            thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 0.5)
        inference_thread.join(timeout=3.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
