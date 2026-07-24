from __future__ import annotations

import argparse
import csv
import math
import os
import threading
from dataclasses import dataclass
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

DETECTOR_MODEL_PATH = "yolo11m.pt"
PERSON_CLASS_ID = 0
CONFIDENCE_THRESHOLD = 0.35
IMAGE_SIZE = 640
MAX_DETECTIONS_PER_CAMERA = 40

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()
REID_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Torchreid OSNet settings. The weight file should be a person-ReID checkpoint,
# not only an ImageNet classification checkpoint.
REID_MODEL_NAME = "osnet_x0_25"
DEFAULT_REID_WEIGHTS = Path(
    os.environ.get("REID_WEIGHTS", "osnet_x0_25_msmt17.pth.tar")
)
REID_IMAGE_HEIGHT = 256
REID_IMAGE_WIDTH = 128
REID_MIN_BOX_HEIGHT = 70
REID_MIN_BOX_WIDTH = 24
REID_HORIZONTAL_CROP_MARGIN = 0.04
REID_EMA_ALPHA = 0.25

OPEN_TIMEOUT_MS = 3000
READ_TIMEOUT_MS = 1500
RECONNECT_DELAY_SECONDS = 0.35

# Local tracking is independent for every camera. ReID assists local association,
# but frame-to-frame geometry remains dominant.
LOCAL_CONFIRM_HITS = 3
LOCAL_MAX_MISSES = 7
LOCAL_TRACK_TIMEOUT_SECONDS = 1.4
LOCAL_MIN_IOU = 0.05
LOCAL_MAX_CENTER_DISTANCE = 0.22
LOCAL_MATCH_MIN_SCORE = 0.22
LOCAL_REID_WEIGHT = 0.22

# Active all-to-all cross-camera matching.
# No entry/exit zones and no departure queue are used in this version.
ACTIVE_REID_SIMILARITY_THRESHOLD = 0.72
ACTIVE_REID_MIN_SECOND_BEST_MARGIN = 0.05
ACTIVE_TRACK_MAX_AGE_SECONDS = 1.25

# UI layout: 10 feeds in a 4 x 3 mosaic, leaving two status tiles.
MOSAIC_COLUMNS = 4
MOSAIC_ROWS = 3
TILE_WIDTH = 384
TILE_HEIGHT = 216
WINDOW_TITLE = "YOLO11 + OSNet Active Multi-Camera ReID"
WINDOW_WIDTH = MOSAIC_COLUMNS * TILE_WIDTH
WINDOW_HEIGHT = MOSAIC_ROWS * TILE_HEIGHT

DEFAULT_LOG_PATH = Path("multicam_active_reid_events.csv")
SNAPSHOT_DIR = Path("multicam_active_reid_snapshots")

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


# =============================================================================
# Data structures
# =============================================================================

Box = tuple[float, float, float, float]
Point = tuple[float, float]
TrackKey = tuple[int, int]  # (channel, local_id)


@dataclass
class FramePacket:
    image: np.ndarray
    frame_id: int
    captured_at: float


@dataclass
class Detection:
    box: Box
    confidence: float
    embedding: Optional[np.ndarray] = None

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
    global_id: Optional[int] = None
    embedding: Optional[np.ndarray] = None

    def update_embedding(self, embedding: Optional[np.ndarray]) -> None:
        if embedding is None:
            return
        embedding = l2_normalize(embedding)
        if self.embedding is None:
            self.embedding = embedding
            return
        alpha = float(np.clip(REID_EMA_ALPHA, 0.0, 1.0))
        merged = (1.0 - alpha) * self.embedding + alpha * embedding
        self.embedding = l2_normalize(merged)


@dataclass(frozen=True)
class ActiveTrackRef:
    channel: int
    track: LocalPersonTrack

    @property
    def key(self) -> TrackKey:
        return self.channel, self.track.local_id


@dataclass(frozen=True)
class ActiveMatchEvent:
    global_id: int
    from_channel: int
    from_local_id: int
    to_channel: int
    to_local_id: int
    similarity: float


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
# Torchreid embedding extractor
# =============================================================================


class TorchreidEmbedder:
    """Batch person-ReID feature extractor backed by Torchreid FeatureExtractor."""

    def __init__(
        self,
        model_name: str,
        weights_path: Path,
        device: str,
    ) -> None:
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"ReID checkpoint not found: {weights_path}. "
                "Pass --reid-weights /path/to/a Torchreid OSNet checkpoint."
            )

        try:
            from torchreid.utils import FeatureExtractor
        except Exception as error:
            raise RuntimeError(
                "Torchreid is required for learned person embeddings. "
                "Install the official deep-person-reid package in this environment."
            ) from error

        self.model_name = model_name
        self.weights_path = weights_path
        self.device = device
        self.extractor = FeatureExtractor(
            model_name=model_name,
            model_path=str(weights_path),
            image_size=(REID_IMAGE_HEIGHT, REID_IMAGE_WIDTH),
            device=device,
            verbose=True,
        )

    def extract(self, rgb_crops: list[np.ndarray]) -> list[np.ndarray]:
        if not rgb_crops:
            return []

        features = self.extractor(rgb_crops)
        if isinstance(features, torch.Tensor):
            matrix = features.detach().float().cpu().numpy()
        else:
            matrix = np.asarray(features, dtype=np.float32)

        if matrix.ndim != 2 or matrix.shape[0] != len(rgb_crops):
            raise RuntimeError(
                f"Unexpected ReID output shape {matrix.shape}; "
                f"expected ({len(rgb_crops)}, embedding_dim)."
            )

        return [l2_normalize(row) for row in matrix]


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
            "confidence": f"{confidence:.5f}",
            "x1": f"{x1:.1f}",
            "y1": f"{y1:.1f}",
            "x2": f"{x2:.1f}",
            "y2": f"{y2:.1f}",
        }
        with self.lock:
            with self.path.open("a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.FIELDNAMES).writerow(row)

        if event == "HANDOVER_ACTIVE":
            print(
                f"[{timestamp}] ASSUMED ACTIVE HANDOVER G{global_id}: "
                f"ch{from_channel}/L{from_local_id} <-> "
                f"ch{channel}/L{local_id} similarity={similarity:.3f}"
            )
        else:
            print(
                f"[{timestamp}] {event} ch{channel}/L{local_id} -> G{global_id} "
                f"conf={confidence:.3f}"
            )


# =============================================================================
# Geometry and embedding helpers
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


def extract_reid_crop(frame: np.ndarray, box: Box) -> Optional[np.ndarray]:
    """Return an RGB person crop suitable for Torchreid FeatureExtractor."""
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = clip_box(box, frame_width, frame_height)
    box_width = x2 - x1
    box_height = y2 - y1
    if box_width < REID_MIN_BOX_WIDTH or box_height < REID_MIN_BOX_HEIGHT:
        return None

    margin = int(round(REID_HORIZONTAL_CROP_MARGIN * box_width))
    if box_width - 2 * margin >= REID_MIN_BOX_WIDTH:
        x1 += margin
        x2 -= margin

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    # Torchreid converts numpy arrays directly to PIL, so OpenCV BGR must be
    # converted explicitly to RGB first.
    return np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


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
        geometric_score = 0.66 * iou + 0.34 * center_score

        if track.embedding is None or detection.embedding is None:
            return geometric_score

        appearance = max(0.0, cosine_similarity(track.embedding, detection.embedding))
        return (
            (1.0 - LOCAL_REID_WEIGHT) * geometric_score
            + LOCAL_REID_WEIGHT * appearance
        )

    def update(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> tuple[list[LocalPersonTrack], list[LocalPersonTrack]]:
        """Update tracks and return (newly_confirmed, ended_tracks)."""
        candidate_pairs: list[tuple[float, int, int]] = []

        for track_id, track in self.tracks.items():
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
            track.update_embedding(detection.embedding)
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
                embedding=detection.embedding,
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
# Active all-to-all global identity manager
# =============================================================================


class ActiveGlobalIdentityManager:
    """Merge global IDs using all active confirmed cross-camera ReID tracks.

    The manager uses a small union-find structure because two local tracks may
    first receive different global IDs and later be recognized as the same
    person. Matching uses mutual nearest neighbours with a second-best margin.
    """

    def __init__(self, similarity_threshold: float, min_margin: float) -> None:
        self.next_global_id = 1
        self.similarity_threshold = similarity_threshold
        self.min_margin = min_margin
        self.parent: dict[int, int] = {}
        self.total_entities = 0
        self.total_active_merges = 0
        self.active_local_tracks_count = 0
        self.active_global_ids_count = 0

    def create_identity(self, track: LocalPersonTrack) -> int:
        global_id = self.next_global_id
        self.next_global_id += 1
        self.parent[global_id] = global_id
        self.total_entities += 1
        track.global_id = global_id
        return global_id

    def find(self, global_id: int) -> int:
        parent = self.parent.setdefault(global_id, global_id)
        if parent != global_id:
            self.parent[global_id] = self.find(parent)
        return self.parent[global_id]

    def _union(self, first_id: int, second_id: int) -> int:
        first_root = self.find(first_id)
        second_root = self.find(second_id)
        if first_root == second_root:
            return first_root

        # Keep the older/smaller global ID as the canonical identity.
        canonical = min(first_root, second_root)
        absorbed = max(first_root, second_root)
        self.parent[absorbed] = canonical
        self.total_active_merges += 1
        return canonical

    def synchronize_tracks(self, trackers: dict[int, LocalPersonTracker]) -> None:
        for tracker in trackers.values():
            for track in tracker.tracks.values():
                if track.global_id is not None:
                    track.global_id = self.find(track.global_id)

    def active_tracks(
        self,
        trackers: dict[int, LocalPersonTracker],
        now: float,
    ) -> list[ActiveTrackRef]:
        active: list[ActiveTrackRef] = []
        for channel, tracker in trackers.items():
            for track in tracker.visible_tracks():
                if not track.confirmed or track.embedding is None:
                    continue
                if now - track.last_seen_at > ACTIVE_TRACK_MAX_AGE_SECONDS:
                    continue
                if track.global_id is None:
                    self.create_identity(track)
                active.append(ActiveTrackRef(channel=channel, track=track))
        return active

    def match_all_active(
        self,
        trackers: dict[int, LocalPersonTracker],
        now: float,
        newly_confirmed_keys: set[TrackKey],
    ) -> list[ActiveMatchEvent]:
        self.synchronize_tracks(trackers)
        active = self.active_tracks(trackers, now)
        self.active_local_tracks_count = len(active)
        self.active_global_ids_count = len({
            self.find(ref.track.global_id)  # type: ignore[arg-type]
            for ref in active
        })
        if len(active) < 2:
            return []

        # Candidate lists contain only different cameras and different current
        # global identities. Same-camera tracks must never be merged here.
        ranked_candidates: dict[int, list[tuple[float, int]]] = {}
        for first_index, first in enumerate(active):
            candidates: list[tuple[float, int]] = []
            first_gid = self.find(first.track.global_id)  # type: ignore[arg-type]
            for second_index, second in enumerate(active):
                if first_index == second_index or first.channel == second.channel:
                    continue
                second_gid = self.find(second.track.global_id)  # type: ignore[arg-type]
                if first_gid == second_gid:
                    continue
                similarity = cosine_similarity(
                    first.track.embedding, second.track.embedding  # type: ignore[arg-type]
                )
                candidates.append((similarity, second_index))
            candidates.sort(key=lambda item: item[0], reverse=True)
            ranked_candidates[first_index] = candidates

        accepted_pairs: list[tuple[float, int, int]] = []
        seen_pairs: set[tuple[int, int]] = set()

        for first_index, candidates in ranked_candidates.items():
            if not candidates:
                continue
            best_similarity, second_index = candidates[0]
            second_best = candidates[1][0] if len(candidates) > 1 else -1.0
            margin = best_similarity - second_best

            if best_similarity < self.similarity_threshold:
                continue
            if len(candidates) > 1 and margin < self.min_margin:
                continue

            reverse_candidates = ranked_candidates.get(second_index, [])
            if not reverse_candidates:
                continue
            reverse_similarity, reverse_best_index = reverse_candidates[0]
            reverse_second_best = (
                reverse_candidates[1][0] if len(reverse_candidates) > 1 else -1.0
            )
            reverse_margin = reverse_similarity - reverse_second_best

            if reverse_best_index != first_index:
                continue
            if reverse_similarity < self.similarity_threshold:
                continue
            if len(reverse_candidates) > 1 and reverse_margin < self.min_margin:
                continue

            pair = tuple(sorted((first_index, second_index)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            accepted_pairs.append((min(best_similarity, reverse_similarity), *pair))

        events: list[ActiveMatchEvent] = []
        for similarity, first_index, second_index in sorted(
            accepted_pairs, reverse=True
        ):
            first = active[first_index]
            second = active[second_index]
            first_gid = self.find(first.track.global_id)  # type: ignore[arg-type]
            second_gid = self.find(second.track.global_id)  # type: ignore[arg-type]
            if first_gid == second_gid:
                continue

            canonical = self._union(first_gid, second_gid)

            # Prefer logging an established track as source and a newly
            # confirmed track as destination. Otherwise use earlier first_seen.
            first_is_new = first.key in newly_confirmed_keys
            second_is_new = second.key in newly_confirmed_keys

            if first_is_new and not second_is_new:
                source, destination = second, first
            elif second_is_new and not first_is_new:
                source, destination = first, second
            elif first.track.first_seen_at <= second.track.first_seen_at:
                source, destination = first, second
            else:
                source, destination = second, first

            events.append(
                ActiveMatchEvent(
                    global_id=canonical,
                    from_channel=source.channel,
                    from_local_id=source.track.local_id,
                    to_channel=destination.channel,
                    to_local_id=destination.track.local_id,
                    similarity=similarity,
                )
            )

        self.synchronize_tracks(trackers)
        self.active_global_ids_count = len({
            self.find(ref.track.global_id)  # type: ignore[arg-type]
            for ref in active
        })
        return events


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
# Inference, ReID, tracking, and rendering
# =============================================================================


def parse_person_detections(result: object) -> list[Detection]:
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
        detections.append(
            Detection(
                box=box,
                confidence=float(confidence),
            )
        )
    return detections


def assign_batch_reid_embeddings(
    packets_by_channel: dict[int, FramePacket],
    detections_by_channel: dict[int, list[Detection]],
    embedder: TorchreidEmbedder,
) -> int:
    crops: list[np.ndarray] = []
    references: list[tuple[int, int]] = []

    for channel, detections in detections_by_channel.items():
        frame = packets_by_channel[channel].image
        for detection_index, detection in enumerate(detections):
            crop = extract_reid_crop(frame, detection.box)
            if crop is None:
                continue
            crops.append(crop)
            references.append((channel, detection_index))

    embeddings = embedder.extract(crops)
    for (channel, detection_index), embedding in zip(references, embeddings):
        detections_by_channel[channel][detection_index].embedding = embedding

    return len(embeddings)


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
        state_text = (
            "active-reid" if track.confirmed
            else f"tentative {track.hits}/{LOCAL_CONFIRM_HITS}"
        )
        embedding_text = "E" if track.embedding is not None else "noE"
        label = (
            f"{global_text}/L{track.local_id} {track.confidence:.2f} "
            f"{state_text} {embedding_text}"
        )
        cv2.putText(
            display,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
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
    detector: YOLO,
    embedder: TorchreidEmbedder,
    trackers: dict[int, LocalPersonTracker],
    global_manager: ActiveGlobalIdentityManager,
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
            results = detector.predict(source=images, **predict_arguments)
        except Exception as error:
            print(f"[DETECTOR ERROR] {error}")
            stop_event.wait(0.05)
            continue

        packets_by_channel = {
            channel: packet
            for channel, packet in zip(batch_channels, batch_packets)
        }
        detections_by_channel = {
            channel: parse_person_detections(result)
            for channel, result in zip(batch_channels, results)
        }

        try:
            embedded_count = assign_batch_reid_embeddings(
                packets_by_channel=packets_by_channel,
                detections_by_channel=detections_by_channel,
                embedder=embedder,
            )
        except Exception as error:
            print(f"[REID ERROR] {error}")
            stop_event.wait(0.05)
            continue

        inference_ms = (perf_counter() - inference_start) * 1000.0
        now = perf_counter()
        newly_confirmed_keys: set[TrackKey] = set()

        # First update every camera so the active matcher sees a consistent
        # multi-camera snapshot rather than one camera at a time.
        for channel in batch_channels:
            packet = packets_by_channel[channel]
            last_processed_ids[channel] = packet.frame_id
            frame_height, frame_width = packet.image.shape[:2]
            tracker = trackers[channel]

            newly_confirmed, ended_tracks = tracker.update(
                detections=detections_by_channel[channel],
                frame_width=frame_width,
                frame_height=frame_height,
                now=now,
            )

            for ended_track in ended_tracks:
                if ended_track.confirmed and ended_track.global_id is not None:
                    event_logger.log(
                        event="LOST",
                        global_id=global_manager.find(ended_track.global_id),
                        channel=channel,
                        local_id=ended_track.local_id,
                        confidence=ended_track.confidence,
                        box=ended_track.box,
                    )

            for track in newly_confirmed:
                global_id = global_manager.create_identity(track)
                newly_confirmed_keys.add((channel, track.local_id))
                event_logger.log(
                    event="DISCOVERED",
                    global_id=global_id,
                    channel=channel,
                    local_id=track.local_id,
                    confidence=track.confidence,
                    box=track.box,
                )

        # Compare every active confirmed track to every active confirmed track
        # from every other channel. Accepted matches merge global IDs.
        match_events = global_manager.match_all_active(
            trackers=trackers,
            now=now,
            newly_confirmed_keys=newly_confirmed_keys,
        )

        for event in match_events:
            destination = trackers[event.to_channel].tracks.get(event.to_local_id)
            if destination is None:
                continue
            event_logger.log(
                event="HANDOVER_ACTIVE",
                global_id=event.global_id,
                channel=event.to_channel,
                local_id=event.to_local_id,
                confidence=destination.confidence,
                box=destination.box,
                from_channel=event.from_channel,
                from_local_id=event.from_local_id,
                similarity=event.similarity,
            )

        for channel in batch_channels:
            packet = packets_by_channel[channel]
            tracker = trackers[channel]
            annotated = draw_channel_result(
                frame=packet.image,
                channel=channel,
                tracker=tracker,
                inference_ms=inference_ms,
            )
            cv2.putText(
                annotated,
                f"ReID crops in batch: {embedded_count}",
                (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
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
    global_manager: ActiveGlobalIdentityManager,
    log_path: Path,
    stream_type: str,
) -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    active_local_tracks = global_manager.active_local_tracks_count
    active_global_ids = global_manager.active_global_ids_count
    lines = [
        "ACTIVE ALL-TO-ALL REID",
        f"stream: {stream_type}",
        f"active local tracks: {active_local_tracks}",
        f"active global IDs: {active_global_ids}",
        f"created IDs: {global_manager.total_entities}",
        f"active merges: {global_manager.total_active_merges}",
        f"similarity threshold: {global_manager.similarity_threshold:.2f}",
        f"margin: {global_manager.min_margin:.2f}",
        f"log: {log_path.name}",
    ]
    for index, line in enumerate(lines):
        cv2.putText(
            tile,
            line,
            (14, 24 + index * 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50 if index else 0.60,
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
        "G# = merged global ReID identity",
        "L# = local ID inside this camera",
        "E  = learned ReID embedding present",
        "No zones or departure gating",
    ]
    for index, line in enumerate(lines):
        cv2.putText(
            tile,
            line,
            (14, 26 + index * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50 if index else 0.62,
            (0, 255, 255) if index == 0 else (220, 220, 220),
            2 if index == 0 else 1,
            cv2.LINE_AA,
        )
    return tile


def build_mosaic(
    channel_states: dict[int, ChannelState],
    global_manager: ActiveGlobalIdentityManager,
    log_path: Path,
    stream_type: str,
) -> np.ndarray:
    tiles = [
        make_channel_tile(channel_states[channel].snapshot())
        for channel in CHANNELS
    ]
    tiles.append(
        make_status_tile(
            global_manager=global_manager,
            log_path=log_path,
            stream_type=stream_type,
        )
    )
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
            "Display ten NVR channels, detect people, extract Torchreid OSNet "
            "embeddings, and compare all active cross-camera tracks all-to-all."
        )
    )
    parser.add_argument("--model", default=DETECTOR_MODEL_PATH)
    parser.add_argument(
        "--stream-type",
        choices=("main", "sub"),
        default=DEFAULT_STREAM_TYPE,
    )
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD)
    parser.add_argument("--reid-model", default=REID_MODEL_NAME)
    parser.add_argument(
        "--reid-weights",
        type=Path,
        default=DEFAULT_REID_WEIGHTS,
        help="Torchreid checkpoint matching --reid-model.",
    )
    parser.add_argument(
        "--reid-threshold",
        type=float,
        default=ACTIVE_REID_SIMILARITY_THRESHOLD,
    )
    parser.add_argument(
        "--reid-margin",
        type=float,
        default=ACTIVE_REID_MIN_SECOND_BEST_MARGIN,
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
    print(f"[CONFIG] detector={args.model}")
    print(f"[CONFIG] detector_device={DEVICE} half={USE_HALF} imgsz={args.imgsz}")
    print(f"[CONFIG] reid_model={args.reid_model}")
    print(f"[CONFIG] reid_weights={args.reid_weights.resolve()}")
    print(f"[CONFIG] reid_device={REID_DEVICE}")
    print(
        f"[CONFIG] active threshold={args.reid_threshold:.3f} "
        f"margin={args.reid_margin:.3f}"
    )
    print(f"[CONFIG] event_log={args.log.resolve()}")

    detector = YOLO(args.model)
    embedder = TorchreidEmbedder(
        model_name=args.reid_model,
        weights_path=args.reid_weights,
        device=REID_DEVICE,
    )

    channel_states = {channel: ChannelState(channel) for channel in CHANNELS}
    trackers = {channel: LocalPersonTracker(channel) for channel in CHANNELS}
    global_manager = ActiveGlobalIdentityManager(
        similarity_threshold=args.reid_threshold,
        min_margin=args.reid_margin,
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
            detector,
            embedder,
            trackers,
            global_manager,
            event_logger,
            args.imgsz,
            args.conf,
        ),
        name="BatchedYOLOAndReIDInference",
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
                path = SNAPSHOT_DIR / f"active_reid_mosaic_{timestamp}.jpg"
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
