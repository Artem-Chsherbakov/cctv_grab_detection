from __future__ import annotations

import argparse
import csv
import json
import math
import os
import threading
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

#CHANNELS = [5, 6, 7, 8, 9, 10, 11, 13, 14, 15]
CHANNELS = [13, 14]
HOST = "192.168.3.11"   
RTSP_PORT = 554
DEFAULT_STREAM_TYPE = "sub"

DETECTOR_MODEL_PATH = "yolo11x.pt"
PERSON_CLASS_ID = 0
CONFIDENCE_THRESHOLD = 0.35
IMAGE_SIZE = 640
MAX_DETECTIONS_PER_CAMERA = 40

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()
REID_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Torchreid OSNet settings. The checkpoint must be a person-ReID checkpoint.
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
PERSON_EMBEDDING_EMA_ALPHA = 0.12

OPEN_TIMEOUT_MS = 3000
READ_TIMEOUT_MS = 1500
RECONNECT_DELAY_SECONDS = 0.35

# Local tracking is independent for every camera. Pearson ReID similarity assists
# local association, but image-plane geometry remains dominant.
LOCAL_CONFIRM_HITS = 3
LOCAL_MAX_MISSES = 7
LOCAL_TRACK_TIMEOUT_SECONDS = 1.4
LOCAL_MIN_IOU = 0.05
LOCAL_MAX_CENTER_DISTANCE = 0.22
LOCAL_MATCH_MIN_SCORE = 0.22
LOCAL_REID_WEIGHT = 0.22
ACTIVE_TRACK_MAX_AGE_SECONDS = 1.25

# Persistent person registry. A newly confirmed local track is assigned to the
# existing PersonEntity with the highest Pearson correlation when that maximum
# reaches this threshold; otherwise a new PersonEntity is created.
NEW_PERSON_SIMILARITY_THRESHOLD = 0.76
NEW_PERSON_LOG_TOP_K = 5
REID_BANK_MIN_DELTA = 0.2
NEW_PERSON_MERGE_WINDOW_SECONDS = 20.0

# Cross-camera handover uses the same Pearson threshold as new-person assignment.
# Zones remain optional overlays for visualization and occupancy labels only.
ZONE_BBOX_OVERLAP_MIN_FRACTION = 0.02

HANDOVER_ZONES_PATH = Path("handover_zones.json")

# UI layout: 10 feeds in a 4 x 3 mosaic, leaving two status tiles.
MOSAIC_COLUMNS = 3
MOSAIC_ROWS = 2
TILE_WIDTH = 960
TILE_HEIGHT = 540
WINDOW_TITLE = "YOLO11 + OSNet Zone-Gated Multi-Camera ReID"
WINDOW_WIDTH = MOSAIC_COLUMNS * TILE_WIDTH
WINDOW_HEIGHT = MOSAIC_ROWS * TILE_HEIGHT

DEFAULT_LOG_PATH = Path("multicam_zone_reid_events.csv")
SNAPSHOT_DIR = Path("multicam_zone_reid_snapshots")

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
    inside_zone_names: set[str] = field(default_factory=set)
    zone_entered_at: dict[str, float] = field(default_factory=dict)
    zone_config_version: int = -1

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
class HandoverZone:
    channel: int
    name: str
    points: tuple[Point, Point, Point, Point]  # normalized coordinates
    links: tuple[int, ...]

    @property
    def key(self) -> tuple[int, str]:
        return self.channel, self.name


@dataclass
class PersonEntity:
    person_id: int
    embedding: np.ndarray
    created_at: float
    last_seen_at: float
    active_tracks: dict[TrackKey, float] = field(default_factory=dict)
    channels: set[int] = field(default_factory=set)
    embedding_updates: int = 1
    probation_until: Optional[float] = None


@dataclass(frozen=True)
class PersonAssignment:
    person_id: int
    created_new: bool
    similarity: Optional[float]


@dataclass(frozen=True)
class HandoverMatch:
    person_id: int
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
    """Batch person-ReID feature extractor backed by Torchreid."""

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
                "Install the official deep-person-reid package."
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
# Handover-zone configuration
# =============================================================================


class HandoverZoneConfig:
    """Thread-safe loader and validator for four-point handover zones.

    JSON format:

    {
      "channels": {
        "5": [
          {
            "name": "door_east",
            "points": [[0.75, 0.10], [0.98, 0.10],
                       [0.98, 0.95], [0.75, 0.95]],
            "links": [6, 7]
          }
        ],
        "6": [
          {
            "name": "door_west",
            "points": [[0.00, 0.10], [0.25, 0.10],
                       [0.25, 0.95], [0.00, 0.95]],
            "links": [5]
          }
        ]
      }
    }

    Points are normalized to the source frame. A link chA -> chB is effective
    only when at least one zone on chB links back to chA.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.version = 0
        self.zones_by_channel: dict[int, tuple[HandoverZone, ...]] = {
            channel: tuple() for channel in CHANNELS
        }
        self.missing_reciprocal_links: tuple[str, ...] = tuple()
        self.config_errors: tuple[str, ...] = tuple()
        self.ensure_template()
        self.reload()

    def ensure_template(self) -> None:
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "channels": {str(channel): [] for channel in CHANNELS},
            "_setup_note": (
                "Run with --setup-zones to draw zone polygons and auto names. "
                "Edit each zone's links array manually afterward."
            ),
            "_example": {
                "name": "zone_1",
                "points": [
                    [0.75, 0.10],
                    [0.98, 0.10],
                    [0.98, 0.95],
                    [0.75, 0.95],
                ],
                "links": [],
            },
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[ZONES] Created template: {self.path.resolve()}")

    @staticmethod
    def _parse_zone(channel: int, raw: object, index: int) -> HandoverZone:
        if not isinstance(raw, dict):
            raise ValueError(f"ch{channel} zone #{index} must be an object")

        name = str(raw.get("name", f"zone_{index + 1}")).strip()
        if not name:
            raise ValueError(f"ch{channel} zone #{index} has an empty name")

        raw_points = raw.get("points")
        if not isinstance(raw_points, list) or len(raw_points) != 4:
            raise ValueError(f"ch{channel}/{name}: points must contain four [x,y] pairs")

        points: list[Point] = []
        for point_index, raw_point in enumerate(raw_points):
            if not isinstance(raw_point, list) or len(raw_point) != 2:
                raise ValueError(
                    f"ch{channel}/{name}: point #{point_index} must be [x,y]"
                )
            x = float(raw_point[0])
            y = float(raw_point[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(
                    f"ch{channel}/{name}: normalized point {(x, y)} is outside [0,1]"
                )
            points.append((x, y))

        contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
        if not cv2.isContourConvex(contour):
            raise ValueError(f"ch{channel}/{name}: four points must form a convex polygon")
        if abs(float(cv2.contourArea(contour))) < 1e-6:
            raise ValueError(f"ch{channel}/{name}: polygon area is zero")

        raw_links = raw.get("links", [])
        if not isinstance(raw_links, list):
            raise ValueError(f"ch{channel}/{name}: links must be a list of channels")

        links: list[int] = []
        for value in raw_links:
            target = int(value)
            if target not in CHANNELS:
                raise ValueError(
                    f"ch{channel}/{name}: linked channel {target} is not configured"
                )
            if target == channel:
                raise ValueError(f"ch{channel}/{name}: a zone cannot link to itself")
            if target not in links:
                links.append(target)

        return HandoverZone(
            channel=channel,
            name=name,
            points=(points[0], points[1], points[2], points[3]),
            links=tuple(links),
        )

    def reload(self) -> None:
        errors: list[str] = []
        parsed: dict[int, list[HandoverZone]] = {
            channel: [] for channel in CHANNELS
        }

        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            channel_payload = payload.get("channels", payload)
            if not isinstance(channel_payload, dict):
                raise ValueError("top-level 'channels' must be an object")

            for channel in CHANNELS:
                raw_zones = channel_payload.get(str(channel), [])
                if not isinstance(raw_zones, list):
                    errors.append(f"ch{channel}: zone value must be a list")
                    continue

                names: set[str] = set()
                for index, raw_zone in enumerate(raw_zones):
                    try:
                        zone = self._parse_zone(channel, raw_zone, index)
                    except Exception as error:
                        errors.append(str(error))
                        continue
                    if zone.name in names:
                        errors.append(f"ch{channel}: duplicate zone name '{zone.name}'")
                        continue
                    names.add(zone.name)
                    parsed[channel].append(zone)

        except Exception as error:
            errors.append(f"Could not load {self.path}: {error}")

        missing: list[str] = []
        for source_channel, zones in parsed.items():
            for zone in zones:
                for target_channel in zone.links:
                    reverse_exists = any(
                        source_channel in reverse_zone.links
                        for reverse_zone in parsed[target_channel]
                    )
                    if not reverse_exists:
                        missing.append(
                            f"ch{source_channel}/{zone.name} -> ch{target_channel}: "
                            f"missing reverse zone on ch{target_channel} linking to ch{source_channel}"
                        )

        with self.lock:
            self.zones_by_channel = {
                channel: tuple(zones) for channel, zones in parsed.items()
            }
            self.missing_reciprocal_links = tuple(missing)
            self.config_errors = tuple(errors)
            self.version += 1

        total = sum(len(zones) for zones in parsed.values())
        print(
            f"[ZONES] Loaded {total} zones from {self.path.resolve()} | "
            f"errors={len(errors)} missing_reverse_links={len(missing)}"
        )
        for message in errors:
            print(f"[ZONE CONFIG ERROR] {message}")
        for message in missing:
            print(f"[ZONE LINK WARNING] {message}")

    def snapshot(
        self,
    ) -> tuple[int, dict[int, tuple[HandoverZone, ...]], tuple[str, ...], tuple[str, ...]]:
        with self.lock:
            return (
                self.version,
                dict(self.zones_by_channel),
                self.missing_reciprocal_links,
                self.config_errors,
            )

    def zones_for_channel(self, channel: int) -> tuple[HandoverZone, ...]:
        with self.lock:
            return self.zones_by_channel.get(channel, tuple())

    def has_reverse_link(self, source_channel: int, target_channel: int) -> bool:
        with self.lock:
            return any(
                source_channel in zone.links
                for zone in self.zones_by_channel.get(target_channel, tuple())
            )

    def effective_links(self, zone: HandoverZone) -> tuple[int, ...]:
        return tuple(
            target
            for target in zone.links
            if self.has_reverse_link(zone.channel, target)
        )

    def destination_zones(
        self,
        source_channel: int,
        target_channel: int,
    ) -> tuple[HandoverZone, ...]:
        if not self.has_reverse_link(source_channel, target_channel):
            return tuple()
        with self.lock:
            return tuple(
                zone
                for zone in self.zones_by_channel.get(target_channel, tuple())
                if source_channel in zone.links
            )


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
        "person_id",
        "channel",
        "local_id",
        "from_channel",
        "from_local_id",
        "source_zone",
        "destination_zone",
        "similarity",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "details",
    ]

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.recent_messages: deque[str] = deque(maxlen=8)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not self.path.exists() or self.path.stat().st_size == 0
        if needs_header:
            with self.path.open("w", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.FIELDNAMES).writeheader()

    def log(
        self,
        event: str,
        person_id: int,
        channel: int,
        local_id: int,
        confidence: float,
        box: Box,
        *,
        from_channel: Optional[int] = None,
        from_local_id: Optional[int] = None,
        source_zone: Optional[str] = None,
        destination_zone: Optional[str] = None,
        similarity: Optional[float] = None,
        details: str = "",
    ) -> None:
        x1, y1, x2, y2 = box
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        row = {
            "timestamp": timestamp,
            "event": event,
            "person_id": person_id,
            "channel": channel,
            "local_id": local_id,
            "from_channel": "" if from_channel is None else from_channel,
            "from_local_id": "" if from_local_id is None else from_local_id,
            "source_zone": "" if source_zone is None else source_zone,
            "destination_zone": "" if destination_zone is None else destination_zone,
            "similarity": "" if similarity is None else f"{similarity:.5f}",
            "confidence": f"{confidence:.5f}",
            "x1": f"{x1:.1f}",
            "y1": f"{y1:.1f}",
            "x2": f"{x2:.1f}",
            "y2": f"{y2:.1f}",
            "details": details,
        }

        similarity_text = "" if similarity is None else f" r={similarity:.3f}"
        if event == "HANDOVER_MATCH":
            message = (
                f"HANDOVER P{person_id}: ch{from_channel}/L{from_local_id} -> "
                f"ch{channel}/L{local_id}{similarity_text}"
            )
        elif event == "ZONE_WATCH_STARTED":
            message = (
                f"WATCH P{person_id}: ch{channel}/{source_zone} -> {details}"
            )
        elif event == "ZONE_WATCH_EXPIRED":
            message = f"EXPIRED P{person_id}: ch{channel}/{source_zone}"
        elif event == "PERSON_CREATED":
            message = f"NEW P{person_id}: ch{channel}/L{local_id}"
        elif event == "PERSON_RECOGNIZED":
            message = f"REID P{person_id}: ch{channel}/L{local_id}{similarity_text}"
        else:
            message = f"{event} P{person_id}: ch{channel}/L{local_id}{similarity_text}"

        with self.lock:
            with self.path.open("a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.FIELDNAMES).writerow(row)
            self.recent_messages.appendleft(message)

        print(f"[{timestamp}] {message}")

    def recent(self, count: int = 6) -> list[str]:
        with self.lock:
            return list(self.recent_messages)[:count]


# =============================================================================
# Geometry and embedding helpers
# =============================================================================


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return vector
    return vector / norm


def pearson_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Pearson correlation between equally sized ReID embedding vectors."""
    first = np.asarray(first, dtype=np.float32).reshape(-1)
    second = np.asarray(second, dtype=np.float32).reshape(-1)
    if first.size != second.size or first.size == 0:
        return -1.0

    first_centered = first - float(first.mean())
    second_centered = second - float(second.mean())
    denominator = float(
        np.linalg.norm(first_centered) * np.linalg.norm(second_centered)
    )
    if denominator < 1e-12:
        return -1.0
    return float(np.clip(
        np.dot(first_centered, second_centered) / denominator,
        -1.0,
        1.0,
    ))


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
    return np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def zone_polygon_pixels(
    zone: HandoverZone,
    frame_width: int,
    frame_height: int,
) -> np.ndarray:
    return np.asarray(
        [
            [
                float(np.clip(x * frame_width, 0, max(0, frame_width - 1))),
                float(np.clip(y * frame_height, 0, max(0, frame_height - 1))),
            ]
            for x, y in zone.points
        ],
        dtype=np.float32,
    )


def bbox_zone_overlap_fraction(
    box: Box,
    zone: HandoverZone,
    frame_width: int,
    frame_height: int,
) -> float:
    x1, y1, x2, y2 = box
    box_width = max(0.0, x2 - x1)
    box_height = max(0.0, y2 - y1)
    box_area = box_width * box_height
    if box_area <= 1e-6:
        return 0.0

    rectangle = np.asarray(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=np.float32,
    )
    polygon = zone_polygon_pixels(zone, frame_width, frame_height)
    try:
        intersection_area, _ = cv2.intersectConvexConvex(rectangle, polygon)
    except cv2.error:
        return 0.0
    return float(max(0.0, intersection_area) / box_area)


def track_zones(
    track: LocalPersonTrack,
    zones: tuple[HandoverZone, ...],
    frame_width: int,
    frame_height: int,
    minimum_overlap: float,
) -> set[str]:
    return {
        zone.name
        for zone in zones
        if bbox_zone_overlap_fraction(
            track.box, zone, frame_width, frame_height
        ) >= minimum_overlap
    }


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

        appearance = max(
            0.0,
            pearson_similarity(track.embedding, detection.embedding),
        )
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

        for _score, track_id, detection_index in sorted(
            candidate_pairs, reverse=True
        ):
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
            self.tracks[local_id] = LocalPersonTrack(
                local_id=local_id,
                box=detection.box,
                confidence=detection.confidence,
                first_seen_at=now,
                last_seen_at=now,
                embedding=detection.embedding,
            )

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
# Persistent PersonEntity registry
# =============================================================================


class PersonRegistry:
    """Persistent person objects indexed by canonical person ID.

    Each person keeps a bank of ReID vectors. Matching compares a detection
    against every vector in every person's bank (best score per person wins).
    New vectors are added when they differ by at least REID_BANK_MIN_DELTA from
    the nearest vector already stored for that person. Newly created people
    remain in probation for NEW_PERSON_MERGE_WINDOW_SECONDS and can merge into
    an existing person if any bank vector correlates above threshold.
    """

    def __init__(self, new_person_threshold: float) -> None:
        self.lock = threading.RLock()
        self.new_person_threshold = new_person_threshold
        self.next_person_id = 1
        self.parent: dict[int, int] = {}
        self.entities: dict[int, PersonEntity] = {}
        self.comparison_bank: dict[int, list[np.ndarray]] = {}
        self.total_created = 0
        self.total_recognized = 0
        self.total_merges = 0
        self.total_probation_merges = 0

    def resolve(self, person_id: int) -> int:
        with self.lock:
            parent = self.parent.setdefault(person_id, person_id)
            if parent != person_id:
                self.parent[person_id] = self.resolve(parent)
            return self.parent[person_id]

    @staticmethod
    def _max_similarity_to_vectors(
        embedding: np.ndarray,
        vectors: list[np.ndarray],
    ) -> float:
        if not vectors:
            return -1.0
        return max(pearson_similarity(embedding, vector) for vector in vectors)

    def _bank_vectors_for_person(self, person_id: int) -> list[np.ndarray]:
        root = self.resolve(person_id)
        return list(self.comparison_bank.get(root, []))

    def _should_add_vector_to_bank(
        self,
        embedding: np.ndarray,
        bank: list[np.ndarray],
    ) -> bool:
        if not bank:
            return True
        nearest = self._max_similarity_to_vectors(embedding, bank)
        return nearest < 1.0 - REID_BANK_MIN_DELTA

    def _append_vector_to_bank(self, person_id: int, embedding: np.ndarray) -> bool:
        root = self.resolve(person_id)
        normalized = l2_normalize(embedding)
        bank = self.comparison_bank.setdefault(root, [])
        if not self._should_add_vector_to_bank(normalized, bank):
            return False
        bank.append(normalized.copy())
        return True

    def _max_similarity_to_person(
        self,
        embedding: np.ndarray,
        person_id: int,
    ) -> float:
        root = self.resolve(person_id)
        return self._max_similarity_to_vectors(
            embedding,
            self.comparison_bank.get(root, []),
        )

    def _total_bank_vectors(self) -> int:
        return sum(len(vectors) for vectors in self.comparison_bank.values())

    def _create_person(
        self,
        embedding: np.ndarray,
        channel: int,
        track_key: TrackKey,
        now: float,
    ) -> int:
        person_id = self.next_person_id
        self.next_person_id += 1
        normalized = l2_normalize(embedding)
        self.parent[person_id] = person_id
        self.entities[person_id] = PersonEntity(
            person_id=person_id,
            embedding=normalized.copy(),
            created_at=now,
            last_seen_at=now,
            active_tracks={track_key: now},
            channels={channel},
            probation_until=now + NEW_PERSON_MERGE_WINDOW_SECONDS,
        )
        self.total_created += 1
        self.comparison_bank[person_id] = [normalized.copy()]
        return person_id

    def _union_reid_banks(self, source_person_id: int, absorbed_person_id: int) -> None:
        source_root = self.resolve(source_person_id)
        absorbed_root = self.resolve(absorbed_person_id)
        absorbed_vectors = self.comparison_bank.pop(absorbed_root, [])
        source_bank = self.comparison_bank.setdefault(source_root, [])
        for vector in absorbed_vectors:
            if self._should_add_vector_to_bank(vector, source_bank):
                source_bank.append(vector.copy())

    def _prune_stale_active_tracks(
        self,
        entity: PersonEntity,
        channel: int,
        tracker: LocalPersonTracker,
    ) -> None:
        stale_keys: list[TrackKey] = []
        for key in entity.active_tracks:
            if key[0] != channel:
                continue
            local_track = tracker.tracks.get(key[1])
            if local_track is None or local_track.misses > 0:
                stale_keys.append(key)
        for key in stale_keys:
            entity.active_tracks.pop(key, None)
        if stale_keys:
            entity.channels = {track_key[0] for track_key in entity.active_tracks}

    def _same_channel_conflict(
        self,
        entity: PersonEntity,
        channel: int,
        track_key: TrackKey,
        tracker: LocalPersonTracker,
    ) -> bool:
        self._prune_stale_active_tracks(entity, channel, tracker)
        for key in entity.active_tracks:
            if key == track_key:
                continue
            if key[0] != channel:
                continue
            local_track = tracker.tracks.get(key[1])
            if local_track is not None and local_track.misses == 0:
                return True
        return False

    def _collect_similarities(
        self,
        embedding: np.ndarray,
    ) -> list[tuple[int, float]]:
        similarities: list[tuple[int, float]] = []
        for person_id, bank_vectors in self.comparison_bank.items():
            if self.resolve(person_id) != person_id:
                continue
            if not bank_vectors:
                continue
            similarity = self._max_similarity_to_vectors(embedding, bank_vectors)
            similarities.append((person_id, similarity))
        similarities.sort(key=lambda item: item[1], reverse=True)
        return similarities

    def _best_recognition_candidate(
        self,
        similarities: list[tuple[int, float]],
        channel: int,
        track_key: TrackKey,
        tracker: LocalPersonTracker,
    ) -> tuple[Optional[int], float]:
        for person_id, similarity in similarities:
            entity = self.entities.get(person_id)
            if entity is None:
                continue
            if self._same_channel_conflict(entity, channel, track_key, tracker):
                continue
            return person_id, similarity
        return None, -1.0

    @staticmethod
    def _log_new_person_correlations(
        channel: int,
        local_id: int,
        similarities: list[tuple[int, float]],
        threshold: float,
        people_count: int,
        vector_count: int,
    ) -> None:
        print(
            f"[NEW PERSON REID] ch{channel}/L{local_id} vs bank "
            f"({people_count} people, {vector_count} vectors, "
            f"threshold={threshold:.3f}, top {NEW_PERSON_LOG_TOP_K}):"
        )
        if not similarities:
            print("  (none - first person in bank)")
            return
        for person_id, similarity in similarities[:NEW_PERSON_LOG_TOP_K]:
            marker = " *" if similarity >= threshold else ""
            print(f"  P{person_id}: r={similarity:.3f}{marker}")
        remaining = len(similarities) - NEW_PERSON_LOG_TOP_K
        if remaining > 0:
            print(f"  ... {remaining} more in bank")

    def assign_or_create(
        self,
        track: LocalPersonTrack,
        channel: int,
        now: float,
        tracker: LocalPersonTracker,
        trackers: dict[int, LocalPersonTracker],
    ) -> Optional[PersonAssignment]:
        if track.embedding is None:
            return None

        track_key = (channel, track.local_id)

        if track.global_id is not None:
            self.observe_track(track, channel, now, tracker, trackers)
            return PersonAssignment(self.resolve(track.global_id), False, None)

        with self.lock:
            similarities = self._collect_similarities(track.embedding)
            best_person_id, best_similarity = self._best_recognition_candidate(
                similarities=similarities,
                channel=channel,
                track_key=track_key,
                tracker=tracker,
            )

            if (
                best_person_id is not None
                and best_similarity >= self.new_person_threshold
            ):
                track.global_id = best_person_id
                self.total_recognized += 1
                recognized_person_id = best_person_id
                recognized_similarity = best_similarity
                created_new = False
            else:
                self._log_new_person_correlations(
                    channel=channel,
                    local_id=track.local_id,
                    similarities=similarities,
                    threshold=self.new_person_threshold,
                    people_count=len(self.comparison_bank),
                    vector_count=self._total_bank_vectors(),
                )
                recognized_person_id = self._create_person(
                    embedding=track.embedding,
                    channel=channel,
                    track_key=track_key,
                    now=now,
                )
                track.global_id = recognized_person_id
                recognized_similarity = (
                    None if best_person_id is None else best_similarity
                )
                created_new = True

        if created_new:
            self._try_probation_merge(
                person_id=recognized_person_id,
                embedding=track.embedding,
                now=now,
                trackers=trackers,
            )
            recognized_person_id = self.resolve(track.global_id)
        else:
            self.observe_track(track, channel, now, tracker, trackers)
            recognized_person_id = self.resolve(track.global_id)

        return PersonAssignment(
            person_id=recognized_person_id,
            created_new=created_new,
            similarity=recognized_similarity,
        )

    def _try_probation_merge(
        self,
        person_id: int,
        embedding: np.ndarray,
        now: float,
        trackers: dict[int, LocalPersonTracker],
    ) -> Optional[int]:
        person_id = self.resolve(person_id)
        entity = self.entities.get(person_id)
        if entity is None:
            return None
        if entity.probation_until is None or now > entity.probation_until:
            return None

        best_other_id: Optional[int] = None
        best_similarity = -1.0
        for other_id, bank_vectors in self.comparison_bank.items():
            other_root = self.resolve(other_id)
            if other_root != other_id or other_root == person_id:
                continue
            similarity = self._max_similarity_to_vectors(embedding, bank_vectors)
            if similarity > best_similarity:
                best_similarity = similarity
                best_other_id = other_root

        if (
            best_other_id is None
            or best_similarity < self.new_person_threshold
        ):
            return None

        canonical_person_id = self.merge_into(
            source_person_id=best_other_id,
            absorbed_person_id=person_id,
            trackers=trackers,
            now=now,
        )
        self.total_probation_merges += 1
        print(
            f"[PROBATION MERGE] P{person_id} -> P{canonical_person_id} "
            f"r={best_similarity:.3f} (window={NEW_PERSON_MERGE_WINDOW_SECONDS:.0f}s)"
        )
        return canonical_person_id

    def observe_track(
        self,
        track: LocalPersonTrack,
        channel: int,
        now: float,
        tracker: LocalPersonTracker,
        trackers: dict[int, LocalPersonTracker],
    ) -> None:
        if track.global_id is None or track.embedding is None:
            return
        with self.lock:
            person_id = self.resolve(track.global_id)
            track.global_id = person_id
            entity = self.entities.get(person_id)
            if entity is None:
                return

            entity.active_tracks[(channel, track.local_id)] = now
            entity.last_seen_at = now
            entity.channels.add(channel)

            alpha = float(np.clip(PERSON_EMBEDDING_EMA_ALPHA, 0.0, 1.0))
            entity.embedding = l2_normalize(
                (1.0 - alpha) * entity.embedding + alpha * track.embedding
            )
            entity.embedding_updates += 1
            self._append_vector_to_bank(person_id, track.embedding)

        merged_person_id = self._try_probation_merge(
            person_id=track.global_id,
            embedding=track.embedding,
            now=now,
            trackers=trackers,
        )
        if merged_person_id is not None:
            track.global_id = merged_person_id

    def mark_track_lost(
        self,
        channel: int,
        track: LocalPersonTrack,
    ) -> None:
        if track.global_id is None:
            return
        with self.lock:
            person_id = self.resolve(track.global_id)
            entity = self.entities.get(person_id)
            if entity is None:
                return
            entity.active_tracks.pop((channel, track.local_id), None)
            entity.channels = {key[0] for key in entity.active_tracks}

    def prune_active_references(self, now: float) -> None:
        with self.lock:
            for entity in self.entities.values():
                entity.active_tracks = {
                    key: seen_at
                    for key, seen_at in entity.active_tracks.items()
                    if now - seen_at <= ACTIVE_TRACK_MAX_AGE_SECONDS
                }
                entity.channels = {key[0] for key in entity.active_tracks}

    def merge_into(
        self,
        source_person_id: int,
        absorbed_person_id: int,
        trackers: dict[int, LocalPersonTracker],
        now: float,
    ) -> int:
        """Merge absorbed identity into source identity and preserve source ID."""
        with self.lock:
            source_root = self.resolve(source_person_id)
            absorbed_root = self.resolve(absorbed_person_id)
            if source_root == absorbed_root:
                return source_root

            source = self.entities[source_root]
            absorbed = self.entities[absorbed_root]

            source_weight = max(1, source.embedding_updates)
            absorbed_weight = max(1, absorbed.embedding_updates)
            merged_embedding = (
                source_weight * source.embedding
                + absorbed_weight * absorbed.embedding
            ) / float(source_weight + absorbed_weight)
            source.embedding = l2_normalize(merged_embedding)
            source.embedding_updates = source_weight + absorbed_weight
            source.last_seen_at = max(source.last_seen_at, absorbed.last_seen_at, now)
            source.active_tracks.update(absorbed.active_tracks)
            source.channels.update(absorbed.channels)
            if source.probation_until is None:
                source.probation_until = absorbed.probation_until
            elif absorbed.probation_until is not None:
                source.probation_until = max(
                    source.probation_until,
                    absorbed.probation_until,
                )

            self.parent[absorbed_root] = source_root
            del self.entities[absorbed_root]
            self._union_reid_banks(source_root, absorbed_root)
            self.total_merges += 1

            for tracker in trackers.values():
                for track in tracker.tracks.values():
                    if track.global_id is not None:
                        track.global_id = self.resolve(track.global_id)

            return source_root

    def similarity_to_person(
        self,
        embedding: np.ndarray,
        person_id: int,
    ) -> float:
        with self.lock:
            return self._max_similarity_to_person(embedding, person_id)

    def person_embedding(self, person_id: int) -> Optional[np.ndarray]:
        with self.lock:
            root = self.resolve(person_id)
            entity = self.entities.get(root)
            return None if entity is None else entity.embedding.copy()

    def stats(self) -> tuple[int, int, int, int, int, int]:
        with self.lock:
            active_people = sum(1 for entity in self.entities.values() if entity.channels)
            return (
                len(self.entities),
                self._total_bank_vectors(),
                active_people,
                self.total_recognized,
                self.total_merges,
                self.total_probation_merges,
            )


# =============================================================================
# Cross-channel ReID handover (no zone requirement)
# =============================================================================


class ZoneHandoverManager:
    def __init__(self, minimum_bbox_overlap: float) -> None:
        self.lock = threading.RLock()
        self.minimum_bbox_overlap = minimum_bbox_overlap
        self.total_matches = 0

    def update_zone_occupancy(
        self,
        trackers: dict[int, LocalPersonTracker],
        frame_sizes: dict[int, tuple[int, int]],
        zone_config: HandoverZoneConfig,
    ) -> None:
        """Track which optional zones each person occupies (display only)."""
        config_version, zones_by_channel, _, _ = zone_config.snapshot()

        for channel, tracker in trackers.items():
            frame_size = frame_sizes.get(channel)
            if frame_size is None:
                continue
            frame_width, frame_height = frame_size
            zones = zones_by_channel.get(channel, tuple())

            for track in tracker.visible_tracks():
                if not track.confirmed:
                    continue

                if track.zone_config_version != config_version:
                    previous_zones: set[str] = set()
                    track.zone_config_version = config_version
                else:
                    previous_zones = set(track.inside_zone_names)

                current_zones = track_zones(
                    track=track,
                    zones=zones,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    minimum_overlap=self.minimum_bbox_overlap,
                )
                now = perf_counter()
                entered_zones = current_zones - previous_zones
                exited_zones = previous_zones - current_zones
                for zone_name in entered_zones:
                    track.zone_entered_at[zone_name] = now
                for zone_name in exited_zones:
                    track.zone_entered_at.pop(zone_name, None)
                track.inside_zone_names = current_zones

    def match_cross_channel_tracks(
        self,
        trackers: dict[int, LocalPersonTracker],
        person_registry: PersonRegistry,
        now: float,
        event_logger: EventLogger,
    ) -> list[HandoverMatch]:
        """Merge identities when two tracks on different channels correlate highly.

        A handover is declared when Pearson similarity between their ReID
        embeddings reaches new_person_threshold. Zone occupancy is not required.
        """
        threshold = person_registry.new_person_threshold
        active_tracks: list[tuple[int, LocalPersonTrack]] = []
        for channel, tracker in trackers.items():
            for track in tracker.visible_tracks():
                if (
                    track.confirmed
                    and track.embedding is not None
                    and track.global_id is not None
                ):
                    active_tracks.append((channel, track))

        candidate_pairs: list[
            tuple[float, int, int, int, int, int, int]
        ] = []
        for left_index in range(len(active_tracks)):
            left_channel, left_track = active_tracks[left_index]
            for right_index in range(left_index + 1, len(active_tracks)):
                right_channel, right_track = active_tracks[right_index]
                if left_channel == right_channel:
                    continue

                left_person_id = person_registry.resolve(left_track.global_id)
                right_person_id = person_registry.resolve(right_track.global_id)
                if left_person_id == right_person_id:
                    continue

                similarity = max(
                    person_registry.similarity_to_person(
                        left_track.embedding,
                        right_person_id,
                    ),
                    person_registry.similarity_to_person(
                        right_track.embedding,
                        left_person_id,
                    ),
                )
                if similarity < threshold:
                    continue
                candidate_pairs.append(
                    (
                        similarity,
                        left_channel,
                        left_track.local_id,
                        right_channel,
                        right_track.local_id,
                        left_person_id,
                        right_person_id,
                    )
                )

        matches: list[HandoverMatch] = []
        merged_roots: set[int] = set()

        for (
            similarity,
            left_channel,
            left_local_id,
            right_channel,
            right_local_id,
            left_person_id,
            right_person_id,
        ) in sorted(candidate_pairs, reverse=True):
            source_root = person_registry.resolve(left_person_id)
            target_root = person_registry.resolve(right_person_id)
            if source_root == target_root:
                continue
            if source_root in merged_roots or target_root in merged_roots:
                continue

            canonical_person_id = person_registry.merge_into(
                source_person_id=source_root,
                absorbed_person_id=target_root,
                trackers=trackers,
                now=now,
            )
            merged_roots.add(canonical_person_id)

            right_track = trackers[right_channel].tracks.get(right_local_id)
            if right_track is None:
                continue

            match = HandoverMatch(
                person_id=canonical_person_id,
                from_channel=left_channel,
                from_local_id=left_local_id,
                to_channel=right_channel,
                to_local_id=right_local_id,
                similarity=similarity,
            )
            matches.append(match)
            with self.lock:
                self.total_matches += 1
            event_logger.log(
                event="HANDOVER_MATCH",
                person_id=canonical_person_id,
                channel=match.to_channel,
                local_id=match.to_local_id,
                confidence=right_track.confidence,
                box=right_track.box,
                from_channel=match.from_channel,
                from_local_id=match.from_local_id,
                similarity=match.similarity,
                details=(
                    f"reid_threshold={threshold:.3f} "
                    f"merged=P{target_root}->P{canonical_person_id}"
                ),
            )

        return matches

    def stats(self) -> int:
        with self.lock:
            return self.total_matches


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
                capture = open_stream(username, password, channel, stream_type)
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
# Inference, ReID, tracking, zones, and rendering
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
        detections.append(Detection(box=box, confidence=float(confidence)))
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


def person_color(person_id: Optional[int]) -> tuple[int, int, int]:
    if person_id is None:
        return (0, 200, 255)
    return (
        60 + (person_id * 53) % 196,
        60 + (person_id * 97) % 196,
        60 + (person_id * 149) % 196,
    )


def draw_handover_zones(
    frame: np.ndarray,
    channel: int,
    zone_config: HandoverZoneConfig,
) -> None:
    frame_height, frame_width = frame.shape[:2]
    for zone in zone_config.zones_for_channel(channel):
        valid_links = set(zone_config.effective_links(zone))
        missing_links = set(zone.links) - valid_links
        if missing_links and valid_links:
            color = (0, 165, 255)
        elif missing_links:
            color = (0, 0, 255)
        else:
            color = (0, 220, 120)

        polygon = zone_polygon_pixels(zone, frame_width, frame_height).astype(np.int32)
        cv2.polylines(frame, [polygon], True, color, 2, cv2.LINE_AA)
        anchor = tuple(int(value) for value in polygon[0])
        links = ",".join(str(value) for value in zone.links) or "none"
        warning = " !" if missing_links else ""
        cv2.putText(
            frame,
            f"{zone.name} -> [{links}]{warning}",
            (anchor[0] + 4, max(18, anchor[1] + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )


def draw_channel_result(
    frame: np.ndarray,
    channel: int,
    tracker: LocalPersonTracker,
    zone_config: HandoverZoneConfig,
    inference_ms: float,
) -> np.ndarray:
    display = frame.copy()
    draw_handover_zones(display, channel, zone_config)

    for track in tracker.visible_tracks():
        x1, y1, x2, y2 = (int(round(value)) for value in track.box)
        color = person_color(track.global_id)
        thickness = 2 if track.confirmed else 1
        cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness)

        person_text = "P?" if track.global_id is None else f"P{track.global_id}"
        state_text = (
            "confirmed" if track.confirmed
            else f"tentative {track.hits}/{LOCAL_CONFIRM_HITS}"
        )
        embedding_text = "E" if track.embedding is not None else "noE"
        zone_text = (
            " Z:" + ",".join(sorted(track.inside_zone_names))
            if track.inside_zone_names else ""
        )
        label = (
            f"{person_text}/L{track.local_id} {track.confidence:.2f} "
            f"{state_text} {embedding_text}{zone_text}"
        )
        cv2.putText(
            display,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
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
    person_registry: PersonRegistry,
    handover_manager: ZoneHandoverManager,
    zone_config: HandoverZoneConfig,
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
        frame_sizes: dict[int, tuple[int, int]] = {}

        # Update each local tracker first, then assign persistent PersonEntity IDs.
        for channel in batch_channels:
            packet = packets_by_channel[channel]
            last_processed_ids[channel] = packet.frame_id
            frame_height, frame_width = packet.image.shape[:2]
            frame_sizes[channel] = (frame_width, frame_height)
            tracker = trackers[channel]

            _newly_confirmed, ended_tracks = tracker.update(
                detections=detections_by_channel[channel],
                frame_width=frame_width,
                frame_height=frame_height,
                now=now,
            )

            for ended_track in ended_tracks:
                if ended_track.confirmed and ended_track.global_id is not None:
                    person_id = person_registry.resolve(ended_track.global_id)
                    event_logger.log(
                        event="LOST",
                        person_id=person_id,
                        channel=channel,
                        local_id=ended_track.local_id,
                        confidence=ended_track.confidence,
                        box=ended_track.box,
                    )
                    person_registry.mark_track_lost(channel, ended_track)

            for track in tracker.visible_tracks():
                if not track.confirmed or track.embedding is None:
                    continue
                had_identity = track.global_id is not None
                assignment = person_registry.assign_or_create(
                    track, channel, now, tracker, trackers
                )
                if assignment is None:
                    continue
                if not had_identity:
                    event_logger.log(
                        event=(
                            "PERSON_CREATED"
                            if assignment.created_new
                            else "PERSON_RECOGNIZED"
                        ),
                        person_id=assignment.person_id,
                        channel=channel,
                        local_id=track.local_id,
                        confidence=track.confidence,
                        box=track.box,
                        similarity=assignment.similarity,
                        details=(
                            f"new_person_threshold="
                            f"{person_registry.new_person_threshold:.3f}"
                        ),
                    )
                else:
                    person_registry.observe_track(
                        track, channel, now, tracker, trackers
                    )

        person_registry.prune_active_references(now)

        # For channels not included in this detector batch, use their latest
        # processed/raw dimensions if available so existing visible tracks can
        # still participate in zone matching.
        for channel in CHANNELS:
            if channel in frame_sizes:
                continue
            snapshot = channel_states[channel].snapshot()
            image = (
                snapshot.processed_frame
                if snapshot.processed_frame is not None
                else snapshot.frame
            )
            if image is not None:
                frame_sizes[channel] = (image.shape[1], image.shape[0])

        handover_manager.update_zone_occupancy(
            trackers=trackers,
            frame_sizes=frame_sizes,
            zone_config=zone_config,
        )
        handover_manager.match_cross_channel_tracks(
            trackers=trackers,
            person_registry=person_registry,
            now=now,
            event_logger=event_logger,
        )

        for channel in batch_channels:
            packet = packets_by_channel[channel]
            tracker = trackers[channel]
            annotated = draw_channel_result(
                frame=packet.image,
                channel=channel,
                tracker=tracker,
                zone_config=zone_config,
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


def put_lines(
    tile: np.ndarray,
    lines: list[str],
    start_y: int = 24,
    line_height: int = 20,
    header_index: int = 0,
) -> None:
    for index, line in enumerate(lines):
        y = start_y + index * line_height
        if y > TILE_HEIGHT - 8:
            break
        cv2.putText(
            tile,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 if index == header_index else 0.43,
            (0, 255, 255) if index == header_index else (220, 220, 220),
            2 if index == header_index else 1,
            cv2.LINE_AA,
        )


def make_status_tile(
    person_registry: PersonRegistry,
    handover_manager: ZoneHandoverManager,
    event_logger: EventLogger,
    log_path: Path,
    stream_type: str,
) -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    total_people, bank_vectors, active_people, recognized, merges, probation_merges = (
        person_registry.stats()
    )
    handover_matches = handover_manager.stats()
    lines = [
        "MULTI-CAM REID",
        f"stream: {stream_type}",
        (
            f"people: {total_people} | reid vectors: {bank_vectors} | "
            f"active: {active_people}"
        ),
        f"recognized: {recognized} | merges: {merges} | probation: {probation_merges}",
        f"handover matches: {handover_matches}",
        f"reid threshold: {person_registry.new_person_threshold:.2f}",
        f"log: {log_path.name}",
        "Recent:",
    ]
    lines.extend(event_logger.recent(4))
    put_lines(tile, lines, start_y=22, line_height=18)
    return tile


def make_zone_validation_tile(
    zone_config: HandoverZoneConfig,
) -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    _version, zones_by_channel, missing_links, errors = zone_config.snapshot()
    zone_count = sum(len(zones) for zones in zones_by_channel.values())
    lines = [
        "ZONE LINK VALIDATION",
        f"zones: {zone_count} | config: {zone_config.path.name}",
        "Z: reload JSON | S: snapshot | Q: quit",
    ]
    problems = list(errors) + list(missing_links)
    if not problems:
        lines.extend(["", "All configured links are reciprocal."])
    else:
        lines.append(f"Problems: {len(problems)}")
        for message in problems[:7]:
            # Compact text to fit the status tile.
            compact = message.replace("missing reverse zone on ", "no reverse on ")
            lines.append(compact[:62])
        if len(problems) > 7:
            lines.append(f"... {len(problems) - 7} more; see console")
    put_lines(tile, lines, start_y=24, line_height=20)
    return tile


def build_mosaic(
    channel_states: dict[int, ChannelState],
    person_registry: PersonRegistry,
    handover_manager: ZoneHandoverManager,
    zone_config: HandoverZoneConfig,
    event_logger: EventLogger,
    log_path: Path,
    stream_type: str,
) -> np.ndarray:
    tiles = [
        make_channel_tile(channel_states[channel].snapshot())
        for channel in CHANNELS
    ]
    tiles.append(
        make_status_tile(
            person_registry=person_registry,
            handover_manager=handover_manager,
            event_logger=event_logger,
            log_path=log_path,
            stream_type=stream_type,
        )
    )
    tiles.append(make_zone_validation_tile(zone_config))

    rows: list[np.ndarray] = []
    for row_index in range(MOSAIC_ROWS):
        start = row_index * MOSAIC_COLUMNS
        row_tiles = tiles[start:start + MOSAIC_COLUMNS]
        while len(row_tiles) < MOSAIC_COLUMNS:
            row_tiles.append(np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8))
        rows.append(np.hstack(row_tiles))
    return np.vstack(rows)


# =============================================================================
# Interactive handover-zone setup (mouse draw, manual links in JSON)
# =============================================================================

SETUP_WINDOW_TITLE = "Handover Zone Setup"
SETUP_DISPLAY_MAX_WIDTH = 1280


def _setup_point_distance(
    a: tuple[int, int],
    b: tuple[int, int],
) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _setup_normalize_pixel_point(
    point_px: tuple[int, int],
    frame_width: int,
    frame_height: int,
) -> Point:
    x, y = point_px
    return (
        float(np.clip(x / max(frame_width, 1), 0.0, 1.0)),
        float(np.clip(y / max(frame_height, 1), 0.0, 1.0)),
    )


def _setup_validate_normalized_quad(
    points: tuple[Point, Point, Point, Point],
) -> None:
    contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
    if not cv2.isContourConvex(contour):
        raise ValueError("four corners must form a convex polygon")
    if abs(float(cv2.contourArea(contour))) < 1e-6:
        raise ValueError("polygon area is zero")


def _setup_normalized_quad_from_four_corners(
    corners_px: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]],
    frame_width: int,
    frame_height: int,
) -> tuple[Point, Point, Point, Point]:
    points = tuple(
        _setup_normalize_pixel_point(corner_px, frame_width, frame_height)
        for corner_px in corners_px
    )
    _setup_validate_normalized_quad(points)
    return points


def _setup_points_to_json(points: tuple[Point, Point, Point, Point]) -> list[list[float]]:
    return [
        [round(float(x), 4), round(float(y), 4)]
        for x, y in points
    ]


def _setup_points_from_json(raw_points: object) -> Optional[tuple[Point, Point, Point, Point]]:
    if not isinstance(raw_points, list) or len(raw_points) != 4:
        return None
    points: list[Point] = []
    for raw_point in raw_points:
        if not isinstance(raw_point, list) or len(raw_point) != 2:
            return None
        points.append((float(raw_point[0]), float(raw_point[1])))
    return (points[0], points[1], points[2], points[3])


def load_zone_draft(path: Path) -> dict[int, list[dict]]:
    draft: dict[int, list[dict]] = {channel: [] for channel in CHANNELS}
    if not path.exists():
        return draft

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        channel_payload = payload.get("channels", payload)
        if not isinstance(channel_payload, dict):
            print(f"[ZONES] Invalid draft in {path.resolve()}; starting empty")
            return draft

        for channel in CHANNELS:
            raw_zones = channel_payload.get(str(channel), [])
            if not isinstance(raw_zones, list):
                continue
            zones: list[dict] = []
            for raw_zone in raw_zones:
                if not isinstance(raw_zone, dict):
                    continue
                points = _setup_points_from_json(raw_zone.get("points"))
                if points is None:
                    continue
                name = str(raw_zone.get("name", "")).strip()
                if not name:
                    continue
                raw_links = raw_zone.get("links", [])
                links: list[int] = []
                if isinstance(raw_links, list):
                    for value in raw_links:
                        try:
                            links.append(int(value))
                        except (TypeError, ValueError):
                            continue
                zones.append(
                    {
                        "name": name,
                        "points": _setup_points_to_json(points),
                        "links": links,
                    }
                )
            draft[channel] = zones
    except Exception as error:
        print(f"[ZONES] Failed to load draft from {path.resolve()}: {error}")

    return draft


def save_zone_draft(path: Path, draft: dict[int, list[dict]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "channels": {
            str(channel): draft.get(channel, [])
            for channel in CHANNELS
        },
        "_setup_note": (
            "Zone polygons and names are created with --setup-zones. "
            "Edit each zone's links array manually to connect channels."
        ),
    }
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp.replace(path)
    print(f"[ZONES] Saved draft to {path.resolve()}")


def next_incremental_zone_name(zones: list[dict]) -> str:
    highest = 0
    for zone in zones:
        name = str(zone.get("name", "")).strip()
        if not name.startswith("zone_"):
            continue
        suffix = name[5:]
        if suffix.isdigit():
            highest = max(highest, int(suffix))
    return f"zone_{highest + 1}"


@dataclass
class HandoverZoneSetupEditor:
    zones_path: Path
    channel: int
    zones_by_channel: dict[int, list[dict]]
    corner_points_display: list[tuple[int, int]] = field(default_factory=list)
    preview_point: Optional[tuple[int, int]] = None
    frame_size: tuple[int, int] = (1, 1)
    display_size: tuple[int, int] = (1, 1)

    def reset_draw(self) -> None:
        self.corner_points_display = []
        self.preview_point = None

    @property
    def draw_step(self) -> int:
        return len(self.corner_points_display)

    def zones_for_channel(self) -> list[dict]:
        return self.zones_by_channel.setdefault(self.channel, [])

    def display_to_frame(self, x: int, y: int) -> tuple[int, int]:
        frame_width, frame_height = self.frame_size
        display_width, display_height = self.display_size
        return (
            int(round(x * frame_width / max(display_width, 1))),
            int(round(y * frame_height / max(display_height, 1))),
        )

    def frame_to_display(self, x: float, y: float) -> tuple[int, int]:
        frame_width, frame_height = self.frame_size
        display_width, display_height = self.display_size
        return (
            int(round(x * display_width / max(frame_width, 1))),
            int(round(y * display_height / max(frame_height, 1))),
        )

    def normalized_points_from_display_corners(
        self,
        corners_display: list[tuple[int, int]],
    ) -> tuple[Point, Point, Point, Point]:
        frame_width, frame_height = self.frame_size
        corners_px = tuple(
            self.display_to_frame(x, y)
            for x, y in corners_display[:4]
        )
        return _setup_normalized_quad_from_four_corners(
            corners_px,
            frame_width,
            frame_height,
        )

    def add_zone(self, points: tuple[Point, Point, Point, Point]) -> str:
        zones = self.zones_for_channel()
        name = next_incremental_zone_name(zones)
        zones.append(
            {
                "name": name,
                "points": _setup_points_to_json(points),
                "links": [],
            }
        )
        save_zone_draft(self.zones_path, self.zones_by_channel)
        return name

    def delete_zone_at_display_point(self, x: int, y: int) -> Optional[str]:
        frame_x, frame_y = self.display_to_frame(x, y)
        frame_width, frame_height = self.frame_size
        zones = self.zones_for_channel()
        for index in range(len(zones) - 1, -1, -1):
            points = _setup_points_from_json(zones[index].get("points"))
            if points is None:
                continue
            polygon = zone_polygon_pixels(
                HandoverZone(
                    channel=self.channel,
                    name=str(zones[index].get("name", "")),
                    points=points,
                    links=tuple(),
                ),
                frame_width,
                frame_height,
            ).astype(np.int32)
            if cv2.pointPolygonTest(polygon, (frame_x, frame_y), False) >= 0:
                removed = str(zones[index].get("name", f"zone_{index + 1}"))
                zones.pop(index)
                save_zone_draft(self.zones_path, self.zones_by_channel)
                return removed
        return None


def handover_zone_setup_mouse_callback(
    event: int,
    x: int,
    y: int,
    flags: int,
    userdata: object,
) -> None:
    del flags
    editor = userdata
    if not isinstance(editor, HandoverZoneSetupEditor):
        return

    if event == cv2.EVENT_MOUSEMOVE:
        if 0 < editor.draw_step < 4:
            editor.preview_point = (x, y)
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        if editor.draw_step < 4:
            if editor.corner_points_display:
                last = editor.corner_points_display[-1]
                if _setup_point_distance(last, (x, y)) < 5.0:
                    return
            editor.corner_points_display.append((x, y))
            editor.preview_point = (x, y)

            if editor.draw_step < 4:
                return

            try:
                points = editor.normalized_points_from_display_corners(
                    editor.corner_points_display
                )
            except ValueError as error:
                print(f"[ZONES] Could not add zone: {error}")
                editor.reset_draw()
                return

            frame_width, frame_height = editor.frame_size
            name = editor.add_zone(points)
            print(
                f"[ZONES] Added ch{editor.channel}/{name} at feed "
                f"{frame_width}x{frame_height} (normalized); "
                f"edit links in {editor.zones_path.name}"
            )
            editor.reset_draw()
        return

    if event == cv2.EVENT_RBUTTONDOWN:
        if editor.draw_step > 0:
            editor.reset_draw()
            print("[ZONES] Cancelled zone draw")
            return
        removed = editor.delete_zone_at_display_point(x, y)
        if removed is not None:
            print(f"[ZONES] Deleted ch{editor.channel}/{removed}")


def draw_handover_zone_setup_overlay(
    display: np.ndarray,
    editor: HandoverZoneSetupEditor,
) -> None:
    frame_width, frame_height = editor.frame_size
    for index, raw_zone in enumerate(editor.zones_for_channel()):
        points = _setup_points_from_json(raw_zone.get("points"))
        if points is None:
            continue
        zone = HandoverZone(
            channel=editor.channel,
            name=str(raw_zone.get("name", f"zone_{index + 1}")),
            points=points,
            links=tuple(int(value) for value in raw_zone.get("links", [])),
        )
        polygon = zone_polygon_pixels(zone, frame_width, frame_height)
        display_polygon = np.asarray(
            [editor.frame_to_display(x, y) for x, y in polygon],
            dtype=np.int32,
        )
        links = raw_zone.get("links", [])
        color = (80, 220, 80) if links else (0, 200, 255)
        cv2.polylines(display, [display_polygon], True, color, 2, cv2.LINE_AA)
        anchor = tuple(int(value) for value in display_polygon[0])
        link_text = ",".join(str(value) for value in links) or "links: edit JSON"
        cv2.putText(
            display,
            f"{zone.name} [{link_text}]",
            (anchor[0] + 4, max(18, anchor[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    if editor.draw_step > 0:
        preview_points = list(editor.corner_points_display)
        if editor.preview_point is not None and editor.draw_step < 4:
            preview_points.append(editor.preview_point)
        if len(preview_points) >= 2:
            closed = preview_points
            if len(preview_points) >= 3:
                closed = preview_points + [preview_points[0]]
            for start, end in zip(closed, closed[1:]):
                cv2.line(display, start, end, (0, 255, 255), 2, cv2.LINE_AA)
        for index, point in enumerate(preview_points, start=1):
            cv2.circle(display, point, 4, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(
                display,
                str(index),
                (point[0] + 6, point[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )


def make_setup_display_frame(frame: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    frame_height, frame_width = frame.shape[:2]
    if frame_width <= SETUP_DISPLAY_MAX_WIDTH:
        return frame.copy(), (frame_width, frame_height)

    scale = SETUP_DISPLAY_MAX_WIDTH / frame_width
    display_width = int(round(frame_width * scale))
    display_height = int(round(frame_height * scale))
    display = cv2.resize(
        frame,
        (display_width, display_height),
        interpolation=cv2.INTER_AREA,
    )
    return display, (display_width, display_height)


def cycle_setup_channel(channel: int, step: int) -> int:
    if channel not in CHANNELS:
        return CHANNELS[0]
    index = CHANNELS.index(channel)
    return CHANNELS[(index + step) % len(CHANNELS)]


def run_handover_zone_setup(
    zones_path: Path,
    username: str,
    password: str,
    stream_type: str,
    start_channel: int,
) -> None:
    if start_channel not in CHANNELS:
        raise ValueError(f"--setup-channel must be one of {CHANNELS}")

    zones_path.parent.mkdir(parents=True, exist_ok=True)
    if not zones_path.exists():
        HandoverZoneConfig(zones_path)

    editor = HandoverZoneSetupEditor(
        zones_path=zones_path,
        channel=start_channel,
        zones_by_channel=load_zone_draft(zones_path),
    )
    channel_states = {channel: ChannelState(channel) for channel in CHANNELS}
    stop_event = threading.Event()
    capture_threads = [
        threading.Thread(
            target=capture_worker,
            args=(
                channel_states[channel],
                username,
                password,
                stream_type,
                stop_event,
            ),
            name=f"CaptureSetup-ch{channel}",
            daemon=True,
        )
        for channel in CHANNELS
    ]

    cv2.namedWindow(SETUP_WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(SETUP_WINDOW_TITLE, handover_zone_setup_mouse_callback, editor)

    for thread in capture_threads:
        thread.start()

    print(
        "[ZONES] Setup mode: LMB x4 place corners | RMB cancel/delete | "
        "P prev channel | N next channel | S save | Q quit"
    )
    print(
        f"[ZONES] Corner coordinates are normalized to each camera feed's native "
        f"resolution and reused in regular mode. New zones get zone_N names with "
        f"links=[]. Edit links in {zones_path.resolve()} afterward."
    )

    try:
        while not stop_event.is_set():
            snapshot = channel_states[editor.channel].snapshot()
            frame = snapshot.frame
            if frame is None:
                placeholder = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(
                    placeholder,
                    f"ch{editor.channel}: {snapshot.status}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 200, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(SETUP_WINDOW_TITLE, placeholder)
                key = cv2.waitKeyEx(50)
                if key >= 0 and (key & 0xFF) in (ord("q"), 27):
                    break
                continue

            frame_height, frame_width = frame.shape[:2]
            editor.frame_size = (frame_width, frame_height)
            display, editor.display_size = make_setup_display_frame(frame)
            draw_handover_zone_setup_overlay(display, editor)

            zone_count = len(editor.zones_for_channel())
            cv2.putText(
                display,
                (
                    f"ch{editor.channel} | feed {frame_width}x{frame_height} | "
                    f"zones: {zone_count} | {snapshot.status} | {zones_path.name}"
                ),
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "LMB x4: corners | RMB: cancel/delete | P/N: prev/next cam | S: save | Q: quit",
                (12, display.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "Coords saved normalized to native feed size (0-1)",
                (12, display.shape[0] - 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (180, 220, 180),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(SETUP_WINDOW_TITLE, display)
            cv2.resizeWindow(SETUP_WINDOW_TITLE, display.shape[1], display.shape[0])
            key = cv2.waitKeyEx(10)
            if key < 0:
                continue
            ascii_key = key & 0xFF
            if ascii_key in (ord("q"), 27):
                break
            if ascii_key in (ord("p"), ord("P")):
                editor.channel = cycle_setup_channel(editor.channel, -1)
                editor.reset_draw()
                print(f"[ZONES] Switched to ch{editor.channel}")
            elif ascii_key in (ord("n"), ord("N")):
                editor.channel = cycle_setup_channel(editor.channel, 1)
                editor.reset_draw()
                print(f"[ZONES] Switched to ch{editor.channel}")
            elif ascii_key == ord("s"):
                save_zone_draft(editor.zones_path, editor.zones_by_channel)
    finally:
        print("[ZONES] Setup finished")
        stop_event.set()
        for thread in capture_threads:
            thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 0.5)
        cv2.destroyAllWindows()


# =============================================================================
# Main
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Display ten NVR channels, detect people, assign persistent "
            "PersonEntity objects by Pearson ReID similarity, and merge "
            "cross-camera handovers when embeddings correlate above "
            "new-person-threshold."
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
        "--new-person-threshold",
        type=float,
        default=NEW_PERSON_SIMILARITY_THRESHOLD,
        help=(
            "Create a new PersonEntity only when the highest Pearson "
            "correlation to existing person objects is below this value."
        ),
    )
    parser.add_argument(
        "--zone-overlap",
        type=float,
        default=ZONE_BBOX_OVERLAP_MIN_FRACTION,
        help="Minimum fraction of a person's bbox inside a zone to count as entry.",
    )
    parser.add_argument("--zones", type=Path, default=HANDOVER_ZONES_PATH)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument(
        "--setup-zones",
        action="store_true",
        help=(
            "Interactive mouse setup: LMB x4 for zone corners, P/N switch cameras. "
            "Coordinates are normalized to native feed size. Edit links in JSON later."
        ),
    )
    parser.add_argument(
        "--setup-channel",
        type=int,
        default=CHANNELS[0],
        help="Starting channel for --setup-zones mode.",
    )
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

    if not -1.0 <= args.new_person_threshold <= 1.0:
        raise ValueError("--new-person-threshold must be in [-1, 1]")
    if not 0.0 <= args.zone_overlap <= 1.0:
        raise ValueError("--zone-overlap must be in [0, 1]")

    print(f"[CONFIG] channels={CHANNELS}")
    print(f"[CONFIG] stream_type={args.stream_type}")
    print(f"[CONFIG] detector={args.model}")
    print(f"[CONFIG] detector_device={DEVICE} half={USE_HALF} imgsz={args.imgsz}")
    print(f"[CONFIG] reid_model={args.reid_model}")
    print(f"[CONFIG] reid_weights={args.reid_weights.resolve()}")
    print(f"[CONFIG] reid_device={REID_DEVICE}")
    print(f"[CONFIG] new_person_pearson_threshold={args.new_person_threshold:.3f}")
    print(f"[CONFIG] handover_uses_new_person_threshold=True")
    print(f"[CONFIG] zone_bbox_overlap={args.zone_overlap:.3f}")
    print(f"[CONFIG] zones={args.zones.resolve()}")
    print(f"[CONFIG] event_log={args.log.resolve()}")

    if args.setup_zones:
        if args.setup_channel not in CHANNELS:
            raise ValueError(f"--setup-channel must be one of {CHANNELS}")
        print(f"[CONFIG] setup_zones=True setup_channel={args.setup_channel}")
        run_handover_zone_setup(
            zones_path=args.zones,
            username=username,
            password=password,
            stream_type=args.stream_type,
            start_channel=args.setup_channel,
        )
        return

    detector = YOLO(args.model)
    embedder = TorchreidEmbedder(
        model_name=args.reid_model,
        weights_path=args.reid_weights,
        device=REID_DEVICE,
    )

    zone_config = HandoverZoneConfig(args.zones)
    channel_states = {channel: ChannelState(channel) for channel in CHANNELS}
    trackers = {channel: LocalPersonTracker(channel) for channel in CHANNELS}
    person_registry = PersonRegistry(
        new_person_threshold=args.new_person_threshold,
    )
    handover_manager = ZoneHandoverManager(
        minimum_bbox_overlap=args.zone_overlap,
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
            person_registry,
            handover_manager,
            zone_config,
            event_logger,
            args.imgsz,
            args.conf,
        ),
        name="BatchedYOLOReIDZoneInference",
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
                person_registry=person_registry,
                handover_manager=handover_manager,
                zone_config=zone_config,
                event_logger=event_logger,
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
            if ascii_key == ord("z"):
                zone_config.reload()
            elif ascii_key == ord("s") and last_mosaic is not None:
                SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                path = SNAPSHOT_DIR / f"zone_reid_mosaic_{timestamp}.jpg"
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
