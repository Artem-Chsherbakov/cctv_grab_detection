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

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # Optional dependency; a deterministic greedy fallback is used.
    linear_sum_assignment = None


# =============================================================================
# Configuration
# =============================================================================

#CHANNELS = [13, 14]
CHANNELS = [5, 6, 7, 8, 9, 10, 11, 13, 14, 15]
HOST = "192.168.3.11"
RTSP_PORT = 554
DEFAULT_STREAM_TYPE = "sub"

DETECTOR_MODEL_PATH = "yolo11x.pt"
PERSON_CLASS_ID = 0
# YOLO runs at a low threshold so weak detections can recover an existing
# trajectory. Only detections above CONFIDENCE_THRESHOLD may start a new track.
DETECTOR_LOW_CONFIDENCE = 0.12
CONFIDENCE_THRESHOLD = 0.40
# 832 uses about 1.69x as many detector pixels as 640 and is the default
# high-fidelity setting for the available additional VRAM.
IMAGE_SIZE = 960
MAX_DETECTIONS_PER_CAMERA = 60
# Wait briefly for slower camera threads so detector calls contain fuller batches.
INFERENCE_BATCH_GATHER_SECONDS = 0.012

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()
REID_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

REID_MODEL_NAME = "osnet_x0_25"
DEFAULT_REID_WEIGHTS = Path(
    os.environ.get("REID_WEIGHTS", "osnet_x0_25_msmt17.pt")
)
REID_IMAGE_HEIGHT = 256
REID_IMAGE_WIDTH = 128
REID_MIN_BOX_HEIGHT = 48
REID_MIN_BOX_WIDTH = 16
REID_HORIZONTAL_CROP_MARGIN = 0.04
# FeatureExtractor receives crops in large GPU batches. Lower this only if the
# selected ReID model or checkpoint exhausts VRAM.
REID_BATCH_SIZE = 96

OPEN_TIMEOUT_MS = 3000
READ_TIMEOUT_MS = 1500
RECONNECT_DELAY_SECONDS = 0.35

# Local tracker: motion/geometry dominate; ReID is only supporting evidence.
LOCAL_CONFIRM_HITS = 4
LOCAL_MAX_MISSES = 40
LOCAL_TRACK_TIMEOUT_SECONDS = 6.0
LOCAL_MIN_IOU = 0.02
LOCAL_MAX_CENTER_DISTANCE = 0.24
LOCAL_MATCH_MIN_SCORE = 0.20
LOCAL_REID_WEIGHT = 0.16
LOCAL_VELOCITY_ALPHA = 0.55
ACTIVE_TRACK_MAX_AGE_SECONDS = 6.5

# A second, looser association stage revives missed tracks before a new local
# track is allowed to appear over the same person.
SECONDARY_RECOVERY_BOX_SCALE = 1.40
SECONDARY_RECOVERY_MIN_IOU = 0.16
SECONDARY_RECOVERY_MAX_CENTER_DISTANCE = 0.15
SECONDARY_RECOVERY_MIN_REID = 0.52
SECONDARY_RECOVERY_MIN_SCORE = 0.34

# Ended local tracks remain recoverable on the same camera. Spatial evidence is
# gradually weakened with age while appearance remains dominant.
LOCAL_REACQUIRE_WINDOW_SECONDS = 30.0
LOCAL_REACQUIRE_REID_THRESHOLD = 0.66
LOCAL_REACQUIRE_MIN_SCORE = 0.62
LOCAL_REACQUIRE_TIME_SCALE_SECONDS = 15.0
RETIRED_TRACK_CACHE_SIZE = 256

# Duplicate detections and spatial ownership safeguards.
DUPLICATE_PERSON_IOU_THRESHOLD = 0.65
DUPLICATE_PERSON_CONTAINMENT_THRESHOLD = 0.82
SPATIAL_OWNER_EXPANSION = 1.40
SPATIAL_OWNER_MIN_EXPANDED_IOU = 0.25
SPATIAL_OWNER_MIN_DIRECT_IOU = 0.45
SPATIAL_OWNER_MAX_CENTER_DISTANCE = 0.08
SPATIAL_OWNER_MIN_REID = 0.55

# Cannot-link is only created for clearly distinct simultaneous people.
CANNOT_LINK_MAX_IOU = 0.05
CANNOT_LINK_MIN_CENTER_DISTANCE = 0.08

# Tracklet construction and crop quality.
TRACKLET_MAX_SAMPLES = 28
TRACKLET_MIN_ASSIGN_SAMPLES = 4
TRACKLET_MIN_NEW_PERSON_SAMPLES = 6
# A stable local trajectory may be identified with fewer, weaker ReID samples.
STABLE_TRACK_MIN_HITS = 10
STABLE_TRACK_MIN_AGE_SECONDS = 2.5
STABLE_TRACK_MIN_CONFIDENCE = 0.20
STABLE_TRACK_MIN_ASSIGN_SAMPLES = 2
STABLE_TRACK_MIN_NEW_PERSON_SAMPLES = 3
# If ReID is unavailable because the person is too small or occluded, a long,
# stable local trajectory may still receive a tracking-only provisional P#.
TRACKING_ONLY_IDENTITY_MIN_HITS = 16
TRACKING_ONLY_IDENTITY_MIN_AGE_SECONDS = 4.0
TRACKING_ONLY_IDENTITY_MIN_CONFIDENCE = 0.20
# Timeout changes the UI state only; it never creates a new identity by itself.
TRACKLET_MAX_UNASSIGNED_SECONDS = 60.0
TRACKLET_SAMPLE_INTERVAL_SECONDS = 0.20
# Extraction, tracklet use, and long-term memory deliberately use different
# quality gates. Weak crops can help continuity but never poison trusted banks.
REID_MIN_EXTRACTION_QUALITY = 0.18
REID_MIN_SAMPLE_QUALITY = 0.28
REID_MIN_BANK_QUALITY = 0.58

# Open-set assignment thresholds. These are intentionally distinct.
ASSIGN_SIMILARITY_THRESHOLD = 0.74
ASSIGN_SECOND_BEST_MARGIN = 0.055
# Same-camera reappearance has spatial/camera evidence and can use a lower bar.
SAME_CAMERA_REACQUIRE_THRESHOLD = 0.62
SAME_CAMERA_REACQUIRE_MARGIN = 0.025
STABLE_TRACK_ASSIGN_THRESHOLD = 0.70
STABLE_TRACK_ASSIGN_MARGIN = 0.035
# A person is only declared new when every known identity is clearly dissimilar.
NEW_PERSON_MAX_SIMILARITY = 0.52

# Prototype-bank admission and promotion.
BANK_OWN_ADMISSION_THRESHOLD = 0.70
BANK_COMPETITOR_MARGIN = 0.07
BANK_REDUNDANCY_THRESHOLD = 0.94
BANK_CANDIDATE_CLUSTER_THRESHOLD = 0.88
BANK_PROMOTION_SUPPORT = 3
BANK_MAX_TRUSTED_PER_CAMERA = 6
BANK_MAX_TRUSTED_GLOBAL = 12
BANK_MAX_CANDIDATES = 16
BANK_UPDATE_INTERVAL_SECONDS = 0.65

# Conservative entity merging. This is stricter than ordinary assignment.
MERGE_SIMILARITY_THRESHOLD = 0.82
MERGE_SECOND_BEST_MARGIN = 0.075
MERGE_MIN_SUPPORTING_SAMPLES = 3
PROVISIONAL_WINDOW_SECONDS = 20.0

# Zone use is optional. With --require-zone-handover, active cross-camera merge
# candidates must occupy reciprocal zones linked to one another.
ZONE_BBOX_OVERLAP_MIN_FRACTION = 0.02
HANDOVER_ZONES_PATH = Path("handover_zones.json")

# UI: two camera tiles plus status and validation tiles.
MOSAIC_COLUMNS = 4
MOSAIC_ROWS = 3
TILE_WIDTH = 960
TILE_HEIGHT = 540
WINDOW_TITLE = "Adaptive Stable YOLO11 + OSNet Multi-Camera ReID"
WINDOW_WIDTH = MOSAIC_COLUMNS * TILE_WIDTH
WINDOW_HEIGHT = MOSAIC_ROWS * TILE_HEIGHT

DEFAULT_LOG_PATH = Path("strong_multicam_reid_events.csv")
SNAPSHOT_DIR = Path("strong_multicam_reid_snapshots")

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


# =============================================================================
# Types and data structures
# =============================================================================

Box = tuple[float, float, float, float]
Point = tuple[float, float]
TrackKey = tuple[int, int]  # channel, local_id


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
    quality: float = 0.0
    # Low-confidence detections may recover a track but cannot create one.
    can_start_new_track: bool = True


@dataclass
class EmbeddingSample:
    embedding: np.ndarray
    quality: float
    captured_at: float
    camera_id: int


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
    velocity: Point = (0.0, 0.0)
    samples: deque[EmbeddingSample] = field(
        default_factory=lambda: deque(maxlen=TRACKLET_MAX_SAMPLES)
    )
    last_sample_at: float = -1e9
    last_bank_update_at: float = -1e9
    inside_zone_names: set[str] = field(default_factory=set)
    zone_config_version: int = -1
    assignment_best: float = -1.0
    assignment_second: float = -1.0
    assignment_margin: float = 0.0
    assignment_state: str = "collecting"

    def add_sample(
        self,
        embedding: Optional[np.ndarray],
        quality: float,
        now: float,
        channel: int,
    ) -> None:
        if embedding is None or quality < REID_MIN_SAMPLE_QUALITY:
            return
        if now - self.last_sample_at < TRACKLET_SAMPLE_INTERVAL_SECONDS:
            return
        self.samples.append(
            EmbeddingSample(
                embedding=l2_normalize(embedding),
                quality=float(np.clip(quality, 0.0, 1.0)),
                captured_at=now,
                camera_id=channel,
            )
        )
        self.last_sample_at = now

    def query_embedding(self) -> Optional[np.ndarray]:
        if not self.samples:
            return None

        # Keep the strongest observations so a long sequence of weak, occluded
        # crops cannot wash out a few useful views. Blend a quality-weighted
        # aggregate with the tracklet medoid for robustness to outliers.
        selected = sorted(
            self.samples,
            key=lambda sample: (sample.quality, sample.captured_at),
            reverse=True,
        )[:12]
        matrix = np.stack([sample.embedding for sample in selected])
        weights = np.asarray(
            [max(0.05, sample.quality) ** 2 for sample in selected],
            dtype=np.float32,
        )
        weights /= max(float(weights.sum()), 1e-8)
        aggregate = l2_normalize((matrix * weights[:, None]).sum(axis=0))

        if len(selected) == 1:
            return aggregate

        similarity_matrix = np.clip(matrix @ matrix.T, -1.0, 1.0)
        medoid_scores = similarity_matrix @ weights
        medoid = matrix[int(np.argmax(medoid_scores))]
        return l2_normalize(0.55 * medoid + 0.45 * aggregate)

    def is_stable_for_identity(self, now: float) -> bool:
        return (
            self.hits >= STABLE_TRACK_MIN_HITS
            and now - self.first_seen_at >= STABLE_TRACK_MIN_AGE_SECONDS
            and self.confidence >= STABLE_TRACK_MIN_CONFIDENCE
            and self.misses == 0
        )

    def is_stable_tracking_only(self, now: float) -> bool:
        return (
            self.hits >= TRACKING_ONLY_IDENTITY_MIN_HITS
            and now - self.first_seen_at >= TRACKING_ONLY_IDENTITY_MIN_AGE_SECONDS
            and self.confidence >= TRACKING_ONLY_IDENTITY_MIN_CONFIDENCE
            and self.misses == 0
        )

    def sample_embeddings(self, min_quality: float = REID_MIN_SAMPLE_QUALITY) -> list[np.ndarray]:
        return [
            sample.embedding
            for sample in self.samples
            if sample.quality >= min_quality
        ]

    def best_sample(self) -> Optional[EmbeddingSample]:
        return max(self.samples, key=lambda item: item.quality, default=None)

    def latest_sample(
        self,
        min_quality: float = REID_MIN_BANK_QUALITY,
    ) -> Optional[EmbeddingSample]:
        for sample in reversed(self.samples):
            if sample.quality >= min_quality:
                return sample
        return None

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    @property
    def mean_quality(self) -> float:
        if not self.samples:
            return 0.0
        return float(np.mean([sample.quality for sample in self.samples]))


@dataclass
class RetiredLocalTrack:
    track: LocalPersonTrack
    retired_at: float


@dataclass(frozen=True)
class LocalRecoveryEvent:
    reason: str
    track: LocalPersonTrack
    score: float


@dataclass(frozen=True)
class HandoverZone:
    channel: int
    name: str
    points: tuple[Point, Point, Point, Point]
    links: tuple[int, ...]


@dataclass
class Prototype:
    embedding: np.ndarray
    camera_id: int
    quality: float
    support: int
    created_at: float
    last_updated_at: float
    origin_person_id: int


@dataclass
class PersonEntity:
    person_id: int
    created_at: float
    last_seen_at: float
    state: str = "provisional"  # provisional or confirmed
    provisional_until: float = 0.0
    trusted_prototypes: list[Prototype] = field(default_factory=list)
    candidate_prototypes: list[Prototype] = field(default_factory=list)
    active_tracks: dict[TrackKey, float] = field(default_factory=dict)
    channels: set[int] = field(default_factory=set)
    aliases: set[int] = field(default_factory=set)
    observations: int = 0


@dataclass(frozen=True)
class PersonAssignment:
    person_id: Optional[int]
    decision: str
    best_similarity: float
    second_similarity: float
    margin: float


@dataclass
class MergeRecord:
    timestamp: float
    canonical_person_id: int
    absorbed_person_id: int
    similarity: float
    margin: float
    support: int
    reason: str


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
    def __init__(
        self,
        model_name: str,
        weights_path: Path,
        device: str,
        batch_size: int = REID_BATCH_SIZE,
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
                "Torchreid is required. Install the official deep-person-reid package."
            ) from error

        self.batch_size = max(1, int(batch_size))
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

        output: list[np.ndarray] = []
        with torch.inference_mode():
            for start_index in range(0, len(rgb_crops), self.batch_size):
                crop_batch = rgb_crops[start_index:start_index + self.batch_size]
                features = self.extractor(crop_batch)
                if isinstance(features, torch.Tensor):
                    matrix = features.detach().float().cpu().numpy()
                else:
                    matrix = np.asarray(features, dtype=np.float32)
                if matrix.ndim != 2 or matrix.shape[0] != len(crop_batch):
                    raise RuntimeError(
                        f"Unexpected ReID output shape {matrix.shape}; "
                        f"expected ({len(crop_batch)}, embedding_dim)."
                    )
                output.extend(l2_normalize(row) for row in matrix)
        return output

# =============================================================================
# Zone configuration
# =============================================================================


class HandoverZoneConfig:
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
        payload = {"channels": {str(channel): [] for channel in CHANNELS}}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[ZONES] Created template: {self.path.resolve()}")

    @staticmethod
    def _parse_zone(channel: int, raw: object, index: int) -> HandoverZone:
        if not isinstance(raw, dict):
            raise ValueError(f"ch{channel} zone #{index} must be an object")
        name = str(raw.get("name", f"zone_{index + 1}")).strip()
        raw_points = raw.get("points")
        if not isinstance(raw_points, list) or len(raw_points) != 4:
            raise ValueError(f"ch{channel}/{name}: points must contain four [x,y] pairs")
        points: list[Point] = []
        for raw_point in raw_points:
            if not isinstance(raw_point, list) or len(raw_point) != 2:
                raise ValueError(f"ch{channel}/{name}: every point must be [x,y]")
            x, y = float(raw_point[0]), float(raw_point[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"ch{channel}/{name}: point {(x, y)} is outside [0,1]")
            points.append((x, y))
        contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
        if not cv2.isContourConvex(contour) or abs(float(cv2.contourArea(contour))) < 1e-6:
            raise ValueError(f"ch{channel}/{name}: polygon must be convex and non-zero")
        raw_links = raw.get("links", [])
        if not isinstance(raw_links, list):
            raise ValueError(f"ch{channel}/{name}: links must be a list")
        links: list[int] = []
        for value in raw_links:
            target = int(value)
            if target not in CHANNELS:
                raise ValueError(f"ch{channel}/{name}: channel {target} is not configured")
            if target == channel:
                raise ValueError(f"ch{channel}/{name}: self-links are not allowed")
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
        parsed: dict[int, list[HandoverZone]] = {channel: [] for channel in CHANNELS}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            channel_payload = payload.get("channels", payload)
            if not isinstance(channel_payload, dict):
                raise ValueError("top-level 'channels' must be an object")
            for channel in CHANNELS:
                raw_zones = channel_payload.get(str(channel), [])
                if not isinstance(raw_zones, list):
                    errors.append(f"ch{channel}: zones must be a list")
                    continue
                names: set[str] = set()
                for index, raw_zone in enumerate(raw_zones):
                    try:
                        zone = self._parse_zone(channel, raw_zone, index)
                    except Exception as error:
                        errors.append(str(error))
                        continue
                    if zone.name in names:
                        errors.append(f"ch{channel}: duplicate zone '{zone.name}'")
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
                        source_channel in reverse.links
                        for reverse in parsed[target_channel]
                    )
                    if not reverse_exists:
                        missing.append(
                            f"ch{source_channel}/{zone.name}->ch{target_channel}: missing reverse link"
                        )

        with self.lock:
            self.zones_by_channel = {
                channel: tuple(zones) for channel, zones in parsed.items()
            }
            self.missing_reciprocal_links = tuple(missing)
            self.config_errors = tuple(errors)
            self.version += 1

        print(
            f"[ZONES] loaded={sum(len(v) for v in parsed.values())} "
            f"errors={len(errors)} missing_reverse={len(missing)}"
        )
        for message in errors:
            print(f"[ZONE ERROR] {message}")
        for message in missing:
            print(f"[ZONE WARNING] {message}")

    def snapshot(self) -> tuple[int, dict[int, tuple[HandoverZone, ...]], tuple[str, ...], tuple[str, ...]]:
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

    def effective_links(self, zone: HandoverZone) -> tuple[int, ...]:
        with self.lock:
            return tuple(
                target
                for target in zone.links
                if any(
                    zone.channel in reverse.links
                    for reverse in self.zones_by_channel.get(target, tuple())
                )
            )


# =============================================================================
# Thread-safe camera state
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
                    None if self.processed_frame is None else self.processed_frame.copy()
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
        "timestamp", "event", "person_id", "channel", "local_id",
        "other_person_id", "other_channel", "other_local_id",
        "best_similarity", "second_similarity", "margin", "quality",
        "confidence", "details",
    ]

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.recent_messages: deque[str] = deque(maxlen=10)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with self.path.open("w", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.FIELDNAMES).writeheader()

    def log(
        self,
        event: str,
        person_id: Optional[int],
        channel: int,
        local_id: int,
        *,
        other_person_id: Optional[int] = None,
        other_channel: Optional[int] = None,
        other_local_id: Optional[int] = None,
        best_similarity: Optional[float] = None,
        second_similarity: Optional[float] = None,
        margin: Optional[float] = None,
        quality: Optional[float] = None,
        confidence: float = 0.0,
        details: str = "",
    ) -> None:
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        row = {
            "timestamp": timestamp,
            "event": event,
            "person_id": "" if person_id is None else person_id,
            "channel": channel,
            "local_id": local_id,
            "other_person_id": "" if other_person_id is None else other_person_id,
            "other_channel": "" if other_channel is None else other_channel,
            "other_local_id": "" if other_local_id is None else other_local_id,
            "best_similarity": "" if best_similarity is None else f"{best_similarity:.5f}",
            "second_similarity": "" if second_similarity is None else f"{second_similarity:.5f}",
            "margin": "" if margin is None else f"{margin:.5f}",
            "quality": "" if quality is None else f"{quality:.5f}",
            "confidence": f"{confidence:.5f}",
            "details": details,
        }
        pid_text = "P?" if person_id is None else f"P{person_id}"
        message = f"{event} {pid_text} ch{channel}/L{local_id}"
        if best_similarity is not None:
            message += f" s={best_similarity:.3f}"
        if margin is not None:
            message += f" m={margin:.3f}"
        if details:
            message += f" {details}"
        with self.lock:
            with self.path.open("a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.FIELDNAMES).writerow(row)
            self.recent_messages.appendleft(message)
        print(f"[{timestamp}] {message}")

    def recent(self, count: int = 6) -> list[str]:
        with self.lock:
            return list(self.recent_messages)[:count]

# =============================================================================
# Geometry, quality, and embedding helpers
# =============================================================================


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return vector
    return vector / norm


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.clip(np.dot(l2_normalize(first), l2_normalize(second)), -1.0, 1.0))


def topk_mean(values: list[float], k: int = 3) -> float:
    if not values:
        return -1.0
    values = sorted(values, reverse=True)
    return float(np.mean(values[: min(k, len(values))]))


def box_iou(first: Box, second: Box) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    intersection = iw * ih
    if intersection <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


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


def translate_box(box: Box, dx: float, dy: float) -> Box:
    x1, y1, x2, y2 = box
    return x1 + dx, y1 + dy, x2 + dx, y2 + dy


def expanded_box(box: Box, scale: float) -> Box:
    x1, y1, x2, y2 = box
    center_x = 0.5 * (x1 + x2)
    center_y = 0.5 * (y1 + y2)
    half_width = 0.5 * max(1.0, x2 - x1) * scale
    half_height = 0.5 * max(1.0, y2 - y1) * scale
    return (
        center_x - half_width,
        center_y - half_height,
        center_x + half_width,
        center_y + half_height,
    )


def box_intersection_over_smaller(first: Box, second: Box) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    smaller = min(first_area, second_area)
    return intersection / smaller if smaller > 0.0 else 0.0


def suppress_duplicate_people(detections: list[Detection]) -> list[Detection]:
    ordered = sorted(detections, key=lambda item: item.confidence, reverse=True)
    retained: list[Detection] = []
    for detection in ordered:
        duplicate = False
        for existing in retained:
            if box_iou(detection.box, existing.box) >= DUPLICATE_PERSON_IOU_THRESHOLD:
                duplicate = True
                break
            if (
                box_intersection_over_smaller(detection.box, existing.box)
                >= DUPLICATE_PERSON_CONTAINMENT_THRESHOLD
            ):
                duplicate = True
                break
        if not duplicate:
            retained.append(detection)
    return retained


def clip_box(box: Box, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        int(np.clip(round(x1), 0, max(0, width - 1))),
        int(np.clip(round(y1), 0, max(0, height - 1))),
        int(np.clip(round(x2), 1, max(1, width))),
        int(np.clip(round(y2), 1, max(1, height))),
    )


def crop_sharpness(crop: np.ndarray) -> float:
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    variance = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    return float(np.clip(math.log1p(variance) / math.log1p(500.0), 0.0, 1.0))


def detection_quality(
    frame: np.ndarray,
    detection: Detection,
    all_boxes: list[Box],
) -> float:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = clip_box(detection.box, width, height)
    box_width, box_height = x2 - x1, y2 - y1
    if box_width <= 0 or box_height <= 0:
        return 0.0

    crop = frame[y1:y2, x1:x2]
    size_score = min(1.0, box_height / 220.0) * min(1.0, box_width / 85.0)
    edge_distance = min(x1, y1, width - x2, height - y2)
    edge_score = float(np.clip(edge_distance / max(12.0, 0.03 * min(width, height)), 0.0, 1.0))
    sharpness_score = crop_sharpness(crop)
    max_overlap = 0.0
    for other in all_boxes:
        if other is detection.box:
            continue
        max_overlap = max(max_overlap, box_iou(detection.box, other))
    non_overlap_score = 1.0 - float(np.clip(max_overlap / 0.65, 0.0, 1.0))

    return float(np.clip(
        0.30 * detection.confidence
        + 0.25 * size_score
        + 0.20 * sharpness_score
        + 0.15 * edge_score
        + 0.10 * non_overlap_score,
        0.0,
        1.0,
    ))


def extract_reid_crop(frame: np.ndarray, box: Box) -> Optional[np.ndarray]:
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = clip_box(box, frame_width, frame_height)
    box_width, box_height = x2 - x1, y2 - y1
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


def zone_polygon_pixels(zone: HandoverZone, frame_width: int, frame_height: int) -> np.ndarray:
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
    box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if box_area <= 1e-6:
        return 0.0
    rectangle = np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    polygon = zone_polygon_pixels(zone, frame_width, frame_height)
    try:
        intersection_area, _ = cv2.intersectConvexConvex(rectangle, polygon)
    except cv2.error:
        return 0.0
    return float(max(0.0, intersection_area) / box_area)


# =============================================================================
# Local tracker with Hungarian assignment and constant-velocity prediction
# =============================================================================


class LocalPersonTracker:
    def __init__(self, channel: int) -> None:
        self.channel = channel
        self.next_local_id = 1
        self.tracks: dict[int, LocalPersonTrack] = {}
        self.retired_tracks: deque[RetiredLocalTrack] = deque(
            maxlen=RETIRED_TRACK_CACHE_SIZE
        )
        self.total_secondary_recoveries = 0
        self.total_retired_recoveries = 0
        self.total_low_confidence_recoveries = 0

    def _predicted_box(self, track: LocalPersonTrack, now: float) -> Box:
        dt = min(max(0.0, now - track.last_seen_at), 2.5)
        return translate_box(track.box, track.velocity[0] * dt, track.velocity[1] * dt)

    def _update_track_from_detection(
        self,
        track: LocalPersonTrack,
        detection: Detection,
        now: float,
    ) -> None:
        old_center = box_center(track.box)
        new_center = box_center(detection.box)
        dt = max(1e-3, now - track.last_seen_at)
        measured_velocity = (
            (new_center[0] - old_center[0]) / dt,
            (new_center[1] - old_center[1]) / dt,
        )
        alpha = LOCAL_VELOCITY_ALPHA
        track.velocity = (
            alpha * measured_velocity[0] + (1.0 - alpha) * track.velocity[0],
            alpha * measured_velocity[1] + (1.0 - alpha) * track.velocity[1],
        )
        track.box = detection.box
        track.confidence = detection.confidence
        track.last_seen_at = now
        track.hits += 1
        track.misses = 0
        track.add_sample(
            detection.embedding,
            detection.quality,
            now,
            self.channel,
        )

    def _match_score(
        self,
        track: LocalPersonTrack,
        detection: Detection,
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> Optional[float]:
        predicted_box = self._predicted_box(track, now)
        iou = box_iou(predicted_box, detection.box)
        center_distance = normalized_center_distance(
            predicted_box, detection.box, frame_width, frame_height
        )
        if iou < LOCAL_MIN_IOU and center_distance > LOCAL_MAX_CENTER_DISTANCE:
            return None
        center_score = max(0.0, 1.0 - center_distance / LOCAL_MAX_CENTER_DISTANCE)
        geometric_score = 0.68 * iou + 0.32 * center_score

        track_embedding = track.query_embedding()
        if track_embedding is None or detection.embedding is None:
            return geometric_score
        appearance = max(0.0, cosine_similarity(track_embedding, detection.embedding))
        return (1.0 - LOCAL_REID_WEIGHT) * geometric_score + LOCAL_REID_WEIGHT * appearance

    def _secondary_recovery_score(
        self,
        track: LocalPersonTrack,
        detection: Detection,
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> Optional[float]:
        predicted = self._predicted_box(track, now)
        expanded_iou = box_iou(
            expanded_box(predicted, SECONDARY_RECOVERY_BOX_SCALE),
            detection.box,
        )
        center_distance = normalized_center_distance(
            predicted, detection.box, frame_width, frame_height
        )
        center_score = max(
            0.0,
            1.0 - center_distance / SECONDARY_RECOVERY_MAX_CENTER_DISTANCE,
        )
        track_embedding = track.query_embedding()
        reid = -1.0
        if track_embedding is not None and detection.embedding is not None:
            reid = cosine_similarity(track_embedding, detection.embedding)

        plausible = (
            expanded_iou >= SECONDARY_RECOVERY_MIN_IOU
            or center_distance <= SECONDARY_RECOVERY_MAX_CENTER_DISTANCE
            or reid >= 0.72
        )
        if not plausible:
            return None
        if reid >= 0.0 and reid < SECONDARY_RECOVERY_MIN_REID and expanded_iou < 0.28:
            return None

        return (
            0.55 * expanded_iou
            + 0.25 * center_score
            + 0.20 * max(0.0, reid)
        )

    def _retired_recovery_score(
        self,
        retired: RetiredLocalTrack,
        detection: Detection,
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> Optional[float]:
        age = now - retired.retired_at
        if age < 0.0 or age > LOCAL_REACQUIRE_WINDOW_SECONDS:
            return None

        track = retired.track
        predicted = self._predicted_box(track, now)
        distance = normalized_center_distance(
            predicted, detection.box, frame_width, frame_height
        )
        allowed_distance = min(0.45, 0.16 + 0.010 * age)
        spatial_score = max(0.0, 1.0 - distance / max(allowed_distance, 1e-6))
        overlap = box_iou(
            expanded_box(predicted, 1.45 + min(age / 60.0, 0.35)),
            detection.box,
        )
        time_score = math.exp(-age / LOCAL_REACQUIRE_TIME_SCALE_SECONDS)

        query = track.query_embedding()
        reid = -1.0
        if query is not None and detection.embedding is not None:
            reid = cosine_similarity(query, detection.embedding)

        if reid >= 0.0:
            score = 0.65 * reid + 0.25 * max(spatial_score, overlap) + 0.10 * time_score
            if reid < LOCAL_REACQUIRE_REID_THRESHOLD and not (
                age <= 3.0 and overlap >= 0.22 and reid >= 0.52
            ):
                return None
            return score

        # No embedding: only permit a very recent, strong spatial resurrection.
        if age <= 2.0 and overlap >= 0.35:
            return 0.80 * overlap + 0.20 * time_score
        return None

    @staticmethod
    def _solve_assignment(
        scores: np.ndarray,
        valid: np.ndarray,
    ) -> list[tuple[int, int]]:
        if scores.size == 0:
            return []
        if linear_sum_assignment is not None:
            cost = np.where(valid, 1.0 - scores, 1e6)
            rows, cols = linear_sum_assignment(cost)
            return [
                (int(row), int(col))
                for row, col in zip(rows, cols)
                if valid[row, col]
            ]

        candidates: list[tuple[float, int, int]] = []
        for row in range(scores.shape[0]):
            for col in range(scores.shape[1]):
                if valid[row, col]:
                    candidates.append((float(scores[row, col]), row, col))
        matched_rows: set[int] = set()
        matched_cols: set[int] = set()
        result: list[tuple[int, int]] = []
        for _score, row, col in sorted(candidates, reverse=True):
            if row in matched_rows or col in matched_cols:
                continue
            matched_rows.add(row)
            matched_cols.add(col)
            result.append((row, col))
        return result

    def _prune_retired(self, now: float) -> None:
        while self.retired_tracks and (
            now - self.retired_tracks[0].retired_at > LOCAL_REACQUIRE_WINDOW_SECONDS
        ):
            self.retired_tracks.popleft()

    def update(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> tuple[
        list[LocalPersonTrack],
        list[LocalPersonTrack],
        list[LocalRecoveryEvent],
    ]:
        self._prune_retired(now)
        detections = suppress_duplicate_people(detections)
        recovery_events: list[LocalRecoveryEvent] = []

        track_ids = list(self.tracks)
        scores = np.zeros((len(track_ids), len(detections)), dtype=np.float32)
        valid = np.zeros_like(scores, dtype=bool)

        for row, track_id in enumerate(track_ids):
            track = self.tracks[track_id]
            for col, detection in enumerate(detections):
                score = self._match_score(
                    track, detection, frame_width, frame_height, now
                )
                if score is not None and score >= LOCAL_MATCH_MIN_SCORE:
                    scores[row, col] = score
                    valid[row, col] = True

        matched_track_ids: set[int] = set()
        matched_detection_indices: set[int] = set()
        for row, col in self._solve_assignment(scores, valid):
            track_id = track_ids[row]
            track = self.tracks.get(track_id)
            if track is None:
                continue
            detection = detections[col]
            self._update_track_from_detection(track, detection, now)
            matched_track_ids.add(track_id)
            matched_detection_indices.add(col)

        # Second association stage: unmatched detections must try missed tracks
        # with expanded geometry before any new local identity can be created.
        remaining_track_ids = [
            track_id for track_id in track_ids if track_id not in matched_track_ids
        ]
        remaining_detection_indices = [
            index for index in range(len(detections))
            if index not in matched_detection_indices
        ]
        secondary_scores = np.zeros(
            (len(remaining_track_ids), len(remaining_detection_indices)),
            dtype=np.float32,
        )
        secondary_valid = np.zeros_like(secondary_scores, dtype=bool)
        for row, track_id in enumerate(remaining_track_ids):
            track = self.tracks[track_id]
            for col, detection_index in enumerate(remaining_detection_indices):
                detection = detections[detection_index]
                score = self._secondary_recovery_score(
                    track, detection, frame_width, frame_height, now
                )
                if score is not None and score >= SECONDARY_RECOVERY_MIN_SCORE:
                    secondary_scores[row, col] = score
                    secondary_valid[row, col] = True

        for row, col in self._solve_assignment(secondary_scores, secondary_valid):
            track_id = remaining_track_ids[row]
            detection_index = remaining_detection_indices[col]
            if track_id in matched_track_ids or detection_index in matched_detection_indices:
                continue
            track = self.tracks.get(track_id)
            if track is None:
                continue
            detection = detections[detection_index]
            score = float(secondary_scores[row, col])
            self._update_track_from_detection(track, detection, now)
            matched_track_ids.add(track_id)
            matched_detection_indices.add(detection_index)
            self.total_secondary_recoveries += 1
            if not detection.can_start_new_track:
                self.total_low_confidence_recoveries += 1
            recovery_events.append(LocalRecoveryEvent("secondary", track, score))

        # Try recently retired same-camera tracks before making a new local ID.
        retired_candidates = list(self.retired_tracks)
        unmatched_detection_indices = [
            index for index in range(len(detections))
            if index not in matched_detection_indices
        ]
        resurrection_scores = np.zeros(
            (len(retired_candidates), len(unmatched_detection_indices)),
            dtype=np.float32,
        )
        resurrection_valid = np.zeros_like(resurrection_scores, dtype=bool)
        for row, retired in enumerate(retired_candidates):
            for col, detection_index in enumerate(unmatched_detection_indices):
                score = self._retired_recovery_score(
                    retired,
                    detections[detection_index],
                    frame_width,
                    frame_height,
                    now,
                )
                if score is not None and score >= LOCAL_REACQUIRE_MIN_SCORE:
                    resurrection_scores[row, col] = score
                    resurrection_valid[row, col] = True

        resurrected_local_ids: set[int] = set()
        for row, col in self._solve_assignment(resurrection_scores, resurrection_valid):
            retired = retired_candidates[row]
            detection_index = unmatched_detection_indices[col]
            if detection_index in matched_detection_indices:
                continue
            track = retired.track
            if track.local_id in self.tracks or track.local_id in resurrected_local_ids:
                continue
            detection = detections[detection_index]
            score = float(resurrection_scores[row, col])
            self._update_track_from_detection(track, detection, now)
            track.assignment_state = "same_camera_reacquired"
            self.tracks[track.local_id] = track
            resurrected_local_ids.add(track.local_id)
            matched_track_ids.add(track.local_id)
            matched_detection_indices.add(detection_index)
            self.total_retired_recoveries += 1
            if not detection.can_start_new_track:
                self.total_low_confidence_recoveries += 1
            recovery_events.append(LocalRecoveryEvent("retired", track, score))

        if resurrected_local_ids:
            self.retired_tracks = deque(
                (
                    retired for retired in self.retired_tracks
                    if retired.track.local_id not in resurrected_local_ids
                ),
                maxlen=RETIRED_TRACK_CACHE_SIZE,
            )

        ended_tracks: list[LocalPersonTrack] = []
        for track_id, track in list(self.tracks.items()):
            if track_id in matched_track_ids:
                continue
            track.misses += 1
            if (
                track.misses > LOCAL_MAX_MISSES
                or now - track.last_seen_at > LOCAL_TRACK_TIMEOUT_SECONDS
            ):
                ended_tracks.append(track)
                self.retired_tracks.append(
                    RetiredLocalTrack(track=track, retired_at=now)
                )
                del self.tracks[track_id]

        # Low-confidence detections are recovery-only and may never start a new
        # local track or, indirectly, a new PersonEntity.
        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detection_indices:
                continue
            if not detection.can_start_new_track:
                continue
            local_id = self.next_local_id
            self.next_local_id += 1
            track = LocalPersonTrack(
                local_id=local_id,
                box=detection.box,
                confidence=detection.confidence,
                first_seen_at=now,
                last_seen_at=now,
            )
            track.add_sample(
                detection.embedding,
                detection.quality,
                now,
                self.channel,
            )
            self.tracks[local_id] = track

        newly_confirmed: list[LocalPersonTrack] = []
        for track in self.tracks.values():
            if (
                not track.confirmed
                and track.hits >= LOCAL_CONFIRM_HITS
                and track.sample_count >= 2
            ):
                track.confirmed = True
                newly_confirmed.append(track)

        return newly_confirmed, ended_tracks, recovery_events

    def visible_tracks(self) -> list[LocalPersonTrack]:
        return [track for track in self.tracks.values() if track.misses == 0]

    def confirmed_tracks(self) -> list[LocalPersonTrack]:
        return [track for track in self.tracks.values() if track.confirmed]

# =============================================================================
# Persistent person registry with staged prototype memory
# =============================================================================


class PersonRegistry:
    def __init__(
        self,
        assign_threshold: float,
        assign_margin: float,
        new_person_max_similarity: float,
        merge_threshold: float,
        merge_margin: float,
    ) -> None:
        self.lock = threading.RLock()
        self.assign_threshold = assign_threshold
        self.assign_margin = assign_margin
        self.new_person_max_similarity = new_person_max_similarity
        self.merge_threshold = merge_threshold
        self.merge_margin = merge_margin

        self.next_person_id = 1
        self.parent: dict[int, int] = {}
        self.entities: dict[int, PersonEntity] = {}
        self.cannot_link_pairs: set[frozenset[int]] = set()
        self.merge_history: list[MergeRecord] = []

        self.total_created = 0
        self.total_recognized = 0
        self.total_merges = 0
        self.total_deferred = 0
        self.total_candidate_promotions = 0
        self.total_rejected_bank_updates = 0

    def resolve(self, person_id: int) -> int:
        with self.lock:
            parent = self.parent.setdefault(person_id, person_id)
            if parent != person_id:
                self.parent[person_id] = self.resolve(parent)
            return self.parent[person_id]

    def _canonical_entities(self) -> list[PersonEntity]:
        return [
            entity
            for person_id, entity in self.entities.items()
            if self.resolve(person_id) == person_id
        ]

    @staticmethod
    def _prototype_scores(query: np.ndarray, prototypes: list[Prototype]) -> list[float]:
        return [cosine_similarity(query, prototype.embedding) for prototype in prototypes]

    @staticmethod
    def _mode_aware_score(scores: list[float], best_weight: float) -> float:
        if not scores:
            return -1.0
        best = max(scores)
        support = topk_mean(scores, k=3)
        return best_weight * best + (1.0 - best_weight) * support

    def _entity_score(
        self,
        query: np.ndarray,
        entity: PersonEntity,
        query_camera: int,
    ) -> float:
        trusted = entity.trusted_prototypes
        if trusted:
            all_scores = self._prototype_scores(query, trusted)
            all_score = self._mode_aware_score(all_scores, best_weight=0.75)
            same_camera = [p for p in trusted if p.camera_id == query_camera]
            if same_camera:
                camera_score = self._mode_aware_score(
                    self._prototype_scores(query, same_camera),
                    best_weight=0.85,
                )
                return 0.75 * camera_score + 0.25 * all_score
            return all_score

        # Provisional identities can be matched using candidate prototypes, but
        # those candidates are never used to update other confirmed banks.
        if entity.state == "provisional" and entity.candidate_prototypes:
            return self._mode_aware_score(
                self._prototype_scores(query, entity.candidate_prototypes),
                best_weight=0.80,
            )
        return -1.0

    @staticmethod
    def _entity_has_camera_prototype(entity: PersonEntity, camera_id: int) -> bool:
        return any(
            prototype.camera_id == camera_id
            for prototype in (
                entity.trusted_prototypes or entity.candidate_prototypes
            )
        )

    def _entity_support_count(
        self,
        sample_embeddings: list[np.ndarray],
        entity: PersonEntity,
        query_camera: int,
        threshold: float,
    ) -> int:
        return sum(
            self._entity_score(sample, entity, query_camera) >= threshold
            for sample in sample_embeddings
        )

    @staticmethod
    def _all_entity_prototypes(entity: PersonEntity) -> list[Prototype]:
        return (
            list(entity.trusted_prototypes)
            if entity.trusted_prototypes
            else list(entity.candidate_prototypes)
        )

    def _symmetric_entity_similarity(
        self,
        first: PersonEntity,
        second: PersonEntity,
    ) -> float:
        first_prototypes = self._all_entity_prototypes(first)
        second_prototypes = self._all_entity_prototypes(second)
        if not first_prototypes or not second_prototypes:
            return -1.0

        # Entity merging is triggered by a matching appearance mode (for example
        # a rear-view prototype shared by two otherwise front/back-separated
        # banks). Reliability comes from the independent multi-frame support
        # requirement, not from averaging unrelated pose modes together.
        return max(
            cosine_similarity(first_prototype.embedding, second_prototype.embedding)
            for first_prototype in first_prototypes
            for second_prototype in second_prototypes
        )

    def _active_same_camera_conflict(
        self,
        entity: PersonEntity,
        channel: int,
        track_key: TrackKey,
        now: float,
    ) -> bool:
        for key, seen_at in entity.active_tracks.items():
            if key == track_key:
                continue
            if key[0] == channel and now - seen_at <= ACTIVE_TRACK_MAX_AGE_SECONDS:
                return True
        return False

    def _rank_entities(
        self,
        query: np.ndarray,
        channel: int,
        track_key: TrackKey,
        now: float,
    ) -> list[tuple[int, float]]:
        ranked: list[tuple[int, float]] = []
        for entity in self._canonical_entities():
            if self._active_same_camera_conflict(entity, channel, track_key, now):
                continue
            score = self._entity_score(query, entity, channel)
            if score > -1.0:
                ranked.append((entity.person_id, score))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked

    def _new_prototype(
        self,
        embedding: np.ndarray,
        camera_id: int,
        quality: float,
        support: int,
        now: float,
        origin_person_id: int,
    ) -> Prototype:
        return Prototype(
            embedding=l2_normalize(embedding),
            camera_id=camera_id,
            quality=float(np.clip(quality, 0.0, 1.0)),
            support=max(1, support),
            created_at=now,
            last_updated_at=now,
            origin_person_id=origin_person_id,
        )

    def _create_provisional_person(
        self,
        track: LocalPersonTrack,
        channel: int,
        now: float,
        *,
        creation_state: str = "provisional_new",
    ) -> int:
        query = track.query_embedding()
        person_id = self.next_person_id
        self.next_person_id += 1
        self.parent[person_id] = person_id
        initial_support = max(1, min(track.sample_count, BANK_PROMOTION_SUPPORT))
        entity = PersonEntity(
            person_id=person_id,
            created_at=now,
            last_seen_at=now,
            state="provisional",
            provisional_until=now + PROVISIONAL_WINDOW_SECONDS,
            active_tracks={(channel, track.local_id): now},
            channels={channel},
            observations=track.sample_count,
        )
        if query is not None:
            entity.candidate_prototypes.append(
                self._new_prototype(
                    embedding=query,
                    camera_id=channel,
                    quality=track.mean_quality,
                    support=initial_support,
                    now=now,
                    origin_person_id=person_id,
                )
            )
        self.entities[person_id] = entity
        self.total_created += 1
        track.global_id = person_id
        track.assignment_state = creation_state
        return person_id

    def _add_cannot_link(self, first_id: int, second_id: int) -> None:
        first_root = self.resolve(first_id)
        second_root = self.resolve(second_id)
        if first_root != second_root:
            self.cannot_link_pairs.add(frozenset((first_root, second_root)))

    def are_cannot_linked(self, first_id: int, second_id: int) -> bool:
        first_root = self.resolve(first_id)
        second_root = self.resolve(second_id)
        return frozenset((first_root, second_root)) in self.cannot_link_pairs

    def update_cannot_links(
        self,
        trackers: dict[int, LocalPersonTracker],
        frame_sizes: dict[int, tuple[int, int]],
    ) -> None:
        with self.lock:
            for channel, tracker in trackers.items():
                frame_size = frame_sizes.get(channel)
                if frame_size is None:
                    continue
                frame_width, frame_height = frame_size
                visible = [
                    track
                    for track in tracker.visible_tracks()
                    if track.confirmed and track.global_id is not None
                ]
                for left_index in range(len(visible)):
                    for right_index in range(left_index + 1, len(visible)):
                        left_track = visible[left_index]
                        right_track = visible[right_index]
                        left_id = self.resolve(left_track.global_id)  # type: ignore[arg-type]
                        right_id = self.resolve(right_track.global_id)  # type: ignore[arg-type]
                        if left_id == right_id:
                            continue
                        overlap = box_iou(left_track.box, right_track.box)
                        center_distance = normalized_center_distance(
                            left_track.box,
                            right_track.box,
                            frame_width,
                            frame_height,
                        )
                        # Overlapping or concentric tracks may be fragments of the
                        # same person and must not create a permanent negative edge.
                        if (
                            overlap <= CANNOT_LINK_MAX_IOU
                            and center_distance >= CANNOT_LINK_MIN_CENTER_DISTANCE
                        ):
                            self._add_cannot_link(left_id, right_id)

    def _same_camera_spatial_owner(
        self,
        track: LocalPersonTrack,
        channel: int,
        tracker: LocalPersonTracker,
    ) -> tuple[Optional[int], float]:
        query = track.query_embedding()
        best_person_id: Optional[int] = None
        best_score = -1.0
        for other in tracker.tracks.values():
            if other.local_id == track.local_id or other.global_id is None:
                continue
            other_person_id = self.resolve(other.global_id)
            expanded_iou = box_iou(
                expanded_box(other.box, SPATIAL_OWNER_EXPANSION),
                track.box,
            )
            direct_iou = box_iou(other.box, track.box)
            # Frame-normalized distance is approximated from the current boxes;
            # the tracker-level second pass already provides the stricter motion
            # association before this registry-level safety net is reached.
            other_center = box_center(other.box)
            track_center = box_center(track.box)
            other_scale = max(
                1.0,
                other.box[2] - other.box[0],
                other.box[3] - other.box[1],
            )
            center_distance = math.hypot(
                other_center[0] - track_center[0],
                other_center[1] - track_center[1],
            ) / other_scale
            reid = -1.0
            other_query = other.query_embedding()
            if query is not None and other_query is not None:
                reid = cosine_similarity(query, other_query)

            plausible = (
                expanded_iou >= SPATIAL_OWNER_MIN_EXPANDED_IOU
                and (
                    other.misses > 0
                    or direct_iou >= SPATIAL_OWNER_MIN_DIRECT_IOU
                    or reid >= SPATIAL_OWNER_MIN_REID
                    or center_distance <= SPATIAL_OWNER_MAX_CENTER_DISTANCE
                )
            )
            if not plausible:
                continue
            score = 0.55 * expanded_iou + 0.25 * direct_iou + 0.20 * max(0.0, reid)
            if score > best_score:
                best_score = score
                best_person_id = other_person_id
        return best_person_id, best_score

    def _has_same_camera_spatial_blocker(
        self,
        track: LocalPersonTrack,
        tracker: LocalPersonTracker,
    ) -> bool:
        query = track.query_embedding()
        for other in tracker.tracks.values():
            if other.local_id == track.local_id:
                continue
            expanded_iou = box_iou(
                expanded_box(other.box, SPATIAL_OWNER_EXPANSION),
                track.box,
            )
            direct_iou = box_iou(other.box, track.box)
            other_center = box_center(other.box)
            track_center = box_center(track.box)
            other_scale = max(
                1.0,
                other.box[2] - other.box[0],
                other.box[3] - other.box[1],
            )
            center_distance = math.hypot(
                other_center[0] - track_center[0],
                other_center[1] - track_center[1],
            ) / other_scale
            reid = -1.0
            other_query = other.query_embedding()
            if query is not None and other_query is not None:
                reid = cosine_similarity(query, other_query)
            if (
                expanded_iou >= SPATIAL_OWNER_MIN_EXPANDED_IOU
                and (
                    other.misses > 0
                    or direct_iou >= SPATIAL_OWNER_MIN_DIRECT_IOU
                    or center_distance <= SPATIAL_OWNER_MAX_CENTER_DISTANCE
                    or reid >= SPATIAL_OWNER_MIN_REID
                )
            ):
                return True
        return False

    def assign_or_defer(
        self,
        track: LocalPersonTrack,
        channel: int,
        now: float,
        tracker: LocalPersonTracker,
    ) -> PersonAssignment:
        track_key = (channel, track.local_id)
        with self.lock:
            if track.global_id is not None:
                person_id = self.resolve(track.global_id)
                track.global_id = person_id
                return PersonAssignment(person_id, "already_assigned", -1.0, -1.0, 0.0)

            query = track.query_embedding()

            # A new local fragment sitting on top of an existing same-camera
            # person inherits that person before global open-set matching.
            owner_id, owner_score = self._same_camera_spatial_owner(
                track, channel, tracker
            )
            if owner_id is not None:
                entity = self.entities.get(owner_id)
                if entity is not None:
                    track.global_id = owner_id
                    track.assignment_state = "spatial_recovery"
                    entity.active_tracks[track_key] = now
                    entity.channels.add(channel)
                    entity.last_seen_at = now
                    return PersonAssignment(
                        owner_id,
                        "spatial_recovery",
                        owner_score,
                        -1.0,
                        owner_score,
                    )

            # Far-away or seated people can be locally stable while never
            # producing a crop that clears the ReID sample gate. Give such a
            # trajectory a provisional tracking identity, but no prototype;
            # later high-quality observations can seed its candidate bank.
            if query is None:
                spatially_blocked = self._has_same_camera_spatial_blocker(track, tracker)
                if track.is_stable_tracking_only(now) and not spatially_blocked:
                    person_id = self._create_provisional_person(
                        track,
                        channel,
                        now,
                        creation_state="tracking_only_provisional",
                    )
                    return PersonAssignment(
                        person_id,
                        "tracking_only_provisional",
                        -1.0,
                        -1.0,
                        0.0,
                    )
                track.assignment_state = (
                    "spatially_blocked" if spatially_blocked else "collecting_low_quality"
                )
                self.total_deferred += 1
                return PersonAssignment(None, track.assignment_state, -1.0, -1.0, 0.0)

            ranked = self._rank_entities(query, channel, track_key, now)
            best_id, best = ranked[0] if ranked else (None, -1.0)
            second = ranked[1][1] if len(ranked) > 1 else -1.0
            margin = best - second if best_id is not None else 0.0
            track.assignment_best = best
            track.assignment_second = second
            track.assignment_margin = margin

            stable_track = track.is_stable_for_identity(now)
            enough_for_assignment = (
                track.sample_count >= TRACKLET_MIN_ASSIGN_SAMPLES
                or (
                    stable_track
                    and track.sample_count >= STABLE_TRACK_MIN_ASSIGN_SAMPLES
                )
            )
            enough_for_new = (
                track.sample_count >= TRACKLET_MIN_NEW_PERSON_SAMPLES
                or (
                    stable_track
                    and track.sample_count >= STABLE_TRACK_MIN_NEW_PERSON_SAMPLES
                )
            )
            timed_out = now - track.first_seen_at >= TRACKLET_MAX_UNASSIGNED_SECONDS

            assignment_threshold = self.assign_threshold
            assignment_margin = self.assign_margin
            if best_id is not None:
                candidate_entity = self.entities[best_id]
                if self._entity_has_camera_prototype(candidate_entity, channel):
                    assignment_threshold = SAME_CAMERA_REACQUIRE_THRESHOLD
                    assignment_margin = SAME_CAMERA_REACQUIRE_MARGIN
                elif stable_track:
                    assignment_threshold = min(
                        assignment_threshold,
                        STABLE_TRACK_ASSIGN_THRESHOLD,
                    )
                    assignment_margin = min(
                        assignment_margin,
                        STABLE_TRACK_ASSIGN_MARGIN,
                    )

            if (
                enough_for_assignment
                and best_id is not None
                and best >= assignment_threshold
                and (len(ranked) == 1 or margin >= assignment_margin)
            ):
                entity = self.entities[best_id]
                track.global_id = best_id
                if assignment_threshold == SAME_CAMERA_REACQUIRE_THRESHOLD:
                    track.assignment_state = "same_camera_reidentified"
                elif stable_track and assignment_threshold <= STABLE_TRACK_ASSIGN_THRESHOLD:
                    track.assignment_state = "stable_track_recognized"
                else:
                    track.assignment_state = "recognized"
                entity.active_tracks[track_key] = now
                entity.channels.add(channel)
                entity.last_seen_at = now
                self.total_recognized += 1
                return PersonAssignment(
                    best_id,
                    track.assignment_state,
                    best,
                    second,
                    margin,
                )

            clear_unknown = best_id is None or best < self.new_person_max_similarity
            spatially_blocked = self._has_same_camera_spatial_blocker(track, tracker)
            if enough_for_new and clear_unknown and not spatially_blocked:
                person_id = self._create_provisional_person(
                    track, channel, now, creation_state="new_provisional"
                )
                return PersonAssignment(person_id, "new_provisional", best, second, margin)

            if spatially_blocked:
                track.assignment_state = "spatially_blocked"
                self.total_deferred += 1
                return PersonAssignment(
                    None, "spatially_blocked", best, second, margin
                )

            # Time is not evidence of novelty. Ambiguous tracks remain P? until
            # appearance or spatial evidence resolves them.
            if timed_out:
                track.assignment_state = "ambiguous_timeout"
                self.total_deferred += 1
                return PersonAssignment(None, "ambiguous_timeout", best, second, margin)

            track.assignment_state = "ambiguous" if enough_for_assignment else "collecting"
            self.total_deferred += 1
            return PersonAssignment(None, track.assignment_state, best, second, margin)

    def _nearest_prototype(
        self,
        embedding: np.ndarray,
        prototypes: list[Prototype],
        camera_id: Optional[int] = None,
    ) -> tuple[Optional[Prototype], float]:
        candidates = [
            prototype
            for prototype in prototypes
            if camera_id is None or prototype.camera_id == camera_id
        ]
        if not candidates:
            return None, -1.0
        scored = [
            (cosine_similarity(embedding, prototype.embedding), prototype)
            for prototype in candidates
        ]
        score, prototype = max(scored, key=lambda item: item[0])
        return prototype, score

    def _trim_trusted_bank(self, entity: PersonEntity) -> None:
        by_camera: dict[int, list[Prototype]] = {}
        for prototype in entity.trusted_prototypes:
            by_camera.setdefault(prototype.camera_id, []).append(prototype)

        retained: list[Prototype] = []
        for camera_id, prototypes in by_camera.items():
            prototypes.sort(
                key=lambda item: (item.support, item.quality, item.last_updated_at),
                reverse=True,
            )
            retained.extend(prototypes[:BANK_MAX_TRUSTED_PER_CAMERA])
        retained.sort(
            key=lambda item: (item.support, item.quality, item.last_updated_at),
            reverse=True,
        )
        entity.trusted_prototypes = retained[:BANK_MAX_TRUSTED_GLOBAL]

    def _promote_candidates(self, entity: PersonEntity) -> int:
        promoted = 0
        remaining: list[Prototype] = []
        for candidate in entity.candidate_prototypes:
            if (
                candidate.support >= BANK_PROMOTION_SUPPORT
                and candidate.quality >= REID_MIN_BANK_QUALITY
            ):
                nearest, nearest_score = self._nearest_prototype(
                    candidate.embedding,
                    entity.trusted_prototypes,
                    camera_id=candidate.camera_id,
                )
                if nearest is not None and nearest_score >= BANK_REDUNDANCY_THRESHOLD:
                    total_support = nearest.support + candidate.support
                    nearest.embedding = l2_normalize(
                        (
                            nearest.support * nearest.embedding
                            + candidate.support * candidate.embedding
                        ) / max(1, total_support)
                    )
                    nearest.support = total_support
                    nearest.quality = max(nearest.quality, candidate.quality)
                    nearest.last_updated_at = max(
                        nearest.last_updated_at, candidate.last_updated_at
                    )
                else:
                    entity.trusted_prototypes.append(candidate)
                promoted += 1
            else:
                remaining.append(candidate)
        entity.candidate_prototypes = remaining[:BANK_MAX_CANDIDATES]
        if promoted:
            self.total_candidate_promotions += promoted
            self._trim_trusted_bank(entity)
            if entity.state == "provisional" and entity.trusted_prototypes:
                entity.state = "confirmed"
        return promoted

    def _candidate_bank_update(
        self,
        entity: PersonEntity,
        embedding: np.ndarray,
        camera_id: int,
        quality: float,
        now: float,
    ) -> str:
        nearest_trusted, trusted_score = self._nearest_prototype(
            embedding, entity.trusted_prototypes, camera_id=camera_id
        )
        if nearest_trusted is not None and trusted_score >= BANK_REDUNDANCY_THRESHOLD:
            nearest_trusted.embedding = l2_normalize(
                0.85 * nearest_trusted.embedding + 0.15 * embedding
            )
            nearest_trusted.support += 1
            nearest_trusted.quality = max(nearest_trusted.quality, quality)
            nearest_trusted.last_updated_at = now
            return "trusted_updated"

        nearest_candidate, candidate_score = self._nearest_prototype(
            embedding, entity.candidate_prototypes, camera_id=camera_id
        )
        if nearest_candidate is not None and candidate_score >= BANK_CANDIDATE_CLUSTER_THRESHOLD:
            total_support = nearest_candidate.support + 1
            nearest_candidate.embedding = l2_normalize(
                (
                    nearest_candidate.support * nearest_candidate.embedding
                    + embedding
                ) / total_support
            )
            nearest_candidate.support = total_support
            nearest_candidate.quality = max(nearest_candidate.quality, quality)
            nearest_candidate.last_updated_at = now
            return "candidate_supported"

        entity.candidate_prototypes.append(
            self._new_prototype(
                embedding=embedding,
                camera_id=camera_id,
                quality=quality,
                support=1,
                now=now,
                origin_person_id=entity.person_id,
            )
        )
        if len(entity.candidate_prototypes) > BANK_MAX_CANDIDATES:
            entity.candidate_prototypes.sort(
                key=lambda item: (item.support, item.quality, item.last_updated_at),
                reverse=True,
            )
            entity.candidate_prototypes = entity.candidate_prototypes[:BANK_MAX_CANDIDATES]
        return "candidate_added"

    def observe_track(
        self,
        track: LocalPersonTrack,
        channel: int,
        now: float,
    ) -> str:
        query = track.query_embedding()
        if track.global_id is None or query is None:
            return "ignored"
        with self.lock:
            person_id = self.resolve(track.global_id)
            track.global_id = person_id
            entity = self.entities.get(person_id)
            if entity is None:
                return "missing_entity"

            entity.active_tracks[(channel, track.local_id)] = now
            entity.channels.add(channel)
            entity.last_seen_at = now
            entity.observations += 1

            if now - track.last_bank_update_at < BANK_UPDATE_INTERVAL_SECONDS:
                return "rate_limited"
            latest_sample = track.latest_sample(REID_MIN_BANK_QUALITY)
            if latest_sample is None:
                self.total_rejected_bank_updates += 1
                return "low_quality"

            own_score = self._entity_score(latest_sample.embedding, entity, channel)
            competing_scores = [
                self._entity_score(latest_sample.embedding, other, channel)
                for other in self._canonical_entities()
                if other.person_id != person_id
            ]
            competitor = max(competing_scores, default=-1.0)
            has_own_memory = bool(
                entity.trusted_prototypes or entity.candidate_prototypes
            )

            # A tracking-only provisional identity has no ReID prototype yet.
            # Its first later high-quality observation may seed the candidate
            # bank unless it already looks like another known person.
            if not has_own_memory and entity.state == "provisional":
                if competitor >= self.assign_threshold:
                    self.total_rejected_bank_updates += 1
                    return f"seed_rejected competitor={competitor:.3f}"
                result = self._candidate_bank_update(
                    entity=entity,
                    embedding=latest_sample.embedding,
                    camera_id=channel,
                    quality=latest_sample.quality,
                    now=now,
                )
                track.last_bank_update_at = now
                promoted = self._promote_candidates(entity)
                if promoted:
                    result += f" promoted={promoted}"
                return "seeded_" + result

            margin = own_score - competitor

            # Provisional identities may collect their own continuous-track
            # evidence before a trusted prototype exists, but once they have a
            # candidate mode it must remain separated from competitors.
            own_ok = (
                entity.state == "provisional"
                or own_score >= BANK_OWN_ADMISSION_THRESHOLD
            )
            if not own_ok or margin < BANK_COMPETITOR_MARGIN:
                self.total_rejected_bank_updates += 1
                return f"rejected own={own_score:.3f} margin={margin:.3f}"

            result = self._candidate_bank_update(
                entity=entity,
                embedding=latest_sample.embedding,
                camera_id=channel,
                quality=latest_sample.quality,
                now=now,
            )
            track.last_bank_update_at = now
            promoted = self._promote_candidates(entity)
            if promoted:
                result += f" promoted={promoted}"
            return result

    def mark_track_lost(self, channel: int, track: LocalPersonTrack) -> None:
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

    def _merge_has_active_conflict(
        self,
        first_id: int,
        second_id: int,
        trackers: dict[int, LocalPersonTracker],
    ) -> bool:
        for channel, tracker in trackers.items():
            first_visible = False
            second_visible = False
            for track in tracker.visible_tracks():
                if track.global_id is None:
                    continue
                root = self.resolve(track.global_id)
                first_visible |= root == first_id
                second_visible |= root == second_id
            if first_visible and second_visible:
                return True
        return False

    def evaluate_merge(
        self,
        source_track: LocalPersonTrack,
        source_channel: int,
        target_track: LocalPersonTrack,
        target_channel: int,
        trackers: dict[int, LocalPersonTracker],
        now: float,
        reason: str,
    ) -> tuple[bool, Optional[int], float, float, int, str]:
        if source_track.global_id is None or target_track.global_id is None:
            return False, None, -1.0, 0.0, 0, "unassigned"
        source_id = self.resolve(source_track.global_id)
        target_id = self.resolve(target_track.global_id)
        if source_id == target_id:
            return False, source_id, 1.0, 1.0, 0, "already_same"
        if self.are_cannot_linked(source_id, target_id):
            return False, None, -1.0, 0.0, 0, "cannot_link"
        if self._merge_has_active_conflict(source_id, target_id, trackers):
            self._add_cannot_link(source_id, target_id)
            return False, None, -1.0, 0.0, 0, "active_same_camera_conflict"

        source_entity = self.entities[source_id]
        target_entity = self.entities[target_id]
        source_query = source_track.query_embedding()
        target_query = target_track.query_embedding()
        if source_query is None or target_query is None:
            return False, None, -1.0, 0.0, 0, "no_query"

        forward = self._entity_score(source_query, target_entity, source_channel)
        reverse = self._entity_score(target_query, source_entity, target_channel)
        similarity = min(forward, reverse)

        source_samples = source_track.sample_embeddings(REID_MIN_BANK_QUALITY)
        target_samples = target_track.sample_embeddings(REID_MIN_BANK_QUALITY)
        support_forward = self._entity_support_count(
            source_samples, target_entity, source_channel, self.merge_threshold
        )
        support_reverse = self._entity_support_count(
            target_samples, source_entity, target_channel, self.merge_threshold
        )
        support = max(support_forward, support_reverse)

        # Compare the weaker side against alternative entities to establish a
        # best-vs-second-best merge margin.
        alternatives: list[float] = []
        for other in self._canonical_entities():
            if other.person_id in {source_id, target_id}:
                continue
            alternatives.append(
                max(
                    self._entity_score(source_query, other, source_channel),
                    self._entity_score(target_query, other, target_channel),
                )
            )
        second = max(alternatives, default=-1.0)
        margin = similarity - second

        if similarity < self.merge_threshold:
            return False, None, similarity, margin, support, "below_merge_threshold"
        if alternatives and margin < self.merge_margin:
            return False, None, similarity, margin, support, "ambiguous_merge"
        if support < MERGE_MIN_SUPPORTING_SAMPLES:
            return False, None, similarity, margin, support, "insufficient_support"

        # Prefer preserving a confirmed identity over a provisional one; then
        # preserve the older identity.
        if source_entity.state == "confirmed" and target_entity.state != "confirmed":
            canonical, absorbed = source_id, target_id
        elif target_entity.state == "confirmed" and source_entity.state != "confirmed":
            canonical, absorbed = target_id, source_id
        elif source_entity.created_at <= target_entity.created_at:
            canonical, absorbed = source_id, target_id
        else:
            canonical, absorbed = target_id, source_id

        canonical_id = self.merge_into(
            canonical,
            absorbed,
            trackers,
            now,
            similarity,
            margin,
            support,
            reason,
        )
        return True, canonical_id, similarity, margin, support, "merged"

    def merge_into(
        self,
        canonical_id: int,
        absorbed_id: int,
        trackers: dict[int, LocalPersonTracker],
        now: float,
        similarity: float,
        margin: float,
        support: int,
        reason: str,
    ) -> int:
        with self.lock:
            canonical_id = self.resolve(canonical_id)
            absorbed_id = self.resolve(absorbed_id)
            if canonical_id == absorbed_id:
                return canonical_id
            canonical = self.entities[canonical_id]
            absorbed = self.entities[absorbed_id]

            canonical.trusted_prototypes.extend(absorbed.trusted_prototypes)
            canonical.candidate_prototypes.extend(absorbed.candidate_prototypes)
            canonical.active_tracks.update(absorbed.active_tracks)
            canonical.channels.update(absorbed.channels)
            canonical.aliases.add(absorbed_id)
            canonical.aliases.update(absorbed.aliases)
            canonical.last_seen_at = max(canonical.last_seen_at, absorbed.last_seen_at, now)
            canonical.observations += absorbed.observations
            if absorbed.state == "confirmed":
                canonical.state = "confirmed"
            canonical.provisional_until = max(
                canonical.provisional_until,
                absorbed.provisional_until,
            )
            self._promote_candidates(canonical)
            self._trim_trusted_bank(canonical)

            self.parent[absorbed_id] = canonical_id
            del self.entities[absorbed_id]
            self.total_merges += 1
            self.merge_history.append(
                MergeRecord(
                    timestamp=now,
                    canonical_person_id=canonical_id,
                    absorbed_person_id=absorbed_id,
                    similarity=similarity,
                    margin=margin,
                    support=support,
                    reason=reason,
                )
            )

            updated_cannot_links: set[frozenset[int]] = set()
            for pair in self.cannot_link_pairs:
                roots = {
                    canonical_id if value == absorbed_id else self.resolve(value)
                    for value in pair
                }
                if len(roots) == 2:
                    updated_cannot_links.add(frozenset(roots))
            self.cannot_link_pairs = updated_cannot_links

            for tracker in trackers.values():
                for track in tracker.tracks.values():
                    if track.global_id is not None:
                        track.global_id = self.resolve(track.global_id)
            return canonical_id

    def try_window_bank_merge(
        self,
        track: LocalPersonTrack,
        channel: int,
        trackers: dict[int, LocalPersonTracker],
        now: float,
    ) -> tuple[bool, Optional[int], Optional[int], float, float, int, str]:
        if track.global_id is None:
            return False, None, None, -1.0, 0.0, 0, "unassigned"
        source_id = self.resolve(track.global_id)
        source = self.entities.get(source_id)
        if source is None:
            return False, None, None, -1.0, 0.0, 0, "missing_source"
        if now > source.provisional_until:
            return False, source_id, None, -1.0, 0.0, 0, "window_expired"

        source_samples = track.sample_embeddings(REID_MIN_BANK_QUALITY)
        if len(source_samples) < MERGE_MIN_SUPPORTING_SAMPLES:
            return False, source_id, None, -1.0, 0.0, len(source_samples), "insufficient_samples"

        ranked: list[tuple[int, float]] = []
        for target in self._canonical_entities():
            if target.person_id == source_id:
                continue
            if self.are_cannot_linked(source_id, target.person_id):
                continue
            if self._merge_has_active_conflict(source_id, target.person_id, trackers):
                continue
            bank_score = self._symmetric_entity_similarity(source, target)
            tracklet_scores = [
                self._entity_score(sample, target, channel)
                for sample in source_samples
            ]
            tracklet_score = topk_mean(tracklet_scores, k=3)
            score = max(bank_score, tracklet_score)
            if score > -1.0:
                ranked.append((target.person_id, score))
        ranked.sort(key=lambda item: item[1], reverse=True)
        if not ranked:
            return False, source_id, None, -1.0, 0.0, 0, "no_candidates"

        target_id, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        margin = best - second
        target = self.entities[target_id]
        support = self._entity_support_count(
            source_samples, target, channel, self.merge_threshold
        )

        if best < self.merge_threshold:
            return False, source_id, target_id, best, margin, support, "below_merge_threshold"
        if len(ranked) > 1 and margin < self.merge_margin:
            return False, source_id, target_id, best, margin, support, "ambiguous_merge"
        if support < MERGE_MIN_SUPPORTING_SAMPLES:
            return False, source_id, target_id, best, margin, support, "insufficient_support"

        # The older identity is preserved, which makes this suitable for the
        # front-view/back-view duplicate-person correction window.
        if target.created_at <= source.created_at:
            canonical_id, absorbed_id = target_id, source_id
        else:
            canonical_id, absorbed_id = source_id, target_id
        canonical_id = self.merge_into(
            canonical_id,
            absorbed_id,
            trackers,
            now,
            best,
            margin,
            support,
            "provisional_bank_window",
        )
        return True, canonical_id, absorbed_id, best, margin, support, "merged"

    def try_provisional_merges(
        self,
        trackers: dict[int, LocalPersonTracker],
        now: float,
        event_logger: EventLogger,
    ) -> None:
        # Only active provisional identities are considered; this prevents an
        # unconstrained all-history clustering pass from creating chain merges.
        active_tracks: list[tuple[int, LocalPersonTrack]] = []
        for channel, tracker in trackers.items():
            for track in tracker.visible_tracks():
                if track.confirmed and track.global_id is not None:
                    active_tracks.append((channel, track))

        seen_pairs: set[tuple[int, int]] = set()
        for left_index in range(len(active_tracks)):
            left_channel, left_track = active_tracks[left_index]
            for right_index in range(left_index + 1, len(active_tracks)):
                right_channel, right_track = active_tracks[right_index]
                if left_channel == right_channel:
                    continue
                left_id = self.resolve(left_track.global_id)  # type: ignore[arg-type]
                right_id = self.resolve(right_track.global_id)  # type: ignore[arg-type]
                if left_id == right_id:
                    continue
                pair = tuple(sorted((left_id, right_id)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                left_entity = self.entities[left_id]
                right_entity = self.entities[right_id]
                if (
                    left_entity.state == "confirmed"
                    and right_entity.state == "confirmed"
                ):
                    continue
                if now > max(left_entity.provisional_until, right_entity.provisional_until):
                    continue
                merged, canonical_id, similarity, margin, support, reason = self.evaluate_merge(
                    left_track,
                    left_channel,
                    right_track,
                    right_channel,
                    trackers,
                    now,
                    reason="provisional_window",
                )
                if merged and canonical_id is not None:
                    event_logger.log(
                        "PROVISIONAL_MERGE",
                        canonical_id,
                        right_channel,
                        right_track.local_id,
                        other_person_id=(right_id if canonical_id == left_id else left_id),
                        other_channel=left_channel,
                        other_local_id=left_track.local_id,
                        best_similarity=similarity,
                        margin=margin,
                        quality=min(left_track.mean_quality, right_track.mean_quality),
                        confidence=right_track.confidence,
                        details=f"support={support}",
                    )

    def stats(self) -> dict[str, int]:
        with self.lock:
            entities = self._canonical_entities()
            return {
                "entities": len(entities),
                "confirmed": sum(entity.state == "confirmed" for entity in entities),
                "provisional": sum(entity.state == "provisional" for entity in entities),
                "trusted": sum(len(entity.trusted_prototypes) for entity in entities),
                "candidates": sum(len(entity.candidate_prototypes) for entity in entities),
                "active": sum(bool(entity.channels) for entity in entities),
                "recognized": self.total_recognized,
                "merges": self.total_merges,
                "deferred": self.total_deferred,
                "promotions": self.total_candidate_promotions,
                "cannot_links": len(self.cannot_link_pairs),
            }

# =============================================================================
# Cross-camera active matching and optional zone gating
# =============================================================================


class CrossCameraMatcher:
    def __init__(
        self,
        minimum_bbox_overlap: float,
        require_zone: bool,
    ) -> None:
        self.minimum_bbox_overlap = minimum_bbox_overlap
        self.require_zone = require_zone
        self.total_matches = 0
        self.total_rejections = 0

    def update_zone_occupancy(
        self,
        trackers: dict[int, LocalPersonTracker],
        frame_sizes: dict[int, tuple[int, int]],
        zone_config: HandoverZoneConfig,
    ) -> None:
        version, zones_by_channel, _, _ = zone_config.snapshot()
        for channel, tracker in trackers.items():
            size = frame_sizes.get(channel)
            if size is None:
                continue
            width, height = size
            zones = zones_by_channel.get(channel, tuple())
            for track in tracker.visible_tracks():
                if track.zone_config_version != version:
                    track.inside_zone_names.clear()
                    track.zone_config_version = version
                track.inside_zone_names = {
                    zone.name
                    for zone in zones
                    if bbox_zone_overlap_fraction(track.box, zone, width, height)
                    >= self.minimum_bbox_overlap
                }

    @staticmethod
    def _track_links_to(
        channel: int,
        track: LocalPersonTrack,
        target_channel: int,
        zone_config: HandoverZoneConfig,
    ) -> bool:
        for zone in zone_config.zones_for_channel(channel):
            if zone.name not in track.inside_zone_names:
                continue
            if target_channel in zone_config.effective_links(zone):
                return True
        return False

    def _zone_pair_allowed(
        self,
        left_channel: int,
        left_track: LocalPersonTrack,
        right_channel: int,
        right_track: LocalPersonTrack,
        zone_config: HandoverZoneConfig,
    ) -> bool:
        if not self.require_zone:
            return True
        return (
            self._track_links_to(left_channel, left_track, right_channel, zone_config)
            and self._track_links_to(right_channel, right_track, left_channel, zone_config)
        )

    def match(
        self,
        trackers: dict[int, LocalPersonTracker],
        registry: PersonRegistry,
        zone_config: HandoverZoneConfig,
        now: float,
        event_logger: EventLogger,
    ) -> None:
        active: list[tuple[int, LocalPersonTrack]] = []
        for channel, tracker in trackers.items():
            for track in tracker.visible_tracks():
                if (
                    track.confirmed
                    and track.global_id is not None
                    and track.query_embedding() is not None
                ):
                    active.append((channel, track))

        ranked: dict[int, list[tuple[float, int]]] = {}
        for first_index, (first_channel, first_track) in enumerate(active):
            candidates: list[tuple[float, int]] = []
            first_embedding = first_track.query_embedding()
            if first_embedding is None:
                continue
            for second_index, (second_channel, second_track) in enumerate(active):
                if first_index == second_index or first_channel == second_channel:
                    continue
                if registry.resolve(first_track.global_id) == registry.resolve(second_track.global_id):  # type: ignore[arg-type]
                    continue
                if not self._zone_pair_allowed(
                    first_channel,
                    first_track,
                    second_channel,
                    second_track,
                    zone_config,
                ):
                    continue
                second_embedding = second_track.query_embedding()
                if second_embedding is None:
                    continue
                candidates.append((cosine_similarity(first_embedding, second_embedding), second_index))
            candidates.sort(key=lambda item: item[0], reverse=True)
            ranked[first_index] = candidates

        accepted: list[tuple[float, int, int]] = []
        seen: set[tuple[int, int]] = set()
        for first_index, candidates in ranked.items():
            if not candidates:
                continue
            best, second_index = candidates[0]
            second_score = candidates[1][0] if len(candidates) > 1 else -1.0
            if best < registry.merge_threshold:
                continue
            if len(candidates) > 1 and best - second_score < registry.merge_margin:
                continue
            reverse = ranked.get(second_index, [])
            if not reverse or reverse[0][1] != first_index:
                continue
            reverse_best = reverse[0][0]
            reverse_second = reverse[1][0] if len(reverse) > 1 else -1.0
            if reverse_best < registry.merge_threshold:
                continue
            if len(reverse) > 1 and reverse_best - reverse_second < registry.merge_margin:
                continue
            pair = tuple(sorted((first_index, second_index)))
            if pair in seen:
                continue
            seen.add(pair)
            accepted.append((min(best, reverse_best), pair[0], pair[1]))

        for _direct_similarity, left_index, right_index in sorted(accepted, reverse=True):
            left_channel, left_track = active[left_index]
            right_channel, right_track = active[right_index]
            left_id = registry.resolve(left_track.global_id)  # type: ignore[arg-type]
            right_id = registry.resolve(right_track.global_id)  # type: ignore[arg-type]
            if left_id == right_id:
                continue
            merged, canonical_id, similarity, margin, support, reason = registry.evaluate_merge(
                left_track,
                left_channel,
                right_track,
                right_channel,
                trackers,
                now,
                reason="active_cross_camera",
            )
            if not merged or canonical_id is None:
                self.total_rejections += 1
                continue
            self.total_matches += 1
            event_logger.log(
                "HANDOVER_MATCH",
                canonical_id,
                right_channel,
                right_track.local_id,
                other_person_id=(right_id if canonical_id == left_id else left_id),
                other_channel=left_channel,
                other_local_id=left_track.local_id,
                best_similarity=similarity,
                margin=margin,
                quality=min(left_track.mean_quality, right_track.mean_quality),
                confidence=right_track.confidence,
                details=f"support={support} zones_required={self.require_zone}",
            )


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
        f"?chID={channel}&streamType={stream_type}&linkType=tcp"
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
# Detection, embedding extraction, inference, and rendering
# =============================================================================


def parse_person_detections(
    result: object,
    new_track_confidence: float,
) -> list[Detection]:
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
        confidence_value = float(confidence)
        detections.append(
            Detection(
                box=box,
                confidence=confidence_value,
                can_start_new_track=confidence_value >= new_track_confidence,
            )
        )
    return suppress_duplicate_people(detections)


def assign_batch_reid_embeddings(
    packets_by_channel: dict[int, FramePacket],
    detections_by_channel: dict[int, list[Detection]],
    embedder: TorchreidEmbedder,
) -> int:
    crops: list[np.ndarray] = []
    references: list[tuple[int, int]] = []

    for channel, detections in detections_by_channel.items():
        frame = packets_by_channel[channel].image
        all_boxes = [detection.box for detection in detections]
        for index, detection in enumerate(detections):
            detection.quality = detection_quality(frame, detection, all_boxes)
            if detection.quality < REID_MIN_EXTRACTION_QUALITY:
                continue
            crop = extract_reid_crop(frame, detection.box)
            if crop is None:
                continue
            crops.append(crop)
            references.append((channel, index))

    embeddings = embedder.extract(crops)
    for (channel, index), embedding in zip(references, embeddings):
        detections_by_channel[channel][index].embedding = embedding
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
        cv2.putText(
            frame,
            f"{zone.name}->[{links}]{' !' if missing_links else ''}",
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
    registry: PersonRegistry,
    zone_config: HandoverZoneConfig,
    inference_ms: float,
) -> np.ndarray:
    display = frame.copy()
    draw_handover_zones(display, channel, zone_config)

    for track in tracker.visible_tracks():
        x1, y1, x2, y2 = (int(round(value)) for value in track.box)
        person_id = None if track.global_id is None else registry.resolve(track.global_id)
        color = person_color(person_id)
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2 if track.confirmed else 1)

        if person_id is None:
            person_text = "P?"
            entity_state = track.assignment_state
        else:
            entity = registry.entities.get(person_id)
            person_text = f"P{person_id}"
            entity_state = "?" if entity is None else entity.state
        zones = ",".join(sorted(track.inside_zone_names))
        label = (
            f"{person_text}/L{track.local_id} {entity_state} "
            f"h={track.hits} n={track.sample_count} q={track.mean_quality:.2f}"
        )
        cv2.putText(
            display,
            label,
            (x1, max(18, y1 - 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            color,
            2,
            cv2.LINE_AA,
        )
        score_text = (
            f"best={track.assignment_best:.2f} second={track.assignment_second:.2f} "
            f"margin={track.assignment_margin:.2f}"
        )
        if zones:
            score_text += f" Z:{zones}"
        cv2.putText(
            display,
            score_text,
            (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    confirmed_visible = sum(track.confirmed for track in tracker.visible_tracks())
    cv2.rectangle(display, (0, 0), (display.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(
        display,
        f"CH {channel} | confirmed {confirmed_visible} | batch {inference_ms:.1f} ms",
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
    registry: PersonRegistry,
    cross_matcher: CrossCameraMatcher,
    zone_config: HandoverZoneConfig,
    event_logger: EventLogger,
    image_size: int,
    new_track_confidence: float,
    detector_low_confidence: float,
) -> None:
    last_processed_ids = {channel: -1 for channel in CHANNELS}
    predict_arguments = {
        "conf": detector_low_confidence,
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
            packet = channel_states[channel].get_new_frame(last_processed_ids[channel])
            if packet is not None:
                batch_channels.append(channel)
                batch_packets.append(packet)
        if not batch_packets:
            stop_event.wait(0.005)
            continue

        # Briefly gather slower channels into the same detector call. This uses
        # the available VRAM for a larger, more efficient multi-camera batch.
        if len(batch_channels) < len(CHANNELS):
            gather_deadline = perf_counter() + INFERENCE_BATCH_GATHER_SECONDS
            collected = set(batch_channels)
            while perf_counter() < gather_deadline and len(collected) < len(CHANNELS):
                added = False
                for channel in CHANNELS:
                    if channel in collected:
                        continue
                    packet = channel_states[channel].get_new_frame(
                        last_processed_ids[channel]
                    )
                    if packet is not None:
                        batch_channels.append(channel)
                        batch_packets.append(packet)
                        collected.add(channel)
                        added = True
                if not added:
                    stop_event.wait(0.001)

        inference_start = perf_counter()
        images = [packet.image for packet in batch_packets]
        try:
            with torch.inference_mode():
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
            channel: parse_person_detections(result, new_track_confidence)
            for channel, result in zip(batch_channels, results)
        }
        try:
            embedded_count = assign_batch_reid_embeddings(
                packets_by_channel,
                detections_by_channel,
                embedder,
            )
        except Exception as error:
            print(f"[REID ERROR] {error}")
            stop_event.wait(0.05)
            continue

        inference_ms = (perf_counter() - inference_start) * 1000.0
        now = perf_counter()
        frame_sizes: dict[int, tuple[int, int]] = {}

        for channel in batch_channels:
            packet = packets_by_channel[channel]
            last_processed_ids[channel] = packet.frame_id
            frame_height, frame_width = packet.image.shape[:2]
            frame_sizes[channel] = (frame_width, frame_height)
            tracker = trackers[channel]
            _, ended_tracks, recovery_events = tracker.update(
                detections_by_channel[channel],
                frame_width,
                frame_height,
                now,
            )

            for recovery in recovery_events:
                recovered_id = (
                    None
                    if recovery.track.global_id is None
                    else registry.resolve(recovery.track.global_id)
                )
                event_logger.log(
                    "LOCAL_TRACK_RECOVERED",
                    recovered_id,
                    channel,
                    recovery.track.local_id,
                    best_similarity=recovery.score,
                    quality=recovery.track.mean_quality,
                    confidence=recovery.track.confidence,
                    details=recovery.reason,
                )

            for ended_track in ended_tracks:
                if ended_track.confirmed:
                    event_logger.log(
                        "TRACK_LOST",
                        None if ended_track.global_id is None else registry.resolve(ended_track.global_id),
                        channel,
                        ended_track.local_id,
                        quality=ended_track.mean_quality,
                        confidence=ended_track.confidence,
                    )
                    registry.mark_track_lost(channel, ended_track)

            for track in tracker.visible_tracks():
                if not track.confirmed:
                    continue
                previous_state = track.assignment_state
                previous_id = track.global_id
                assignment = registry.assign_or_defer(
                    track, channel, now, tracker
                )
                if assignment.decision in {
                    "recognized",
                    "stable_track_recognized",
                    "same_camera_reidentified",
                    "spatial_recovery",
                } and previous_id is None:
                    event_logger.log(
                        "PERSON_RECOGNIZED",
                        assignment.person_id,
                        channel,
                        track.local_id,
                        best_similarity=assignment.best_similarity,
                        second_similarity=assignment.second_similarity,
                        margin=assignment.margin,
                        quality=track.mean_quality,
                        confidence=track.confidence,
                    )
                elif assignment.decision in {
                    "new_provisional",
                    "tracking_only_provisional",
                } and previous_id is None:
                    event_logger.log(
                        "PERSON_CREATED_PROVISIONAL",
                        assignment.person_id,
                        channel,
                        track.local_id,
                        best_similarity=assignment.best_similarity,
                        second_similarity=assignment.second_similarity,
                        margin=assignment.margin,
                        quality=track.mean_quality,
                        confidence=track.confidence,
                        details=assignment.decision,
                    )
                elif assignment.decision in {
                    "ambiguous",
                    "ambiguous_timeout",
                    "spatially_blocked",
                    "collecting",
                    "collecting_low_quality",
                } and previous_state != assignment.decision:
                    event_logger.log(
                        "ASSIGNMENT_DEFERRED",
                        None,
                        channel,
                        track.local_id,
                        best_similarity=assignment.best_similarity,
                        second_similarity=assignment.second_similarity,
                        margin=assignment.margin,
                        quality=track.mean_quality,
                        confidence=track.confidence,
                        details=assignment.decision,
                    )

                if track.global_id is not None:
                    bank_result = registry.observe_track(track, channel, now)
                    if (
                        bank_result.startswith("candidate")
                        or bank_result.startswith("seeded_")
                        or "promoted=" in bank_result
                    ):
                        event_logger.log(
                            "BANK_UPDATE",
                            registry.resolve(track.global_id),
                            channel,
                            track.local_id,
                            quality=track.mean_quality,
                            confidence=track.confidence,
                            details=bank_result,
                        )

                    (
                        window_merged,
                        canonical_id,
                        absorbed_id,
                        merge_similarity,
                        merge_margin,
                        merge_support,
                        _merge_reason,
                    ) = registry.try_window_bank_merge(
                        track, channel, trackers, now
                    )
                    if window_merged and canonical_id is not None:
                        event_logger.log(
                            "WINDOW_BANK_MERGE",
                            canonical_id,
                            channel,
                            track.local_id,
                            other_person_id=absorbed_id,
                            best_similarity=merge_similarity,
                            margin=merge_margin,
                            quality=track.mean_quality,
                            confidence=track.confidence,
                            details=f"support={merge_support}",
                        )

        registry.prune_active_references(now)

        for channel in CHANNELS:
            if channel in frame_sizes:
                continue
            snapshot = channel_states[channel].snapshot()
            image = snapshot.processed_frame if snapshot.processed_frame is not None else snapshot.frame
            if image is not None:
                frame_sizes[channel] = (image.shape[1], image.shape[0])

        registry.update_cannot_links(trackers, frame_sizes)
        cross_matcher.update_zone_occupancy(trackers, frame_sizes, zone_config)
        cross_matcher.match(trackers, registry, zone_config, now, event_logger)
        registry.try_provisional_merges(trackers, now, event_logger)

        for channel in batch_channels:
            packet = packets_by_channel[channel]
            tracker = trackers[channel]
            annotated = draw_channel_result(
                packet.image,
                channel,
                tracker,
                registry,
                zone_config,
                inference_ms,
            )
            cv2.putText(
                annotated,
                f"ReID crops: {embedded_count} | cosine + staged banks",
                (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            channel_states[channel].set_processed(
                annotated,
                packet.frame_id,
                len(tracker.visible_tracks()),
                len(tracker.confirmed_tracks()),
                inference_ms,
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
    canvas[y_offset:y_offset + target_height, x_offset:x_offset + target_width] = resized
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
    start_y: int = 28,
    line_height: int = 24,
) -> None:
    for index, line in enumerate(lines):
        y = start_y + index * line_height
        if y > TILE_HEIGHT - 10:
            break
        cv2.putText(
            tile,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62 if index == 0 else 0.49,
            (0, 255, 255) if index == 0 else (220, 220, 220),
            2 if index == 0 else 1,
            cv2.LINE_AA,
        )


def make_status_tile(
    registry: PersonRegistry,
    matcher: CrossCameraMatcher,
    event_logger: EventLogger,
    stream_type: str,
    log_path: Path,
) -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    stats = registry.stats()
    lines = [
        "STAGED PERSON REID",
        f"stream: {stream_type} | active: {stats['active']}",
        (
            f"entities: {stats['entities']} | confirmed: {stats['confirmed']} | "
            f"provisional: {stats['provisional']}"
        ),
        f"trusted prototypes: {stats['trusted']} | candidates: {stats['candidates']}",
        f"recognized: {stats['recognized']} | merges: {stats['merges']}",
        f"deferred: {stats['deferred']} | promotions: {stats['promotions']}",
        f"cannot-links: {stats['cannot_links']}",
        f"active matches: {matcher.total_matches} | rejected: {matcher.total_rejections}",
        "local recovery: secondary + retired cache enabled",
        (
            f"assign >= {registry.assign_threshold:.2f}, margin >= {registry.assign_margin:.2f}, "
            f"new if < {registry.new_person_max_similarity:.2f}"
        ),
        f"merge >= {registry.merge_threshold:.2f}, margin >= {registry.merge_margin:.2f}",
        f"log: {log_path.name}",
        "Recent events:",
    ]
    lines.extend(event_logger.recent(7))
    put_lines(tile, lines, start_y=28, line_height=25)
    return tile


def make_validation_tile(
    zone_config: HandoverZoneConfig,
    matcher: CrossCameraMatcher,
) -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    _version, zones, missing, errors = zone_config.snapshot()
    lines = [
        "CONTROLS / VALIDATION",
        "Q / Esc: quit",
        "S: save mosaic snapshot",
        "Z: reload handover_zones.json",
        f"zone-gated handover: {'ON' if matcher.require_zone else 'OFF'}",
        f"configured zones: {sum(len(value) for value in zones.values())}",
        f"zone errors: {len(errors)} | missing reverse links: {len(missing)}",
        "",
        "Memory rules:",
        "- low-quality crops never enter identity memory",
        "- weak matches stay unresolved; timeout never creates P#",
        "- low-conf detections recover tracks but cannot start them",
        "- ended local tracks remain recoverable for 30 seconds",
        "- candidate prototypes require repeated support",
        "- merges require multi-sample evidence",
        "- simultaneous same-camera IDs become cannot-link",
    ]
    problems = list(errors) + list(missing)
    if problems:
        lines.append("")
        lines.append("Problems:")
        lines.extend(problem[:100] for problem in problems[:6])
    put_lines(tile, lines, start_y=28, line_height=25)
    return tile


def build_mosaic(
    channel_states: dict[int, ChannelState],
    registry: PersonRegistry,
    matcher: CrossCameraMatcher,
    zone_config: HandoverZoneConfig,
    event_logger: EventLogger,
    stream_type: str,
    log_path: Path,
) -> np.ndarray:
    tiles = [
        make_channel_tile(channel_states[channel].snapshot())
        for channel in CHANNELS
    ]
    tiles.append(make_status_tile(registry, matcher, event_logger, stream_type, log_path))
    tiles.append(make_validation_tile(zone_config, matcher))
    rows: list[np.ndarray] = []
    for row_index in range(MOSAIC_ROWS):
        start = row_index * MOSAIC_COLUMNS
        row_tiles = tiles[start:start + MOSAIC_COLUMNS]
        while len(row_tiles) < MOSAIC_COLUMNS:
            row_tiles.append(np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8))
        rows.append(np.hstack(row_tiles))
    return np.vstack(rows)



# =============================================================================
# Interactive handover-zone setup
# =============================================================================

SETUP_WINDOW_TITLE = "Handover Zone Setup"
SETUP_DISPLAY_MAX_WIDTH = 1280


def load_zone_draft(path: Path) -> dict[int, list[dict]]:
    draft = {channel: [] for channel in CHANNELS}
    if not path.exists():
        return draft
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        channel_payload = payload.get("channels", payload)
        if not isinstance(channel_payload, dict):
            return draft
        for channel in CHANNELS:
            raw_zones = channel_payload.get(str(channel), [])
            if not isinstance(raw_zones, list):
                continue
            for raw_zone in raw_zones:
                if not isinstance(raw_zone, dict):
                    continue
                points = raw_zone.get("points")
                if not isinstance(points, list) or len(points) != 4:
                    continue
                draft[channel].append(
                    {
                        "name": str(raw_zone.get("name", f"zone_{len(draft[channel]) + 1}")),
                        "points": points,
                        "links": list(raw_zone.get("links", [])),
                    }
                )
    except Exception as error:
        print(f"[ZONES] Could not load setup draft: {error}")
    return draft


def save_zone_draft(path: Path, draft: dict[int, list[dict]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"channels": {str(channel): draft.get(channel, []) for channel in CHANNELS}}
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)
    print(f"[ZONES] Saved {path.resolve()}")


def next_zone_name(zones: list[dict]) -> str:
    used = {str(zone.get("name", "")) for zone in zones}
    index = 1
    while f"zone_{index}" in used:
        index += 1
    return f"zone_{index}"


@dataclass
class ZoneSetupEditor:
    path: Path
    channel: int
    draft: dict[int, list[dict]]
    display_points: list[tuple[int, int]] = field(default_factory=list)
    preview: Optional[tuple[int, int]] = None
    frame_size: tuple[int, int] = (1, 1)
    display_size: tuple[int, int] = (1, 1)

    def reset(self) -> None:
        self.display_points.clear()
        self.preview = None

    def zones(self) -> list[dict]:
        return self.draft.setdefault(self.channel, [])

    def display_to_normalized(self, point: tuple[int, int]) -> Point:
        display_width, display_height = self.display_size
        return (
            float(np.clip(point[0] / max(1, display_width), 0.0, 1.0)),
            float(np.clip(point[1] / max(1, display_height), 0.0, 1.0)),
        )

    def add_current_zone(self) -> str:
        points = [self.display_to_normalized(point) for point in self.display_points]
        contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
        if not cv2.isContourConvex(contour) or abs(float(cv2.contourArea(contour))) < 1e-6:
            raise ValueError("four points must form a non-zero convex polygon")
        name = next_zone_name(self.zones())
        self.zones().append(
            {
                "name": name,
                "points": [[round(x, 4), round(y, 4)] for x, y in points],
                "links": [],
            }
        )
        save_zone_draft(self.path, self.draft)
        return name

    def delete_at(self, x: int, y: int) -> Optional[str]:
        display_width, display_height = self.display_size
        point = (float(x), float(y))
        for index in range(len(self.zones()) - 1, -1, -1):
            raw = self.zones()[index]
            raw_points = raw.get("points", [])
            if not isinstance(raw_points, list) or len(raw_points) != 4:
                continue
            polygon = np.asarray(
                [
                    [float(p[0]) * display_width, float(p[1]) * display_height]
                    for p in raw_points
                ],
                dtype=np.float32,
            )
            if cv2.pointPolygonTest(polygon, point, False) >= 0:
                name = str(raw.get("name", f"zone_{index + 1}"))
                self.zones().pop(index)
                save_zone_draft(self.path, self.draft)
                return name
        return None


def zone_setup_mouse_callback(
    event: int,
    x: int,
    y: int,
    flags: int,
    userdata: object,
) -> None:
    del flags
    editor = userdata
    if not isinstance(editor, ZoneSetupEditor):
        return
    if event == cv2.EVENT_MOUSEMOVE and editor.display_points:
        editor.preview = (x, y)
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        editor.display_points.append((x, y))
        editor.preview = (x, y)
        if len(editor.display_points) == 4:
            try:
                name = editor.add_current_zone()
                print(f"[ZONES] Added ch{editor.channel}/{name}; edit links in JSON")
            except ValueError as error:
                print(f"[ZONES] Could not add zone: {error}")
            editor.reset()
        return
    if event == cv2.EVENT_RBUTTONDOWN:
        if editor.display_points:
            editor.reset()
            print("[ZONES] Cancelled drawing")
        else:
            removed = editor.delete_at(x, y)
            if removed:
                print(f"[ZONES] Deleted ch{editor.channel}/{removed}")


def draw_zone_setup_overlay(display: np.ndarray, editor: ZoneSetupEditor) -> None:
    width, height = editor.display_size
    for raw_zone in editor.zones():
        points = raw_zone.get("points", [])
        if not isinstance(points, list) or len(points) != 4:
            continue
        polygon = np.asarray(
            [[float(p[0]) * width, float(p[1]) * height] for p in points],
            dtype=np.int32,
        )
        links = list(raw_zone.get("links", []))
        color = (80, 220, 80) if links else (0, 200, 255)
        cv2.polylines(display, [polygon], True, color, 2, cv2.LINE_AA)
        anchor = tuple(int(value) for value in polygon[0])
        cv2.putText(
            display,
            f"{raw_zone.get('name', 'zone')} links={links or 'edit JSON'}",
            (anchor[0] + 4, max(18, anchor[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    preview = list(editor.display_points)
    if editor.preview is not None and len(preview) < 4:
        preview.append(editor.preview)
    if len(preview) >= 2:
        for start, end in zip(preview, preview[1:]):
            cv2.line(display, start, end, (0, 255, 255), 2, cv2.LINE_AA)
        if len(editor.display_points) >= 3 and editor.preview is not None:
            cv2.line(display, preview[-1], preview[0], (0, 255, 255), 1, cv2.LINE_AA)
    for index, point in enumerate(preview, start=1):
        cv2.circle(display, point, 4, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(
            display,
            str(index),
            (point[0] + 5, point[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )


def setup_display_frame(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    if width <= SETUP_DISPLAY_MAX_WIDTH:
        return frame.copy()
    scale = SETUP_DISPLAY_MAX_WIDTH / width
    return cv2.resize(
        frame,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def run_zone_setup(
    path: Path,
    username: str,
    password: str,
    stream_type: str,
    start_channel: int,
) -> None:
    if start_channel not in CHANNELS:
        raise ValueError(f"--setup-channel must be one of {CHANNELS}")
    editor = ZoneSetupEditor(path, start_channel, load_zone_draft(path))
    states = {channel: ChannelState(channel) for channel in CHANNELS}
    stop_event = threading.Event()
    threads = [
        threading.Thread(
            target=capture_worker,
            args=(states[channel], username, password, stream_type, stop_event),
            daemon=True,
            name=f"ZoneSetup-ch{channel}",
        )
        for channel in CHANNELS
    ]
    cv2.namedWindow(SETUP_WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(SETUP_WINDOW_TITLE, zone_setup_mouse_callback, editor)
    for thread in threads:
        thread.start()
    print("[ZONES] LMB x4 draw | RMB cancel/delete | P/N camera | S save | Q quit")
    try:
        while not stop_event.is_set():
            snapshot = states[editor.channel].snapshot()
            if snapshot.frame is None:
                display = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(
                    display,
                    f"ch{editor.channel}: {snapshot.status}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                display = setup_display_frame(snapshot.frame)
                editor.frame_size = (snapshot.frame.shape[1], snapshot.frame.shape[0])
            editor.display_size = (display.shape[1], display.shape[0])
            draw_zone_setup_overlay(display, editor)
            cv2.putText(
                display,
                f"ch{editor.channel} | zones={len(editor.zones())} | {path.name}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "LMB x4 draw | RMB cancel/delete | P/N camera | S save | Q quit",
                (12, display.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(SETUP_WINDOW_TITLE, display)
            key = cv2.waitKeyEx(10)
            if key < 0:
                continue
            ascii_key = key & 0xFF
            if ascii_key in (ord("q"), 27):
                break
            if ascii_key in (ord("p"), ord("P")):
                index = CHANNELS.index(editor.channel)
                editor.channel = CHANNELS[(index - 1) % len(CHANNELS)]
                editor.reset()
            elif ascii_key in (ord("n"), ord("N")):
                index = CHANNELS.index(editor.channel)
                editor.channel = CHANNELS[(index + 1) % len(CHANNELS)]
                editor.reset()
            elif ascii_key == ord("s"):
                save_zone_draft(path, editor.draft)
    finally:
        stop_event.set()
        for thread in threads:
            thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 0.5)
        cv2.destroyAllWindows()


# =============================================================================
# CLI and main
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stable multi-camera person ReID with local-track resurrection, "
            "trusted/candidate prototype banks, open-set thresholds, conservative "
            "merging, and optional reciprocal-zone gating."
        )
    )
    parser.add_argument("--model", default=DETECTOR_MODEL_PATH)
    parser.add_argument(
        "--stream-type",
        choices=("main", "sub"),
        default=DEFAULT_STREAM_TYPE,
    )
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument(
        "--conf",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help="Minimum confidence allowed to start a new local person track.",
    )
    parser.add_argument(
        "--detector-low-conf",
        type=float,
        default=DETECTOR_LOW_CONFIDENCE,
        help="YOLO threshold for recovery-only detections.",
    )
    parser.add_argument("--reid-model", default=REID_MODEL_NAME)
    parser.add_argument(
        "--reid-batch-size",
        type=int,
        default=REID_BATCH_SIZE,
        help="Maximum person crops per Torchreid GPU batch.",
    )
    parser.add_argument("--reid-weights", type=Path, default=DEFAULT_REID_WEIGHTS)
    parser.add_argument("--assign-threshold", type=float, default=ASSIGN_SIMILARITY_THRESHOLD)
    parser.add_argument("--assign-margin", type=float, default=ASSIGN_SECOND_BEST_MARGIN)
    parser.add_argument("--new-person-max-sim", type=float, default=NEW_PERSON_MAX_SIMILARITY)
    parser.add_argument("--merge-threshold", type=float, default=MERGE_SIMILARITY_THRESHOLD)
    parser.add_argument("--merge-margin", type=float, default=MERGE_SECOND_BEST_MARGIN)
    parser.add_argument("--zone-overlap", type=float, default=ZONE_BBOX_OVERLAP_MIN_FRACTION)
    parser.add_argument("--zones", type=Path, default=HANDOVER_ZONES_PATH)
    parser.add_argument("--require-zone-handover", action="store_true")
    parser.add_argument("--setup-zones", action="store_true")
    parser.add_argument("--setup-channel", type=int, default=CHANNELS[0])
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    return parser.parse_args()


def validate_similarity(name: str, value: float) -> None:
    if not -1.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [-1, 1]")


def main() -> None:
    args = parse_args()
    try:
        username = os.environ["CAMERA_LOGIN"]
        password = os.environ["CAMERA_PASSWORD"]
    except KeyError as error:
        raise RuntimeError(
            "Set CAMERA_LOGIN and CAMERA_PASSWORD before running the script."
        ) from error

    validate_similarity("--assign-threshold", args.assign_threshold)
    validate_similarity("--new-person-max-sim", args.new_person_max_sim)
    validate_similarity("--merge-threshold", args.merge_threshold)
    if args.new_person_max_sim >= args.assign_threshold:
        raise ValueError("--new-person-max-sim must be lower than --assign-threshold")
    if args.assign_margin < 0 or args.merge_margin < 0:
        raise ValueError("margins must be non-negative")
    if not 0.0 <= args.zone_overlap <= 1.0:
        raise ValueError("--zone-overlap must be in [0,1]")
    if not 0.0 <= args.detector_low_conf <= args.conf <= 1.0:
        raise ValueError(
            "Require 0 <= --detector-low-conf <= --conf <= 1"
        )
    if args.reid_batch_size < 1:
        raise ValueError("--reid-batch-size must be positive")

    print(f"[CONFIG] channels={CHANNELS}")
    print(
        f"[CONFIG] detector={args.model} device={DEVICE} imgsz={args.imgsz} "
        f"low_conf={args.detector_low_conf:.3f} new_track_conf={args.conf:.3f}"
    )
    print(
        f"[CONFIG] reid={args.reid_model} weights={args.reid_weights.resolve()} "
        f"batch={args.reid_batch_size}"
    )
    print(
        f"[CONFIG] assign={args.assign_threshold:.3f} margin={args.assign_margin:.3f} "
        f"new_max={args.new_person_max_sim:.3f}"
    )
    print(
        f"[CONFIG] merge={args.merge_threshold:.3f} margin={args.merge_margin:.3f} "
        f"support={MERGE_MIN_SUPPORTING_SAMPLES}"
    )
    print(f"[CONFIG] require_zone_handover={args.require_zone_handover}")

    if args.setup_zones:
        run_zone_setup(
            path=args.zones,
            username=username,
            password=password,
            stream_type=args.stream_type,
            start_channel=args.setup_channel,
        )
        return

    detector = YOLO(args.model)
    embedder = TorchreidEmbedder(
        args.reid_model,
        args.reid_weights,
        REID_DEVICE,
        batch_size=args.reid_batch_size,
    )
    zone_config = HandoverZoneConfig(args.zones)
    channel_states = {channel: ChannelState(channel) for channel in CHANNELS}
    trackers = {channel: LocalPersonTracker(channel) for channel in CHANNELS}
    registry = PersonRegistry(
        assign_threshold=args.assign_threshold,
        assign_margin=args.assign_margin,
        new_person_max_similarity=args.new_person_max_sim,
        merge_threshold=args.merge_threshold,
        merge_margin=args.merge_margin,
    )
    matcher = CrossCameraMatcher(
        minimum_bbox_overlap=args.zone_overlap,
        require_zone=args.require_zone_handover,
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
            registry,
            matcher,
            zone_config,
            event_logger,
            args.imgsz,
            args.conf,
            args.detector_low_conf,
        ),
        name="StableBatchedYOLOReID",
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
                channel_states,
                registry,
                matcher,
                zone_config,
                event_logger,
                args.stream_type,
                args.log,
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
                path = SNAPSHOT_DIR / f"strong_reid_{timestamp}.jpg"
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
