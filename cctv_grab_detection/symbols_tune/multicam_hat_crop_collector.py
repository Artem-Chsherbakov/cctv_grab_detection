"""
Multi-camera hat-crop dataset collector.

The pipeline is deliberately limited to:
    RTSP cameras -> YOLO Pose person boxes -> hat detector on each person crop
    -> padded/jittered 640x640 hat crops -> JPEG files + CSV metadata.

Normal UI mode draws only person and accepted hat bounding boxes. It does not
run ReID, cross-camera identity matching, pose-behaviour rules, production
zones, handover zones, suspicious-pose logic, or skeleton rendering.

Required environment variables
------------------------------
Linux:
    export CAMERA_LOGIN='admin'
    export CAMERA_PASSWORD='password'

Windows CMD:
    set CAMERA_LOGIN=admin
    set CAMERA_PASSWORD=password

Basic run
---------
python multicam_hat_crop_collector.py \
    --pose-model yolo11m-pose.pt \
    --hat-model /path/to/hat_detector.pt \
    --person-conf 0.35 \
    --hat-conf 0.20 \
    --crop-interval 0.5 \
    --output-dir ../../../datasets/hat_crop_dataset

Worker-pool run similar to the original multi-camera configuration
-------------------------------------------------------------------
python multicam_hat_crop_collector.py \
    --pose-model ../helmet_reid/yolo11m-pose.pt \
    --hat-model ../helmet_reid/hat_tune/yolo26_tune/yolo26n_head_hat.pt \
    --channels 5,6,7,8,9,11,13,14,15 \
    --detector-workers 9 \
    --detector-batch-size 1 \
    --imgsz 896 \
    --frame-queue-size 2 \
    --idle-scan-seconds 0.001 \
    --tracked-idle-scan-seconds 0.001 \
    --active-min-interval 0 \
    --batch-gather-ms 50 \
    --no-explicit-cuda-streams\
    --stream-type main \
    --person-conf 0.30 \
    --hat-conf 0.50 \
    --crop-padding-min 0.15 \
    --crop-padding-max 0.30 \
    --crop-center-jitter 0.08 \
    --crop-size 640 \
    --crop-interval 0.5 \
    --min-changed-pixel-fraction 0.0 \
    --pixel-difference-threshold 18

Main-stream collection with explicit crop variation
----------------------------------------------------
python multicam_hat_crop_collector.py \
    --stream-type main \
    --person-conf 0.30 \
    --hat-conf 0.15 \
    --crop-padding-min 0.15 \
    --crop-padding-max 0.30 \
    --crop-center-jitter 0.08 \
    --crop-size 640 \
    --crop-interval 0.5

Useful controls
---------------
    Q / Esc   quit
    S         save a mosaic snapshot
    D         toggle debug UI

Important threshold arguments
-----------------------------
    --person-conf   confidence threshold used by the full-frame YOLO Pose model
    --hat-conf      confidence threshold used by the hat detector on person crops

Crop timing
-----------
For every camera, all accepted hats are saved from the first processed frame at
or after each 0.5-second boundary. The exact source frame depends on available
camera FPS and detector throughput. The cadence is based on frame capture time,
not UI refresh time.

Crop policy
-----------
* The hat box is expanded by random padding sampled from the configured range.
* The crop centre is randomly jittered by a fraction of hat width/height.
* The rectangular crop is extracted from the original full-resolution frame.
* Areas outside the frame are padded with black rather than shrinking the crop.
* Aspect ratio is preserved and the crop is letterboxed to the requested square
  output size; the hat is never geometrically stretched.
* Naturally occluded, crowded, edge-truncated, and imperfect upstream crops are
  retained. Metadata records crowd overlap and edge truncation for later audit.


python multicam_hat_crop_collector.py     --pose-model ../helmet_reid/yolo11m-pose.pt     --hat-model ../helmet_reid/hat_tune/yolo26_tune/yolo26n_head_hat.pt     --channels 9,13,14     --detector-workers 3     --detector-batch-size 1     --imgsz 896     --frame-queue-size 2     --idle-scan-seconds 0.001     --tracked-idle-scan-seconds 0.001     --active-min-interval 0     --batch-gather-ms 50     --no-explicit-cuda-streams    --stream-type main     --person-conf 0.50     --hat-conf 0.80     --crop-padding-min 0.15     --crop-padding-max 0.30     --crop-center-jitter 0.08     --crop-size 640     --crop-interval 0.5     --min-changed-pixel-fraction 0.0     --pixel-difference-threshold 18
"""



from __future__ import annotations

import argparse
import csv
import math
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Optional, Sequence
from urllib.parse import quote

# Configure FFmpeg before importing OpenCV.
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
# Defaults
# =============================================================================

#DEFAULT_CHANNELS = [5, 6, 7, 8, 9, 10, 11, 13, 14, 15]
DEFAULT_CHANNELS = [9, 13, 14]
DEFAULT_HOST = "192.168.3.11"
DEFAULT_RTSP_PORT = 554
DEFAULT_STREAM_TYPE = "sub"

DEFAULT_POSE_MODEL = "yolo11x-pose.pt"
DEFAULT_HAT_MODEL = Path(
    "../helmet_reid/hat_tune/"
    "yolo26_tune/yolo26n_head_hat.pt"
)

PERSON_CLASS_ID = 0
DEFAULT_PERSON_CONFIDENCE = 0.35
DEFAULT_HAT_CONFIDENCE = 0.20
DEFAULT_POSE_IMAGE_SIZE = 960
DEFAULT_HAT_IMAGE_SIZE = 640
DEFAULT_PERSON_MAX_DETECTIONS = 60
DEFAULT_HAT_MAX_DETECTIONS_PER_PERSON = 12
DEFAULT_HAT_CLASS_SELECTORS = "hat,helmet,hardhat,hard_hat"

DEFAULT_CROP_INTERVAL_SECONDS = 0.5
DEFAULT_CROP_SIZE = 640
DEFAULT_CROP_PADDING_MIN = 0.15
DEFAULT_CROP_PADDING_MAX = 0.30
DEFAULT_CROP_CENTER_JITTER = 0.08
DEFAULT_PERSON_CROP_PADDING = 0.05
DEFAULT_MIN_HAT_SIDE_PIXELS = 8
DEFAULT_JPEG_QUALITY = 95
DEFAULT_CROP_WRITER_QUEUE_SIZE = 512

# Static-crop suppression. A grayscale comparison pixel is considered changed
# when its 0..255 intensity difference reaches this threshold. The candidate is
# saved only when the changed-pixel fraction reaches the configured minimum.
DEFAULT_MIN_CHANGED_PIXEL_FRACTION = 0.10
DEFAULT_PIXEL_DIFFERENCE_THRESHOLD = 18
DEFAULT_NOVELTY_COMPARISON_SIZE = 96
DEFAULT_NOVELTY_COMPARISON_PADDING = 0.20
DEFAULT_NOVELTY_REFERENCE_TTL_SECONDS = 5.0
DEFAULT_NOVELTY_MATCH_MIN_IOU = 0.05
DEFAULT_NOVELTY_MATCH_MAX_CENTER_SCALE = 1.50

DEFAULT_FRAME_QUEUE_SIZE = 2
DEFAULT_DETECTOR_BATCH_SIZE = 2
DEFAULT_DETECTOR_WORKERS = 1
DEFAULT_DETECTOR_RESULT_QUEUE_SIZE = 32
DEFAULT_BATCH_GATHER_SECONDS = 0.050
DEFAULT_USE_EXPLICIT_CUDA_STREAMS = True

MOTION_ANALYSIS_WIDTH = 160
MOTION_ANALYSIS_STRIDE = 2
MOTION_PIXEL_THRESHOLD = 22
MOTION_ACTIVE_RATIO = 0.006
MOTION_SCORE_ALPHA = 0.35
MOTION_ACTIVE_HOLD_SECONDS = 1.50
DEFAULT_IDLE_SCAN_INTERVAL_SECONDS = 0.85
DEFAULT_TRACKED_IDLE_SCAN_INTERVAL_SECONDS = 0.30
DEFAULT_ACTIVE_MIN_INTERVAL_SECONDS = 0.0
MOTION_PRIORITY_BONUS = 100.0
PERSON_PRIORITY_BONUS = 200.0
RECENT_PERSON_HOLD_SECONDS = 2.0

OPEN_TIMEOUT_MS = 3000
READ_TIMEOUT_MS = 1500
RECONNECT_DELAY_SECONDS = 0.35

DEFAULT_TILE_WIDTH = 640
DEFAULT_TILE_HEIGHT = 360
DEFAULT_UI_WAIT_MS = 1
WINDOW_TITLE = "Multi-camera Pose -> Hat Crop Collector"
SNAPSHOT_DIR = Path("hat_crop_collector_snapshots")

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


# =============================================================================
# Types
# =============================================================================

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class FramePacket:
    image: np.ndarray
    frame_id: int
    captured_at: float
    captured_wall_time: float


@dataclass
class HatDetection:
    box: Box
    confidence: float
    class_id: int
    class_name: str
    person_index: int
    touches_person_crop_edge: bool = False


@dataclass
class PersonDetection:
    box: Box
    confidence: float
    hats: list[HatDetection] = field(default_factory=list)


@dataclass(frozen=True)
class DetectorBatchTask:
    worker_id: int
    channels: tuple[int, ...]
    packets: tuple[FramePacket, ...]
    submitted_at: float


@dataclass(frozen=True)
class DetectorBatchResult:
    worker_id: int
    channels: tuple[int, ...]
    packets: tuple[FramePacket, ...]
    detections_by_channel: dict[int, list[PersonDetection]]
    detector_ms: float
    finished_at: float
    error: Optional[str] = None


@dataclass(frozen=True)
class DetectorWorkerSnapshot:
    worker_id: int
    channels: tuple[int, ...]
    ready: bool
    busy: bool
    failed: bool
    completed_batches: int
    completed_frames: int
    last_batch_size: int
    last_batch_ms: float
    average_batch_ms: float
    error_count: int


@dataclass(frozen=True)
class ChannelSnapshot:
    channel: int
    status: str
    frame: Optional[np.ndarray]
    frame_id: int
    processed_frame: Optional[np.ndarray]
    processed_frame_id: int
    visible_people: int
    visible_hats: int
    inference_ms: float
    updated_at: float
    pending_frames: int
    dropped_frames: int
    capture_fps: float
    processed_fps: float
    motion_score: float
    motion_active: bool
    scheduler_skipped_frames: int
    saved_crops: int
    save_drops: int
    duplicate_skips: int
    recent_person_active: bool


@dataclass(frozen=True)
class CropSaveTask:
    image: np.ndarray
    output_path: Path
    metadata: dict[str, object]


@dataclass(frozen=True)
class CropWriterSnapshot:
    queued: int
    saved: int
    dropped: int
    failed: int


@dataclass(frozen=True)
class CropGeometry:
    image: np.ndarray
    requested_box: tuple[int, int, int, int]
    clipped_box: tuple[int, int, int, int]
    padding_fraction: float
    jitter_x_fraction: float
    jitter_y_fraction: float
    edge_truncated: bool
    letterbox_scale: float
    letterbox_offset_x: int
    letterbox_offset_y: int


@dataclass
class SavedHatReference:
    reference_id: int
    box: Box
    class_id: int
    signature: np.ndarray
    last_seen_at: float
    last_saved_at: float


@dataclass(frozen=True)
class CropNoveltyDecision:
    should_save: bool
    changed_pixel_fraction: float
    mean_absolute_difference: float
    reference_id: int
    signature: np.ndarray


# =============================================================================
# Small geometry helpers
# =============================================================================


def box_area(box: Box) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_intersection_area(first: Box, second: Box) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    return max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )


def box_iou(first: Box, second: Box) -> float:
    intersection = box_intersection_area(first, second)
    if intersection <= 0.0:
        return 0.0
    union = box_area(first) + box_area(second) - intersection
    return intersection / union if union > 0.0 else 0.0


def smaller_box_containment(first: Box, second: Box) -> float:
    smaller = min(box_area(first), box_area(second))
    if smaller <= 1e-8:
        return 0.0
    return box_intersection_area(first, second) / smaller


def clip_box(box: Box, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        int(np.clip(math.floor(x1), 0, max(0, width - 1))),
        int(np.clip(math.floor(y1), 0, max(0, height - 1))),
        int(np.clip(math.ceil(x2), 1, max(1, width))),
        int(np.clip(math.ceil(y2), 1, max(1, height))),
    )


def expand_box(box: Box, padding_fraction: float) -> Box:
    x1, y1, x2, y2 = box
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    return (
        x1 - padding_fraction * width,
        y1 - padding_fraction * height,
        x2 + padding_fraction * width,
        y2 + padding_fraction * height,
    )


def model_class_name(names: object, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def normalized_class_name(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def parse_channels(value: str) -> list[int]:
    channels: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        channel = int(token)
        if channel <= 0:
            raise ValueError("camera channel IDs must be positive")
        if channel not in channels:
            channels.append(channel)
    if not channels:
        raise ValueError("at least one channel is required")
    return channels


def resolve_hat_class_ids(names: object, selectors_text: str) -> set[int]:
    if isinstance(names, dict):
        available = {int(class_id): str(name) for class_id, name in names.items()}
    elif isinstance(names, (list, tuple)):
        available = {index: str(name) for index, name in enumerate(names)}
    else:
        raise ValueError(f"unsupported model.names value: {type(names)!r}")

    selectors = [token.strip() for token in selectors_text.split(",") if token.strip()]
    if not selectors:
        raise ValueError("--hat-classes must contain at least one class selector")
    if any(selector.lower() == "all" for selector in selectors):
        return set(available)

    selected: set[int] = set()
    normalized_available = {
        class_id: normalized_class_name(name)
        for class_id, name in available.items()
    }
    for selector in selectors:
        try:
            class_id = int(selector)
        except ValueError:
            normalized_selector = normalized_class_name(selector)
            for candidate_id, candidate_name in normalized_available.items():
                if candidate_name == normalized_selector:
                    selected.add(candidate_id)
        else:
            if class_id in available:
                selected.add(class_id)

    if not selected:
        raise ValueError(
            "None of --hat-classes matched the hat model. "
            f"Requested={selectors}; available={available}"
        )
    return selected


def suppress_duplicate_people(
    detections: list[PersonDetection],
    iou_threshold: float = 0.72,
    containment_threshold: float = 0.86,
) -> list[PersonDetection]:
    retained: list[PersonDetection] = []
    for detection in sorted(
        detections, key=lambda item: item.confidence, reverse=True
    ):
        duplicate = any(
            box_iou(detection.box, existing.box) >= iou_threshold
            or smaller_box_containment(detection.box, existing.box)
            >= containment_threshold
            for existing in retained
        )
        if not duplicate:
            retained.append(detection)
    return retained


def deduplicate_hats_across_people(
    people: list[PersonDetection],
    iou_threshold: float = 0.60,
) -> None:
    flattened: list[tuple[HatDetection, PersonDetection]] = [
        (hat, person)
        for person in people
        for hat in person.hats
    ]
    retained: list[HatDetection] = []
    for hat, _person in sorted(
        flattened, key=lambda item: item[0].confidence, reverse=True
    ):
        duplicate = any(
            hat.class_id == existing.class_id
            and box_iou(hat.box, existing.box) >= iou_threshold
            for existing in retained
        )
        if not duplicate:
            retained.append(hat)

    retained_ids = {id(hat) for hat in retained}
    for person in people:
        person.hats = [hat for hat in person.hats if id(hat) in retained_ids]


# =============================================================================
# Thread-safe camera state and capture
# =============================================================================


class ChannelState:
    def __init__(self, channel: int, frame_queue_size: int) -> None:
        self.channel = channel
        self.lock = threading.Lock()
        self.status = "Starting"
        self.frame_id = 0
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_frame_at = 0.0
        self.frame_queue: deque[FramePacket] = deque(
            maxlen=max(1, int(frame_queue_size))
        )
        self.dropped_frames = 0
        self.capture_timestamps: deque[float] = deque(maxlen=120)
        self.processed_timestamps: deque[float] = deque(maxlen=120)
        self.motion_preview: Optional[np.ndarray] = None
        self.motion_score = 0.0
        self.motion_active_until = 0.0
        self.motion_frame_counter = 0
        self.last_scheduled_at = -1e9
        self.scheduler_skipped_frames = 0
        self.processed_frame_id = -1
        self.processed_frame: Optional[np.ndarray] = None
        self.visible_people = 0
        self.visible_hats = 0
        self.inference_ms = 0.0
        self.updated_at = perf_counter()
        self.saved_crops = 0
        self.save_drops = 0
        self.duplicate_skips = 0
        self.recent_person_until = -1e9

    @staticmethod
    def _rate(timestamps: deque[float]) -> float:
        if len(timestamps) < 2:
            return 0.0
        duration = timestamps[-1] - timestamps[0]
        if duration <= 1e-6:
            return 0.0
        return float((len(timestamps) - 1) / duration)

    def set_status(self, status: str) -> None:
        with self.lock:
            self.status = status
            self.updated_at = perf_counter()

    def set_frame(self, frame: np.ndarray) -> None:
        now = perf_counter()
        wall_time = time.time()

        motion_preview: Optional[np.ndarray] = None
        with self.lock:
            self.motion_frame_counter += 1
            analyze_motion = (
                self.motion_frame_counter % max(1, MOTION_ANALYSIS_STRIDE) == 0
            )
            previous_preview = self.motion_preview

        if analyze_motion:
            frame_height, frame_width = frame.shape[:2]
            preview_width = min(MOTION_ANALYSIS_WIDTH, max(1, frame_width))
            preview_height = max(
                1,
                int(round(frame_height * preview_width / max(1, frame_width))),
            )
            motion_preview = cv2.resize(
                frame,
                (preview_width, preview_height),
                interpolation=cv2.INTER_AREA,
            )
            motion_preview = cv2.cvtColor(motion_preview, cv2.COLOR_BGR2GRAY)
            motion_preview = cv2.GaussianBlur(motion_preview, (5, 5), 0)

        with self.lock:
            if motion_preview is not None:
                if (
                    previous_preview is not None
                    and previous_preview.shape == motion_preview.shape
                ):
                    difference = cv2.absdiff(previous_preview, motion_preview)
                    changed = difference >= MOTION_PIXEL_THRESHOLD
                    raw_motion = float(
                        np.count_nonzero(changed) / max(1, changed.size)
                    )
                    self.motion_score = (
                        MOTION_SCORE_ALPHA * raw_motion
                        + (1.0 - MOTION_SCORE_ALPHA) * self.motion_score
                    )
                    if raw_motion >= MOTION_ACTIVE_RATIO:
                        self.motion_active_until = max(
                            self.motion_active_until,
                            now + MOTION_ACTIVE_HOLD_SECONDS,
                        )
                else:
                    self.motion_score = max(
                        self.motion_score, MOTION_ACTIVE_RATIO
                    )
                    self.motion_active_until = now + MOTION_ACTIVE_HOLD_SECONDS
                self.motion_preview = motion_preview

            self.frame_id += 1
            self.latest_frame = frame
            self.latest_frame_at = now
            self.capture_timestamps.append(now)
            if len(self.frame_queue) == self.frame_queue.maxlen:
                self.dropped_frames += 1
            self.frame_queue.append(
                FramePacket(
                    image=frame,
                    frame_id=self.frame_id,
                    captured_at=now,
                    captured_wall_time=wall_time,
                )
            )
            self.updated_at = now

    def scheduling_info(
        self, now: float
    ) -> tuple[int, float, bool, bool, float, float]:
        with self.lock:
            return (
                len(self.frame_queue),
                self.motion_score,
                now <= self.motion_active_until,
                now <= self.recent_person_until,
                self.last_scheduled_at,
                self.latest_frame_at,
            )

    def get_latest_frame(self, now: float) -> Optional[FramePacket]:
        with self.lock:
            if not self.frame_queue:
                return None
            skipped = max(0, len(self.frame_queue) - 1)
            packet = self.frame_queue[-1]
            self.frame_queue.clear()
            self.scheduler_skipped_frames += skipped
            self.last_scheduled_at = now
            return packet

    def set_processed(
        self,
        frame: np.ndarray,
        source_frame_id: int,
        visible_people: int,
        visible_hats: int,
        inference_ms: float,
    ) -> None:
        now = perf_counter()
        with self.lock:
            if source_frame_id < self.processed_frame_id:
                return
            self.processed_frame = frame
            self.processed_frame_id = source_frame_id
            self.visible_people = visible_people
            self.visible_hats = visible_hats
            self.inference_ms = inference_ms
            if visible_people > 0:
                self.recent_person_until = now + RECENT_PERSON_HOLD_SECONDS
            self.processed_timestamps.append(now)
            self.updated_at = now

    def add_crop_result(
        self, saved: int, dropped: int, duplicate_skips: int = 0
    ) -> None:
        with self.lock:
            self.saved_crops += int(saved)
            self.save_drops += int(dropped)
            self.duplicate_skips += int(duplicate_skips)

    def snapshot(self) -> ChannelSnapshot:
        now = perf_counter()
        with self.lock:
            return ChannelSnapshot(
                channel=self.channel,
                status=self.status,
                frame=self.latest_frame,
                frame_id=self.frame_id,
                processed_frame=self.processed_frame,
                processed_frame_id=self.processed_frame_id,
                visible_people=self.visible_people,
                visible_hats=self.visible_hats,
                inference_ms=self.inference_ms,
                updated_at=self.updated_at,
                pending_frames=len(self.frame_queue),
                dropped_frames=self.dropped_frames,
                capture_fps=self._rate(self.capture_timestamps),
                processed_fps=self._rate(self.processed_timestamps),
                motion_score=self.motion_score,
                motion_active=now <= self.motion_active_until,
                scheduler_skipped_frames=self.scheduler_skipped_frames,
                saved_crops=self.saved_crops,
                save_drops=self.save_drops,
                duplicate_skips=self.duplicate_skips,
                recent_person_active=now <= self.recent_person_until,
            )


def build_rtsp_url(
    username: str,
    password: str,
    host: str,
    rtsp_port: int,
    channel: int,
    stream_type: str,
) -> str:
    encoded_username = quote(username, safe="")
    encoded_password = quote(password, safe="")
    return (
        f"rtsp://{encoded_username}:{encoded_password}"
        f"@{host}:{rtsp_port}/"
        f"?chID={channel}&streamType={stream_type}&linkType=tcp"
    )


def open_stream(
    username: str,
    password: str,
    host: str,
    rtsp_port: int,
    channel: int,
    stream_type: str,
) -> cv2.VideoCapture:
    url = build_rtsp_url(
        username, password, host, rtsp_port, channel, stream_type
    )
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
    host: str,
    rtsp_port: int,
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
                channel_state.set_status(
                    f"ch{channel}: connecting {stream_type}"
                )
                capture = open_stream(
                    username,
                    password,
                    host,
                    rtsp_port,
                    channel,
                    stream_type,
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
                channel_state.set_status(
                    f"ch{channel}: read failed; reconnecting"
                )
                capture.release()
                capture = None
                stop_event.wait(RECONNECT_DELAY_SECONDS)
                continue
            channel_state.set_frame(frame)
    finally:
        if capture is not None:
            capture.release()


# =============================================================================
# Pose and hat inference
# =============================================================================


def parse_pose_person_detections(result: object) -> list[PersonDetection]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.detach().cpu().numpy()
    confidences = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)

    detections: list[PersonDetection] = []
    for raw_box, confidence, class_id in zip(xyxy, confidences, classes):
        if int(class_id) != PERSON_CLASS_ID:
            continue
        box: Box = tuple(float(value) for value in raw_box)  # type: ignore
        detections.append(
            PersonDetection(box=box, confidence=float(confidence))
        )
    return suppress_duplicate_people(detections)


def apply_hat_detector_to_person_crops(
    hat_detector: YOLO,
    channels: tuple[int, ...],
    packets: tuple[FramePacket, ...],
    detections_by_channel: dict[int, list[PersonDetection]],
    predict_arguments: dict[str, object],
    accepted_class_ids: set[int],
    person_crop_padding: float,
    minimum_hat_side_pixels: int,
) -> int:
    crops: list[np.ndarray] = []
    references: list[
        tuple[PersonDetection, int, int, int, int, int]
    ] = []

    for channel, packet in zip(channels, packets):
        frame = packet.image
        frame_height, frame_width = frame.shape[:2]
        for person_index, detection in enumerate(
            detections_by_channel.get(channel, [])
        ):
            padded_person_box = expand_box(
                detection.box, person_crop_padding
            )
            x1, y1, x2, y2 = clip_box(
                padded_person_box, frame_width, frame_height
            )
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crops.append(np.ascontiguousarray(crop))
            references.append((detection, person_index, x1, y1, x2, y2))

    if not crops:
        return 0

    raw_results = hat_detector.predict(source=crops, **predict_arguments)
    names = getattr(hat_detector, "names", {})
    total = 0
    edge_tolerance = 2.0

    for result, reference in zip(raw_results, references):
        detection, person_index, offset_x, offset_y, crop_x2, crop_y2 = reference
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            detection.hats = []
            continue

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        observations: list[HatDetection] = []
        person_crop_width = crop_x2 - offset_x
        person_crop_height = crop_y2 - offset_y

        for raw_box, confidence, class_id in zip(
            xyxy, confidences, classes
        ):
            class_id = int(class_id)
            if class_id not in accepted_class_ids:
                continue
            local_x1, local_y1, local_x2, local_y2 = (
                float(value) for value in raw_box
            )
            width = local_x2 - local_x1
            height = local_y2 - local_y1
            if (
                width < minimum_hat_side_pixels
                or height < minimum_hat_side_pixels
            ):
                continue

            hx1 = float(np.clip(local_x1 + offset_x, offset_x, crop_x2))
            hy1 = float(np.clip(local_y1 + offset_y, offset_y, crop_y2))
            hx2 = float(np.clip(local_x2 + offset_x, offset_x, crop_x2))
            hy2 = float(np.clip(local_y2 + offset_y, offset_y, crop_y2))
            if hx2 <= hx1 or hy2 <= hy1:
                continue

            touches_edge = (
                local_x1 <= edge_tolerance
                or local_y1 <= edge_tolerance
                or local_x2 >= person_crop_width - edge_tolerance
                or local_y2 >= person_crop_height - edge_tolerance
            )
            observations.append(
                HatDetection(
                    box=(hx1, hy1, hx2, hy2),
                    confidence=float(confidence),
                    class_id=class_id,
                    class_name=model_class_name(names, class_id),
                    person_index=person_index,
                    touches_person_crop_edge=touches_edge,
                )
            )

        detection.hats = observations
        total += len(observations)

    for people in detections_by_channel.values():
        deduplicate_hats_across_people(people)
    return total


# =============================================================================
# Crop creation and asynchronous writing
# =============================================================================


def extract_box_with_border(
    frame: np.ndarray,
    requested_box: tuple[int, int, int, int],
) -> tuple[np.ndarray, tuple[int, int, int, int], bool]:
    frame_height, frame_width = frame.shape[:2]
    requested_x1, requested_y1, requested_x2, requested_y2 = requested_box
    requested_width = max(1, requested_x2 - requested_x1)
    requested_height = max(1, requested_y2 - requested_y1)

    output = np.zeros(
        (requested_height, requested_width, 3), dtype=frame.dtype
    )
    clipped_x1 = max(0, requested_x1)
    clipped_y1 = max(0, requested_y1)
    clipped_x2 = min(frame_width, requested_x2)
    clipped_y2 = min(frame_height, requested_y2)

    if clipped_x2 > clipped_x1 and clipped_y2 > clipped_y1:
        destination_x1 = clipped_x1 - requested_x1
        destination_y1 = clipped_y1 - requested_y1
        destination_x2 = destination_x1 + (clipped_x2 - clipped_x1)
        destination_y2 = destination_y1 + (clipped_y2 - clipped_y1)
        output[
            destination_y1:destination_y2,
            destination_x1:destination_x2,
        ] = frame[clipped_y1:clipped_y2, clipped_x1:clipped_x2]

    edge_truncated = (
        requested_x1 < 0
        or requested_y1 < 0
        or requested_x2 > frame_width
        or requested_y2 > frame_height
    )
    return (
        output,
        (clipped_x1, clipped_y1, clipped_x2, clipped_y2),
        edge_truncated,
    )


def letterbox_square(
    image: np.ndarray,
    output_size: int,
) -> tuple[np.ndarray, float, int, int]:
    source_height, source_width = image.shape[:2]
    scale = min(
        output_size / max(1, source_width),
        output_size / max(1, source_height),
    )
    target_width = max(1, int(round(source_width * scale)))
    target_height = max(1, int(round(source_height * scale)))
    interpolation = (
        cv2.INTER_AREA
        if scale < 1.0
        else cv2.INTER_LINEAR
    )
    resized = cv2.resize(
        image,
        (target_width, target_height),
        interpolation=interpolation,
    )
    canvas = np.zeros((output_size, output_size, 3), dtype=image.dtype)
    offset_x = (output_size - target_width) // 2
    offset_y = (output_size - target_height) // 2
    canvas[
        offset_y:offset_y + target_height,
        offset_x:offset_x + target_width,
    ] = resized
    return canvas, scale, offset_x, offset_y


def make_hat_crop(
    frame: np.ndarray,
    hat_box: Box,
    output_size: int,
    padding_min: float,
    padding_max: float,
    center_jitter: float,
    rng: np.random.Generator,
) -> CropGeometry:
    x1, y1, x2, y2 = hat_box
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    padding_fraction = float(rng.uniform(padding_min, padding_max))
    jitter_x_fraction = float(rng.uniform(-center_jitter, center_jitter))
    jitter_y_fraction = float(rng.uniform(-center_jitter, center_jitter))

    center_x = 0.5 * (x1 + x2) + jitter_x_fraction * width
    center_y = 0.5 * (y1 + y2) + jitter_y_fraction * height
    expanded_width = width * (1.0 + 2.0 * padding_fraction)
    expanded_height = height * (1.0 + 2.0 * padding_fraction)

    requested_x1 = int(math.floor(center_x - 0.5 * expanded_width))
    requested_y1 = int(math.floor(center_y - 0.5 * expanded_height))
    requested_x2 = int(math.ceil(center_x + 0.5 * expanded_width))
    requested_y2 = int(math.ceil(center_y + 0.5 * expanded_height))
    requested_x2 = max(requested_x1 + 1, requested_x2)
    requested_y2 = max(requested_y1 + 1, requested_y2)

    extracted, clipped_box, edge_truncated = extract_box_with_border(
        frame,
        (requested_x1, requested_y1, requested_x2, requested_y2),
    )
    letterboxed, scale, offset_x, offset_y = letterbox_square(
        extracted, output_size
    )
    return CropGeometry(
        image=letterboxed,
        requested_box=(
            requested_x1,
            requested_y1,
            requested_x2,
            requested_y2,
        ),
        clipped_box=clipped_box,
        padding_fraction=padding_fraction,
        jitter_x_fraction=jitter_x_fraction,
        jitter_y_fraction=jitter_y_fraction,
        edge_truncated=edge_truncated,
        letterbox_scale=scale,
        letterbox_offset_x=offset_x,
        letterbox_offset_y=offset_y,
    )


def make_novelty_signature(
    frame: np.ndarray,
    hat_box: Box,
    output_size: int,
    padding_fraction: float,
) -> np.ndarray:
    """Build a deterministic, noise-reduced hat thumbnail for comparison.

    This path intentionally has no random padding or centre jitter. Otherwise a
    stationary hat could appear novel only because the saved training crop was
    randomly shifted. A square source window also normalizes absolute image
    position while retaining changes in viewpoint, occlusion, scale, and light.
    """
    x1, y1, x2, y2 = hat_box
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    center_x = 0.5 * (x1 + x2)
    center_y = 0.5 * (y1 + y2)
    side = max(width, height) * (1.0 + 2.0 * padding_fraction)
    requested = (
        int(math.floor(center_x - 0.5 * side)),
        int(math.floor(center_y - 0.5 * side)),
        int(math.ceil(center_x + 0.5 * side)),
        int(math.ceil(center_y + 0.5 * side)),
    )
    extracted, _clipped, _truncated = extract_box_with_border(frame, requested)
    resized = cv2.resize(
        extracted,
        (output_size, output_size),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    # Suppress JPEG/RTSP block noise and one-pixel detector-box jitter.
    return cv2.GaussianBlur(gray, (5, 5), 0)


def hat_center_distance_scale(first: Box, second: Box) -> float:
    first_center_x = 0.5 * (first[0] + first[2])
    first_center_y = 0.5 * (first[1] + first[3])
    second_center_x = 0.5 * (second[0] + second[2])
    second_center_y = 0.5 * (second[1] + second[3])
    distance = math.hypot(
        first_center_x - second_center_x,
        first_center_y - second_center_y,
    )
    scale = max(
        1.0,
        first[2] - first[0],
        first[3] - first[1],
        second[2] - second[0],
        second[3] - second[1],
    )
    return distance / scale


class CropNoveltyFilter:
    """Suppress repeated static hat views without requiring person ReID.

    References are channel-local and matched one-to-one by hat class plus box
    geometry. The reference signature is replaced only after a crop is accepted,
    so many small changes accumulate until they exceed the novelty threshold.
    """

    def __init__(
        self,
        channels: list[int],
        minimum_changed_pixel_fraction: float,
        pixel_difference_threshold: int,
        comparison_size: int,
        comparison_padding: float,
        reference_ttl_seconds: float,
        match_min_iou: float,
        match_max_center_scale: float,
    ) -> None:
        self.minimum_changed_pixel_fraction = float(
            minimum_changed_pixel_fraction
        )
        self.pixel_difference_threshold = int(pixel_difference_threshold)
        self.comparison_size = int(comparison_size)
        self.comparison_padding = float(comparison_padding)
        self.reference_ttl_seconds = float(reference_ttl_seconds)
        self.match_min_iou = float(match_min_iou)
        self.match_max_center_scale = float(match_max_center_scale)
        self.references: dict[int, list[SavedHatReference]] = {
            channel: [] for channel in channels
        }
        self.next_reference_id = 1

    def _prune(self, channel: int, captured_at: float) -> None:
        cutoff = captured_at - self.reference_ttl_seconds
        self.references[channel] = [
            reference
            for reference in self.references[channel]
            if reference.last_seen_at >= cutoff
        ]

    def evaluate_batch(
        self,
        channel: int,
        frame: np.ndarray,
        hats: list[tuple[PersonDetection, HatDetection]],
        captured_at: float,
    ) -> list[CropNoveltyDecision]:
        self._prune(channel, captured_at)
        channel_references = self.references[channel]
        used_reference_ids: set[int] = set()
        decisions: list[CropNoveltyDecision] = []

        for _person, hat in hats:
            signature = make_novelty_signature(
                frame,
                hat.box,
                self.comparison_size,
                self.comparison_padding,
            )

            best_reference: Optional[SavedHatReference] = None
            best_score = -float("inf")
            for reference in channel_references:
                if reference.reference_id in used_reference_ids:
                    continue
                if reference.class_id != hat.class_id:
                    continue
                overlap = box_iou(reference.box, hat.box)
                center_scale = hat_center_distance_scale(reference.box, hat.box)
                if (
                    overlap < self.match_min_iou
                    and center_scale > self.match_max_center_scale
                ):
                    continue
                score = overlap - 0.10 * center_scale
                if score > best_score:
                    best_score = score
                    best_reference = reference

            if best_reference is None:
                reference = SavedHatReference(
                    reference_id=self.next_reference_id,
                    box=hat.box,
                    class_id=hat.class_id,
                    signature=signature,
                    last_seen_at=captured_at,
                    # A reference is committed only after its JPEG task enters
                    # the writer queue successfully.
                    last_saved_at=-1e9,
                )
                self.next_reference_id += 1
                channel_references.append(reference)
                used_reference_ids.add(reference.reference_id)
                decisions.append(
                    CropNoveltyDecision(
                        should_save=True,
                        changed_pixel_fraction=1.0,
                        mean_absolute_difference=1.0,
                        reference_id=reference.reference_id,
                        signature=signature,
                    )
                )
                continue

            used_reference_ids.add(best_reference.reference_id)
            difference = cv2.absdiff(signature, best_reference.signature)
            changed_fraction = float(
                np.count_nonzero(
                    difference >= self.pixel_difference_threshold
                )
                / max(1, difference.size)
            )
            mean_absolute_difference = float(
                np.mean(difference, dtype=np.float64) / 255.0
            )
            should_save = (
                best_reference.last_saved_at < 0.0
                or self.minimum_changed_pixel_fraction <= 0.0
                or changed_fraction
                >= self.minimum_changed_pixel_fraction
            )

            # Follow the current detection even when it is skipped, while
            # keeping the last successfully queued appearance as the baseline.
            best_reference.box = hat.box
            best_reference.last_seen_at = captured_at

            decisions.append(
                CropNoveltyDecision(
                    should_save=should_save,
                    changed_pixel_fraction=changed_fraction,
                    mean_absolute_difference=mean_absolute_difference,
                    reference_id=best_reference.reference_id,
                    signature=signature,
                )
            )

        return decisions

    def commit_saved(
        self,
        channel: int,
        reference_id: int,
        signature: np.ndarray,
        captured_at: float,
    ) -> None:
        """Advance the baseline only after the crop enters the writer queue."""
        for reference in self.references[channel]:
            if reference.reference_id != reference_id:
                continue
            reference.signature = signature
            reference.last_saved_at = captured_at
            return


class CropWriter:
    FIELDNAMES = [
        "timestamp",
        "session",
        "channel",
        "frame_id",
        "image_path",
        "person_index",
        "person_confidence",
        "hat_class_id",
        "hat_class_name",
        "hat_confidence",
        "frame_width",
        "frame_height",
        "person_x1",
        "person_y1",
        "person_x2",
        "person_y2",
        "hat_x1",
        "hat_y1",
        "hat_x2",
        "hat_y2",
        "hat_width_pixels",
        "hat_height_pixels",
        "crop_requested_x1",
        "crop_requested_y1",
        "crop_requested_x2",
        "crop_requested_y2",
        "crop_clipped_x1",
        "crop_clipped_y1",
        "crop_clipped_x2",
        "crop_clipped_y2",
        "padding_fraction",
        "jitter_x_fraction",
        "jitter_y_fraction",
        "edge_truncated",
        "hat_touches_person_crop_edge",
        "crowd_overlap_fraction",
        "letterbox_scale",
        "letterbox_offset_x",
        "letterbox_offset_y",
        "novelty_reference_id",
        "changed_pixel_fraction",
        "mean_absolute_difference",
    ]

    def __init__(
        self,
        metadata_path: Path,
        queue_size: int,
        jpeg_quality: int,
    ) -> None:
        self.metadata_path = metadata_path
        self.jpeg_quality = int(jpeg_quality)
        self.task_queue: queue.Queue[CropSaveTask] = queue.Queue(
            maxsize=max(1, int(queue_size))
        )
        self.lock = threading.Lock()
        self.saved = 0
        self.dropped = 0
        self.failed = 0
        self.thread: Optional[threading.Thread] = None

        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        if (
            not self.metadata_path.exists()
            or self.metadata_path.stat().st_size == 0
        ):
            with self.metadata_path.open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                csv.DictWriter(
                    handle, fieldnames=self.FIELDNAMES
                ).writeheader()

    def start(self, stop_event: threading.Event) -> None:
        self.thread = threading.Thread(
            target=self._worker,
            args=(stop_event,),
            name="HatCropWriter",
            daemon=True,
        )
        self.thread.start()

    def submit(self, task: CropSaveTask) -> bool:
        try:
            self.task_queue.put_nowait(task)
            return True
        except queue.Full:
            with self.lock:
                self.dropped += 1
            return False

    def snapshot(self) -> CropWriterSnapshot:
        with self.lock:
            return CropWriterSnapshot(
                queued=self.task_queue.qsize(),
                saved=self.saved,
                dropped=self.dropped,
                failed=self.failed,
            )

    def join(self, timeout: float = 5.0) -> None:
        if self.thread is not None:
            self.thread.join(timeout=timeout)

    def _worker(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set() or not self.task_queue.empty():
            try:
                task = self.task_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            success = False
            try:
                task.output_path.parent.mkdir(parents=True, exist_ok=True)
                success = cv2.imwrite(
                    str(task.output_path),
                    task.image,
                    [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
                )
                if not success:
                    raise RuntimeError("cv2.imwrite returned False")
                with self.metadata_path.open(
                    "a", newline="", encoding="utf-8"
                ) as handle:
                    csv.DictWriter(
                        handle, fieldnames=self.FIELDNAMES
                    ).writerow(task.metadata)
            except Exception as error:
                print(f"[CROP WRITE ERROR] {task.output_path}: {error}")
                with self.lock:
                    self.failed += 1
            else:
                with self.lock:
                    self.saved += 1
            finally:
                self.task_queue.task_done()


# =============================================================================
# Detector worker pool
# =============================================================================


def partition_channels_for_workers(
    channels: list[int], worker_count: int
) -> list[list[int]]:
    worker_count = max(1, min(int(worker_count), len(channels)))
    base_size, remainder = divmod(len(channels), worker_count)
    groups: list[list[int]] = []
    cursor = 0
    for worker_id in range(worker_count):
        group_size = base_size + (1 if worker_id < remainder else 0)
        groups.append(channels[cursor:cursor + group_size])
        cursor += group_size
    return groups


class DetectorWorkerPool:
    """Independent pose+hat model pair per worker.

    Workers only perform inference and return CPU-side detections. The
    coordinator is the sole writer to camera state and crop schedules.
    """

    def __init__(
        self,
        channels: list[int],
        pose_model_path: str,
        hat_model_path: str,
        worker_count: int,
        worker_batch_size: int,
        pose_image_size: int,
        hat_image_size: int,
        person_confidence: float,
        hat_confidence: float,
        person_max_detections: int,
        hat_max_detections_per_person: int,
        hat_class_selectors: str,
        person_crop_padding: float,
        minimum_hat_side_pixels: int,
        result_queue_size: int,
        use_explicit_cuda_streams: bool,
    ) -> None:
        self.channels = list(channels)
        self.pose_model_path = pose_model_path
        self.hat_model_path = hat_model_path
        self.worker_count = max(1, min(int(worker_count), len(channels)))
        self.worker_batch_size = max(1, int(worker_batch_size))
        self.person_confidence = float(person_confidence)
        self.hat_confidence = float(hat_confidence)
        self.hat_class_selectors = hat_class_selectors
        self.person_crop_padding = float(person_crop_padding)
        self.minimum_hat_side_pixels = int(minimum_hat_side_pixels)
        self.use_explicit_cuda_streams = bool(
            use_explicit_cuda_streams and torch.cuda.is_available()
        )
        self.channel_groups = partition_channels_for_workers(
            self.channels, self.worker_count
        )
        self.pose_predict_arguments = {
            "conf": self.person_confidence,
            "imgsz": int(pose_image_size),
            "device": DEVICE,
            "half": USE_HALF,
            "max_det": int(person_max_detections),
            "classes": [PERSON_CLASS_ID],
            "verbose": False,
        }
        self.hat_predict_arguments = {
            "conf": self.hat_confidence,
            "imgsz": int(hat_image_size),
            "device": DEVICE,
            "half": USE_HALF,
            "max_det": int(hat_max_detections_per_person),
            "verbose": False,
        }
        self.task_queues: list[queue.Queue[DetectorBatchTask]] = [
            queue.Queue(maxsize=1) for _ in range(self.worker_count)
        ]
        self.result_queue: queue.Queue[DetectorBatchResult] = queue.Queue(
            maxsize=max(self.worker_count * 2, int(result_queue_size))
        )
        self.state_lock = threading.Lock()
        self.model_init_lock = threading.Lock()
        self.ready = [False] * self.worker_count
        self.busy = [False] * self.worker_count
        self.failed = [False] * self.worker_count
        self.completed_batches = [0] * self.worker_count
        self.completed_frames = [0] * self.worker_count
        self.total_batch_ms = [0.0] * self.worker_count
        self.last_batch_size = [0] * self.worker_count
        self.last_batch_ms = [0.0] * self.worker_count
        self.error_count = [0] * self.worker_count
        self.threads: list[threading.Thread] = []

    def start(self, stop_event: threading.Event) -> None:
        if self.threads:
            return
        for worker_id in range(self.worker_count):
            thread = threading.Thread(
                target=self._worker,
                args=(worker_id, stop_event),
                name=f"PoseHatWorker-{worker_id}",
                daemon=True,
            )
            self.threads.append(thread)
            thread.start()

    def join(self, timeout_per_worker: float = 4.0) -> None:
        for thread in self.threads:
            thread.join(timeout=timeout_per_worker)

    def channels_for_worker(self, worker_id: int) -> list[int]:
        return list(self.channel_groups[worker_id])

    def is_available(self, worker_id: int) -> bool:
        with self.state_lock:
            return (
                self.ready[worker_id]
                and not self.failed[worker_id]
                and not self.busy[worker_id]
            )

    def submit(
        self,
        worker_id: int,
        selected: list[tuple[int, FramePacket]],
    ) -> bool:
        if not selected:
            return False
        with self.state_lock:
            if (
                not self.ready[worker_id]
                or self.failed[worker_id]
                or self.busy[worker_id]
            ):
                return False
            self.busy[worker_id] = True

        task = DetectorBatchTask(
            worker_id=worker_id,
            channels=tuple(channel for channel, _packet in selected),
            packets=tuple(packet for _channel, packet in selected),
            submitted_at=perf_counter(),
        )
        try:
            self.task_queues[worker_id].put_nowait(task)
            return True
        except queue.Full:
            with self.state_lock:
                self.busy[worker_id] = False
            return False

    def drain_results(self, maximum: int = 64) -> list[DetectorBatchResult]:
        results: list[DetectorBatchResult] = []
        for _ in range(maximum):
            try:
                result = self.result_queue.get_nowait()
            except queue.Empty:
                break
            with self.state_lock:
                self.busy[result.worker_id] = False
            results.append(result)
            self.result_queue.task_done()
        return results

    def snapshots(self) -> list[DetectorWorkerSnapshot]:
        with self.state_lock:
            snapshots: list[DetectorWorkerSnapshot] = []
            for worker_id in range(self.worker_count):
                completed = self.completed_batches[worker_id]
                snapshots.append(
                    DetectorWorkerSnapshot(
                        worker_id=worker_id,
                        channels=tuple(self.channel_groups[worker_id]),
                        ready=self.ready[worker_id],
                        busy=self.busy[worker_id],
                        failed=self.failed[worker_id],
                        completed_batches=completed,
                        completed_frames=self.completed_frames[worker_id],
                        last_batch_size=self.last_batch_size[worker_id],
                        last_batch_ms=self.last_batch_ms[worker_id],
                        average_batch_ms=(
                            self.total_batch_ms[worker_id] / completed
                            if completed > 0
                            else 0.0
                        ),
                        error_count=self.error_count[worker_id],
                    )
                )
            return snapshots

    def _publish_result(
        self,
        result: DetectorBatchResult,
        stop_event: threading.Event,
    ) -> None:
        while not stop_event.is_set():
            try:
                self.result_queue.put(result, timeout=0.05)
                return
            except queue.Full:
                continue
        try:
            self.result_queue.put_nowait(result)
        except queue.Full:
            with self.state_lock:
                self.busy[result.worker_id] = False

    def _worker(self, worker_id: int, stop_event: threading.Event) -> None:
        pose_detector: Optional[YOLO] = None
        hat_detector: Optional[YOLO] = None
        accepted_hat_class_ids: set[int] = set()
        cuda_stream: Optional[torch.cuda.Stream] = None

        try:
            with self.model_init_lock:
                if torch.cuda.is_available() and isinstance(DEVICE, int):
                    torch.cuda.set_device(DEVICE)
                pose_detector = YOLO(self.pose_model_path, task="pose")
                hat_detector = YOLO(self.hat_model_path, task="detect")
                accepted_hat_class_ids = resolve_hat_class_ids(
                    getattr(hat_detector, "names", {}),
                    self.hat_class_selectors,
                )
                if self.use_explicit_cuda_streams:
                    cuda_stream = torch.cuda.Stream(device=DEVICE)

            with self.state_lock:
                self.ready[worker_id] = True
            accepted_names = [
                model_class_name(hat_detector.names, class_id)
                for class_id in sorted(accepted_hat_class_ids)
            ]
            print(
                f"[WORKER {worker_id}] ready channels="
                f"{self.channel_groups[worker_id]} stream="
                f"{'cuda' if cuda_stream is not None else 'default'} "
                f"hat_classes={accepted_names}"
            )
        except Exception as error:
            with self.state_lock:
                self.failed[worker_id] = True
                self.error_count[worker_id] += 1
            print(f"[WORKER {worker_id} INIT ERROR] {error}")
            return

        assert pose_detector is not None
        assert hat_detector is not None

        while not stop_event.is_set() or not self.task_queues[worker_id].empty():
            try:
                task = self.task_queues[worker_id].get(timeout=0.05)
            except queue.Empty:
                continue

            started = perf_counter()
            detections_by_channel: dict[int, list[PersonDetection]] = {}
            error_text: Optional[str] = None
            try:
                images = [packet.image for packet in task.packets]
                with torch.inference_mode():
                    if cuda_stream is not None:
                        with torch.cuda.stream(cuda_stream):
                            raw_results = pose_detector.predict(
                                source=images,
                                **self.pose_predict_arguments,
                            )
                            parsed = [
                                parse_pose_person_detections(result)
                                for result in raw_results
                            ]
                            detections_by_channel = {
                                channel: detections
                                for channel, detections in zip(
                                    task.channels, parsed
                                )
                            }
                            apply_hat_detector_to_person_crops(
                                hat_detector,
                                task.channels,
                                task.packets,
                                detections_by_channel,
                                self.hat_predict_arguments,
                                accepted_hat_class_ids,
                                self.person_crop_padding,
                                self.minimum_hat_side_pixels,
                            )
                        cuda_stream.synchronize()
                    else:
                        raw_results = pose_detector.predict(
                            source=images,
                            **self.pose_predict_arguments,
                        )
                        parsed = [
                            parse_pose_person_detections(result)
                            for result in raw_results
                        ]
                        detections_by_channel = {
                            channel: detections
                            for channel, detections in zip(task.channels, parsed)
                        }
                        apply_hat_detector_to_person_crops(
                            hat_detector,
                            task.channels,
                            task.packets,
                            detections_by_channel,
                            self.hat_predict_arguments,
                            accepted_hat_class_ids,
                            self.person_crop_padding,
                            self.minimum_hat_side_pixels,
                        )
            except Exception as error:
                error_text = str(error)
                print(f"[WORKER {worker_id} ERROR] {error}")

            detector_ms = (perf_counter() - started) * 1000.0
            with self.state_lock:
                self.completed_batches[worker_id] += 1
                self.completed_frames[worker_id] += len(task.channels)
                self.total_batch_ms[worker_id] += detector_ms
                self.last_batch_size[worker_id] = len(task.channels)
                self.last_batch_ms[worker_id] = detector_ms
                if error_text is not None:
                    self.error_count[worker_id] += 1

            self._publish_result(
                DetectorBatchResult(
                    worker_id=worker_id,
                    channels=task.channels,
                    packets=task.packets,
                    detections_by_channel=detections_by_channel,
                    detector_ms=detector_ms,
                    finished_at=perf_counter(),
                    error=error_text,
                ),
                stop_event,
            )
            self.task_queues[worker_id].task_done()


# =============================================================================
# Scheduling and result processing
# =============================================================================


def select_motion_priority_batch(
    channels: Sequence[int],
    channel_states: dict[int, ChannelState],
    maximum: int,
    now: float,
    idle_scan_interval_seconds: float,
    tracked_idle_scan_interval_seconds: float,
    active_min_interval_seconds: float,
) -> list[tuple[int, FramePacket]]:
    candidates: list[tuple[float, int]] = []
    for channel in channels:
        (
            pending,
            motion_score,
            motion_active,
            recent_person,
            last_scheduled,
            latest_at,
        ) = channel_states[channel].scheduling_info(now)
        if pending <= 0:
            continue

        elapsed = now - last_scheduled
        if motion_active:
            minimum_interval = active_min_interval_seconds
        elif recent_person:
            minimum_interval = tracked_idle_scan_interval_seconds
        else:
            minimum_interval = idle_scan_interval_seconds
        if elapsed < minimum_interval:
            continue

        priority = elapsed + max(0.0, now - latest_at)
        if recent_person:
            priority += PERSON_PRIORITY_BONUS
        if motion_active:
            priority += MOTION_PRIORITY_BONUS
        priority += 1000.0 * motion_score
        candidates.append((priority, channel))

    candidates.sort(reverse=True)
    selected: list[tuple[int, FramePacket]] = []
    for _priority, channel in candidates[:maximum]:
        packet = channel_states[channel].get_latest_frame(now)
        if packet is not None:
            selected.append((channel, packet))
    return selected


def select_worker_batch(
    worker_id: int,
    detector_pool: DetectorWorkerPool,
    channel_states: dict[int, ChannelState],
    detector_batch_size: int,
    batch_gather_seconds: float,
    idle_scan_interval_seconds: float,
    tracked_idle_scan_interval_seconds: float,
    active_min_interval_seconds: float,
    stop_event: threading.Event,
) -> list[tuple[int, FramePacket]]:
    worker_channels = detector_pool.channels_for_worker(worker_id)
    maximum = min(detector_batch_size, len(worker_channels))
    selected = select_motion_priority_batch(
        worker_channels,
        channel_states,
        maximum,
        perf_counter(),
        idle_scan_interval_seconds,
        tracked_idle_scan_interval_seconds,
        active_min_interval_seconds,
    )

    gather_deadline = perf_counter() + batch_gather_seconds
    selected_channels = {channel for channel, _packet in selected}
    while len(selected) < maximum and perf_counter() < gather_deadline:
        remaining_channels = [
            channel
            for channel in worker_channels
            if channel not in selected_channels
        ]
        extra = select_motion_priority_batch(
            remaining_channels,
            channel_states,
            maximum - len(selected),
            perf_counter(),
            idle_scan_interval_seconds,
            tracked_idle_scan_interval_seconds,
            active_min_interval_seconds,
        )
        for channel, packet in extra:
            selected_channels.add(channel)
            selected.append((channel, packet))
        if len(selected) < maximum:
            stop_event.wait(0.0005)
    return selected


def maximum_other_person_overlap(
    hat_box: Box,
    owner_person_index: int,
    people: list[PersonDetection],
) -> float:
    hat_area = box_area(hat_box)
    if hat_area <= 1e-8:
        return 0.0
    maximum_overlap = 0.0
    for person_index, person in enumerate(people):
        if person_index == owner_person_index:
            continue
        maximum_overlap = max(
            maximum_overlap,
            box_intersection_area(hat_box, person.box) / hat_area,
        )
    return float(np.clip(maximum_overlap, 0.0, 1.0))


def flatten_hats(
    people: list[PersonDetection],
) -> list[tuple[PersonDetection, HatDetection]]:
    return [
        (person, hat)
        for person in people
        for hat in person.hats
    ]


def draw_channel_result(
    frame: np.ndarray,
    channel: int,
    people: list[PersonDetection],
    detector_ms: float,
    person_confidence: float,
    hat_confidence: float,
    saved_total: int,
    debug_ui: bool,
    worker_id: int,
) -> np.ndarray:
    display = frame.copy()

    for person_index, person in enumerate(people):
        x1, y1, x2, y2 = (int(round(value)) for value in person.box)
        person_color = (255, 190, 0)
        cv2.rectangle(display, (x1, y1), (x2, y2), person_color, 2)
        cv2.putText(
            display,
            f"person {person.confidence:.2f}",
            (x1, max(18, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            person_color,
            2,
            cv2.LINE_AA,
        )

        for hat in person.hats:
            hx1, hy1, hx2, hy2 = (
                int(round(value)) for value in hat.box
            )
            hat_color = (0, 220, 0)
            cv2.rectangle(
                display, (hx1, hy1), (hx2, hy2), hat_color, 2
            )
            cv2.putText(
                display,
                f"{hat.class_name} {hat.confidence:.2f}",
                (hx1, max(16, hy1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                hat_color,
                2,
                cv2.LINE_AA,
            )

    cv2.rectangle(display, (0, 0), (display.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(
        display,
        (
            f"CH {channel} | people {len(people)} | "
            f"hats {len(flatten_hats(people))} | saved {saved_total}"
        ),
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if debug_ui:
        cv2.putText(
            display,
            (
                f"W{worker_id} {detector_ms:.1f} ms | "
                f"person-conf={person_confidence:.2f} "
                f"hat-conf={hat_confidence:.2f}"
            ),
            (10, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return display


class CropSchedule:
    def __init__(self, channels: list[int], interval_seconds: float) -> None:
        self.interval_seconds = float(interval_seconds)
        self.next_due: dict[int, Optional[float]] = {
            channel: None for channel in channels
        }

    def is_due(self, channel: int, captured_at: float) -> bool:
        due = self.next_due[channel]
        if due is None:
            self.next_due[channel] = captured_at
            due = captured_at
        return captured_at + 1e-9 >= due

    def advance(self, channel: int, captured_at: float) -> None:
        due = self.next_due[channel]
        if due is None:
            due = captured_at
        while due <= captured_at + 1e-9:
            due += self.interval_seconds
        self.next_due[channel] = due


def process_detector_batch_result(
    result: DetectorBatchResult,
    channel_states: dict[int, ChannelState],
    crop_schedule: CropSchedule,
    crop_novelty_filter: CropNoveltyFilter,
    crop_writer: CropWriter,
    session_name: str,
    image_dir: Path,
    crop_size: int,
    crop_padding_min: float,
    crop_padding_max: float,
    crop_center_jitter: float,
    rng: np.random.Generator,
    person_confidence: float,
    hat_confidence: float,
    debug_ui_getter,
) -> None:
    if result.error is not None:
        return

    for channel, packet in zip(result.channels, result.packets):
        state_snapshot = channel_states[channel].snapshot()
        if packet.frame_id <= state_snapshot.processed_frame_id:
            continue

        people = result.detections_by_channel.get(channel, [])
        hats = flatten_hats(people)
        submitted_count = 0
        dropped_count = 0
        duplicate_skip_count = 0

        if hats and crop_schedule.is_due(channel, packet.captured_at):
            frame_height, frame_width = packet.image.shape[:2]
            timestamp = datetime.fromtimestamp(
                packet.captured_wall_time
            ).astimezone()
            timestamp_text = timestamp.isoformat(timespec="milliseconds")
            filename_stamp = timestamp.strftime("%Y%m%d_%H%M%S_%f")[:-3]

            novelty_decisions = crop_novelty_filter.evaluate_batch(
                channel, packet.image, hats, packet.captured_at
            )

            for hat_index, ((person, hat), novelty) in enumerate(
                zip(hats, novelty_decisions)
            ):
                if not novelty.should_save:
                    duplicate_skip_count += 1
                    continue

                crop = make_hat_crop(
                    packet.image,
                    hat.box,
                    crop_size,
                    crop_padding_min,
                    crop_padding_max,
                    crop_center_jitter,
                    rng,
                )
                safe_class = "".join(
                    character
                    if character.isalnum() or character in "-_"
                    else "_"
                    for character in hat.class_name
                )
                filename = (
                    f"ch{channel:02d}_{filename_stamp}_f{packet.frame_id:08d}_"
                    f"p{hat.person_index:02d}_h{hat_index:02d}_"
                    f"{safe_class}_{hat.confidence:.3f}.jpg"
                )
                output_path = image_dir / f"ch{channel:02d}" / filename

                person_x1, person_y1, person_x2, person_y2 = person.box
                hat_x1, hat_y1, hat_x2, hat_y2 = hat.box
                requested_x1, requested_y1, requested_x2, requested_y2 = (
                    crop.requested_box
                )
                clipped_x1, clipped_y1, clipped_x2, clipped_y2 = (
                    crop.clipped_box
                )
                crowd_overlap = maximum_other_person_overlap(
                    hat.box, hat.person_index, people
                )
                metadata = {
                    "timestamp": timestamp_text,
                    "session": session_name,
                    "channel": channel,
                    "frame_id": packet.frame_id,
                    "image_path": str(output_path),
                    "person_index": hat.person_index,
                    "person_confidence": f"{person.confidence:.6f}",
                    "hat_class_id": hat.class_id,
                    "hat_class_name": hat.class_name,
                    "hat_confidence": f"{hat.confidence:.6f}",
                    "frame_width": frame_width,
                    "frame_height": frame_height,
                    "person_x1": f"{person_x1:.3f}",
                    "person_y1": f"{person_y1:.3f}",
                    "person_x2": f"{person_x2:.3f}",
                    "person_y2": f"{person_y2:.3f}",
                    "hat_x1": f"{hat_x1:.3f}",
                    "hat_y1": f"{hat_y1:.3f}",
                    "hat_x2": f"{hat_x2:.3f}",
                    "hat_y2": f"{hat_y2:.3f}",
                    "hat_width_pixels": f"{hat_x2 - hat_x1:.3f}",
                    "hat_height_pixels": f"{hat_y2 - hat_y1:.3f}",
                    "crop_requested_x1": requested_x1,
                    "crop_requested_y1": requested_y1,
                    "crop_requested_x2": requested_x2,
                    "crop_requested_y2": requested_y2,
                    "crop_clipped_x1": clipped_x1,
                    "crop_clipped_y1": clipped_y1,
                    "crop_clipped_x2": clipped_x2,
                    "crop_clipped_y2": clipped_y2,
                    "padding_fraction": f"{crop.padding_fraction:.6f}",
                    "jitter_x_fraction": f"{crop.jitter_x_fraction:.6f}",
                    "jitter_y_fraction": f"{crop.jitter_y_fraction:.6f}",
                    "edge_truncated": int(crop.edge_truncated),
                    "hat_touches_person_crop_edge": int(
                        hat.touches_person_crop_edge
                    ),
                    "crowd_overlap_fraction": f"{crowd_overlap:.6f}",
                    "letterbox_scale": f"{crop.letterbox_scale:.6f}",
                    "letterbox_offset_x": crop.letterbox_offset_x,
                    "letterbox_offset_y": crop.letterbox_offset_y,
                    "novelty_reference_id": novelty.reference_id,
                    "changed_pixel_fraction": (
                        f"{novelty.changed_pixel_fraction:.6f}"
                    ),
                    "mean_absolute_difference": (
                        f"{novelty.mean_absolute_difference:.6f}"
                    ),
                }
                submitted = crop_writer.submit(
                    CropSaveTask(
                        image=crop.image,
                        output_path=output_path,
                        metadata=metadata,
                    )
                )
                if submitted:
                    submitted_count += 1
                    crop_novelty_filter.commit_saved(
                        channel,
                        novelty.reference_id,
                        novelty.signature,
                        packet.captured_at,
                    )
                else:
                    dropped_count += 1

            crop_schedule.advance(channel, packet.captured_at)

        channel_states[channel].add_crop_result(
            submitted_count, dropped_count, duplicate_skip_count
        )
        current_snapshot = channel_states[channel].snapshot()
        annotated = draw_channel_result(
            packet.image,
            channel,
            people,
            result.detector_ms,
            person_confidence,
            hat_confidence,
            current_snapshot.saved_crops,
            bool(debug_ui_getter()),
            result.worker_id,
        )
        channel_states[channel].set_processed(
            annotated,
            packet.frame_id,
            len(people),
            len(hats),
            result.detector_ms,
        )


def inference_coordinator(
    channel_states: dict[int, ChannelState],
    stop_event: threading.Event,
    detector_pool: DetectorWorkerPool,
    crop_schedule: CropSchedule,
    crop_novelty_filter: CropNoveltyFilter,
    crop_writer: CropWriter,
    session_name: str,
    image_dir: Path,
    detector_batch_size: int,
    batch_gather_seconds: float,
    idle_scan_interval_seconds: float,
    tracked_idle_scan_interval_seconds: float,
    active_min_interval_seconds: float,
    crop_size: int,
    crop_padding_min: float,
    crop_padding_max: float,
    crop_center_jitter: float,
    random_seed: int,
    person_confidence: float,
    hat_confidence: float,
    debug_ui_getter,
) -> None:
    rng = np.random.default_rng(random_seed)

    while not stop_event.is_set():
        did_work = False
        for result in detector_pool.drain_results():
            process_detector_batch_result(
                result,
                channel_states,
                crop_schedule,
                crop_novelty_filter,
                crop_writer,
                session_name,
                image_dir,
                crop_size,
                crop_padding_min,
                crop_padding_max,
                crop_center_jitter,
                rng,
                person_confidence,
                hat_confidence,
                debug_ui_getter,
            )
            did_work = True

        for worker_id in range(detector_pool.worker_count):
            if not detector_pool.is_available(worker_id):
                continue
            selected = select_worker_batch(
                worker_id,
                detector_pool,
                channel_states,
                detector_batch_size,
                batch_gather_seconds,
                idle_scan_interval_seconds,
                tracked_idle_scan_interval_seconds,
                active_min_interval_seconds,
                stop_event,
            )
            if selected and detector_pool.submit(worker_id, selected):
                did_work = True

        if not did_work:
            stop_event.wait(0.0005)

    for result in detector_pool.drain_results(maximum=1024):
        process_detector_batch_result(
            result,
            channel_states,
            crop_schedule,
            crop_novelty_filter,
            crop_writer,
            session_name,
            image_dir,
            crop_size,
            crop_padding_min,
            crop_padding_max,
            crop_center_jitter,
            rng,
            person_confidence,
            hat_confidence,
            debug_ui_getter,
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
    offset_x = (width - target_width) // 2
    offset_y = (height - target_height) // 2
    canvas[
        offset_y:offset_y + target_height,
        offset_x:offset_x + target_width,
    ] = resized
    return canvas


def make_channel_tile(
    snapshot: ChannelSnapshot,
    tile_width: int,
    tile_height: int,
    debug_ui: bool,
) -> np.ndarray:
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
        base = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
        cv2.putText(
            base,
            snapshot.status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    tile = letterbox_tile(base, tile_width, tile_height)
    if debug_ui:
        footer = (
            f"cap {snapshot.capture_fps:.1f} proc {snapshot.processed_fps:.1f} "
            f"q {snapshot.pending_frames} drop {snapshot.dropped_frames} "
            f"skip {snapshot.scheduler_skipped_frames} "
            f"save-drop {snapshot.save_drops} "
            f"static-skip {snapshot.duplicate_skips} "
            f"motion {snapshot.motion_score:.3f}"
            f"{'*' if snapshot.motion_active else ''}"
        )
        cv2.rectangle(
            tile,
            (0, tile_height - 28),
            (tile_width, tile_height),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            tile,
            footer,
            (8, tile_height - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return tile


def mosaic_shape(channel_count: int, requested_columns: int) -> tuple[int, int]:
    if requested_columns > 0:
        columns = min(requested_columns, channel_count)
    else:
        columns = max(1, int(math.ceil(math.sqrt(channel_count))))
    rows = int(math.ceil(channel_count / columns))
    return columns, rows


def build_mosaic(
    channels: list[int],
    channel_states: dict[int, ChannelState],
    tile_width: int,
    tile_height: int,
    columns: int,
    debug_ui: bool,
    crop_writer: CropWriter,
    detector_pool: DetectorWorkerPool,
) -> np.ndarray:
    tiles = [
        make_channel_tile(
            channel_states[channel].snapshot(),
            tile_width,
            tile_height,
            debug_ui,
        )
        for channel in channels
    ]
    _columns, rows = mosaic_shape(len(channels), columns)
    columns = _columns
    while len(tiles) < rows * columns:
        tiles.append(np.zeros((tile_height, tile_width, 3), dtype=np.uint8))

    row_images = [
        np.hstack(tiles[row * columns:(row + 1) * columns])
        for row in range(rows)
    ]
    mosaic = np.vstack(row_images)

    if debug_ui:
        writer = crop_writer.snapshot()
        workers = detector_pool.snapshots()
        ready = sum(item.ready and not item.failed for item in workers)
        busy = sum(item.busy for item in workers)
        line = (
            f"workers {ready}/{len(workers)} ready, {busy} busy | "
            f"crop queue {writer.queued}, saved {writer.saved}, "
            f"dropped {writer.dropped}, failed {writer.failed} | "
            "D debug, S snapshot, Q quit"
        )
        cv2.rectangle(mosaic, (0, 0), (mosaic.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(
            mosaic,
            line,
            (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return mosaic


# =============================================================================
# CLI and main
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect padded 640x640 hat crops from multiple RTSP cameras using "
            "YOLO Pose person boxes followed by a hat detector."
        )
    )
    parser.add_argument(
        "--channels",
        default=",".join(str(channel) for channel in DEFAULT_CHANNELS),
        help="Comma-separated NVR camera channel IDs.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--rtsp-port", type=int, default=DEFAULT_RTSP_PORT)
    parser.add_argument(
        "--stream-type",
        choices=("main", "sub"),
        default=DEFAULT_STREAM_TYPE,
    )

    parser.add_argument("--pose-model", default=DEFAULT_POSE_MODEL)
    parser.add_argument("--hat-model", default=str(DEFAULT_HAT_MODEL))
    parser.add_argument("--imgsz", type=int, default=DEFAULT_POSE_IMAGE_SIZE)
    parser.add_argument(
        "--hat-imgsz", type=int, default=DEFAULT_HAT_IMAGE_SIZE
    )

    parser.add_argument(
        "--person-conf",
        type=float,
        default=DEFAULT_PERSON_CONFIDENCE,
        help=(
            "PERSON DETECTION THRESHOLD: confidence passed to the full-frame "
            "YOLO Pose model."
        ),
    )
    parser.add_argument(
        "--hat-conf",
        type=float,
        default=DEFAULT_HAT_CONFIDENCE,
        help=(
            "HAT DETECTION THRESHOLD: confidence passed to the hat detector "
            "running on each person crop."
        ),
    )
    parser.add_argument(
        "--hat-classes",
        default=DEFAULT_HAT_CLASS_SELECTORS,
        help=(
            "Comma-separated accepted hat-model class names or IDs. Use 'all' "
            "to accept every class."
        ),
    )
    parser.add_argument(
        "--person-max-det",
        type=int,
        default=DEFAULT_PERSON_MAX_DETECTIONS,
    )
    parser.add_argument(
        "--hat-max-det",
        type=int,
        default=DEFAULT_HAT_MAX_DETECTIONS_PER_PERSON,
    )
    parser.add_argument(
        "--person-crop-padding",
        type=float,
        default=DEFAULT_PERSON_CROP_PADDING,
        help="Padding added around each pose person box before hat inference.",
    )
    parser.add_argument(
        "--min-hat-side",
        type=int,
        default=DEFAULT_MIN_HAT_SIDE_PIXELS,
        help="Reject hat detections smaller than this in either dimension.",
    )

    parser.add_argument(
        "--crop-interval",
        type=float,
        default=DEFAULT_CROP_INTERVAL_SECONDS,
        help="Per-camera crop cadence in seconds.",
    )
    parser.add_argument(
        "--crop-size", type=int, default=DEFAULT_CROP_SIZE
    )
    parser.add_argument(
        "--crop-padding-min",
        type=float,
        default=DEFAULT_CROP_PADDING_MIN,
    )
    parser.add_argument(
        "--crop-padding-max",
        type=float,
        default=DEFAULT_CROP_PADDING_MAX,
    )
    parser.add_argument(
        "--crop-center-jitter",
        type=float,
        default=DEFAULT_CROP_CENTER_JITTER,
        help="Maximum random centre shift as a fraction of hat width/height.",
    )
    parser.add_argument(
        "--min-changed-pixel-fraction",
        type=float,
        default=DEFAULT_MIN_CHANGED_PIXEL_FRACTION,
        help=(
            "Save a timed candidate only when at least this fraction of the "
            "deterministic comparison pixels changed. Set 0 to disable."
        ),
    )
    parser.add_argument(
        "--pixel-difference-threshold",
        type=int,
        default=DEFAULT_PIXEL_DIFFERENCE_THRESHOLD,
        help=(
            "Minimum 0..255 grayscale intensity difference for one comparison "
            "pixel to count as changed."
        ),
    )
    parser.add_argument(
        "--novelty-comparison-size",
        type=int,
        default=DEFAULT_NOVELTY_COMPARISON_SIZE,
        help="Side length of the deterministic grayscale comparison thumbnail.",
    )
    parser.add_argument(
        "--novelty-reference-ttl",
        type=float,
        default=DEFAULT_NOVELTY_REFERENCE_TTL_SECONDS,
        help="Forget an unmatched channel-local hat reference after this many seconds.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("../../../datasets/hat_crop_dataset")
    )
    parser.add_argument(
        "--session-name",
        default=None,
        help="Optional stable collection-session name; defaults to a timestamp.",
    )
    parser.add_argument(
        "--jpeg-quality", type=int, default=DEFAULT_JPEG_QUALITY
    )
    parser.add_argument(
        "--crop-writer-queue-size",
        type=int,
        default=DEFAULT_CROP_WRITER_QUEUE_SIZE,
    )
    parser.add_argument("--seed", type=int, default=12345)

    parser.add_argument(
        "--frame-queue-size",
        type=int,
        default=DEFAULT_FRAME_QUEUE_SIZE,
    )
    parser.add_argument(
        "--detector-batch-size",
        type=int,
        default=DEFAULT_DETECTOR_BATCH_SIZE,
    )
    parser.add_argument(
        "--detector-workers",
        type=int,
        default=DEFAULT_DETECTOR_WORKERS,
        help=(
            "Independent pose+hat model pairs. Cameras are split into fixed "
            "balanced groups across workers."
        ),
    )
    parser.add_argument(
        "--detector-result-queue-size",
        type=int,
        default=DEFAULT_DETECTOR_RESULT_QUEUE_SIZE,
    )
    parser.add_argument(
        "--batch-gather-ms",
        type=float,
        default=DEFAULT_BATCH_GATHER_SECONDS * 1000.0,
    )
    parser.add_argument(
        "--no-explicit-cuda-streams",
        action="store_true",
    )
    parser.add_argument(
        "--idle-scan-seconds",
        type=float,
        default=DEFAULT_IDLE_SCAN_INTERVAL_SECONDS,
    )
    parser.add_argument(
        "--tracked-idle-scan-seconds",
        type=float,
        default=DEFAULT_TRACKED_IDLE_SCAN_INTERVAL_SECONDS,
        help=(
            "Scan interval while a person was seen recently; no tracker or "
            "ReID is used."
        ),
    )
    parser.add_argument(
        "--active-min-interval",
        type=float,
        default=DEFAULT_ACTIVE_MIN_INTERVAL_SECONDS,
    )

    parser.add_argument("--tile-width", type=int, default=DEFAULT_TILE_WIDTH)
    parser.add_argument("--tile-height", type=int, default=DEFAULT_TILE_HEIGHT)
    parser.add_argument(
        "--mosaic-columns",
        type=int,
        default=0,
        help="0 chooses columns automatically.",
    )
    parser.add_argument("--ui-wait-ms", type=int, default=DEFAULT_UI_WAIT_MS)
    parser.add_argument("--debug-ui", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace, channels: list[int]) -> None:
    if not 0.0 <= args.person_conf <= 1.0:
        raise ValueError("--person-conf must be in [0,1]")
    if not 0.0 <= args.hat_conf <= 1.0:
        raise ValueError("--hat-conf must be in [0,1]")
    if args.imgsz <= 0 or args.hat_imgsz <= 0:
        raise ValueError("model image sizes must be positive")
    if args.person_max_det < 1 or args.hat_max_det < 1:
        raise ValueError("maximum detections must be positive")
    if args.person_crop_padding < 0.0:
        raise ValueError("--person-crop-padding must be non-negative")
    if args.min_hat_side < 1:
        raise ValueError("--min-hat-side must be positive")
    if args.crop_interval <= 0.0:
        raise ValueError("--crop-interval must be positive")
    if args.crop_size <= 0:
        raise ValueError("--crop-size must be positive")
    if args.crop_padding_min < 0.0:
        raise ValueError("--crop-padding-min must be non-negative")
    if args.crop_padding_max < args.crop_padding_min:
        raise ValueError(
            "--crop-padding-max must be >= --crop-padding-min"
        )
    if not 0.0 <= args.crop_center_jitter <= 1.0:
        raise ValueError("--crop-center-jitter must be in [0,1]")
    if not 0.0 <= args.min_changed_pixel_fraction <= 1.0:
        raise ValueError("--min-changed-pixel-fraction must be in [0,1]")
    if not 0 <= args.pixel_difference_threshold <= 255:
        raise ValueError("--pixel-difference-threshold must be in [0,255]")
    if args.novelty_comparison_size < 16:
        raise ValueError("--novelty-comparison-size must be at least 16")
    if args.novelty_reference_ttl <= 0.0:
        raise ValueError("--novelty-reference-ttl must be positive")
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be in [1,100]")
    if args.crop_writer_queue_size < 1:
        raise ValueError("--crop-writer-queue-size must be positive")
    if args.frame_queue_size < 1:
        raise ValueError("--frame-queue-size must be positive")
    if not 1 <= args.detector_batch_size <= len(channels):
        raise ValueError(
            f"--detector-batch-size must be in [1,{len(channels)}]"
        )
    if not 1 <= args.detector_workers <= len(channels):
        raise ValueError(
            f"--detector-workers must be in [1,{len(channels)}]"
        )
    if args.detector_result_queue_size < 1:
        raise ValueError("--detector-result-queue-size must be positive")
    if args.batch_gather_ms < 0.0:
        raise ValueError("--batch-gather-ms must be non-negative")
    if args.idle_scan_seconds <= 0.0:
        raise ValueError("--idle-scan-seconds must be positive")
    if args.tracked_idle_scan_seconds <= 0.0:
        raise ValueError("--tracked-idle-scan-seconds must be positive")
    if args.active_min_interval < 0.0:
        raise ValueError("--active-min-interval must be non-negative")
    if args.tile_width <= 0 or args.tile_height <= 0:
        raise ValueError("tile dimensions must be positive")
    if args.mosaic_columns < 0:
        raise ValueError("--mosaic-columns must be non-negative")
    if args.ui_wait_ms < 1:
        raise ValueError("--ui-wait-ms must be positive")


def main() -> None:
    args = parse_args()
    channels = parse_channels(args.channels)
    validate_args(args, channels)

    try:
        username = os.environ["CAMERA_LOGIN"]
        password = os.environ["CAMERA_PASSWORD"]
    except KeyError as error:
        raise RuntimeError(
            "Set CAMERA_LOGIN and CAMERA_PASSWORD before running the script."
        ) from error

    session_name = (
        args.session_name
        if args.session_name
        else datetime.now().strftime("session_%Y%m%d_%H%M%S")
    )
    session_dir = args.output_dir / session_name
    image_dir = session_dir / "images"
    metadata_path = session_dir / "metadata.csv"
    image_dir.mkdir(parents=True, exist_ok=True)

    print(f"[CONFIG] channels={channels}")
    print(
        f"[CONFIG] pose_model={args.pose_model} imgsz={args.imgsz} "
        f"device={DEVICE} half={USE_HALF}"
    )
    print(
        f"[CONFIG] hat_model={args.hat_model} hat_imgsz={args.hat_imgsz} "
        f"hat_classes={args.hat_classes}"
    )
    print(
        "[THRESHOLDS] "
        f"PERSON --person-conf={args.person_conf:.3f} | "
        f"HAT --hat-conf={args.hat_conf:.3f}"
    )
    print(
        f"[CROPS] interval={args.crop_interval:.3f}s size={args.crop_size} "
        f"padding=[{args.crop_padding_min:.2f},{args.crop_padding_max:.2f}] "
        f"jitter=±{args.crop_center_jitter:.2f} | "
        f"min_changed={args.min_changed_pixel_fraction:.2f} "
        f"pixel_delta={args.pixel_difference_threshold}"
    )
    print(f"[OUTPUT] session={session_dir.resolve()}")

    channel_states = {
        channel: ChannelState(channel, args.frame_queue_size)
        for channel in channels
    }
    stop_event = threading.Event()
    crop_writer = CropWriter(
        metadata_path=metadata_path,
        queue_size=args.crop_writer_queue_size,
        jpeg_quality=args.jpeg_quality,
    )
    crop_schedule = CropSchedule(channels, args.crop_interval)
    crop_novelty_filter = CropNoveltyFilter(
        channels=channels,
        minimum_changed_pixel_fraction=(
            args.min_changed_pixel_fraction
        ),
        pixel_difference_threshold=args.pixel_difference_threshold,
        comparison_size=args.novelty_comparison_size,
        comparison_padding=DEFAULT_NOVELTY_COMPARISON_PADDING,
        reference_ttl_seconds=args.novelty_reference_ttl,
        match_min_iou=DEFAULT_NOVELTY_MATCH_MIN_IOU,
        match_max_center_scale=(
            DEFAULT_NOVELTY_MATCH_MAX_CENTER_SCALE
        ),
    )
    detector_pool = DetectorWorkerPool(
        channels=channels,
        pose_model_path=args.pose_model,
        hat_model_path=args.hat_model,
        worker_count=args.detector_workers,
        worker_batch_size=args.detector_batch_size,
        pose_image_size=args.imgsz,
        hat_image_size=args.hat_imgsz,
        person_confidence=args.person_conf,
        hat_confidence=args.hat_conf,
        person_max_detections=args.person_max_det,
        hat_max_detections_per_person=args.hat_max_det,
        hat_class_selectors=args.hat_classes,
        person_crop_padding=args.person_crop_padding,
        minimum_hat_side_pixels=args.min_hat_side,
        result_queue_size=args.detector_result_queue_size,
        use_explicit_cuda_streams=not args.no_explicit_cuda_streams,
    )
    print(f"[CONFIG] worker_groups={detector_pool.channel_groups}")

    debug_state = {"enabled": bool(args.debug_ui)}
    debug_lock = threading.Lock()

    def get_debug_ui() -> bool:
        with debug_lock:
            return debug_state["enabled"]

    def toggle_debug_ui() -> bool:
        with debug_lock:
            debug_state["enabled"] = not debug_state["enabled"]
            return debug_state["enabled"]

    capture_threads = [
        threading.Thread(
            target=capture_worker,
            args=(
                channel_states[channel],
                username,
                password,
                args.host,
                args.rtsp_port,
                args.stream_type,
                stop_event,
            ),
            name=f"Capture-ch{channel}",
            daemon=True,
        )
        for channel in channels
    ]
    coordinator_thread = threading.Thread(
        target=inference_coordinator,
        args=(
            channel_states,
            stop_event,
            detector_pool,
            crop_schedule,
            crop_novelty_filter,
            crop_writer,
            session_name,
            image_dir,
            args.detector_batch_size,
            args.batch_gather_ms / 1000.0,
            args.idle_scan_seconds,
            args.tracked_idle_scan_seconds,
            args.active_min_interval,
            args.crop_size,
            args.crop_padding_min,
            args.crop_padding_max,
            args.crop_center_jitter,
            args.seed,
            args.person_conf,
            args.hat_conf,
            get_debug_ui,
        ),
        name="PoseHatCoordinator",
        daemon=True,
    )

    columns, rows = mosaic_shape(len(channels), args.mosaic_columns)
    window_width = columns * args.tile_width
    window_height = rows * args.tile_height
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, window_width, window_height)

    for thread in capture_threads:
        thread.start()
    crop_writer.start(stop_event)
    detector_pool.start(stop_event)
    coordinator_thread.start()

    last_mosaic: Optional[np.ndarray] = None
    try:
        while not stop_event.is_set():
            mosaic = build_mosaic(
                channels,
                channel_states,
                args.tile_width,
                args.tile_height,
                columns,
                get_debug_ui(),
                crop_writer,
                detector_pool,
            )
            last_mosaic = mosaic
            cv2.imshow(WINDOW_TITLE, mosaic)
            key = cv2.waitKeyEx(args.ui_wait_ms)
            if key < 0:
                continue
            ascii_key = key & 0xFF
            if ascii_key in (ord("q"), 27):
                break
            if ascii_key in (ord("d"), ord("D")):
                enabled = toggle_debug_ui()
                print(f"[UI] debug={'ON' if enabled else 'OFF'}")
            elif ascii_key in (ord("s"), ord("S")) and last_mosaic is not None:
                SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                path = SNAPSHOT_DIR / f"hat_collector_{timestamp}.jpg"
                ok = cv2.imwrite(str(path), last_mosaic)
                print(f"[SNAPSHOT] {'saved' if ok else 'failed'}: {path}")
    finally:
        print("[APP] stopping")
        stop_event.set()
        for thread in capture_threads:
            thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 0.5)
        coordinator_thread.join(timeout=3.0)
        detector_pool.join(timeout_per_worker=4.0)
        crop_writer.join(timeout=5.0)
        cv2.destroyAllWindows()

        writer = crop_writer.snapshot()
        print(
            f"[DONE] saved={writer.saved} dropped={writer.dropped} "
            f"failed={writer.failed} metadata={metadata_path.resolve()}"
        )


if __name__ == "__main__":
    main()

