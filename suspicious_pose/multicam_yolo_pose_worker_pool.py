from __future__ import annotations

"""Concurrent multi-camera YOLO pose viewer.

This is the pose-only adaptation of the original multi-camera ReID script.
It intentionally contains no OSNet/Torchreid model, no local/global identity
tracker, no cross-camera handover matching, and no handover-zone logic.

Retained architecture
---------------------
- One RTSP capture thread per configured channel.
- A bounded per-camera newest-frame queue.
- A pool of independent Ultralytics YOLO model instances.
- Fixed, balanced camera groups assigned to workers.
- Batched inference inside each worker, with optional per-worker CUDA streams.
- A coordinator thread that schedules work and publishes processed frames.
- All camera feeds displayed in one OpenCV mosaic window.

Controls
--------
Q / Esc  Quit
S        Save the current mosaic
"""

import argparse
import math
import os
import queue
import sys
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Optional
from urllib.parse import quote

# Must be set before importing cv2.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;3000000",
)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
from ultralytics import YOLO

print("[PYTHON]", sys.executable)
print("[CV2 FILE]", cv2.__file__)
print("[CV2 VERSION]", cv2.__version__)
for build_line in cv2.getBuildInformation().splitlines():
    if "GUI:" in build_line:
        print("[CV2 GUI]", build_line.strip())


# =============================================================================
# Configuration
# =============================================================================

'''
python multicam_yolo_pose_worker_pool.py --model yolo11m-pose.engine --detector-workers 2 --detector-batch-size 2 --imgsz 640 --frame-queue-size 2 --scheduler all --active-min-interval 0 --batch-gather-ms 50 --no-explicit-cuda-streams
'''


'''
yolo export model=yolo11m-pose.pt format=engine imgsz=640 batch=2 dynamic=True half=True device=0
'''


CHANNELS = [5, 6, 7, 8, 9, 10, 11, 13, 14, 15]
HOST = "192.168.3.11"
RTSP_PORT = 554
DEFAULT_STREAM_TYPE = "sub"

POSE_MODEL_PATH = "yolo11m-pose.pt"
PERSON_CLASS_ID = 0
POSE_CONFIDENCE = 0.25
KEYPOINT_CONFIDENCE = 0.30
IMAGE_SIZE = 960
MAX_DETECTIONS_PER_CAMERA = 60

CAPTURE_FRAME_QUEUE_SIZE = 2
DETECTOR_BATCH_SIZE = min(10, len(CHANNELS))
DETECTOR_WORKERS = 1
DETECTOR_RESULT_QUEUE_SIZE = 32
DETECTOR_USE_EXPLICIT_CUDA_STREAMS = True
INFERENCE_BATCH_GATHER_SECONDS = 0.002

# Scheduler settings. "all" is the default and gives every feed equal access.
# "motion" retains the old CPU motion-priority behavior, but there is no longer
# a tracker-dependent middle cadence.
DEFAULT_SCHEDULER = "all"
ACTIVE_CAMERA_MIN_INTERVAL_SECONDS = 0.0
IDLE_CAMERA_SCAN_INTERVAL_SECONDS = 0.85
MOTION_ANALYSIS_WIDTH = 160
MOTION_ANALYSIS_STRIDE = 2
MOTION_PIXEL_THRESHOLD = 22
MOTION_ACTIVE_RATIO = 0.006
MOTION_SCORE_ALPHA = 0.35
MOTION_ACTIVE_HOLD_SECONDS = 1.50
MOTION_PRIORITY_BONUS = 100.0

OPEN_TIMEOUT_MS = 3000
READ_TIMEOUT_MS = 1500
RECONNECT_DELAY_SECONDS = 0.35

MOSAIC_COLUMNS = 4
TILE_WIDTH = 960
TILE_HEIGHT = 540
UI_WAIT_MS = 1
WINDOW_TITLE = "Concurrent Multi-Camera YOLO Pose Worker Pool"
SNAPSHOT_DIR = Path("multicam_pose_snapshots")

# COCO-17 keypoint indexing used by Ultralytics pose models.
COCO_KEYPOINT_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

COCO_SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (3, 5), (4, 6), (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
)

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


@dataclass(frozen=True)
class PosePerson:
    box: Box
    confidence: float
    keypoints_xy: np.ndarray       # Shape: [K, 2], CPU float32
    keypoints_conf: np.ndarray     # Shape: [K], CPU float32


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
    poses_by_channel: dict[int, tuple[PosePerson, ...]]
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
    pose_count: int
    inference_ms: float
    worker_id: int
    worker_batch_size: int
    updated_at: float
    pending_frames: int
    dropped_frames: int
    capture_fps: float
    processed_fps: float
    motion_score: float
    motion_active: bool
    scheduler_skipped_frames: int


# =============================================================================
# Thread-safe camera state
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
        self.scheduler_skipped_frames = 0

        self.capture_timestamps: deque[float] = deque(maxlen=120)
        self.processed_timestamps: deque[float] = deque(maxlen=120)

        self.motion_preview: Optional[np.ndarray] = None
        self.motion_score = 0.0
        self.motion_active_until = 0.0
        self.motion_frame_counter = 0
        self.last_scheduled_at = -1e9

        self.processed_frame_id = -1
        self.processed_frame: Optional[np.ndarray] = None
        self.pose_count = 0
        self.inference_ms = 0.0
        self.worker_id = -1
        self.worker_batch_size = 0
        self.updated_at = perf_counter()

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

        # Motion analysis remains CPU-only and is used only when the optional
        # motion scheduler is selected.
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
                    raw_motion = float(
                        np.count_nonzero(difference >= MOTION_PIXEL_THRESHOLD)
                        / max(1, difference.size)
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
                        self.motion_score,
                        MOTION_ACTIVE_RATIO,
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
                )
            )
            self.updated_at = now

    def scheduling_info(self, now: float) -> tuple[int, float, bool, float, float]:
        with self.lock:
            return (
                len(self.frame_queue),
                self.motion_score,
                now <= self.motion_active_until,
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
        pose_count: int,
        inference_ms: float,
        worker_id: int,
        worker_batch_size: int,
    ) -> None:
        now = perf_counter()
        with self.lock:
            if source_frame_id < self.processed_frame_id:
                return
            self.processed_frame = frame
            self.processed_frame_id = source_frame_id
            self.pose_count = int(pose_count)
            self.inference_ms = float(inference_ms)
            self.worker_id = int(worker_id)
            self.worker_batch_size = int(worker_batch_size)
            self.processed_timestamps.append(now)
            self.updated_at = now

    def snapshot(self) -> ChannelSnapshot:
        with self.lock:
            return ChannelSnapshot(
                channel=self.channel,
                status=self.status,
                frame=self.latest_frame,
                frame_id=self.frame_id,
                processed_frame=self.processed_frame,
                processed_frame_id=self.processed_frame_id,
                pose_count=self.pose_count,
                inference_ms=self.inference_ms,
                worker_id=self.worker_id,
                worker_batch_size=self.worker_batch_size,
                updated_at=self.updated_at,
                pending_frames=len(self.frame_queue),
                dropped_frames=self.dropped_frames,
                capture_fps=self._rate(self.capture_timestamps),
                processed_fps=self._rate(self.processed_timestamps),
                motion_score=self.motion_score,
                motion_active=perf_counter() <= self.motion_active_until,
                scheduler_skipped_frames=self.scheduler_skipped_frames,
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
                capture = open_stream(
                    username,
                    password,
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
# Pose parsing and rendering
# =============================================================================


def parse_pose_result(result: object) -> tuple[PosePerson, ...]:
    boxes = getattr(result, "boxes", None)
    keypoints = getattr(result, "keypoints", None)
    if boxes is None or keypoints is None or len(boxes) == 0:
        return tuple()

    xyxy = boxes.xyxy.detach().float().cpu().numpy()
    box_conf = boxes.conf.detach().float().cpu().numpy()
    classes_tensor = getattr(boxes, "cls", None)
    if classes_tensor is None:
        classes = np.zeros(len(xyxy), dtype=np.int32)
    else:
        classes = classes_tensor.detach().cpu().numpy().astype(np.int32)

    all_xy = keypoints.xy.detach().float().cpu().numpy()
    keypoint_conf_tensor = getattr(keypoints, "conf", None)
    if keypoint_conf_tensor is None:
        all_keypoint_conf = np.ones(all_xy.shape[:2], dtype=np.float32)
    else:
        all_keypoint_conf = (
            keypoint_conf_tensor.detach().float().cpu().numpy()
        )

    count = min(
        len(xyxy),
        len(box_conf),
        len(classes),
        len(all_xy),
        len(all_keypoint_conf),
    )
    people: list[PosePerson] = []
    for index in range(count):
        if int(classes[index]) != PERSON_CLASS_ID:
            continue
        people.append(
            PosePerson(
                box=tuple(float(value) for value in xyxy[index]),  # type: ignore[arg-type]
                confidence=float(box_conf[index]),
                keypoints_xy=np.asarray(all_xy[index], dtype=np.float32),
                keypoints_conf=np.asarray(
                    all_keypoint_conf[index],
                    dtype=np.float32,
                ),
            )
        )
    return tuple(people)


def _valid_keypoint(
    xy: np.ndarray,
    confidence: np.ndarray,
    index: int,
    threshold: float,
    frame_width: int,
    frame_height: int,
) -> bool:
    if index >= len(xy) or index >= len(confidence):
        return False
    if float(confidence[index]) < threshold:
        return False
    x, y = float(xy[index, 0]), float(xy[index, 1])
    return (
        math.isfinite(x)
        and math.isfinite(y)
        and 0.0 <= x < frame_width
        and 0.0 <= y < frame_height
    )


def draw_pose_frame(
    frame: np.ndarray,
    channel: int,
    people: tuple[PosePerson, ...],
    keypoint_threshold: float,
    detector_ms: float,
    worker_id: int,
    batch_size: int,
    draw_boxes: bool,
) -> np.ndarray:
    annotated = frame.copy()
    frame_height, frame_width = annotated.shape[:2]

    for person_index, person in enumerate(people, start=1):
        xy = person.keypoints_xy
        confidence = person.keypoints_conf

        for start_index, end_index in COCO_SKELETON:
            if not _valid_keypoint(
                xy,
                confidence,
                start_index,
                keypoint_threshold,
                frame_width,
                frame_height,
            ):
                continue
            if not _valid_keypoint(
                xy,
                confidence,
                end_index,
                keypoint_threshold,
                frame_width,
                frame_height,
            ):
                continue
            start = (
                int(round(float(xy[start_index, 0]))),
                int(round(float(xy[start_index, 1]))),
            )
            end = (
                int(round(float(xy[end_index, 0]))),
                int(round(float(xy[end_index, 1]))),
            )
            cv2.line(
                annotated,
                start,
                end,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )

        for keypoint_index in range(min(len(xy), len(confidence))):
            if not _valid_keypoint(
                xy,
                confidence,
                keypoint_index,
                keypoint_threshold,
                frame_width,
                frame_height,
            ):
                continue
            point = (
                int(round(float(xy[keypoint_index, 0]))),
                int(round(float(xy[keypoint_index, 1]))),
            )
            cv2.circle(
                annotated,
                point,
                3,
                (0, 255, 0),
                -1,
                cv2.LINE_AA,
            )

        if draw_boxes:
            x1, y1, x2, y2 = (
                int(round(value)) for value in person.box
            )
            x1 = int(np.clip(x1, 0, max(0, frame_width - 1)))
            y1 = int(np.clip(y1, 0, max(0, frame_height - 1)))
            x2 = int(np.clip(x2, 0, max(0, frame_width - 1)))
            y2 = int(np.clip(y2, 0, max(0, frame_height - 1)))
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (255, 180, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                f"person {person_index} {person.confidence:.2f}",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 180, 0),
                1,
                cv2.LINE_AA,
            )

    cv2.rectangle(
        annotated,
        (0, 0),
        (min(frame_width - 1, 760), 64),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        annotated,
        f"ch{channel} | poses {len(people)} | W{worker_id}",
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        f"YOLO pose batch {batch_size}: {detector_ms:.1f} ms",
        (10, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated


# =============================================================================
# Concurrent YOLO worker pool
# =============================================================================


def partition_channels_for_workers(
    channels: list[int],
    worker_count: int,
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


def resolve_device(raw_device: str) -> int | str:
    text = raw_device.strip()
    if text.lower() == "cpu":
        return "cpu"
    try:
        return int(text)
    except ValueError:
        return text


def cuda_device_index(device: int | str) -> Optional[int]:
    if not torch.cuda.is_available() or device == "cpu":
        return None
    if isinstance(device, int):
        return device
    text = str(device).lower()
    if text.startswith("cuda:"):
        try:
            return int(text.split(":", 1)[1])
        except ValueError:
            return torch.cuda.current_device()
    if text == "cuda":
        return torch.cuda.current_device()
    return None


class DetectorWorkerPool:
    """Pool of independent YOLO pose model instances.

    Each worker owns one model, one task queue, and optionally one CUDA stream.
    Workers return only CPU-side pose arrays; no tracking or identity state is
    shared between workers.
    """

    def __init__(
        self,
        model_path: str,
        worker_count: int,
        worker_batch_size: int,
        image_size: int,
        confidence: float,
        keypoint_confidence: float,
        device: int | str,
        use_half: bool,
        result_queue_size: int,
        use_explicit_cuda_streams: bool,
    ) -> None:
        self.model_path = model_path
        self.worker_count = max(1, min(int(worker_count), len(CHANNELS)))
        self.worker_batch_size = max(1, int(worker_batch_size))
        self.image_size = int(image_size)
        self.confidence = float(confidence)
        self.keypoint_confidence = float(keypoint_confidence)
        self.device = device
        self.use_half = bool(use_half)
        self.cuda_index = cuda_device_index(device)
        self.use_explicit_cuda_streams = bool(
            use_explicit_cuda_streams and self.cuda_index is not None
        )
        self.channel_groups = partition_channels_for_workers(
            list(CHANNELS),
            self.worker_count,
        )
        self.predict_arguments = {
            "conf": self.confidence,
            "imgsz": self.image_size,
            "device": self.device,
            "half": self.use_half,
            "max_det": MAX_DETECTIONS_PER_CAMERA,
            "classes": [PERSON_CLASS_ID],
            "verbose": False,
        }

        self.task_queues: list[queue.Queue[DetectorBatchTask]] = [
            queue.Queue(maxsize=1)
            for _ in range(self.worker_count)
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
                name=f"YOLOPoseWorker-{worker_id}",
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
            channels=tuple(channel for channel, _ in selected),
            packets=tuple(packet for _, packet in selected),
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
        detector: Optional[YOLO] = None
        stream: Optional[torch.cuda.Stream] = None
        try:
            # Serializing construction avoids startup-time disk/CUDA allocator
            # contention while preserving one permanent model per worker.
            with self.model_init_lock:
                if self.cuda_index is not None:
                    torch.cuda.set_device(self.cuda_index)
                detector = YOLO(self.model_path)
                if self.use_explicit_cuda_streams:
                    stream = torch.cuda.Stream(device=self.cuda_index)

            with self.state_lock:
                self.ready[worker_id] = True
            print(
                f"[YOLO POSE WORKER {worker_id}] ready "
                f"channels={self.channel_groups[worker_id]} "
                f"stream={'cuda' if stream is not None else 'default'}"
            )
        except Exception as error:
            with self.state_lock:
                self.failed[worker_id] = True
                self.error_count[worker_id] += 1
            print(f"[YOLO POSE WORKER {worker_id} INIT ERROR] {error}")
            return

        while not stop_event.is_set() or not self.task_queues[worker_id].empty():
            try:
                task = self.task_queues[worker_id].get(timeout=0.05)
            except queue.Empty:
                continue

            started = perf_counter()
            poses_by_channel: dict[int, tuple[PosePerson, ...]] = {}
            error_text: Optional[str] = None
            try:
                images = [packet.image for packet in task.packets]
                with torch.inference_mode():
                    if stream is not None:
                        with torch.cuda.stream(stream):
                            raw_results = detector.predict(
                                source=images,
                                **self.predict_arguments,
                            )
                            parsed = [
                                parse_pose_result(result)
                                for result in raw_results
                            ]
                        stream.synchronize()
                    else:
                        raw_results = detector.predict(
                            source=images,
                            **self.predict_arguments,
                        )
                        parsed = [
                            parse_pose_result(result)
                            for result in raw_results
                        ]

                poses_by_channel = {
                    channel: poses
                    for channel, poses in zip(task.channels, parsed)
                }
            except Exception as error:
                error_text = str(error)
                print(f"[YOLO POSE WORKER {worker_id} ERROR] {error}")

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
                    poses_by_channel=poses_by_channel,
                    detector_ms=detector_ms,
                    finished_at=perf_counter(),
                    error=error_text,
                ),
                stop_event,
            )
            self.task_queues[worker_id].task_done()


# =============================================================================
# Scheduler and coordinator
# =============================================================================


def select_priority_batch(
    channel_states: dict[int, ChannelState],
    maximum: int,
    now: float,
    scheduler: str,
    idle_scan_interval_seconds: float,
    active_min_interval_seconds: float,
    candidate_channels: list[int],
) -> list[tuple[int, FramePacket]]:
    candidates: list[tuple[float, int]] = []

    for channel in candidate_channels:
        pending, motion_score, motion_active, last_scheduled, latest_at = (
            channel_states[channel].scheduling_info(now)
        )
        if pending <= 0:
            continue

        elapsed = now - last_scheduled
        if scheduler == "motion":
            minimum_interval = (
                active_min_interval_seconds
                if motion_active
                else idle_scan_interval_seconds
            )
        else:
            minimum_interval = active_min_interval_seconds

        if elapsed < minimum_interval:
            continue

        # Elapsed time is dominant and prevents starvation. In all-feed mode,
        # motion is only a small tie-breaker; in motion mode it receives the old
        # large priority bonus.
        priority = elapsed + max(0.0, now - latest_at)
        if scheduler == "motion" and motion_active:
            priority += MOTION_PRIORITY_BONUS
            priority += 1000.0 * motion_score
        else:
            priority += motion_score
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
    scheduler: str,
    idle_scan_interval_seconds: float,
    active_min_interval_seconds: float,
    stop_event: threading.Event,
) -> list[tuple[int, FramePacket]]:
    worker_channels = detector_pool.channels_for_worker(worker_id)
    maximum = min(detector_batch_size, len(worker_channels))
    selected = select_priority_batch(
        channel_states=channel_states,
        maximum=maximum,
        now=perf_counter(),
        scheduler=scheduler,
        idle_scan_interval_seconds=idle_scan_interval_seconds,
        active_min_interval_seconds=active_min_interval_seconds,
        candidate_channels=worker_channels,
    )

    gather_deadline = perf_counter() + batch_gather_seconds
    selected_channels = {channel for channel, _ in selected}
    while len(selected) < maximum and perf_counter() < gather_deadline:
        remaining_channels = [
            channel
            for channel in worker_channels
            if channel not in selected_channels
        ]
        extra = select_priority_batch(
            channel_states=channel_states,
            maximum=maximum - len(selected),
            now=perf_counter(),
            scheduler=scheduler,
            idle_scan_interval_seconds=idle_scan_interval_seconds,
            active_min_interval_seconds=active_min_interval_seconds,
            candidate_channels=remaining_channels,
        )
        for channel, packet in extra:
            selected_channels.add(channel)
            selected.append((channel, packet))
        if len(selected) < maximum:
            stop_event.wait(0.0005)
    return selected


def process_detector_batch_result(
    detector_result: DetectorBatchResult,
    channel_states: dict[int, ChannelState],
    keypoint_confidence: float,
    draw_boxes: bool,
) -> None:
    if detector_result.error is not None:
        for channel in detector_result.channels:
            channel_states[channel].set_status(
                f"ch{channel}: inference error on W{detector_result.worker_id}"
            )
        return

    batch_size = len(detector_result.channels)
    for channel, packet in zip(
        detector_result.channels,
        detector_result.packets,
    ):
        current = channel_states[channel].snapshot()
        if packet.frame_id <= current.processed_frame_id:
            continue

        people = detector_result.poses_by_channel.get(channel, tuple())
        annotated = draw_pose_frame(
            frame=packet.image,
            channel=channel,
            people=people,
            keypoint_threshold=keypoint_confidence,
            detector_ms=detector_result.detector_ms,
            worker_id=detector_result.worker_id,
            batch_size=batch_size,
            draw_boxes=draw_boxes,
        )
        channel_states[channel].set_processed(
            frame=annotated,
            source_frame_id=packet.frame_id,
            pose_count=len(people),
            inference_ms=detector_result.detector_ms,
            worker_id=detector_result.worker_id,
            worker_batch_size=batch_size,
        )


def inference_coordinator(
    channel_states: dict[int, ChannelState],
    stop_event: threading.Event,
    detector_pool: DetectorWorkerPool,
    detector_batch_size: int,
    batch_gather_seconds: float,
    scheduler: str,
    idle_scan_interval_seconds: float,
    active_min_interval_seconds: float,
    keypoint_confidence: float,
    draw_boxes: bool,
) -> None:
    while not stop_event.is_set():
        did_work = False

        for detector_result in detector_pool.drain_results():
            process_detector_batch_result(
                detector_result,
                channel_states,
                keypoint_confidence,
                draw_boxes,
            )
            did_work = True

        for worker_id in range(detector_pool.worker_count):
            if not detector_pool.is_available(worker_id):
                continue
            selected = select_worker_batch(
                worker_id=worker_id,
                detector_pool=detector_pool,
                channel_states=channel_states,
                detector_batch_size=detector_batch_size,
                batch_gather_seconds=batch_gather_seconds,
                scheduler=scheduler,
                idle_scan_interval_seconds=idle_scan_interval_seconds,
                active_min_interval_seconds=active_min_interval_seconds,
                stop_event=stop_event,
            )
            if selected and detector_pool.submit(worker_id, selected):
                did_work = True

        if not did_work:
            stop_event.wait(0.0005)

    for detector_result in detector_pool.drain_results(maximum=1024):
        process_detector_batch_result(
            detector_result,
            channel_states,
            keypoint_confidence,
            draw_boxes,
        )


# =============================================================================
# Mosaic UI
# =============================================================================


def letterbox_tile(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image is None or image.size == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    source_height, source_width = image.shape[:2]
    scale = min(
        width / max(1, source_width),
        height / max(1, source_height),
    )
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
            "Pose inference pending",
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
    cv2.rectangle(
        tile,
        (0, 0),
        (TILE_WIDTH - 1, TILE_HEIGHT - 1),
        (80, 80, 80),
        1,
    )
    footer = (
        f"{snapshot.status} | pose {snapshot.pose_count} | "
        f"cap {snapshot.capture_fps:.1f} proc {snapshot.processed_fps:.1f} fps | "
        f"q {snapshot.pending_frames} drop {snapshot.dropped_frames} "
        f"skip {snapshot.scheduler_skipped_frames} | "
        f"W{snapshot.worker_id} b{snapshot.worker_batch_size} "
        f"{snapshot.inference_ms:.0f}ms"
    )
    cv2.rectangle(
        tile,
        (0, TILE_HEIGHT - 34),
        (TILE_WIDTH - 1, TILE_HEIGHT - 1),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        tile,
        footer,
        (8, TILE_HEIGHT - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )
    return tile


def put_lines(
    tile: np.ndarray,
    lines: list[str],
    start_y: int = 30,
    line_height: int = 27,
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
            0.72 if index == 0 else 0.55,
            (0, 255, 255) if index == 0 else (220, 220, 220),
            2 if index == 0 else 1,
            cv2.LINE_AA,
        )


def make_status_tile(
    channel_states: dict[int, ChannelState],
    detector_pool: DetectorWorkerPool,
    model_path: str,
    stream_type: str,
    device: int | str,
    scheduler: str,
) -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    worker_stats = detector_pool.snapshots()
    channel_stats = [state.snapshot() for state in channel_states.values()]

    ready_workers = sum(item.ready and not item.failed for item in worker_stats)
    busy_workers = sum(item.busy for item in worker_stats)
    total_poses = sum(item.pose_count for item in channel_stats)
    total_processed_fps = sum(item.processed_fps for item in channel_stats)
    total_capture_fps = sum(item.capture_fps for item in channel_stats)

    lines = [
        "YOLO POSE ONLY",
        f"model: {Path(model_path).name}",
        f"device: {device} | stream: {stream_type}",
        f"scheduler: {scheduler}",
        (
            f"workers: {ready_workers}/{len(worker_stats)} ready | "
            f"busy: {busy_workers}"
        ),
        f"visible poses: {total_poses}",
        f"aggregate capture: {total_capture_fps:.1f} fps",
        f"aggregate processed: {total_processed_fps:.1f} fps",
        "",
        "Workers:",
    ]
    for item in worker_stats:
        status = (
            "FAILED" if item.failed
            else "BUSY" if item.busy
            else "READY" if item.ready
            else "STARTING"
        )
        lines.append(
            f"W{item.worker_id} {status} ch={list(item.channels)}"
        )
        lines.append(
            f"  last b{item.last_batch_size} {item.last_batch_ms:.1f}ms "
            f"avg {item.average_batch_ms:.1f}ms err {item.error_count}"
        )
    put_lines(tile, lines, start_y=30, line_height=25)
    return tile


def make_controls_tile(
    confidence: float,
    keypoint_confidence: float,
    image_size: int,
    batch_size: int,
    worker_count: int,
    frame_queue_size: int,
    batch_gather_ms: float,
    explicit_streams: bool,
) -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    lines = [
        "CONTROLS / CONFIG",
        "Q / Esc: quit",
        "S: save full mosaic snapshot",
        "",
        f"channels: {CHANNELS}",
        f"imgsz: {image_size}",
        f"pose confidence: {confidence:.2f}",
        f"keypoint confidence: {keypoint_confidence:.2f}",
        f"workers: {worker_count}",
        f"max batch/worker call: {batch_size}",
        f"capture queue/camera: {frame_queue_size}",
        f"batch gather: {batch_gather_ms:.1f} ms",
        f"CUDA streams: {'explicit' if explicit_streams else 'default'}",
        "",
        "Removed:",
        "- OSNet / Torchreid",
        "- local person tracking",
        "- global person identities",
        "- cross-camera handover",
        "- handover zones and event log",
        "",
        "Each feed now receives only YOLO pose inference.",
    ]
    put_lines(tile, lines, start_y=30, line_height=25)
    return tile


def build_mosaic(
    channel_states: dict[int, ChannelState],
    detector_pool: DetectorWorkerPool,
    model_path: str,
    stream_type: str,
    device: int | str,
    scheduler: str,
    confidence: float,
    keypoint_confidence: float,
    image_size: int,
    batch_size: int,
    worker_count: int,
    frame_queue_size: int,
    batch_gather_ms: float,
    explicit_streams: bool,
) -> np.ndarray:
    tiles = [
        make_channel_tile(channel_states[channel].snapshot())
        for channel in CHANNELS
    ]
    tiles.append(
        make_status_tile(
            channel_states,
            detector_pool,
            model_path,
            stream_type,
            device,
            scheduler,
        )
    )
    tiles.append(
        make_controls_tile(
            confidence,
            keypoint_confidence,
            image_size,
            batch_size,
            worker_count,
            frame_queue_size,
            batch_gather_ms,
            explicit_streams,
        )
    )

    row_count = math.ceil(len(tiles) / MOSAIC_COLUMNS)
    rows: list[np.ndarray] = []
    for row_index in range(row_count):
        start = row_index * MOSAIC_COLUMNS
        row_tiles = tiles[start:start + MOSAIC_COLUMNS]
        while len(row_tiles) < MOSAIC_COLUMNS:
            row_tiles.append(
                np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
            )
        rows.append(np.hstack(row_tiles))
    return np.vstack(rows)


# =============================================================================
# CLI and main
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pose-only multi-camera RTSP viewer with concurrent YOLO worker "
            "pool, batched inference, and a single mosaic window."
        )
    )
    parser.add_argument("--model", default=POSE_MODEL_PATH)
    parser.add_argument(
        "--stream-type",
        choices=("main", "sub"),
        default=DEFAULT_STREAM_TYPE,
    )
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument(
        "--conf",
        type=float,
        default=POSE_CONFIDENCE,
        help="YOLO person/pose detection confidence.",
    )
    parser.add_argument(
        "--keypoint-conf",
        type=float,
        default=KEYPOINT_CONFIDENCE,
        help="Minimum confidence for drawing a keypoint or skeleton edge.",
    )
    parser.add_argument(
        "--frame-queue-size",
        type=int,
        default=CAPTURE_FRAME_QUEUE_SIZE,
    )
    parser.add_argument(
        "--detector-batch-size",
        type=int,
        default=DETECTOR_BATCH_SIZE,
        help="Maximum frames in one YOLO call made by one worker.",
    )
    parser.add_argument(
        "--detector-workers",
        type=int,
        default=DETECTOR_WORKERS,
        help="Independent YOLO pose model instances.",
    )
    parser.add_argument(
        "--detector-result-queue-size",
        type=int,
        default=DETECTOR_RESULT_QUEUE_SIZE,
    )
    parser.add_argument(
        "--no-explicit-cuda-streams",
        action="store_true",
        help="Use the default CUDA stream instead of one stream per worker.",
    )
    parser.add_argument(
        "--batch-gather-ms",
        type=float,
        default=INFERENCE_BATCH_GATHER_SECONDS * 1000.0,
    )
    parser.add_argument(
        "--scheduler",
        choices=("all", "motion"),
        default=DEFAULT_SCHEDULER,
        help=(
            "all: every feed has equal priority; motion: active feeds run "
            "continuously while idle feeds receive heartbeat scans."
        ),
    )
    parser.add_argument(
        "--idle-scan-seconds",
        type=float,
        default=IDLE_CAMERA_SCAN_INTERVAL_SECONDS,
        help="Heartbeat interval for idle cameras when --scheduler motion.",
    )
    parser.add_argument(
        "--tracked-idle-scan-seconds",
        type=float,
        default=IDLE_CAMERA_SCAN_INTERVAL_SECONDS,
        help=(
            "Accepted for command compatibility with the ReID script; pose-only "
            "mode has no track state, so this value is not used."
        ),
    )
    parser.add_argument(
        "--active-min-interval",
        type=float,
        default=ACTIVE_CAMERA_MIN_INTERVAL_SECONDS,
    )
    parser.add_argument("--ui-wait-ms", type=int, default=UI_WAIT_MS)
    parser.add_argument(
        "--device",
        default="0" if torch.cuda.is_available() else "cpu",
        help="Ultralytics device, for example 0, 1, cpu, or cuda:0.",
    )
    parser.add_argument("--no-half", action="store_true")
    parser.add_argument(
        "--no-boxes",
        action="store_true",
        help="Draw skeletons/keypoints without person bounding boxes.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf must be in [0,1]")
    if not 0.0 <= args.keypoint_conf <= 1.0:
        raise ValueError("--keypoint-conf must be in [0,1]")
    if args.imgsz < 32:
        raise ValueError("--imgsz must be at least 32")
    if args.frame_queue_size < 1:
        raise ValueError("--frame-queue-size must be positive")
    if not 1 <= args.detector_batch_size <= len(CHANNELS):
        raise ValueError(
            f"--detector-batch-size must be in [1,{len(CHANNELS)}]"
        )
    if not 1 <= args.detector_workers <= len(CHANNELS):
        raise ValueError(
            f"--detector-workers must be in [1,{len(CHANNELS)}]"
        )
    if args.detector_result_queue_size < 1:
        raise ValueError("--detector-result-queue-size must be positive")
    if args.batch_gather_ms < 0.0:
        raise ValueError("--batch-gather-ms must be non-negative")
    if args.idle_scan_seconds <= 0.0:
        raise ValueError("--idle-scan-seconds must be positive")
    if args.active_min_interval < 0.0:
        raise ValueError("--active-min-interval must be non-negative")
    if args.ui_wait_ms < 1:
        raise ValueError("--ui-wait-ms must be positive")


def main() -> None:
    args = parse_args()
    validate_args(args)

    try:
        username = os.environ["CAMERA_LOGIN"]
        password = os.environ["CAMERA_PASSWORD"]
    except KeyError as error:
        raise RuntimeError(
            "Set CAMERA_LOGIN and CAMERA_PASSWORD before running the script."
        ) from error

    device = resolve_device(args.device)
    use_half = (
        not args.no_half
        and torch.cuda.is_available()
        and device != "cpu"
    )
    use_explicit_streams = not args.no_explicit_cuda_streams

    print(f"[CONFIG] channels={CHANNELS}")
    print(
        f"[CONFIG] pose_model={args.model} device={device} "
        f"half={use_half} imgsz={args.imgsz} conf={args.conf:.3f} "
        f"keypoint_conf={args.keypoint_conf:.3f}"
    )
    print(
        f"[CONFIG] workers={args.detector_workers} "
        f"batch={args.detector_batch_size} "
        f"frame_queue={args.frame_queue_size} "
        f"gather={args.batch_gather_ms:.1f}ms "
        f"streams={'explicit' if use_explicit_streams else 'default'}"
    )
    print(
        f"[CONFIG] scheduler={args.scheduler} "
        f"idle_scan={args.idle_scan_seconds:.3f}s "
        f"active_min={args.active_min_interval:.3f}s"
    )

    channel_states = {
        channel: ChannelState(
            channel,
            frame_queue_size=args.frame_queue_size,
        )
        for channel in CHANNELS
    }
    stop_event = threading.Event()
    detector_pool = DetectorWorkerPool(
        model_path=args.model,
        worker_count=args.detector_workers,
        worker_batch_size=args.detector_batch_size,
        image_size=args.imgsz,
        confidence=args.conf,
        keypoint_confidence=args.keypoint_conf,
        device=device,
        use_half=use_half,
        result_queue_size=args.detector_result_queue_size,
        use_explicit_cuda_streams=use_explicit_streams,
    )
    print(f"[CONFIG] worker_groups={detector_pool.channel_groups}")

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
    coordinator_thread = threading.Thread(
        target=inference_coordinator,
        args=(
            channel_states,
            stop_event,
            detector_pool,
            args.detector_batch_size,
            args.batch_gather_ms / 1000.0,
            args.scheduler,
            args.idle_scan_seconds,
            args.active_min_interval,
            args.keypoint_conf,
            not args.no_boxes,
        ),
        name="ConcurrentYOLOPoseCoordinator",
        daemon=True,
    )

    row_count = math.ceil((len(CHANNELS) + 2) / MOSAIC_COLUMNS)
    window_width = MOSAIC_COLUMNS * TILE_WIDTH
    window_height = row_count * TILE_HEIGHT
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, window_width, window_height)

    for thread in capture_threads:
        thread.start()
    detector_pool.start(stop_event)
    coordinator_thread.start()

    last_mosaic: Optional[np.ndarray] = None
    try:
        while not stop_event.is_set():
            mosaic = build_mosaic(
                channel_states=channel_states,
                detector_pool=detector_pool,
                model_path=args.model,
                stream_type=args.stream_type,
                device=device,
                scheduler=args.scheduler,
                confidence=args.conf,
                keypoint_confidence=args.keypoint_conf,
                image_size=args.imgsz,
                batch_size=args.detector_batch_size,
                worker_count=args.detector_workers,
                frame_queue_size=args.frame_queue_size,
                batch_gather_ms=args.batch_gather_ms,
                explicit_streams=(
                    use_explicit_streams
                    and detector_pool.cuda_index is not None
                ),
            )
            last_mosaic = mosaic
            cv2.imshow(WINDOW_TITLE, mosaic)

            # Also stop if the user closes the window through the title bar.
            try:
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                pass

            key = cv2.waitKeyEx(args.ui_wait_ms)
            if key < 0:
                continue
            ascii_key = key & 0xFF
            if ascii_key in (ord("q"), 27):
                break
            if ascii_key == ord("s") and last_mosaic is not None:
                SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                path = SNAPSHOT_DIR / f"multicam_pose_{timestamp}.jpg"
                ok = cv2.imwrite(str(path), last_mosaic)
                print(f"[SNAPSHOT] {'saved' if ok else 'failed'}: {path}")
    finally:
        print("[APP] stopping")
        stop_event.set()
        for thread in capture_threads:
            thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 0.5)
        coordinator_thread.join(timeout=3.0)
        detector_pool.join(timeout_per_worker=4.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
