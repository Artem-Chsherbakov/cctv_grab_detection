from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter, time
from typing import Optional
from urllib.parse import quote

# Configure OpenCV/FFmpeg before importing cv2.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp|stimeout;3000000"
)

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# =====================================================================
# Configuration
# =====================================================================

USERNAME = os.environ["CAMERA_LOGIN"]
PASSWORD = os.environ["CAMERA_PASSWORD"]

HOST = "192.168.3.11"
RTSP_PORT = 554

CHANNELS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    13, 14, 15, 16,
]

INITIAL_CHANNEL_INDEX = 0
INITIAL_STREAM_TYPE = "main"

GENERAL_MODEL_PATH = "yolo11m.pt"
POSE_MODEL_PATH = "yolo11m-pose.pt"
EVENT_MODEL_PATH = "yolo11m.pt"

CONFIDENCE_THRESHOLD = 0.40
IMAGE_SIZE = 512
MAX_DETECTIONS = 100
GENERAL_CLASSES: Optional[list[int]] = None
PERSON_CLASS_ID = 0

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()

WINDOW_TITLE = "YOLO11 NVR Viewer + Line Events (Batched GPU)"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

OPEN_TIMEOUT_MS = 3000
READ_TIMEOUT_MS = 1500

LINES_FILE = Path("channel_lines.json")
EVENT_OUTPUT_DIR = Path("events")
EVENT_COOLDOWN_SECONDS = 10.0
EVENT_STREAM_TYPE = "sub"  # cheaper for parallel background monitoring
EVENT_FRAME_INTERVAL_SECONDS = 0.10
EVENT_BATCH_MAX_SIZE = 8
EVENT_BATCH_COLLECT_TIMEOUT_SECONDS = 0.02
LINE_TOUCH_DISTANCE_NORM = 0.012
LINE_ERASE_DISTANCE_PX = 18

# Foreground inference and the batched event worker share one GPU. The lock
# serializes CUDA calls between them; event channels batch inside that lock.
GPU_INFERENCE_LOCK = threading.Lock()

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


# =====================================================================
# Data structures
# =====================================================================

@dataclass
class FramePacket:
    image: np.ndarray
    frame_id: int
    stream_version: int
    channel: int
    stream_type: str
    captured_at: float


@dataclass
class OutputPacket:
    image: np.ndarray
    source_frame_id: int
    stream_version: int
    channel: int
    stream_type: str
    pose_enabled: bool
    object_count: int
    pose_count: int
    inference_fps: float
    inference_ms: float
    completed_at: float


@dataclass
class EventFramePacket:
    channel: int
    frame: np.ndarray
    lines: list[LineNorm]
    captured_at: float


LineNorm = tuple[float, float, float, float]


# =====================================================================
# Persistent per-channel line storage
# =====================================================================

class LineStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()
        self._lines: dict[int, list[LineNorm]] = {}
        self.load()

    @staticmethod
    def _clamp(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    def load(self) -> None:
        with self.lock:
            if not self.path.exists():
                self._lines = {}
                return

            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                loaded: dict[int, list[LineNorm]] = {}

                for channel_text, entries in raw.items():
                    channel = int(channel_text)
                    parsed: list[LineNorm] = []

                    for entry in entries:
                        if not isinstance(entry, list) or len(entry) != 4:
                            continue
                        x1, y1, x2, y2 = map(self._clamp, entry)
                        parsed.append((x1, y1, x2, y2))

                    if parsed:
                        loaded[channel] = parsed

                self._lines = loaded
                print(f"Loaded lines for channels: {sorted(self._lines)}")
            except Exception as error:
                print(f"Could not load {self.path}: {error}")
                self._lines = {}

    def save(self) -> None:
        with self.lock:
            serializable = {
                str(channel): [list(line) for line in lines]
                for channel, lines in self._lines.items()
                if lines
            }
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(serializable, indent=2),
                encoding="utf-8",
            )
            temporary.replace(self.path)

    def get(self, channel: int) -> list[LineNorm]:
        with self.lock:
            return list(self._lines.get(channel, []))

    def channels_with_lines(self) -> list[int]:
        with self.lock:
            return sorted(
                channel for channel, lines in self._lines.items() if lines
            )

    def add(self, channel: int, line: LineNorm) -> None:
        with self.lock:
            self._lines.setdefault(channel, []).append(line)
            self.save()

    def clear(self, channel: int) -> None:
        with self.lock:
            self._lines.pop(channel, None)
            self.save()

    def remove_nearest(
        self,
        channel: int,
        point_px: tuple[int, int],
        display_size: tuple[int, int],
        max_distance_px: float,
    ) -> bool:
        with self.lock:
            lines = self._lines.get(channel, [])
            if not lines:
                return False

            width, height = display_size
            best_index = -1
            best_distance = float("inf")

            for index, line in enumerate(lines):
                x1, y1, x2, y2 = line
                start = (x1 * width, y1 * height)
                end = (x2 * width, y2 * height)
                distance = point_to_segment_distance(point_px, start, end)

                if distance < best_distance:
                    best_distance = distance
                    best_index = index

            if best_index < 0 or best_distance > max_distance_px:
                return False

            del lines[best_index]
            if not lines:
                self._lines.pop(channel, None)
            self.save()
            return True


# =====================================================================
# Foreground viewer shared state
# =====================================================================

class SharedState:
    def __init__(self) -> None:
        self.control_lock = threading.Lock()
        self.frame_lock = threading.Lock()
        self.output_lock = threading.Lock()
        self.status_lock = threading.Lock()

        self.channel_index = INITIAL_CHANNEL_INDEX
        self.stream_type = INITIAL_STREAM_TYPE
        self.stream_version = 0
        self.pose_enabled = False

        self.frame_id = 0
        self.latest_frame: Optional[FramePacket] = None
        self.latest_output: Optional[OutputPacket] = None
        self.capture_status = "Starting"

    def get_control(self) -> tuple[int, int, str, bool]:
        with self.control_lock:
            return (
                self.stream_version,
                self.channel_index,
                self.stream_type,
                self.pose_enabled,
            )

    def get_stream_version(self) -> int:
        with self.control_lock:
            return self.stream_version

    def get_pose_enabled(self) -> bool:
        with self.control_lock:
            return self.pose_enabled

    def toggle_pose(self) -> bool:
        with self.control_lock:
            self.pose_enabled = not self.pose_enabled
            enabled = self.pose_enabled
        with self.output_lock:
            self.latest_output = None
        return enabled

    def request_channel_index(self, channel_index: int) -> None:
        channel_index %= len(CHANNELS)
        with self.control_lock:
            if channel_index == self.channel_index:
                return
            self.channel_index = channel_index
            self.stream_version += 1
        self.clear_media()

    def request_stream_type(self, stream_type: str) -> None:
        if stream_type not in {"main", "sub"}:
            raise ValueError(f"Unsupported stream type: {stream_type}")
        with self.control_lock:
            if stream_type == self.stream_type:
                return
            self.stream_type = stream_type
            self.stream_version += 1
        self.clear_media()

    def clear_media(self) -> None:
        with self.frame_lock:
            self.latest_frame = None
        with self.output_lock:
            self.latest_output = None

    def set_frame(
        self,
        image: np.ndarray,
        stream_version: int,
        channel: int,
        stream_type: str,
    ) -> None:
        with self.frame_lock:
            self.frame_id += 1
            self.latest_frame = FramePacket(
                image=image,
                frame_id=self.frame_id,
                stream_version=stream_version,
                channel=channel,
                stream_type=stream_type,
                captured_at=perf_counter(),
            )

    def get_latest_frame(
        self,
        last_frame_id: Optional[int] = None,
    ) -> Optional[FramePacket]:
        with self.frame_lock:
            packet = self.latest_frame
            if packet is None:
                return None
            if last_frame_id is not None and packet.frame_id == last_frame_id:
                return None
            return FramePacket(
                image=packet.image.copy(),
                frame_id=packet.frame_id,
                stream_version=packet.stream_version,
                channel=packet.channel,
                stream_type=packet.stream_type,
                captured_at=packet.captured_at,
            )

    def set_output(self, packet: OutputPacket) -> None:
        with self.output_lock:
            self.latest_output = packet

    def get_latest_output(self) -> Optional[OutputPacket]:
        with self.output_lock:
            packet = self.latest_output
            if packet is None:
                return None
            return OutputPacket(
                image=packet.image.copy(),
                source_frame_id=packet.source_frame_id,
                stream_version=packet.stream_version,
                channel=packet.channel,
                stream_type=packet.stream_type,
                pose_enabled=packet.pose_enabled,
                object_count=packet.object_count,
                pose_count=packet.pose_count,
                inference_fps=packet.inference_fps,
                inference_ms=packet.inference_ms,
                completed_at=packet.completed_at,
            )

    def set_capture_status(self, status: str) -> None:
        with self.status_lock:
            self.capture_status = status

    def get_capture_status(self) -> str:
        with self.status_lock:
            return self.capture_status


# =====================================================================
# Event frame queue for batched GPU inference
# =====================================================================

class EventFrameQueue:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._pending: list[EventFramePacket] = []

    def put(self, packet: EventFramePacket) -> None:
        with self._not_empty:
            self._pending.append(packet)
            self._not_empty.notify()

    def collect_batch(
        self,
        max_size: int,
        max_wait_seconds: float,
    ) -> list[EventFramePacket]:
        with self._not_empty:
            if not self._pending:
                self._not_empty.wait(timeout=max_wait_seconds)
            if not self._pending:
                return []
            batch = self._pending[:max_size]
            del self._pending[:max_size]
        return batch


# =====================================================================
# Geometry helpers
# =====================================================================

def point_to_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    px, py = point
    x1, y1 = start
    x2, y2 = end
    dx = x2 - x1
    dy = y2 - y1

    if dx == 0 and dy == 0:
        return math.hypot(px - x1, py - y1)

    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    nearest_x = x1 + t * dx
    nearest_y = y1 + t * dy
    return math.hypot(px - nearest_x, py - nearest_y)


def normalized_line_to_pixels(
    line: LineNorm,
    width: int,
    height: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    x1, y1, x2, y2 = line
    return (
        (int(round(x1 * width)), int(round(y1 * height))),
        (int(round(x2 * width)), int(round(y2 * height))),
    )


def person_center_touches_any_line(
    center_px: tuple[float, float],
    lines: list[LineNorm],
    width: int,
    height: int,
) -> bool:
    threshold_px = LINE_TOUCH_DISTANCE_NORM * math.hypot(width, height)

    for line in lines:
        start, end = normalized_line_to_pixels(line, width, height)
        if point_to_segment_distance(center_px, start, end) <= threshold_px:
            return True
    return False


def draw_saved_lines(
    image: np.ndarray,
    lines: list[LineNorm],
    active_start: Optional[tuple[int, int]] = None,
    active_end: Optional[tuple[int, int]] = None,
) -> None:
    height, width = image.shape[:2]

    for index, line in enumerate(lines, start=1):
        start, end = normalized_line_to_pixels(line, width, height)
        cv2.line(image, start, end, (0, 165, 255), 3, cv2.LINE_AA)
        midpoint = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
        cv2.putText(
            image,
            str(index),
            midpoint,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )

    if active_start is not None and active_end is not None:
        cv2.line(
            image,
            active_start,
            active_end,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )


# =====================================================================
# RTSP helpers
# =====================================================================

def build_rtsp_url(channel: int, stream_type: str) -> str:
    encoded_username = quote(USERNAME, safe="")
    encoded_password = quote(PASSWORD, safe="")
    return (
        f"rtsp://{encoded_username}:{encoded_password}"
        f"@{HOST}:{RTSP_PORT}/"
        f"?chID={channel}&streamType={stream_type}&linkType=tcp"
    )


def open_stream(channel: int, stream_type: str) -> cv2.VideoCapture:
    url = build_rtsp_url(channel, stream_type)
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


# =====================================================================
# Foreground capture and dual-model inference
# =====================================================================

def capture_worker(state: SharedState, stop_event: threading.Event) -> None:
    capture: Optional[cv2.VideoCapture] = None
    active_version = -1

    try:
        while not stop_event.is_set():
            version, channel_index, stream_type, _ = state.get_control()
            channel = CHANNELS[channel_index]

            if (
                capture is None
                or version != active_version
                or not capture.isOpened()
            ):
                if capture is not None:
                    capture.release()

                state.set_capture_status(
                    f"Connecting to channel {channel} ({stream_type})"
                )
                capture = open_stream(channel, stream_type)
                active_version = version

                if not capture.isOpened():
                    state.set_capture_status(f"Channel {channel} unavailable")
                    capture.release()
                    capture = None
                    stop_event.wait(0.5)
                    continue

                state.set_capture_status(f"Connected to channel {channel}")

            ok, frame = capture.read()
            if state.get_stream_version() != active_version:
                continue

            if not ok or frame is None:
                state.set_capture_status(
                    f"Frame read failed on channel {channel}; reconnecting"
                )
                capture.release()
                capture = None
                stop_event.wait(0.2)
                continue

            state.set_frame(frame, active_version, channel, stream_type)
    finally:
        if capture is not None:
            capture.release()


def inference_worker(
    state: SharedState,
    stop_event: threading.Event,
    general_model: YOLO,
    pose_model: YOLO,
) -> None:
    last_frame_id = -1
    general_args = {
        "conf": CONFIDENCE_THRESHOLD,
        "imgsz": IMAGE_SIZE,
        "device": DEVICE,
        "half": USE_HALF,
        "max_det": MAX_DETECTIONS,
        "verbose": False,
    }
    if GENERAL_CLASSES is not None:
        general_args["classes"] = GENERAL_CLASSES

    while not stop_event.is_set():
        frame_packet = state.get_latest_frame(last_frame_id)
        if frame_packet is None:
            stop_event.wait(0.005)
            continue

        last_frame_id = frame_packet.frame_id
        pose_enabled = state.get_pose_enabled()
        started = perf_counter()

        try:
            with GPU_INFERENCE_LOCK:
                general_result = general_model.predict(
                    source=frame_packet.image,
                    **general_args,
                )[0]

                annotated = general_result.plot()
                object_count = len(general_result.boxes)
                pose_count = 0

                if pose_enabled:
                    pose_result = pose_model.predict(
                        source=frame_packet.image,
                        conf=CONFIDENCE_THRESHOLD,
                        imgsz=IMAGE_SIZE,
                        device=DEVICE,
                        half=USE_HALF,
                        max_det=MAX_DETECTIONS,
                        verbose=False,
                    )[0]
                    pose_count = len(pose_result.boxes)
                    annotated = pose_result.plot(
                        img=annotated,
                        boxes=False,
                        labels=False,
                        conf=False,
                        kpt_line=True,
                        kpt_radius=3,
                        line_width=2,
                    )
        except Exception as error:
            print(f"Foreground inference error: {error}")
            stop_event.wait(0.05)
            continue

        elapsed = perf_counter() - started
        if state.get_stream_version() != frame_packet.stream_version:
            continue
        if state.get_pose_enabled() != pose_enabled:
            continue

        state.set_output(
            OutputPacket(
                image=annotated,
                source_frame_id=frame_packet.frame_id,
                stream_version=frame_packet.stream_version,
                channel=frame_packet.channel,
                stream_type=frame_packet.stream_type,
                pose_enabled=pose_enabled,
                object_count=object_count,
                pose_count=pose_count,
                inference_fps=(1.0 / elapsed if elapsed > 0 else 0.0),
                inference_ms=elapsed * 1000.0,
                completed_at=perf_counter(),
            )
        )


# =====================================================================
# Background event monitoring (batched GPU)
# =====================================================================

def save_event_image(
    frame: np.ndarray,
    channel: int,
    people_count: int,
    touching_centers: list[tuple[int, int]],
    lines: list[LineNorm],
) -> Path:
    EVENT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    annotated = frame.copy()
    height, width = annotated.shape[:2]

    for line in lines:
        start, end = normalized_line_to_pixels(line, width, height)
        cv2.line(annotated, start, end, (0, 165, 255), 3, cv2.LINE_AA)

    for center in touching_centers:
        cv2.circle(annotated, center, 10, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(annotated, center, 16, (255, 255, 255), 2, cv2.LINE_AA)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")[:-3]
    filename = f"ch{channel:02d}_{stamp}_people{people_count}.jpg"
    path = EVENT_OUTPUT_DIR / filename

    if not cv2.imwrite(str(path), annotated):
        raise OSError(f"cv2.imwrite failed for {path}")
    return path


def process_event_detection(
    packet: EventFramePacket,
    result,
    last_event_at: dict[int, float],
) -> None:
    boxes = result.boxes
    people_count = len(boxes)
    if people_count == 0:
        return

    height, width = packet.frame.shape[:2]
    touching_centers: list[tuple[int, int]] = []

    for xyxy in boxes.xyxy.detach().cpu().numpy():
        x1, y1, x2, y2 = map(float, xyxy[:4])
        center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        if person_center_touches_any_line(
            center,
            packet.lines,
            width,
            height,
        ):
            touching_centers.append(
                (int(round(center[0])), int(round(center[1])))
            )

    if not touching_centers:
        return

    now = packet.captured_at
    channel_last_event = last_event_at.get(packet.channel, 0.0)
    if now - channel_last_event < EVENT_COOLDOWN_SECONDS:
        return

    try:
        path = save_event_image(
            packet.frame,
            packet.channel,
            people_count,
            touching_centers,
            packet.lines,
        )
        last_event_at[packet.channel] = now
        print(
            f"[event] Channel {packet.channel}: "
            f"{len(touching_centers)} crossing center(s), "
            f"{people_count} people -> {path}"
        )
    except Exception as error:
        print(f"[event] Save failed on channel {packet.channel}: {error}")


def event_channel_capture_worker(
    channel: int,
    line_store: LineStore,
    frame_queue: EventFrameQueue,
    stop_event: threading.Event,
) -> None:
    capture: Optional[cv2.VideoCapture] = None
    last_processed_at = 0.0

    try:
        while not stop_event.is_set():
            lines = line_store.get(channel)
            if not lines:
                break

            if capture is None or not capture.isOpened():
                if capture is not None:
                    capture.release()
                print(f"[event] Opening channel {channel} ({EVENT_STREAM_TYPE})")
                capture = open_stream(channel, EVENT_STREAM_TYPE)
                if not capture.isOpened():
                    print(f"[event] Channel {channel} unavailable")
                    capture.release()
                    capture = None
                    stop_event.wait(1.0)
                    continue

            ok, frame = capture.read()
            if not ok or frame is None:
                print(f"[event] Read failed on channel {channel}; reconnecting")
                capture.release()
                capture = None
                stop_event.wait(0.3)
                continue

            now = time()
            if now - last_processed_at < EVENT_FRAME_INTERVAL_SECONDS:
                continue
            last_processed_at = now

            frame_queue.put(
                EventFramePacket(
                    channel=channel,
                    frame=frame.copy(),
                    lines=lines,
                    captured_at=now,
                )
            )
    finally:
        if capture is not None:
            capture.release()
        print(f"[event] Capture worker stopped for channel {channel}")


def event_batch_inference_worker(
    frame_queue: EventFrameQueue,
    event_model: YOLO,
    stop_event: threading.Event,
) -> None:
    last_event_at: dict[int, float] = {}

    while not stop_event.is_set():
        batch = frame_queue.collect_batch(
            EVENT_BATCH_MAX_SIZE,
            EVENT_BATCH_COLLECT_TIMEOUT_SECONDS,
        )
        if not batch:
            continue

        frames = [packet.frame for packet in batch]
        started = perf_counter()

        try:
            with GPU_INFERENCE_LOCK:
                results = event_model.predict(
                    source=frames,
                    classes=[PERSON_CLASS_ID],
                    conf=CONFIDENCE_THRESHOLD,
                    imgsz=IMAGE_SIZE,
                    device=DEVICE,
                    half=USE_HALF,
                    max_det=MAX_DETECTIONS,
                    verbose=False,
                )
        except Exception as error:
            print(f"[event] Batch inference error ({len(batch)} frames): {error}")
            stop_event.wait(0.1)
            continue

        elapsed_ms = (perf_counter() - started) * 1000.0
        channels = [packet.channel for packet in batch]
        print(
            f"[event] Batch inference: {len(batch)} frame(s) "
            f"ch={channels} ({elapsed_ms:.1f} ms)"
        )

        for packet, result in zip(batch, results):
            process_event_detection(packet, result, last_event_at)


def event_manager_worker(
    line_store: LineStore,
    event_model: YOLO,
    stop_event: threading.Event,
) -> None:
    frame_queue = EventFrameQueue()
    capture_workers: dict[int, tuple[threading.Thread, threading.Event]] = {}

    batch_thread = threading.Thread(
        target=event_batch_inference_worker,
        args=(frame_queue, event_model, stop_event),
        name="EventBatchInference",
        daemon=True,
    )
    batch_thread.start()

    try:
        while not stop_event.is_set():
            desired = set(line_store.channels_with_lines())

            for channel in list(capture_workers):
                thread, local_stop = capture_workers[channel]
                if channel not in desired or not thread.is_alive():
                    local_stop.set()
                    thread.join(timeout=2.0)
                    capture_workers.pop(channel, None)

            for channel in sorted(desired):
                if channel in capture_workers:
                    continue

                local_stop = threading.Event()
                combined_stop = CombinedEvent(stop_event, local_stop)
                thread = threading.Thread(
                    target=event_channel_capture_worker,
                    args=(channel, line_store, frame_queue, combined_stop),
                    name=f"EventCapture-{channel}",
                    daemon=True,
                )
                capture_workers[channel] = (thread, local_stop)
                thread.start()

            stop_event.wait(0.5)
    finally:
        for thread, local_stop in capture_workers.values():
            local_stop.set()
        for thread, _ in capture_workers.values():
            thread.join(timeout=2.0)
        batch_thread.join(timeout=3.0)


class CombinedEvent:
    """Small adapter exposing Event-like is_set()/wait() for two events."""

    def __init__(self, first: threading.Event, second: threading.Event) -> None:
        self.first = first
        self.second = second

    def is_set(self) -> bool:
        return self.first.is_set() or self.second.is_set()

    def wait(self, timeout: float) -> bool:
        if self.is_set():
            return True
        self.first.wait(min(timeout, 0.05))
        remaining = max(0.0, timeout - 0.05)
        if remaining:
            self.second.wait(remaining)
        return self.is_set()


# =====================================================================
# UI and mouse editor
# =====================================================================

class LineEditor:
    def __init__(self, line_store: LineStore, state: SharedState) -> None:
        self.line_store = line_store
        self.state = state
        self.lock = threading.Lock()
        self.drawing = False
        self.start: Optional[tuple[int, int]] = None
        self.current: Optional[tuple[int, int]] = None

    @staticmethod
    def _clip_point(x: int, y: int) -> tuple[int, int]:
        return (
            max(0, min(WINDOW_WIDTH - 1, x)),
            max(0, min(WINDOW_HEIGHT - 1, y)),
        )

    def mouse_callback(self, event: int, x: int, y: int, flags: int, param) -> None:
        del flags, param
        point = self._clip_point(x, y)
        _, channel_index, _, _ = self.state.get_control()
        channel = CHANNELS[channel_index]

        with self.lock:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.drawing = True
                self.start = point
                self.current = point

            elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
                self.current = point

            elif event == cv2.EVENT_LBUTTONUP and self.drawing:
                end = point
                start = self.start
                self.drawing = False
                self.start = None
                self.current = None

                if start is None:
                    return
                if math.hypot(end[0] - start[0], end[1] - start[1]) < 8:
                    return

                line: LineNorm = (
                    start[0] / WINDOW_WIDTH,
                    start[1] / WINDOW_HEIGHT,
                    end[0] / WINDOW_WIDTH,
                    end[1] / WINDOW_HEIGHT,
                )
                self.line_store.add(channel, line)
                print(f"Added line to channel {channel}: {line}")

            elif event == cv2.EVENT_RBUTTONDOWN:
                removed = self.line_store.remove_nearest(
                    channel,
                    point,
                    (WINDOW_WIDTH, WINDOW_HEIGHT),
                    LINE_ERASE_DISTANCE_PX,
                )
                if removed:
                    print(f"Removed nearest line from channel {channel}")

    def preview(self) -> tuple[Optional[tuple[int, int]], Optional[tuple[int, int]]]:
        with self.lock:
            return self.start, self.current

    def cancel(self) -> None:
        with self.lock:
            self.drawing = False
            self.start = None
            self.current = None


def make_placeholder() -> np.ndarray:
    return np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)


def prepare_display_frame(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, (WINDOW_WIDTH, WINDOW_HEIGHT))


def draw_ui(
    display: np.ndarray,
    state: SharedState,
    channel_input: str,
    output_packet: Optional[OutputPacket],
    displaying_raw_frame: bool,
    line_store: LineStore,
    editor: LineEditor,
) -> np.ndarray:
    _, channel_index, stream_type, pose_enabled = state.get_control()
    channel = CHANNELS[channel_index]

    lines = line_store.get(channel)
    active_start, active_end = editor.preview()
    draw_saved_lines(display, lines, active_start, active_end)

    cv2.rectangle(display, (0, 0), (WINDOW_WIDTH, 132), (0, 0, 0), -1)
    cv2.putText(
        display,
        (
            f"Channel: {channel} ({channel_index + 1}/{len(CHANNELS)}) | "
            f"Stream: {stream_type} | Pose: {'ON' if pose_enabled else 'OFF'} | "
            f"Lines: {len(lines)} | Event batch: {EVENT_BATCH_MAX_SIZE}"
        ),
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        display,
        state.get_capture_status(),
        (15, 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if output_packet is not None and not displaying_raw_frame:
        text = (
            f"Inference: {output_packet.inference_fps:.1f} FPS "
            f"({output_packet.inference_ms:.1f} ms) | "
            f"Objects: {output_packet.object_count}"
        )
        if pose_enabled:
            text += f" | Poses: {output_packet.pose_count}"
    else:
        text = "Inference pending - displaying latest raw frame"

    cv2.putText(
        display,
        text,
        (15, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    if channel_input:
        cv2.putText(
            display,
            f"Go to channel: {channel_input}",
            (15, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.rectangle(
        display,
        (0, WINDOW_HEIGHT - 48),
        (WINDOW_WIDTH, WINDOW_HEIGHT),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        display,
        (
            "LMB drag: draw | RMB: erase nearest | `: clear channel | "
            "N/P: channel | X: pose | M/S: stream | digits+Enter | Q: quit"
        ),
        (15, WINDOW_HEIGHT - 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.49,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return display


# =====================================================================
# Main
# =====================================================================

def main() -> None:
    print(f"YOLO device: {DEVICE}")
    print(f"FP16 enabled: {USE_HALF}")
    print(
        f"Event batching: max_size={EVENT_BATCH_MAX_SIZE}, "
        f"collect_timeout={EVENT_BATCH_COLLECT_TIMEOUT_SECONDS}s"
    )
    print("Loading foreground and background models...")

    general_model = YOLO(GENERAL_MODEL_PATH)
    pose_model = YOLO(POSE_MODEL_PATH)
    event_model = YOLO(EVENT_MODEL_PATH)

    print("Models loaded")
    print(f"Lines file: {LINES_FILE.resolve()}")
    print(f"Event output: {EVENT_OUTPUT_DIR.resolve()}")

    line_store = LineStore(LINES_FILE)
    state = SharedState()
    stop_event = threading.Event()
    editor = LineEditor(line_store, state)

    capture_thread = threading.Thread(
        target=capture_worker,
        args=(state, stop_event),
        name="ForegroundCapture",
        daemon=True,
    )
    inference_thread = threading.Thread(
        target=inference_worker,
        args=(state, stop_event, general_model, pose_model),
        name="ForegroundInference",
        daemon=True,
    )
    event_manager_thread = threading.Thread(
        target=event_manager_worker,
        args=(line_store, event_model, stop_event),
        name="EventManager",
        daemon=True,
    )

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW_TITLE, editor.mouse_callback)

    capture_thread.start()
    inference_thread.start()
    event_manager_thread.start()

    channel_input = ""

    try:
        while not stop_event.is_set():
            version, channel_index, stream_type, pose_enabled = state.get_control()
            channel = CHANNELS[channel_index]

            output_packet = state.get_latest_output()
            output_is_current = (
                output_packet is not None
                and output_packet.stream_version == version
                and output_packet.channel == channel
                and output_packet.stream_type == stream_type
                and output_packet.pose_enabled == pose_enabled
            )

            displaying_raw = False
            if output_is_current:
                source_frame = output_packet.image
            else:
                raw_packet = state.get_latest_frame()
                raw_is_current = (
                    raw_packet is not None
                    and raw_packet.stream_version == version
                    and raw_packet.channel == channel
                    and raw_packet.stream_type == stream_type
                )
                if raw_is_current:
                    source_frame = raw_packet.image
                else:
                    source_frame = make_placeholder()
                displaying_raw = True

            display = prepare_display_frame(source_frame)
            display = draw_ui(
                display,
                state,
                channel_input,
                output_packet if output_is_current else None,
                displaying_raw,
                line_store,
                editor,
            )
            cv2.imshow(WINDOW_TITLE, display)

            key = cv2.waitKeyEx(10)
            if key < 0:
                continue
            ascii_key = key & 0xFF

            if ascii_key in (ord("q"), 27):
                break
            elif ascii_key == ord("x"):
                enabled = state.toggle_pose()
                print("Pose mode:", "enabled" if enabled else "disabled")
            elif ascii_key == ord("n"):
                _, index, _, _ = state.get_control()
                editor.cancel()
                state.request_channel_index(index + 1)
                channel_input = ""
            elif ascii_key == ord("p"):
                _, index, _, _ = state.get_control()
                editor.cancel()
                state.request_channel_index(index - 1)
                channel_input = ""
            elif ascii_key == ord("m"):
                state.request_stream_type("main")
            elif ascii_key == ord("s"):
                state.request_stream_type("sub")
            elif ascii_key == ord("`"):
                line_store.clear(channel)
                editor.cancel()
                print(f"Cleared all lines for channel {channel}")
            elif ord("0") <= ascii_key <= ord("9"):
                channel_input = (channel_input + chr(ascii_key))[-2:]
            elif ascii_key in (8, 127):
                channel_input = channel_input[:-1]
            elif ascii_key in (10, 13):
                if not channel_input:
                    continue
                requested_channel = int(channel_input)
                channel_input = ""
                if requested_channel not in CHANNELS:
                    print(
                        f"Channel {requested_channel} is unavailable. "
                        f"Configured channels: {CHANNELS}"
                    )
                    continue
                editor.cancel()
                state.request_channel_index(CHANNELS.index(requested_channel))
    finally:
        print("Stopping viewer and event workers...")
        stop_event.set()
        capture_thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 1.0)
        inference_thread.join(timeout=3.0)
        event_manager_thread.join(timeout=4.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
