"""
Single-camera object grab and zone tracker.

Assumptions
-----------
- One person is visible.
- At most one relevant instance exists for each configured target class.
- The camera is fixed.
- A detected object centre is always preferred over an inferred palm position.
- If an object is missing for several frames while a palm remains visible, the
  object is assumed to be held by the palm nearest to its last detected centre.

Controls
--------
1                  Select INITIAL zone drawing mode
2                  Select SORT zone drawing mode
3                  Select STEAL zone drawing mode
Left mouse drag    Draw/replace the selected rectangle
Right mouse click  Delete the selected rectangle
`                  Delete all rectangles
R                  Reset all object states
S                  Save current annotated frame
P                  Pause/resume
H                  Print controls
Q / Esc            Quit

Zones are saved in normalized coordinates to ZONES_FILE and persist across runs.
An annotated rolling video buffer is saved whenever an object enters the STEAL
zone. Each saved clip contains approximately 10 seconds before the event and
1 second after it, subject to a 5-second recording cooldown.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000",
)

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from urllib.parse import quote


# =============================================================================
# Configuration
# =============================================================================



def build_rtsp_url(channel: int, stream_type: str) -> str:
    # Percent-encode credentials in case they contain characters such as
    # @, :, /, ?, or &.
    encoded_username = quote(USERNAME, safe="")
    encoded_password = quote(PASSWORD, safe="")

    return (
        f"rtsp://{encoded_username}:{encoded_password}"
        f"@{HOST}:{RTSP_PORT}/"
        f"?chID={channel}"
        f"&streamType={stream_type}"
        f"&linkType=tcp"
    )


USERNAME = os.environ["CAMERA_LOGIN"]
PASSWORD = os.environ["CAMERA_PASSWORD"]

HOST = "192.168.3.11"
RTSP_PORT = 554

CHANNEL = 13

# rtsp://10.31.108.21:8080/h264.sdp
# rtsp://192.168.3.166:8080/h264.sdp

STREAM_URL = build_rtsp_url(CHANNEL, "main")
#STREAM_URL = "rtsp://10.31.108.21:8080/h264.sdp"

DETECTOR_MODEL_PATH = "yolo11m.pt"
POSE_MODEL_PATH = "yolo11m-pose.pt"

# Add or remove names here. Each class is tracked independently, but only the
# highest-confidence instance of each class is retained in a frame.
TARGET_CLASS_NAMES = ["mouse"]

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()

DETECTION_CONFIDENCE = 0.18
POSE_CONFIDENCE = 0.30
MIN_KEYPOINT_CONFIDENCE = 0.30
IMAGE_SIZE = 960
MAX_DETECTIONS = 100

# The palm proxy is projected beyond the wrist in the elbow -> wrist direction.
PALM_EXTENSION_FOREARM = 0.42

# A visible object is considered grabbed when the nearest palm is within this
# fraction of the detected person's bounding-box height. A minimum pixel radius
# protects very small/cropped person detections.
PALM_VICINITY_PERSON_HEIGHT = 0.10
MIN_PALM_VICINITY_PIXELS = 35.0

# If an object is not detected for this many consecutive inference frames while
# a palm remains visible, infer that it is held by the nearest palm.
MISSING_FRAMES_TO_GRAB = 4

# State expiry when both object and palms are unavailable.
LOST_STATE_TIMEOUT_SECONDS = 2.0

# Console output controls.
STATUS_PRINT_INTERVAL_SECONDS = 0.50
ZONE_EVENT_COOLDOWN_SECONDS = 2.0

WINDOW_TITLE = "YOLO11 Grab + Zone Tracker"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
OPEN_TIMEOUT_MS = 5000
READ_TIMEOUT_MS = 2000

ZONES_FILE = Path("grab_zones.json")
SNAPSHOT_DIR = Path("grab_zone_snapshots")
JPEG_QUALITY = 94

# Rolling event-video recording. Frames are sampled and JPEG-compressed in
# memory to avoid keeping hundreds of full-resolution raw frames. When any
# tracked class enters the STEAL zone, the most recent buffer is written to MP4.
VIDEO_BUFFER_SECONDS = 10.0
POST_EVENT_SECONDS = 1.0
VIDEO_BUFFER_FPS = 10.0
VIDEO_BUFFER_JPEG_QUALITY = 82
STEAL_VIDEO_COOLDOWN_SECONDS = 5.0
EVENT_VIDEO_DIR = Path("grab_zone_event_videos")
EVENT_VIDEO_CODEC = "mp4v"

# COCO pose keypoints.
LEFT_ELBOW_INDEX = 7
RIGHT_ELBOW_INDEX = 8
LEFT_WRIST_INDEX = 9
RIGHT_WRIST_INDEX = 10

ZONE_NAMES = ("initial", "sort", "steal")
ZONE_COLORS = {
    "initial": (0, 220, 255),
    "sort": (0, 200, 0),
    "steal": (0, 0, 255),
}

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


# =============================================================================
# Types and state
# =============================================================================

Point = tuple[float, float]
Box = tuple[float, float, float, float]
NormRect = tuple[float, float, float, float]


@dataclass
class PalmObservation:
    side: str
    elbow: Point
    wrist: Point
    palm: Point
    confidence: float


@dataclass
class ObjectObservation:
    class_id: int
    class_name: str
    confidence: float
    box: Box
    center: Point


@dataclass
class ObjectTrackState:
    class_id: int
    class_name: str

    detected: bool = False
    confidence: float = 0.0
    box: Optional[Box] = None
    detected_center: Optional[Point] = None
    effective_center: Optional[Point] = None
    last_detected_center: Optional[Point] = None
    last_detected_at: Optional[float] = None

    missing_frames: int = 0
    grabbed: bool = False
    grab_reason: str = "not_grabbed"
    associated_palm_side: Optional[str] = None
    palm_distance: Optional[float] = None

    current_zone: str = "outside"
    previous_zone: str = "outside"
    last_zone_event_at: dict[str, float] = field(default_factory=dict)
    last_status_signature: str = ""

    def reset_runtime(self) -> None:
        self.detected = False
        self.confidence = 0.0
        self.box = None
        self.detected_center = None
        self.effective_center = None
        self.last_detected_center = None
        self.last_detected_at = None
        self.missing_frames = 0
        self.grabbed = False
        self.grab_reason = "not_grabbed"
        self.associated_palm_side = None
        self.palm_distance = None
        self.current_zone = "outside"
        self.previous_zone = "outside"
        self.last_zone_event_at.clear()
        self.last_status_signature = ""


@dataclass
class FrameStore:
    lock: threading.Lock = field(default_factory=threading.Lock)
    latest: Optional[np.ndarray] = None
    frame_id: int = 0
    status: str = "Starting"

    def set_frame(self, frame: np.ndarray) -> None:
        with self.lock:
            self.latest = frame
            self.frame_id += 1

    def get_frame(self, last_frame_id: int) -> tuple[int, Optional[np.ndarray]]:
        with self.lock:
            if self.latest is None or self.frame_id == last_frame_id:
                return last_frame_id, None
            return self.frame_id, self.latest.copy()

    def set_status(self, status: str) -> None:
        with self.lock:
            self.status = status

    def get_status(self) -> str:
        with self.lock:
            return self.status


@dataclass
class ZoneEditor:
    zones: dict[str, Optional[NormRect]]
    active_zone: str = "initial"
    dragging: bool = False
    drag_start: Optional[tuple[int, int]] = None
    drag_current: Optional[tuple[int, int]] = None
    frame_size: tuple[int, int] = (1, 1)  # width, height


@dataclass(frozen=True)
class BufferedVideoFrame:
    captured_at: float
    jpeg_bytes: bytes


@dataclass(frozen=True)
class PendingVideoEvent:
    event_at: float
    save_after: float
    class_name: str
    position_source: str


class RollingVideoBuffer:
    """Thread-safe annotated buffer with delayed asynchronous MP4 saving."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frames: deque[BufferedVideoFrame] = deque()
        self.last_sample_at = -1e9
        self.last_video_event_at = -1e9
        self.pending_event: Optional[PendingVideoEvent] = None
        self.writer_threads: list[threading.Thread] = []

    def add_frame(self, frame: np.ndarray, captured_at: float) -> None:
        """Add a fully rendered frame, then finalize any due event clip."""
        sample_interval = 1.0 / max(VIDEO_BUFFER_FPS, 0.1)
        with self.lock:
            if captured_at - self.last_sample_at < sample_interval:
                return
            self.last_sample_at = captured_at

        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, VIDEO_BUFFER_JPEG_QUALITY],
        )
        if not ok:
            print("[VIDEO BUFFER] JPEG encoding failed")
            return

        packet = BufferedVideoFrame(
            captured_at=captured_at,
            jpeg_bytes=encoded.tobytes(),
        )

        # Keep enough history to preserve all 10 pre-event seconds while the
        # extra one second of post-event footage is being collected.
        retention = VIDEO_BUFFER_SECONDS + POST_EVENT_SECONDS + 0.5
        cutoff = captured_at - retention
        due_event: Optional[PendingVideoEvent] = None
        due_frames: list[BufferedVideoFrame] = []

        with self.lock:
            self.frames.append(packet)
            while self.frames and self.frames[0].captured_at < cutoff:
                self.frames.popleft()

            if (
                self.pending_event is not None
                and captured_at >= self.pending_event.save_after
            ):
                due_event = self.pending_event
                clip_start = due_event.event_at - VIDEO_BUFFER_SECONDS
                clip_end = due_event.event_at + POST_EVENT_SECONDS
                due_frames = [
                    item
                    for item in self.frames
                    if clip_start <= item.captured_at <= clip_end
                ]
                self.pending_event = None

        if due_event is not None:
            self._start_writer(due_event, due_frames)

    def request_steal_clip(
        self,
        class_name: str,
        position_source: str,
        now: float,
    ) -> bool:
        """Schedule one clip after collecting POST_EVENT_SECONDS footage."""
        with self.lock:
            cooldown_remaining = (
                STEAL_VIDEO_COOLDOWN_SECONDS
                - (now - self.last_video_event_at)
            )
            if cooldown_remaining > 0 or self.pending_event is not None:
                return False

            self.last_video_event_at = now
            self.pending_event = PendingVideoEvent(
                event_at=now,
                save_after=now + POST_EVENT_SECONDS,
                class_name=class_name,
                position_source=position_source,
            )

        print(
            f"[VIDEO EVENT] Scheduled class={class_name} "
            f"source={position_source}; collecting "
            f"{POST_EVENT_SECONDS:.1f}s of post-event footage"
        )
        return True

    def _start_writer(
        self,
        event: PendingVideoEvent,
        frames: list[BufferedVideoFrame],
    ) -> None:
        if not frames:
            print("[VIDEO EVENT] Event became due, but no buffered frames exist")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        safe_class = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in event.class_name
        )
        output_path = EVENT_VIDEO_DIR / (
            f"ch{CHANNEL}_{safe_class}_steal_{event.position_source}_{timestamp}.mp4"
        )

        writer_thread = threading.Thread(
            target=self._write_clip,
            args=(frames, output_path),
            name=f"VideoWriter-{safe_class}-{timestamp}",
            daemon=True,
        )
        with self.lock:
            self.writer_threads = [
                thread for thread in self.writer_threads if thread.is_alive()
            ]
            self.writer_threads.append(writer_thread)
        writer_thread.start()

        duration = max(0.0, frames[-1].captured_at - frames[0].captured_at)
        print(
            f"[VIDEO EVENT] Saving {len(frames)} annotated frames "
            f"({duration:.2f}s) for class={event.class_name} "
            f"source={event.position_source} -> {output_path}"
        )

    @staticmethod
    def _write_clip(
        frames: list[BufferedVideoFrame],
        output_path: Path,
    ) -> None:
        try:
            EVENT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
            first = cv2.imdecode(
                np.frombuffer(frames[0].jpeg_bytes, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if first is None:
                raise RuntimeError("Failed to decode first buffered frame")

            height, width = first.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*EVENT_VIDEO_CODEC)
            writer = cv2.VideoWriter(
                str(output_path),
                fourcc,
                VIDEO_BUFFER_FPS,
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(
                    f"Could not open VideoWriter with codec {EVENT_VIDEO_CODEC}"
                )

            try:
                writer.write(first)
                for packet in frames[1:]:
                    frame = cv2.imdecode(
                        np.frombuffer(packet.jpeg_bytes, dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                    if frame is None:
                        continue
                    if frame.shape[1] != width or frame.shape[0] != height:
                        frame = cv2.resize(frame, (width, height))
                    writer.write(frame)
            finally:
                writer.release()

            print(f"[VIDEO SAVED] {output_path.resolve()}")
        except Exception as error:
            print(f"[VIDEO ERROR] Failed to save {output_path}: {error}")

    def join_writers(self, timeout_per_thread: float = 2.0) -> None:
        with self.lock:
            threads = list(self.writer_threads)
        for thread in threads:
            thread.join(timeout=timeout_per_thread)

    def status(self, now: float) -> tuple[int, float, float, float]:
        with self.lock:
            count = len(self.frames)
            duration = (
                self.frames[-1].captured_at - self.frames[0].captured_at
                if count >= 2
                else 0.0
            )
            cooldown = max(
                0.0,
                STEAL_VIDEO_COOLDOWN_SECONDS
                - (now - self.last_video_event_at),
            )
            post_remaining = (
                max(0.0, self.pending_event.save_after - now)
                if self.pending_event is not None
                else 0.0
            )
        return count, duration, cooldown, post_remaining


# =============================================================================
# Geometry
# =============================================================================


def center_of_box(box: Box) -> Point:
    x1, y1, x2, y2 = box
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def point_distance(a: Point, b: Point) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def project_palm(elbow: Point, wrist: Point) -> Point:
    dx = wrist[0] - elbow[0]
    dy = wrist[1] - elbow[1]
    return (
        wrist[0] + PALM_EXTENSION_FOREARM * dx,
        wrist[1] + PALM_EXTENSION_FOREARM * dy,
    )


def clamp_point(point: Point, width: int, height: int) -> Point:
    return (
        float(np.clip(point[0], 0, max(0, width - 1))),
        float(np.clip(point[1], 0, max(0, height - 1))),
    )


def normalize_rect(rect_px: tuple[int, int, int, int], width: int, height: int) -> NormRect:
    x1, y1, x2, y2 = rect_px
    xa, xb = sorted((x1, x2))
    ya, yb = sorted((y1, y2))
    return (
        float(np.clip(xa / max(width, 1), 0.0, 1.0)),
        float(np.clip(ya / max(height, 1), 0.0, 1.0)),
        float(np.clip(xb / max(width, 1), 0.0, 1.0)),
        float(np.clip(yb / max(height, 1), 0.0, 1.0)),
    )


def denormalize_rect(rect: NormRect, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = rect
    return (
        int(round(x1 * width)),
        int(round(y1 * height)),
        int(round(x2 * width)),
        int(round(y2 * height)),
    )


def point_in_rect(point: Point, rect: Optional[NormRect], width: int, height: int) -> bool:
    if rect is None:
        return False
    x1, y1, x2, y2 = denormalize_rect(rect, width, height)
    return x1 <= point[0] <= x2 and y1 <= point[1] <= y2


def locate_zone(point: Optional[Point], zones: dict[str, Optional[NormRect]], width: int, height: int) -> str:
    if point is None:
        return "unknown"

    # Safety-prioritized ordering: steal wins if rectangles overlap.
    for name in ("steal", "sort", "initial"):
        if point_in_rect(point, zones.get(name), width, height):
            return name
    return "outside"


# =============================================================================
# Persistent zones and mouse interaction
# =============================================================================


def load_zones() -> dict[str, Optional[NormRect]]:
    zones: dict[str, Optional[NormRect]] = {name: None for name in ZONE_NAMES}
    if not ZONES_FILE.exists():
        return zones

    try:
        payload = json.loads(ZONES_FILE.read_text(encoding="utf-8"))
        for name in ZONE_NAMES:
            value = payload.get(name)
            if isinstance(value, list) and len(value) == 4:
                zones[name] = tuple(float(v) for v in value)  # type: ignore[assignment]
        print(f"[ZONES] Loaded from {ZONES_FILE.resolve()}")
    except Exception as error:
        print(f"[ZONES] Failed to load {ZONES_FILE}: {error}")
    return zones


def save_zones(zones: dict[str, Optional[NormRect]]) -> None:
    payload = {
        name: list(rect) if rect is not None else None
        for name, rect in zones.items()
    }
    temp_path = ZONES_FILE.with_suffix(ZONES_FILE.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp_path.replace(ZONES_FILE)
    print(f"[ZONES] Saved to {ZONES_FILE.resolve()}")


def mouse_callback(event: int, x: int, y: int, flags: int, userdata: object) -> None:
    del flags
    editor = userdata
    if not isinstance(editor, ZoneEditor):
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        editor.dragging = True
        editor.drag_start = (x, y)
        editor.drag_current = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and editor.dragging:
        editor.drag_current = (x, y)

    elif event == cv2.EVENT_LBUTTONUP and editor.dragging:
        editor.dragging = False
        editor.drag_current = (x, y)
        if editor.drag_start is None:
            return

        width, height = editor.frame_size
        sx, sy = editor.drag_start
        if abs(x - sx) >= 5 and abs(y - sy) >= 5:
            editor.zones[editor.active_zone] = normalize_rect(
                (sx, sy, x, y), width, height
            )
            save_zones(editor.zones)
            print(f"[ZONES] Updated {editor.active_zone} zone")

        editor.drag_start = None
        editor.drag_current = None

    elif event == cv2.EVENT_RBUTTONDOWN:
        editor.zones[editor.active_zone] = None
        save_zones(editor.zones)
        print(f"[ZONES] Deleted {editor.active_zone} zone")


# =============================================================================
# Capture
# =============================================================================


def open_capture() -> cv2.VideoCapture:
    parameters = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        OPEN_TIMEOUT_MS,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        READ_TIMEOUT_MS,
    ]
    try:
        capture = cv2.VideoCapture(STREAM_URL, cv2.CAP_FFMPEG, parameters)
    except (TypeError, cv2.error):
        capture = cv2.VideoCapture(STREAM_URL, cv2.CAP_FFMPEG)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def capture_worker(
    store: FrameStore,
    stop_event: threading.Event,
) -> None:
    capture: Optional[cv2.VideoCapture] = None
    try:
        while not stop_event.is_set():
            if capture is None or not capture.isOpened():
                store.set_status("Connecting")
                if capture is not None:
                    capture.release()
                capture = open_capture()
                if not capture.isOpened():
                    store.set_status("Connection failed; retrying")
                    capture.release()
                    capture = None
                    stop_event.wait(0.5)
                    continue
                store.set_status("Connected")

            ok, frame = capture.read()
            if not ok or frame is None:
                store.set_status("Read failed; reconnecting")
                capture.release()
                capture = None
                stop_event.wait(0.2)
                continue

            store.set_frame(frame)
    finally:
        if capture is not None:
            capture.release()


# =============================================================================
# Model parsing
# =============================================================================


def resolve_target_classes(model: YOLO) -> dict[int, str]:
    name_to_id = {str(name).lower(): int(class_id) for class_id, name in model.names.items()}
    resolved: dict[int, str] = {}
    missing: list[str] = []

    for requested_name in TARGET_CLASS_NAMES:
        class_id = name_to_id.get(requested_name.lower())
        if class_id is None:
            missing.append(requested_name)
        else:
            resolved[class_id] = str(model.names[class_id])

    if missing:
        raise ValueError(
            f"Classes not found in detector model: {missing}. "
            f"Available classes: {list(model.names.values())}"
        )

    print("[CONFIG] Target classes:", resolved)
    return resolved


def parse_best_objects(result: object, target_classes: dict[int, str]) -> dict[int, ObjectObservation]:
    best: dict[int, ObjectObservation] = {}
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return best

    xyxy = boxes.xyxy.detach().cpu().numpy()
    confs = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)

    for raw_box, confidence, class_id in zip(xyxy, confs, classes):
        if class_id not in target_classes:
            continue
        current = best.get(class_id)
        if current is not None and current.confidence >= float(confidence):
            continue

        box: Box = tuple(float(v) for v in raw_box)  # type: ignore[assignment]
        best[class_id] = ObjectObservation(
            class_id=class_id,
            class_name=target_classes[class_id],
            confidence=float(confidence),
            box=box,
            center=center_of_box(box),
        )

    return best


def parse_palms(result: object, frame_width: int, frame_height: int) -> tuple[list[PalmObservation], Optional[Box]]:
    boxes = getattr(result, "boxes", None)
    keypoints = getattr(result, "keypoints", None)
    if boxes is None or keypoints is None or len(boxes) == 0:
        return [], None

    person_boxes = boxes.xyxy.detach().cpu().numpy()
    areas = (person_boxes[:, 2] - person_boxes[:, 0]) * (person_boxes[:, 3] - person_boxes[:, 1])
    person_index = int(np.argmax(areas))
    person_box: Box = tuple(float(v) for v in person_boxes[person_index])  # type: ignore[assignment]

    xy = keypoints.xy[person_index].detach().cpu().numpy()
    if keypoints.conf is not None:
        confidence = keypoints.conf[person_index].detach().cpu().numpy()
    else:
        confidence = np.ones((xy.shape[0],), dtype=np.float32)

    palms: list[PalmObservation] = []
    definitions = (
        ("left", LEFT_ELBOW_INDEX, LEFT_WRIST_INDEX),
        ("right", RIGHT_ELBOW_INDEX, RIGHT_WRIST_INDEX),
    )

    for side, elbow_index, wrist_index in definitions:
        elbow_conf = float(confidence[elbow_index])
        wrist_conf = float(confidence[wrist_index])
        combined_conf = min(elbow_conf, wrist_conf)
        if combined_conf < MIN_KEYPOINT_CONFIDENCE:
            continue

        elbow = (float(xy[elbow_index, 0]), float(xy[elbow_index, 1]))
        wrist = (float(xy[wrist_index, 0]), float(xy[wrist_index, 1]))
        palm = clamp_point(project_palm(elbow, wrist), frame_width, frame_height)
        palms.append(
            PalmObservation(
                side=side,
                elbow=elbow,
                wrist=wrist,
                palm=palm,
                confidence=combined_conf,
            )
        )

    return palms, person_box


def nearest_palm(reference: Point, palms: list[PalmObservation]) -> tuple[Optional[PalmObservation], Optional[float]]:
    if not palms:
        return None, None
    selected = min(palms, key=lambda p: point_distance(reference, p.palm))
    return selected, point_distance(reference, selected.palm)


# =============================================================================
# State machine
# =============================================================================


def update_object_state(
    state: ObjectTrackState,
    observation: Optional[ObjectObservation],
    palms: list[PalmObservation],
    person_box: Optional[Box],
    zones: dict[str, Optional[NormRect]],
    frame_width: int,
    frame_height: int,
    now: float,
    video_buffer: RollingVideoBuffer,
) -> None:
    state.previous_zone = state.current_zone
    person_height = (
        max(1.0, person_box[3] - person_box[1])
        if person_box is not None
        else float(frame_height)
    )
    vicinity_threshold = max(
        MIN_PALM_VICINITY_PIXELS,
        PALM_VICINITY_PERSON_HEIGHT * person_height,
    )

    if observation is not None:
        # Actual object detection always has positional priority.
        state.detected = True
        state.confidence = observation.confidence
        state.box = observation.box
        state.detected_center = observation.center
        state.effective_center = observation.center
        state.last_detected_center = observation.center
        state.last_detected_at = now
        state.missing_frames = 0

        palm, distance = nearest_palm(observation.center, palms)
        state.palm_distance = distance

        if palm is not None and distance is not None and distance <= vicinity_threshold:
            transition = not state.grabbed or state.grab_reason != "grabbed_by_vicinity" or state.associated_palm_side != palm.side
            state.grabbed = True
            state.grab_reason = "grabbed_by_vicinity"
            state.associated_palm_side = palm.side
            if transition:
                print(
                    f"[GRAB] class={state.class_name} status=grabbed_by_vicinity "
                    f"palm={palm.side} distance={distance:.1f}px "
                    f"threshold={vicinity_threshold:.1f}px conf={observation.confidence:.3f}"
                )
        else:
            # Visible and no palm nearby: trust the detector and mark unheld.
            state.grabbed = False
            state.grab_reason = "visible_not_grabbed"
            state.associated_palm_side = None

    else:
        state.detected = False
        state.confidence = 0.0
        state.box = None
        state.detected_center = None
        state.missing_frames += 1

        reference = state.last_detected_center
        palm: Optional[PalmObservation] = None
        distance: Optional[float] = None

        if reference is not None:
            # Prefer the already associated palm if it is still available.
            if state.associated_palm_side is not None:
                palm = next((p for p in palms if p.side == state.associated_palm_side), None)
                if palm is not None:
                    distance = point_distance(reference, palm.palm)
            if palm is None:
                palm, distance = nearest_palm(reference, palms)

        state.palm_distance = distance

        if state.missing_frames >= MISSING_FRAMES_TO_GRAB and palm is not None:
            transition = not state.grabbed or state.grab_reason != "grabbed_by_overlap" or state.associated_palm_side != palm.side
            state.grabbed = True
            state.grab_reason = "grabbed_by_overlap"
            state.associated_palm_side = palm.side
            state.effective_center = palm.palm
            if transition:
                print(
                    f"[GRAB] class={state.class_name} status=grabbed_by_overlap "
                    f"palm={palm.side} missing_frames={state.missing_frames} "
                    f"last_object_to_palm={distance:.1f}px" if distance is not None else
                    f"[GRAB] class={state.class_name} status=grabbed_by_overlap palm={palm.side}"
                )
        elif state.grabbed and state.associated_palm_side is not None:
            associated = next((p for p in palms if p.side == state.associated_palm_side), None)
            if associated is not None:
                state.effective_center = associated.palm
            else:
                state.effective_center = state.last_detected_center
        else:
            # During the short missing grace period, retain the last true centre,
            # but do not yet call the object grabbed.
            state.grabbed = False
            state.grab_reason = "temporarily_missing"
            state.effective_center = state.last_detected_center

        if (
            not palms
            and state.last_detected_at is not None
            and now - state.last_detected_at > LOST_STATE_TIMEOUT_SECONDS
        ):
            state.grabbed = False
            state.grab_reason = "lost"
            state.associated_palm_side = None
            state.effective_center = None

    state.current_zone = locate_zone(state.effective_center, zones, frame_width, frame_height)
    emit_zone_event(state, now)

    # Saving is driven by the effective position, so both a real detector centre
    # and an inferred palm centre can trigger the same steal-zone recording.
    if state.current_zone == "steal":
        position_source = "detected_bbox" if state.detected else "assumed_palm"
        video_buffer.request_steal_clip(
            class_name=state.class_name,
            position_source=position_source,
            now=now,
        )


def emit_zone_event(state: ObjectTrackState, now: float) -> None:
    zone = state.current_zone
    if zone not in {"sort", "steal"}:
        return

    last_time = state.last_zone_event_at.get(zone, -1e9)
    entered = state.previous_zone != zone
    cooldown_elapsed = now - last_time >= ZONE_EVENT_COOLDOWN_SECONDS
    if not entered and not cooldown_elapsed:
        return

    source = "detected_bbox" if state.detected else "assumed_palm"
    print(
        f"[ZONE EVENT] class={state.class_name} zone={zone.upper()} "
        f"position_source={source} grabbed={state.grabbed} "
        f"grab_reason={state.grab_reason} palm={state.associated_palm_side or 'none'}"
    )
    state.last_zone_event_at[zone] = now


# =============================================================================
# Rendering and console status
# =============================================================================


def draw_zones(frame: np.ndarray, editor: ZoneEditor) -> None:
    height, width = frame.shape[:2]
    editor.frame_size = (width, height)

    for name in ZONE_NAMES:
        rect = editor.zones.get(name)
        if rect is None:
            continue
        x1, y1, x2, y2 = denormalize_rect(rect, width, height)
        color = ZONE_COLORS[name]
        thickness = 3 if name == editor.active_zone else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            frame,
            name.upper(),
            (x1 + 5, max(18, y1 + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    if editor.dragging and editor.drag_start is not None and editor.drag_current is not None:
        color = ZONE_COLORS[editor.active_zone]
        cv2.rectangle(frame, editor.drag_start, editor.drag_current, color, 2)


def draw_palms(frame: np.ndarray, palms: list[PalmObservation]) -> None:
    for palm in palms:
        elbow = tuple(int(round(v)) for v in palm.elbow)
        wrist = tuple(int(round(v)) for v in palm.wrist)
        proxy = tuple(int(round(v)) for v in palm.palm)
        cv2.line(frame, elbow, wrist, (255, 180, 0), 2, cv2.LINE_AA)
        cv2.line(frame, wrist, proxy, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, wrist, 5, (255, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, proxy, 8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"{palm.side} palm",
            (proxy[0] + 8, proxy[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )


def draw_object_state(frame: np.ndarray, state: ObjectTrackState, row: int) -> None:
    class_color = (255, 120, 255)

    if state.box is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in state.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), class_color, 2)
        cv2.putText(
            frame,
            f"{state.class_name} {state.confidence:.2f}",
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            class_color,
            2,
            cv2.LINE_AA,
        )

    if state.effective_center is not None:
        point = tuple(int(round(v)) for v in state.effective_center)
        center_color = (0, 255, 0) if state.detected else (0, 165, 255)
        cv2.circle(frame, point, 7, center_color, -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"{state.class_name}: {'bbox' if state.detected else 'palm/last'}",
            (point[0] + 8, point[1] + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            center_color,
            1,
            cv2.LINE_AA,
        )

    line = (
        f"{state.class_name}: detected={'YES' if state.detected else 'NO'} "
        f"conf={state.confidence:.2f} missing={state.missing_frames} "
        f"grabbed={'YES' if state.grabbed else 'NO'} reason={state.grab_reason} "
        f"palm={state.associated_palm_side or '-'} zone={state.current_zone}"
    )
    cv2.putText(
        frame,
        line,
        (15, row),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def print_periodic_status(states: dict[int, ObjectTrackState], palms: list[PalmObservation], now: float, holder: dict[str, float]) -> None:
    if now - holder.get("last", -1e9) < STATUS_PRINT_INTERVAL_SECONDS:
        return
    holder["last"] = now

    palm_names = ",".join(p.side for p in palms) if palms else "none"
    print(f"[STATUS] palms={palm_names}")
    for state in states.values():
        position_source = "bbox" if state.detected else (
            "palm" if state.grabbed and state.effective_center is not None else "last/none"
        )
        distance_text = "n/a" if state.palm_distance is None else f"{state.palm_distance:.1f}px"
        print(
            f"  class={state.class_name:<8} detected={str(state.detected):<5} "
            f"conf={state.confidence:.3f} missing={state.missing_frames:<3} "
            f"grabbed={str(state.grabbed):<5} reason={state.grab_reason:<21} "
            f"palm={state.associated_palm_side or 'none':<5} "
            f"distance={distance_text:<9} source={position_source:<9} zone={state.current_zone}"
        )


def print_controls() -> None:
    print(
        "\nControls:\n"
        "  1 / 2 / 3       select INITIAL / SORT / STEAL zone\n"
        "  Left drag       draw/replace selected rectangle\n"
        "  Right click     delete selected rectangle\n"
        "  `               delete all rectangles\n"
        "  R               reset class states\n"
        "  S               save annotated snapshot\n"
        "  P               pause/resume\n"
        "  H               show controls\n"
        "  Q / Esc         quit\n"
    )


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    print(f"[CONFIG] device={DEVICE} half={USE_HALF} imgsz={IMAGE_SIZE}")
    print(f"[CONFIG] detector={DETECTOR_MODEL_PATH}")
    print(f"[CONFIG] pose={POSE_MODEL_PATH}")
    print(f"[CONFIG] stream={STREAM_URL}")
    print(
        f"[CONFIG] rolling_video={VIDEO_BUFFER_SECONDS:.1f}s pre + "
        f"{POST_EVENT_SECONDS:.1f}s post at {VIDEO_BUFFER_FPS:.1f} FPS; "
        f"steal_video_cooldown={STEAL_VIDEO_COOLDOWN_SECONDS:.1f}s"
    )

    detector = YOLO(DETECTOR_MODEL_PATH)
    pose_model = YOLO(POSE_MODEL_PATH)
    target_classes = resolve_target_classes(detector)

    states = {
        class_id: ObjectTrackState(class_id=class_id, class_name=class_name)
        for class_id, class_name in target_classes.items()
    }

    zones = load_zones()
    editor = ZoneEditor(zones=zones)

    store = FrameStore()
    video_buffer = RollingVideoBuffer()
    stop_event = threading.Event()
    thread = threading.Thread(
        target=capture_worker,
        args=(store, stop_event),
        name="Capture",
        daemon=True,
    )

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, WINDOW_WIDTH, WINDOW_HEIGHT)
    cv2.setMouseCallback(WINDOW_TITLE, mouse_callback, editor)

    thread.start()
    print_controls()

    detector_args = {
        "conf": DETECTION_CONFIDENCE,
        "imgsz": IMAGE_SIZE,
        "device": DEVICE,
        "half": USE_HALF,
        "max_det": MAX_DETECTIONS,
        "classes": list(target_classes.keys()),
        "verbose": False,
    }
    pose_args = {
        "conf": POSE_CONFIDENCE,
        "imgsz": IMAGE_SIZE,
        "device": DEVICE,
        "half": USE_HALF,
        "max_det": 5,
        "verbose": False,
    }

    last_frame_id = -1
    paused = False
    last_display: Optional[np.ndarray] = None
    status_holder: dict[str, float] = {"last": -1e9}

    try:
        while not stop_event.is_set():
            if paused and last_display is not None:
                display = last_display.copy()
            else:
                new_frame_id, frame = store.get_frame(last_frame_id)
                if frame is None:
                    placeholder = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
                    cv2.putText(
                        placeholder,
                        store.get_status(),
                        (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(WINDOW_TITLE, placeholder)
                    key = cv2.waitKeyEx(10)
                    if key >= 0 and (key & 0xFF) in (ord("q"), 27):
                        break
                    continue

                last_frame_id = new_frame_id
                frame_height, frame_width = frame.shape[:2]
                now = time.monotonic()
                inference_start = time.perf_counter()

                try:
                    detector_result = detector.predict(frame, **detector_args)[0]
                    pose_result = pose_model.predict(frame, **pose_args)[0]
                except Exception as error:
                    print(f"[ERROR] Inference failed: {error}")
                    time.sleep(0.05)
                    continue

                inference_ms = (time.perf_counter() - inference_start) * 1000.0
                observations = parse_best_objects(detector_result, target_classes)
                palms, person_box = parse_palms(pose_result, frame_width, frame_height)

                for class_id, state in states.items():
                    update_object_state(
                        state=state,
                        observation=observations.get(class_id),
                        palms=palms,
                        person_box=person_box,
                        zones=editor.zones,
                        frame_width=frame_width,
                        frame_height=frame_height,
                        now=now,
                        video_buffer=video_buffer,
                    )

                display = frame.copy()
                draw_zones(display, editor)
                draw_palms(display, palms)

                buffer_count, buffer_duration, video_cooldown, post_remaining = video_buffer.status(now)
                cv2.putText(
                    display,
                    (
                        f"Stream: {store.get_status()} | inference: {inference_ms:.1f} ms | "
                        f"active zone: {editor.active_zone.upper()} | "
                        f"buffer: {buffer_duration:.1f}s/{buffer_count}f | "
                        f"post-event: {post_remaining:.1f}s | "
                        f"video cooldown: {video_cooldown:.1f}s"
                    ),
                    (15, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                row = 56
                for state in states.values():
                    draw_object_state(display, state, row)
                    row += 24

                cv2.putText(
                    display,
                    "1/2/3 zone | LMB draw | RMB delete active | ` clear all | R reset | P pause | S save | Q quit",
                    (15, frame_height - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                # Buffer the final annotated image, not the raw capture. Saved
                # event clips therefore include zones, palms, boxes, centres,
                # status text, and the one-second post-event sequence.
                video_buffer.add_frame(display, now)

                print_periodic_status(states, palms, now, status_holder)
                last_display = display.copy()

            cv2.imshow(WINDOW_TITLE, display)
            key = cv2.waitKeyEx(10)
            if key < 0:
                continue
            ascii_key = key & 0xFF

            if ascii_key in (ord("q"), 27):
                break
            if ascii_key == ord("1"):
                editor.active_zone = "initial"
                print("[UI] Active zone: INITIAL")
            elif ascii_key == ord("2"):
                editor.active_zone = "sort"
                print("[UI] Active zone: SORT")
            elif ascii_key == ord("3"):
                editor.active_zone = "steal"
                print("[UI] Active zone: STEAL")
            elif ascii_key == ord("`"):
                for name in ZONE_NAMES:
                    editor.zones[name] = None
                save_zones(editor.zones)
                print("[ZONES] Deleted all zones")
            elif ascii_key == ord("r"):
                for state in states.values():
                    state.reset_runtime()
                print("[STATE] Reset all classes")
            elif ascii_key == ord("p"):
                paused = not paused
                print(f"[UI] {'Paused' if paused else 'Resumed'}")
            elif ascii_key == ord("h"):
                print_controls()
            elif ascii_key == ord("s") and last_display is not None:
                SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                path = SNAPSHOT_DIR / f"snapshot_{timestamp}.jpg"
                ok = cv2.imwrite(
                    str(path),
                    last_display,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
                print(f"[SNAPSHOT] {'Saved' if ok else 'Failed'}: {path}")

    finally:
        print("[APP] Stopping")
        stop_event.set()
        thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 1.0)
        video_buffer.join_writers(timeout_per_thread=3.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
