"""
Multi-person, multi-object grab and zone tracker with annotated event buffering.

Core behavior
-------------
- Tracks every configured object instance with ByteTrack IDs.
- Tracks every person with a separate pose-model ByteTrack instance.
- Represents each hand as a persistent palm key: (person_track_id, left/right).
- Uses actual object bbox centers whenever detections exist.
- If an object disappears for several frames, its position can follow its
  associated palm.
- Supports persistent INITIAL, SORT, and STEAL oriented rectangles.
- Saves an annotated clip containing ~10 s before and 1 s after a STEAL event.

Controls
--------
1 / 2 / 3        Select INITIAL / SORT / STEAL zone
Left click x3    Draw/replace zone (width edge, then height point)
Right click      Cancel in-progress draw or delete selected zone
`                Delete all zones
R                Reset logical object states
S                Save annotated snapshot
P                Pause/resume
H                Print controls
Q / Esc          Quit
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
from urllib.parse import quote

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000",
)

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# =============================================================================
# Configuration
# =============================================================================


def build_rtsp_url_standalone() -> str:
    encoded_username = quote(USERNAME, safe="")
    encoded_password = quote(PASSWORD, safe="")
    return (
        f"rtsp://{encoded_username}:{encoded_password}"
        f"@{HOST}:{RTSP_PORT}/"
        f"ch01"
    )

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



RTSP_PORT = 554

NET = True

if NET:
    USERNAME = os.environ["CAMERA_LOGIN"]
    PASSWORD = os.environ["CAMERA_PASSWORD"]
    HOST = "192.168.3.11"
    CHANNEL = 14
    STREAM_URL = build_rtsp_url(CHANNEL, "main")
else:
    USERNAME = 'admin'
    PASSWORD = '123456'
    HOST = "192.168.3.108"
    STREAM_URL = build_rtsp_url_standalone()

print(f"STREAM_URL: {STREAM_URL}")

DETECTOR_MODEL_PATH = "yolo11m.pt"
POSE_MODEL_PATH = "yolo11m-pose.pt"

# All instances of every class in this list are tracked independently.
TARGET_CLASS_NAMES = ["apple", "orange", "mouse"]

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()

DETECTION_CONFIDENCE = 0.15
# Draw every raw mouse detection at or above this confidence, even when
# ByteTrack has not assigned it a persistent ID yet.
MOUSE_OVERLAY_CONFIDENCE = DETECTION_CONFIDENCE
POSE_CONFIDENCE = 0.30
MIN_KEYPOINT_CONFIDENCE = 0.30
IMAGE_SIZE = 960
MAX_DETECTIONS = 150

OBJECT_TRACKER = "bytetrack.yaml"
PERSON_TRACKER = "bytetrack.yaml"

PALM_EXTENSION_FOREARM = 0.42
PALM_VICINITY_PERSON_HEIGHT = 0.10
MIN_PALM_VICINITY_PIXELS = 35.0

# Missing-object inference.
MISSING_FRAMES_TO_GRAB = 4
MAX_MISSING_PALM_DISTANCE_PERSON_HEIGHT = 0.24
MIN_MISSING_PALM_DISTANCE_PIXELS = 90.0
LOST_STATE_TIMEOUT_SECONDS = 3.0
TRACK_STATE_RETENTION_SECONDS = 8.0

# Reconnect a new detector ID to a recently missing logical object of the same
# class when the tracker changes IDs after short occlusion.
REASSOCIATE_NEW_TRACKS = True
REASSOCIATION_PERSON_HEIGHT = 0.20
MIN_REASSOCIATION_PIXELS = 80.0

STATUS_PRINT_INTERVAL_SECONDS = 0.50
ZONE_EVENT_COOLDOWN_SECONDS = 2.0

WINDOW_TITLE = "YOLO11 Multi-person Multi-class Grab + Zone Tracker"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
OPEN_TIMEOUT_MS = 5000
READ_TIMEOUT_MS = 2000

ZONES_FILE = Path("grab_zones.json")
SNAPSHOT_DIR = Path("grab_zone_snapshots")
JPEG_QUALITY = 94

VIDEO_BUFFER_SECONDS = 10.0
POST_EVENT_SECONDS = 1.0
VIDEO_BUFFER_FPS = 10.0
VIDEO_BUFFER_JPEG_QUALITY = 82
STEAL_VIDEO_COOLDOWN_SECONDS = 5.0
EVENT_VIDEO_DIR = Path("grab_zone_event_videos")
EVENT_VIDEO_CODEC = "mp4v"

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
# Types
# =============================================================================

Point = tuple[float, float]
Box = tuple[float, float, float, float]
NormZone = tuple[float, float, float, float, float, float]
PalmKey = tuple[int, str]


@dataclass
class PalmObservation:
    person_id: int
    side: str
    person_box: Box
    elbow: Point
    wrist: Point
    palm: Point
    confidence: float

    @property
    def key(self) -> PalmKey:
        return (self.person_id, self.side)

    @property
    def label(self) -> str:
        return f"P{self.person_id}:{self.side}"

    @property
    def person_height(self) -> float:
        return max(1.0, self.person_box[3] - self.person_box[1])


@dataclass
class ObjectObservation:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    box: Box
    center: Point


@dataclass
class ObjectTrackState:
    track_id: int
    class_id: int
    class_name: str

    detected: bool = False
    confidence: float = 0.0
    box: Optional[Box] = None
    detected_center: Optional[Point] = None
    effective_center: Optional[Point] = None
    last_detected_center: Optional[Point] = None
    last_detected_at: Optional[float] = None
    last_update_at: float = 0.0

    missing_frames: int = 0
    grabbed: bool = False
    grab_reason: str = "not_grabbed"
    associated_palm_key: Optional[PalmKey] = None
    palm_distance: Optional[float] = None

    current_zone: str = "outside"
    previous_zone: str = "outside"
    last_zone_event_at: dict[str, float] = field(default_factory=dict)

    def reset_runtime(self) -> None:
        self.detected = False
        self.confidence = 0.0
        self.box = None
        self.detected_center = None
        self.effective_center = None
        self.last_detected_center = None
        self.last_detected_at = None
        self.last_update_at = 0.0
        self.missing_frames = 0
        self.grabbed = False
        self.grab_reason = "not_grabbed"
        self.associated_palm_key = None
        self.palm_distance = None
        self.current_zone = "outside"
        self.previous_zone = "outside"
        self.last_zone_event_at.clear()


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
    zones: dict[str, Optional[NormZone]]
    active_zone: str = "initial"
    draw_step: int = 0
    point1: Optional[tuple[int, int]] = None
    point2: Optional[tuple[int, int]] = None
    preview_point: Optional[tuple[int, int]] = None
    frame_size: tuple[int, int] = (1, 1)

    def reset_draw(self) -> None:
        self.draw_step = 0
        self.point1 = None
        self.point2 = None
        self.preview_point = None


@dataclass(frozen=True)
class BufferedVideoFrame:
    captured_at: float
    jpeg_bytes: bytes


@dataclass(frozen=True)
class PendingVideoEvent:
    event_at: float
    save_after: float
    class_name: str
    object_track_id: int
    position_source: str
    palm_label: str


# =============================================================================
# Rolling annotated video buffer
# =============================================================================


class RollingVideoBuffer:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frames: deque[BufferedVideoFrame] = deque()
        self.last_sample_at = -1e9
        self.last_video_event_at = -1e9
        self.pending_event: Optional[PendingVideoEvent] = None
        self.writer_threads: list[threading.Thread] = []

    def add_frame(self, frame: np.ndarray, captured_at: float) -> None:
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

        packet = BufferedVideoFrame(captured_at, encoded.tobytes())
        retention = VIDEO_BUFFER_SECONDS + POST_EVENT_SECONDS + 0.5
        cutoff = captured_at - retention
        due_event: Optional[PendingVideoEvent] = None
        due_frames: list[BufferedVideoFrame] = []

        with self.lock:
            self.frames.append(packet)
            while self.frames and self.frames[0].captured_at < cutoff:
                self.frames.popleft()

            if self.pending_event and captured_at >= self.pending_event.save_after:
                due_event = self.pending_event
                clip_start = due_event.event_at - VIDEO_BUFFER_SECONDS
                clip_end = due_event.event_at + POST_EVENT_SECONDS
                due_frames = [
                    item for item in self.frames
                    if clip_start <= item.captured_at <= clip_end
                ]
                self.pending_event = None

        if due_event:
            self._start_writer(due_event, due_frames)

    def request_steal_clip(
        self,
        class_name: str,
        object_track_id: int,
        position_source: str,
        palm_label: str,
        now: float,
    ) -> bool:
        with self.lock:
            cooldown_remaining = STEAL_VIDEO_COOLDOWN_SECONDS - (
                now - self.last_video_event_at
            )
            if cooldown_remaining > 0 or self.pending_event is not None:
                return False

            self.last_video_event_at = now
            self.pending_event = PendingVideoEvent(
                event_at=now,
                save_after=now + POST_EVENT_SECONDS,
                class_name=class_name,
                object_track_id=object_track_id,
                position_source=position_source,
                palm_label=palm_label,
            )

        print(
            f"[VIDEO EVENT] Scheduled class={class_name} "
            f"object_id={object_track_id} source={position_source} "
            f"palm={palm_label}; collecting {POST_EVENT_SECONDS:.1f}s post-event"
        )
        return True

    def _start_writer(
        self,
        event: PendingVideoEvent,
        frames: list[BufferedVideoFrame],
    ) -> None:
        if not frames:
            print("[VIDEO EVENT] No buffered frames available")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        safe_class = "".join(
            c if c.isalnum() or c in "-_" else "_" for c in event.class_name
        )
        safe_palm = event.palm_label.replace(":", "-")
        output_path = EVENT_VIDEO_DIR / (
            f"ch{CHANNEL}_{safe_class}_id{event.object_track_id}_steal_"
            f"{event.position_source}_{safe_palm}_{timestamp}.mp4"
        )

        thread = threading.Thread(
            target=self._write_clip,
            args=(frames, output_path),
            daemon=True,
            name=f"VideoWriter-{safe_class}-{event.object_track_id}",
        )
        with self.lock:
            self.writer_threads = [t for t in self.writer_threads if t.is_alive()]
            self.writer_threads.append(thread)
        thread.start()

        duration = max(0.0, frames[-1].captured_at - frames[0].captured_at)
        print(
            f"[VIDEO EVENT] Saving {len(frames)} annotated frames "
            f"({duration:.2f}s) -> {output_path}"
        )

    @staticmethod
    def _write_clip(frames: list[BufferedVideoFrame], output_path: Path) -> None:
        try:
            EVENT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
            first = cv2.imdecode(
                np.frombuffer(frames[0].jpeg_bytes, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if first is None:
                raise RuntimeError("Failed to decode first buffered frame")

            height, width = first.shape[:2]
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*EVENT_VIDEO_CODEC),
                VIDEO_BUFFER_FPS,
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not open codec {EVENT_VIDEO_CODEC}")

            try:
                for packet in frames:
                    frame = cv2.imdecode(
                        np.frombuffer(packet.jpeg_bytes, dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                    if frame is None:
                        continue
                    if frame.shape[:2] != (height, width):
                        frame = cv2.resize(frame, (width, height))
                    writer.write(frame)
            finally:
                writer.release()
            print(f"[VIDEO SAVED] {output_path.resolve()}")
        except Exception as error:
            print(f"[VIDEO ERROR] {output_path}: {error}")

    def status(self, now: float) -> tuple[int, float, float, float]:
        with self.lock:
            count = len(self.frames)
            duration = (
                self.frames[-1].captured_at - self.frames[0].captured_at
                if count >= 2 else 0.0
            )
            cooldown = max(
                0.0,
                STEAL_VIDEO_COOLDOWN_SECONDS - (now - self.last_video_event_at),
            )
            post_remaining = (
                max(0.0, self.pending_event.save_after - now)
                if self.pending_event else 0.0
            )
        return count, duration, cooldown, post_remaining

    def join_writers(self, timeout_per_thread: float = 2.0) -> None:
        with self.lock:
            threads = list(self.writer_threads)
        for thread in threads:
            thread.join(timeout=timeout_per_thread)


# =============================================================================
# Geometry and zones
# =============================================================================


def center_of_box(box: Box) -> Point:
    x1, y1, x2, y2 = box
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def point_distance(a: Point, b: Point) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def project_palm(elbow: Point, wrist: Point) -> Point:
    dx, dy = wrist[0] - elbow[0], wrist[1] - elbow[1]
    return (
        wrist[0] + PALM_EXTENSION_FOREARM * dx,
        wrist[1] + PALM_EXTENSION_FOREARM * dy,
    )


def clamp_point(point: Point, width: int, height: int) -> Point:
    return (
        float(np.clip(point[0], 0, max(0, width - 1))),
        float(np.clip(point[1], 0, max(0, height - 1))),
    )


def normalize_point(
    point_px: tuple[int, int], width: int, height: int
) -> Point:
    x, y = point_px
    return (
        float(np.clip(x / max(width, 1), 0.0, 1.0)),
        float(np.clip(y / max(height, 1), 0.0, 1.0)),
    )


def normalize_zone(
    p1_px: tuple[int, int],
    p2_px: tuple[int, int],
    p3_px: tuple[int, int],
    width: int,
    height: int,
) -> NormZone:
    x1, y1 = normalize_point(p1_px, width, height)
    x2, y2 = normalize_point(p2_px, width, height)
    x3, y3 = normalize_point(p3_px, width, height)
    return (x1, y1, x2, y2, x3, y3)


def denormalize_zone_points(
    zone: NormZone, width: int, height: int
) -> tuple[Point, Point, Point]:
    x1, y1, x2, y2, x3, y3 = zone
    return (
        (x1 * width, y1 * height),
        (x2 * width, y2 * height),
        (x3 * width, y3 * height),
    )


def axis_aligned_rect_to_zone(
    rect: tuple[float, float, float, float],
) -> NormZone:
    x1, y1, x2, y2 = rect
    return (x1, y2, x2, y2, x1, y1)


def zone_corners_from_points(
    p1: Point, p2: Point, p3: Point
) -> tuple[Point, Point, Point, Point]:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    width_len = float(np.hypot(dx, dy))
    if width_len < 1e-6:
        raise ValueError("zone width edge is too short")

    ux, uy = dx / width_len, dy / width_len
    vx, vy = -uy, ux
    height = (p3[0] - p1[0]) * vx + (p3[1] - p1[1]) * vy
    offset = (height * vx, height * vy)

    return (
        p1,
        p2,
        (p2[0] + offset[0], p2[1] + offset[1]),
        (p1[0] + offset[0], p1[1] + offset[1]),
    )


def zone_corners(
    zone: Optional[NormZone], width: int, height: int
) -> Optional[tuple[Point, Point, Point, Point]]:
    if zone is None:
        return None
    p1, p2, p3 = denormalize_zone_points(zone, width, height)
    try:
        return zone_corners_from_points(p1, p2, p3)
    except ValueError:
        return None


def zone_perpendicular_height(p1: Point, p2: Point, p3: Point) -> float:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    width_len = float(np.hypot(dx, dy))
    if width_len < 1e-6:
        return 0.0
    vx, vy = -dy / width_len, dx / width_len
    return abs((p3[0] - p1[0]) * vx + (p3[1] - p1[1]) * vy)


def point_in_zone(
    point: Point, zone: Optional[NormZone], width: int, height: int
) -> bool:
    corners = zone_corners(zone, width, height)
    if corners is None:
        return False
    polygon = np.array(
        [[int(round(x)), int(round(y))] for x, y in corners],
        dtype=np.int32,
    )
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def locate_zone(
    point: Optional[Point],
    zones: dict[str, Optional[NormZone]],
    width: int,
    height: int,
) -> str:
    if point is None:
        return "unknown"
    for name in ("steal", "sort", "initial"):
        if point_in_zone(point, zones.get(name), width, height):
            return name
    return "outside"


# =============================================================================
# Persistent zone editor
# =============================================================================


def load_zones() -> dict[str, Optional[NormZone]]:
    zones: dict[str, Optional[NormZone]] = {name: None for name in ZONE_NAMES}
    if not ZONES_FILE.exists():
        return zones
    try:
        payload = json.loads(ZONES_FILE.read_text(encoding="utf-8"))
        for name in ZONE_NAMES:
            value = payload.get(name)
            if isinstance(value, list) and len(value) == 6:
                zones[name] = tuple(float(v) for v in value)  # type: ignore
            elif isinstance(value, list) and len(value) == 4:
                zones[name] = axis_aligned_rect_to_zone(
                    tuple(float(v) for v in value)  # type: ignore
                )
        print(f"[ZONES] Loaded from {ZONES_FILE.resolve()}")
    except Exception as error:
        print(f"[ZONES] Failed to load: {error}")
    return zones


def save_zones(zones: dict[str, Optional[NormZone]]) -> None:
    payload = {
        name: list(rect) if rect is not None else None
        for name, rect in zones.items()
    }
    temp = ZONES_FILE.with_suffix(ZONES_FILE.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp.replace(ZONES_FILE)
    print(f"[ZONES] Saved to {ZONES_FILE.resolve()}")


def mouse_callback(event: int, x: int, y: int, flags: int, userdata: object) -> None:
    del flags
    editor = userdata
    if not isinstance(editor, ZoneEditor):
        return

    width, height = editor.frame_size

    if event == cv2.EVENT_MOUSEMOVE:
        if editor.draw_step > 0:
            editor.preview_point = (x, y)
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        if editor.draw_step == 0:
            editor.point1 = (x, y)
            editor.point2 = None
            editor.preview_point = (x, y)
            editor.draw_step = 1
            return

        if editor.draw_step == 1 and editor.point1 is not None:
            if point_distance(editor.point1, (x, y)) < 5.0:
                return
            editor.point2 = (x, y)
            editor.preview_point = (x, y)
            editor.draw_step = 2
            return

        if (
            editor.draw_step == 2
            and editor.point1 is not None
            and editor.point2 is not None
        ):
            p1 = (float(editor.point1[0]), float(editor.point1[1]))
            p2 = (float(editor.point2[0]), float(editor.point2[1]))
            p3 = (float(x), float(y))
            if zone_perpendicular_height(p1, p2, p3) < 5.0:
                return
            editor.zones[editor.active_zone] = normalize_zone(
                editor.point1,
                editor.point2,
                (x, y),
                width,
                height,
            )
            save_zones(editor.zones)
            print(f"[ZONES] Updated {editor.active_zone}")
            editor.reset_draw()
        return

    if event == cv2.EVENT_RBUTTONDOWN:
        if editor.draw_step > 0:
            editor.reset_draw()
            print("[ZONES] Cancelled zone draw")
            return
        editor.zones[editor.active_zone] = None
        save_zones(editor.zones)
        print(f"[ZONES] Deleted {editor.active_zone}")


# =============================================================================
# Capture
# =============================================================================


def open_capture() -> cv2.VideoCapture:
    params = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS,
    ]
    try:
        capture = cv2.VideoCapture(STREAM_URL, cv2.CAP_FFMPEG, params)
    except (TypeError, cv2.error):
        capture = cv2.VideoCapture(STREAM_URL, cv2.CAP_FFMPEG)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def capture_worker(store: FrameStore, stop_event: threading.Event) -> None:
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
    name_to_id = {
        str(name).lower(): int(class_id)
        for class_id, name in model.names.items()
    }
    resolved: dict[int, str] = {}
    missing: list[str] = []
    for requested in TARGET_CLASS_NAMES:
        class_id = name_to_id.get(requested.lower())
        if class_id is None:
            missing.append(requested)
        else:
            resolved[class_id] = str(model.names[class_id])
    if missing:
        raise ValueError(
            f"Classes missing from detector: {missing}. "
            f"Available: {list(model.names.values())}"
        )
    print("[CONFIG] Target classes:", resolved)
    return resolved


def parse_tracked_objects(
    result: object,
    target_classes: dict[int, str],
) -> list[ObjectObservation]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    ids_tensor = getattr(boxes, "id", None)
    if ids_tensor is None:
        print("[WARN] Object tracker returned detections without IDs")
        return []

    xyxy = boxes.xyxy.detach().cpu().numpy()
    confs = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)
    track_ids = ids_tensor.detach().cpu().numpy().astype(int)

    observations: list[ObjectObservation] = []
    for raw_box, confidence, class_id, track_id in zip(
        xyxy, confs, classes, track_ids
    ):
        if class_id not in target_classes:
            continue
        box: Box = tuple(float(v) for v in raw_box)  # type: ignore
        observations.append(
            ObjectObservation(
                track_id=int(track_id),
                class_id=int(class_id),
                class_name=target_classes[int(class_id)],
                confidence=float(confidence),
                box=box,
                center=center_of_box(box),
            )
        )
    return observations


def draw_all_mouse_detections(
    frame: np.ndarray,
    result: object,
    mouse_class_id: Optional[int],
) -> int:
    """Draw every mouse detection above the overlay threshold.

    This intentionally does not depend on ``boxes.id``. As a result, a mouse
    detection is visible immediately, including during ByteTrack's tentative
    period before a persistent track ID is assigned.
    """
    if mouse_class_id is None:
        return 0

    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return 0

    xyxy = boxes.xyxy.detach().cpu().numpy()
    confs = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)

    drawn = 0
    for raw_box, confidence, class_id in zip(xyxy, confs, classes):
        confidence = float(confidence)
        if int(class_id) != mouse_class_id:
            continue
        if confidence < MOUSE_OVERLAY_CONFIDENCE:
            continue

        x1, y1, x2, y2 = (int(round(float(v))) for v in raw_box)
        color = (255, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
        cv2.putText(
            frame,
            f"mouse raw {confidence:.2f}",
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            color,
            1,
            cv2.LINE_AA,
        )
        drawn += 1

    return drawn


def parse_tracked_palms(
    result: object,
    frame_width: int,
    frame_height: int,
) -> tuple[list[PalmObservation], dict[int, Box]]:
    boxes = getattr(result, "boxes", None)
    keypoints = getattr(result, "keypoints", None)
    if boxes is None or keypoints is None or len(boxes) == 0:
        return [], {}

    ids_tensor = getattr(boxes, "id", None)
    if ids_tensor is None:
        print("[WARN] Pose tracker returned persons without IDs")
        return [], {}

    person_boxes = boxes.xyxy.detach().cpu().numpy()
    person_ids = ids_tensor.detach().cpu().numpy().astype(int)
    all_xy = keypoints.xy.detach().cpu().numpy()
    if keypoints.conf is not None:
        all_conf = keypoints.conf.detach().cpu().numpy()
    else:
        all_conf = np.ones(all_xy.shape[:2], dtype=np.float32)

    palms: list[PalmObservation] = []
    boxes_by_person: dict[int, Box] = {}
    definitions = (
        ("left", LEFT_ELBOW_INDEX, LEFT_WRIST_INDEX),
        ("right", RIGHT_ELBOW_INDEX, RIGHT_WRIST_INDEX),
    )

    for row, person_id in enumerate(person_ids):
        person_box: Box = tuple(float(v) for v in person_boxes[row])  # type: ignore
        boxes_by_person[int(person_id)] = person_box
        xy = all_xy[row]
        confidence = all_conf[row]

        for side, elbow_index, wrist_index in definitions:
            combined_conf = min(
                float(confidence[elbow_index]),
                float(confidence[wrist_index]),
            )
            if combined_conf < MIN_KEYPOINT_CONFIDENCE:
                continue
            elbow = (
                float(xy[elbow_index, 0]),
                float(xy[elbow_index, 1]),
            )
            wrist = (
                float(xy[wrist_index, 0]),
                float(xy[wrist_index, 1]),
            )
            palm = clamp_point(
                project_palm(elbow, wrist), frame_width, frame_height
            )
            palms.append(
                PalmObservation(
                    person_id=int(person_id),
                    side=side,
                    person_box=person_box,
                    elbow=elbow,
                    wrist=wrist,
                    palm=palm,
                    confidence=combined_conf,
                )
            )
    return palms, boxes_by_person


# =============================================================================
# Multi-instance association and state update
# =============================================================================


def vicinity_threshold(palm: PalmObservation) -> float:
    return max(
        MIN_PALM_VICINITY_PIXELS,
        PALM_VICINITY_PERSON_HEIGHT * palm.person_height,
    )


def missing_association_threshold(palm: PalmObservation) -> float:
    return max(
        MIN_MISSING_PALM_DISTANCE_PIXELS,
        MAX_MISSING_PALM_DISTANCE_PERSON_HEIGHT * palm.person_height,
    )


def reassociation_threshold(palm_heights: list[float], frame_height: int) -> float:
    reference_height = max(palm_heights) if palm_heights else float(frame_height)
    return max(
        MIN_REASSOCIATION_PIXELS,
        REASSOCIATION_PERSON_HEIGHT * reference_height,
    )


def palm_label(key: Optional[PalmKey]) -> str:
    if key is None:
        return "none"
    return f"P{key[0]}:{key[1]}"


def reconcile_new_track_ids(
    states: dict[int, ObjectTrackState],
    observations: list[ObjectObservation],
    palms: list[PalmObservation],
    frame_height: int,
) -> None:
    if not REASSOCIATE_NEW_TRACKS:
        return

    known_ids = set(states)
    palm_heights = [p.person_height for p in palms]
    max_distance = reassociation_threshold(palm_heights, frame_height)

    for observation in observations:
        if observation.track_id in known_ids:
            continue

        candidates = [
            state for state in states.values()
            if state.class_id == observation.class_id
            and not state.detected
            and state.effective_center is not None
            and state.missing_frames > 0
        ]
        if not candidates:
            continue

        candidate = min(
            candidates,
            key=lambda s: point_distance(observation.center, s.effective_center),
        )
        distance = point_distance(observation.center, candidate.effective_center)
        if distance > max_distance:
            continue

        old_id = candidate.track_id
        del states[old_id]
        candidate.track_id = observation.track_id
        states[observation.track_id] = candidate
        known_ids.add(observation.track_id)
        print(
            f"[REASSOCIATE] class={candidate.class_name} "
            f"old_object_id={old_id} new_object_id={observation.track_id} "
            f"distance={distance:.1f}px"
        )


def assign_visible_objects_to_palms(
    observations: list[ObjectObservation],
    palms: list[PalmObservation],
) -> dict[int, tuple[PalmObservation, float]]:
    """Greedy one-object/one-palm matching for visible detections."""
    candidates: list[tuple[float, int, PalmObservation]] = []
    for observation in observations:
        for palm in palms:
            distance = point_distance(observation.center, palm.palm)
            if distance <= vicinity_threshold(palm):
                candidates.append((distance, observation.track_id, palm))

    candidates.sort(key=lambda item: item[0])
    assigned_objects: set[int] = set()
    assigned_palms: set[PalmKey] = set()
    matches: dict[int, tuple[PalmObservation, float]] = {}

    for distance, object_id, palm in candidates:
        if object_id in assigned_objects or palm.key in assigned_palms:
            continue
        matches[object_id] = (palm, distance)
        assigned_objects.add(object_id)
        assigned_palms.add(palm.key)
    return matches


def update_all_states(
    states: dict[int, ObjectTrackState],
    observations: list[ObjectObservation],
    palms: list[PalmObservation],
    zones: dict[str, Optional[NormZone]],
    frame_width: int,
    frame_height: int,
    now: float,
    video_buffer: RollingVideoBuffer,
) -> None:
    reconcile_new_track_ids(states, observations, palms, frame_height)

    observation_by_id = {obs.track_id: obs for obs in observations}
    for observation in observations:
        if observation.track_id not in states:
            states[observation.track_id] = ObjectTrackState(
                track_id=observation.track_id,
                class_id=observation.class_id,
                class_name=observation.class_name,
            )
            print(
                f"[OBJECT NEW] class={observation.class_name} "
                f"object_id={observation.track_id} conf={observation.confidence:.3f}"
            )

    visible_matches = assign_visible_objects_to_palms(observations, palms)
    palms_by_key = {palm.key: palm for palm in palms}
    reserved_palms: set[PalmKey] = {
        palm.key for palm, _ in visible_matches.values()
    }

    # Reserve still-visible associated palms for missing objects before allowing
    # unassociated missing states to claim them.
    missing_states = [
        state for state in states.values()
        if state.track_id not in observation_by_id
    ]
    for state in missing_states:
        if state.associated_palm_key in palms_by_key:
            reserved_palms.add(state.associated_palm_key)  # type: ignore[arg-type]

    for track_id, state in list(states.items()):
        state.previous_zone = state.current_zone
        state.last_update_at = now
        observation = observation_by_id.get(track_id)

        if observation is not None:
            state.detected = True
            state.confidence = observation.confidence
            state.box = observation.box
            state.detected_center = observation.center
            state.effective_center = observation.center
            state.last_detected_center = observation.center
            state.last_detected_at = now
            state.missing_frames = 0

            match = visible_matches.get(track_id)
            if match is not None:
                palm, distance = match
                transition = (
                    not state.grabbed
                    or state.grab_reason != "grabbed_by_vicinity"
                    or state.associated_palm_key != palm.key
                )
                state.grabbed = True
                state.grab_reason = "grabbed_by_vicinity"
                state.associated_palm_key = palm.key
                state.palm_distance = distance
                if transition:
                    print(
                        f"[GRAB] class={state.class_name} object_id={track_id} "
                        f"status=grabbed_by_vicinity palm={palm.label} "
                        f"distance={distance:.1f}px conf={observation.confidence:.3f}"
                    )
            else:
                state.grabbed = False
                state.grab_reason = "visible_not_grabbed"
                state.associated_palm_key = None
                state.palm_distance = None

        else:
            state.detected = False
            state.confidence = 0.0
            state.box = None
            state.detected_center = None
            state.missing_frames += 1

            selected_palm: Optional[PalmObservation] = None
            distance: Optional[float] = None

            if state.associated_palm_key is not None:
                selected_palm = palms_by_key.get(state.associated_palm_key)
                if selected_palm is not None and state.last_detected_center is not None:
                    distance = point_distance(
                        state.last_detected_center, selected_palm.palm
                    )

            if selected_palm is None and state.last_detected_center is not None:
                available = [p for p in palms if p.key not in reserved_palms]
                candidates = []
                for palm in available:
                    candidate_distance = point_distance(
                        state.last_detected_center, palm.palm
                    )
                    if candidate_distance <= missing_association_threshold(palm):
                        candidates.append((candidate_distance, palm))
                if candidates:
                    distance, selected_palm = min(candidates, key=lambda x: x[0])
                    reserved_palms.add(selected_palm.key)

            state.palm_distance = distance

            if (
                state.missing_frames >= MISSING_FRAMES_TO_GRAB
                and selected_palm is not None
            ):
                transition = (
                    not state.grabbed
                    or state.grab_reason != "grabbed_by_overlap"
                    or state.associated_palm_key != selected_palm.key
                )
                state.grabbed = True
                state.grab_reason = "grabbed_by_overlap"
                state.associated_palm_key = selected_palm.key
                state.effective_center = selected_palm.palm
                if transition:
                    distance_text = (
                        f"{distance:.1f}px" if distance is not None else "n/a"
                    )
                    print(
                        f"[GRAB] class={state.class_name} object_id={track_id} "
                        f"status=grabbed_by_overlap palm={selected_palm.label} "
                        f"missing_frames={state.missing_frames} "
                        f"last_object_to_palm={distance_text}"
                    )
            elif state.grabbed and state.associated_palm_key is not None:
                associated = palms_by_key.get(state.associated_palm_key)
                if associated is not None:
                    state.effective_center = associated.palm
                else:
                    state.effective_center = state.last_detected_center
            else:
                state.grabbed = False
                state.grab_reason = "temporarily_missing"
                state.effective_center = state.last_detected_center

            if (
                state.last_detected_at is not None
                and now - state.last_detected_at > LOST_STATE_TIMEOUT_SECONDS
                and state.associated_palm_key not in palms_by_key
            ):
                state.grabbed = False
                state.grab_reason = "lost"
                state.associated_palm_key = None
                state.effective_center = None

        state.current_zone = locate_zone(
            state.effective_center, zones, frame_width, frame_height
        )
        emit_zone_event(state, now)

        if state.current_zone == "steal":
            source = "detected_bbox" if state.detected else "assumed_palm"
            video_buffer.request_steal_clip(
                class_name=state.class_name,
                object_track_id=state.track_id,
                position_source=source,
                palm_label=palm_label(state.associated_palm_key),
                now=now,
            )

    # Remove stale logical states after they have been absent long enough.
    for track_id, state in list(states.items()):
        if (
            not state.detected
            and state.last_detected_at is not None
            and now - state.last_detected_at > TRACK_STATE_RETENTION_SECONDS
        ):
            print(
                f"[OBJECT EXPIRE] class={state.class_name} object_id={track_id}"
            )
            del states[track_id]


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
        f"[ZONE EVENT] class={state.class_name} object_id={state.track_id} "
        f"zone={zone.upper()} source={source} grabbed={state.grabbed} "
        f"reason={state.grab_reason} palm={palm_label(state.associated_palm_key)}"
    )
    state.last_zone_event_at[zone] = now


# =============================================================================
# Rendering and diagnostics
# =============================================================================


def _draw_zone_outline(
    frame: np.ndarray,
    corners: tuple[Point, Point, Point, Point],
    color: tuple[int, int, int],
    thickness: int,
    label: Optional[str] = None,
) -> None:
    polygon = np.array(
        [[int(round(x)), int(round(y))] for x, y in corners],
        dtype=np.int32,
    )
    cv2.polylines(frame, [polygon], True, color, thickness, cv2.LINE_AA)
    if label is None:
        return
    anchor_x = int(polygon[:, 0].min())
    anchor_y = int(polygon[:, 1].min())
    cv2.putText(
        frame,
        label,
        (anchor_x + 5, max(18, anchor_y + 22)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_zones(frame: np.ndarray, editor: ZoneEditor) -> None:
    height, width = frame.shape[:2]
    editor.frame_size = (width, height)
    for name in ZONE_NAMES:
        corners = zone_corners(editor.zones.get(name), width, height)
        if corners is None:
            continue
        color = ZONE_COLORS[name]
        thickness = 3 if name == editor.active_zone else 2
        _draw_zone_outline(frame, corners, color, thickness, name.upper())

    preview_color = ZONE_COLORS[editor.active_zone]
    if editor.draw_step == 1 and editor.point1 is not None:
        cv2.circle(frame, editor.point1, 5, preview_color, -1, cv2.LINE_AA)
        if editor.preview_point is not None:
            cv2.line(
                frame,
                editor.point1,
                editor.preview_point,
                preview_color,
                2,
                cv2.LINE_AA,
            )
            cv2.circle(frame, editor.preview_point, 4, preview_color, 1, cv2.LINE_AA)
    elif (
        editor.draw_step == 2
        and editor.point1 is not None
        and editor.point2 is not None
    ):
        p1 = (float(editor.point1[0]), float(editor.point1[1]))
        p2 = (float(editor.point2[0]), float(editor.point2[1]))
        cv2.circle(frame, editor.point1, 5, preview_color, -1, cv2.LINE_AA)
        cv2.circle(frame, editor.point2, 5, preview_color, -1, cv2.LINE_AA)
        cv2.line(frame, editor.point1, editor.point2, preview_color, 2, cv2.LINE_AA)
        if editor.preview_point is not None:
            p3 = (
                float(editor.preview_point[0]),
                float(editor.preview_point[1]),
            )
            try:
                preview_corners = zone_corners_from_points(p1, p2, p3)
                _draw_zone_outline(frame, preview_corners, preview_color, 2)
            except ValueError:
                pass


def draw_people_and_palms(
    frame: np.ndarray,
    palms: list[PalmObservation],
    person_boxes: dict[int, Box],
) -> None:
    for person_id, box in person_boxes.items():
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 1)
        cv2.putText(
            frame, f"person P{person_id}", (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 0), 1, cv2.LINE_AA,
        )

    for palm in palms:
        elbow = tuple(int(round(v)) for v in palm.elbow)
        wrist = tuple(int(round(v)) for v in palm.wrist)
        proxy = tuple(int(round(v)) for v in palm.palm)
        cv2.line(frame, elbow, wrist, (255, 180, 0), 2, cv2.LINE_AA)
        cv2.line(frame, wrist, proxy, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, wrist, 4, (255, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, proxy, 7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            frame, palm.label, (proxy[0] + 7, proxy[1] - 7),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA,
        )


def object_color(track_id: int) -> tuple[int, int, int]:
    # Deterministic vivid BGR color from track ID.
    return (
        70 + (track_id * 53) % 185,
        70 + (track_id * 97) % 185,
        70 + (track_id * 149) % 185,
    )


def draw_object_state(frame: np.ndarray, state: ObjectTrackState) -> None:
    color = object_color(state.track_id)
    if state.box is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in state.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{state.class_name} ID{state.track_id} {state.confidence:.2f}",
            (x1, max(18, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA,
        )

    if state.effective_center is not None:
        point = tuple(int(round(v)) for v in state.effective_center)
        center_color = color if state.detected else (0, 165, 255)
        cv2.circle(frame, point, 7, center_color, -1, cv2.LINE_AA)
        source = "bbox" if state.detected else "palm/last"
        cv2.putText(
            frame,
            f"{state.class_name}#{state.track_id} {source} {state.current_zone}",
            (point[0] + 8, point[1] + 17),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, center_color, 1, cv2.LINE_AA,
        )

    if state.associated_palm_key is not None and state.effective_center is not None:
        # The palm itself is drawn elsewhere; label association near object.
        point = tuple(int(round(v)) for v in state.effective_center)
        cv2.putText(
            frame,
            f"held by {palm_label(state.associated_palm_key)}",
            (point[0] + 8, point[1] + 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA,
        )


def draw_status_panel(
    frame: np.ndarray,
    states: dict[int, ObjectTrackState],
    start_row: int = 55,
    max_rows: int = 12,
) -> None:
    ordered = sorted(states.values(), key=lambda s: (s.class_name, s.track_id))
    for index, state in enumerate(ordered[:max_rows]):
        row = start_row + 21 * index
        source = "bbox" if state.detected else (
            "palm" if state.grabbed else "last/none"
        )
        line = (
            f"{state.class_name}#{state.track_id} det={'Y' if state.detected else 'N'} "
            f"miss={state.missing_frames} grab={'Y' if state.grabbed else 'N'} "
            f"{state.grab_reason} palm={palm_label(state.associated_palm_key)} "
            f"src={source} zone={state.current_zone}"
        )
        cv2.putText(
            frame, line, (15, row), cv2.FONT_HERSHEY_SIMPLEX,
            0.43, (255, 255, 255), 1, cv2.LINE_AA,
        )
    if len(ordered) > max_rows:
        cv2.putText(
            frame, f"... {len(ordered) - max_rows} more object tracks",
            (15, start_row + 21 * max_rows),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1,
            cv2.LINE_AA,
        )


def print_periodic_status(
    states: dict[int, ObjectTrackState],
    palms: list[PalmObservation],
    now: float,
    holder: dict[str, float],
) -> None:
    if now - holder.get("last", -1e9) < STATUS_PRINT_INTERVAL_SECONDS:
        return
    holder["last"] = now
    palm_names = ",".join(p.label for p in palms) if palms else "none"
    print(
        f"[STATUS] people={len(set(p.person_id for p in palms))} "
        f"palms={palm_names} object_tracks={len(states)}"
    )
    for state in sorted(states.values(), key=lambda s: (s.class_name, s.track_id)):
        source = "bbox" if state.detected else (
            "palm" if state.grabbed else "last/none"
        )
        distance = "n/a" if state.palm_distance is None else f"{state.palm_distance:.1f}px"
        print(
            f"  class={state.class_name:<8} id={state.track_id:<4} "
            f"det={str(state.detected):<5} conf={state.confidence:.3f} "
            f"missing={state.missing_frames:<3} grabbed={str(state.grabbed):<5} "
            f"reason={state.grab_reason:<21} "
            f"palm={palm_label(state.associated_palm_key):<10} "
            f"distance={distance:<9} source={source:<9} zone={state.current_zone}"
        )


def print_controls() -> None:
    print(
        "\nControls:\n"
        "  1 / 2 / 3       select INITIAL / SORT / STEAL zone\n"
        "  Left click x3    draw zone: width edge, then height point\n"
        "  Right click      cancel draw or delete selected zone\n"
        "  `               delete all zones\n"
        "  R               reset logical object states\n"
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
    print(f"[CONFIG] object_tracker={OBJECT_TRACKER}")
    print(f"[CONFIG] person_tracker={PERSON_TRACKER}")
    print(f"[CONFIG] stream={STREAM_URL}")

    detector = YOLO(DETECTOR_MODEL_PATH)
    pose_model = YOLO(POSE_MODEL_PATH)
    target_classes = resolve_target_classes(detector)
    mouse_class_id = next(
        (class_id for class_id, name in target_classes.items()
         if name.lower() == "mouse"),
        None,
    )
    print(
        f"[CONFIG] raw mouse overlay confidence="
        f"{MOUSE_OVERLAY_CONFIDENCE:.2f}"
    )

    states: dict[int, ObjectTrackState] = {}
    zones = load_zones()
    editor = ZoneEditor(zones=zones)
    video_buffer = RollingVideoBuffer()

    store = FrameStore()
    stop_event = threading.Event()
    capture_thread = threading.Thread(
        target=capture_worker,
        args=(store, stop_event),
        name="Capture",
        daemon=True,
    )

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, WINDOW_WIDTH, WINDOW_HEIGHT)
    cv2.setMouseCallback(WINDOW_TITLE, mouse_callback, editor)

    capture_thread.start()
    print_controls()

    detector_args = {
        "persist": True,
        "tracker": OBJECT_TRACKER,
        "conf": DETECTION_CONFIDENCE,
        "imgsz": IMAGE_SIZE,
        "device": DEVICE,
        "half": USE_HALF,
        "max_det": MAX_DETECTIONS,
        "classes": list(target_classes.keys()),
        "verbose": False,
    }
    pose_args = {
        "persist": True,
        "tracker": PERSON_TRACKER,
        "conf": POSE_CONFIDENCE,
        "imgsz": IMAGE_SIZE,
        "device": DEVICE,
        "half": USE_HALF,
        "max_det": 20,
        "verbose": False,
    }

    last_frame_id = -1
    paused = False
    last_display: Optional[np.ndarray] = None
    status_holder = {"last": -1e9}

    try:
        while not stop_event.is_set():
            if paused and last_display is not None:
                display = last_display.copy()
                now = time.monotonic()
            else:
                new_frame_id, frame = store.get_frame(last_frame_id)
                if frame is None:
                    placeholder = np.zeros(
                        (WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8
                    )
                    cv2.putText(
                        placeholder, store.get_status(), (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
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
                    detector_result = detector.track(frame, **detector_args)[0]
                    pose_result = pose_model.track(frame, **pose_args)[0]
                except Exception as error:
                    print(f"[ERROR] Tracking/inference failed: {error}")
                    time.sleep(0.05)
                    continue

                inference_ms = (time.perf_counter() - inference_start) * 1000.0
                observations = parse_tracked_objects(
                    detector_result, target_classes
                )
                palms, person_boxes = parse_tracked_palms(
                    pose_result, frame_width, frame_height
                )

                update_all_states(
                    states=states,
                    observations=observations,
                    palms=palms,
                    zones=editor.zones,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    now=now,
                    video_buffer=video_buffer,
                )

                display = frame.copy()
                raw_mouse_count = draw_all_mouse_detections(
                    display, detector_result, mouse_class_id
                )
                draw_zones(display, editor)
                draw_people_and_palms(display, palms, person_boxes)
                for state in states.values():
                    draw_object_state(display, state)

                buffer_count, buffer_duration, cooldown, post_remaining = (
                    video_buffer.status(now)
                )
                cv2.putText(
                    display,
                    f"{store.get_status()} | inference {inference_ms:.1f}ms | "
                    f"persons {len(person_boxes)} | palms {len(palms)} | "
                    f"objects {len(observations)}/{len(states)} | "
                    f"raw mice {raw_mouse_count} | "
                    f"zone mode {editor.active_zone.upper()}",
                    (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.53,
                    (0, 255, 255), 2, cv2.LINE_AA,
                )
                cv2.putText(
                    display,
                    f"buffer {buffer_duration:.1f}s/{buffer_count}f | "
                    f"post-event {post_remaining:.1f}s | cooldown {cooldown:.1f}s",
                    (15, frame_height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (0, 255, 255), 1, cv2.LINE_AA,
                )
                cv2.putText(
                    display,
                    "1/2/3 zone | LMB x3 draw | RMB cancel/delete | ` clear | "
                    "R reset | P pause | S save | Q quit",
                    (15, frame_height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                    (0, 255, 255), 1, cv2.LINE_AA,
                )
                draw_status_panel(display, states)
                print_periodic_status(states, palms, now, status_holder)

                # Buffer the final annotated frame.
                video_buffer.add_frame(display, now)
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
                editor.reset_draw()
                print("[UI] Active zone: INITIAL")
            elif ascii_key == ord("2"):
                editor.active_zone = "sort"
                editor.reset_draw()
                print("[UI] Active zone: SORT")
            elif ascii_key == ord("3"):
                editor.active_zone = "steal"
                editor.reset_draw()
                print("[UI] Active zone: STEAL")
            elif ascii_key == ord("`"):
                for name in ZONE_NAMES:
                    editor.zones[name] = None
                save_zones(editor.zones)
                print("[ZONES] Deleted all zones")
            elif ascii_key == ord("r"):
                states.clear()
                print("[STATE] Cleared logical object states")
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
                    str(path), last_display,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
                print(f"[SNAPSHOT] {'Saved' if ok else 'Failed'}: {path}")

    finally:
        print("[APP] Stopping")
        stop_event.set()
        capture_thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 1.0)
        video_buffer.join_writers()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
