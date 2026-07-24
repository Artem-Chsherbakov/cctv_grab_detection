"""
YOLO11-seg multi-person, multi-object grab and zone tracker with mask centroids.

Core behavior
-------------
- Tracks every configured object instance with YOLO11-seg + BoT-SORT raw IDs.
- Computes each visible object center as the arithmetic mean of all pixels
  belonging to its predicted binary instance mask, never from its bounding box.
- Draws every predicted instance mask, including tentative detections that do
  not yet have a tracker ID.
- Tracks every person with a separate pose-model ByteTrack instance.
- Represents each hand as a persistent palm key: (person_track_id, left/right).
- Associates an object with every palm inside that palm's own reach radius.
- Uses the midpoint of all associated palms for zone logic when two or more
  palms hold an object; the UI draws a marker at each associated palm instead.
- If an object disappears, it is considered grabbed only when at least one palm
  was inside the object's disappearance vicinity; otherwise it is simply lost.
- Maintains stable logical object IDs across raw tracker-ID changes using associated
  palms first, velocity prediction second, and a coordinate-memory fallback.
- Supports persistent INITIAL, SORT, and STEAL oriented rectangles.
- A grabbed object triggers STEAL when either its inferred position or any
  currently associated palm enters the STEAL zone.
- STEAL video clips, zone-event logs, and UI spotlight apply only to classes
  listed in STEAL_TRIGGER_CLASS_NAMES; other classes in the STEAL zone are ignored.
- Saves an annotated clip containing ~10 s before and 1 s after a STEAL event.
- MediaPipe hand landmarks refine palm position when the model returns hands:
  each hand is linked to the nearest YOLO pose wrist, palm center = mean of
  landmarks 0/5/9/13/17, interaction radius = max distance to fingertips
  4/8/12/16/20. Per-person wrists without a MediaPipe hand use skeleton extrapolation.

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

import argparse
import json
import math
import os
import urllib.request

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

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
import mediapipe as mp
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
WEBCAM_DEVICE_INDEX = 1

NET = True
USE_WEBCAM = False
CAPTURE_MODE = "net"
USERNAME = ""
PASSWORD = ""
HOST = ""
CHANNEL = 1
STREAM_URL = ""


def configure_capture_mode(mode: str) -> None:
    global NET, USE_WEBCAM, CAPTURE_MODE, USERNAME, PASSWORD, HOST, CHANNEL, STREAM_URL

    if mode not in {"net", "local", "web"}:
        raise ValueError(f"Unsupported capture mode: {mode!r}")

    CAPTURE_MODE = mode
    NET = mode == "net"
    USE_WEBCAM = mode == "web"

    if USE_WEBCAM:
        STREAM_URL = WEBCAM_DEVICE_INDEX
        return

    if NET:
        USERNAME = os.environ["CAMERA_LOGIN"]
        PASSWORD = os.environ["CAMERA_PASSWORD"]
        HOST = "192.168.3.11"
        CHANNEL = 14
        STREAM_URL = build_rtsp_url(CHANNEL, "main")
    else:
        USERNAME = "admin"
        PASSWORD = "123456"
        HOST = "192.168.3.108"
        CHANNEL = 1
        STREAM_URL = build_rtsp_url_standalone()


def stream_label() -> str:
    if USE_WEBCAM:
        return f"webcam:{WEBCAM_DEVICE_INDEX}"
    return str(STREAM_URL)

DETECTOR_MODEL_PATH = "yolo11x-seg.pt"
POSE_MODEL_PATH = "yolo11x-pose.pt"

# All instances of every class in this list are tracked independently.
TARGET_CLASS_NAMES = ["apple", "orange", "mouse"]

# STEAL zone events, video clips, and spotlight UI apply only to these classes.
STEAL_TRIGGER_CLASS_NAMES = ["orange"]

# MediaPipe hand landmarks refine palm position and interaction radius.
HAND_LANDMARKER_MODEL_PATH = Path("hand_landmarker.task")
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/"
    "hand_landmarker.task"
)
DRAW_MEDIAPIPE_HAND_SKELETON = True
MAX_MEDIAPIPE_HANDS = 4
# Model pipeline minimums for HandLandmarker; palm estimation is not gated here.
MEDIAPIPE_MODEL_MIN_CONFIDENCE = 0.3
MEDIAPIPE_WRIST_MATCH_MIN_DISTANCE_PIXELS = 80.0
MEDIAPIPE_WRIST_MATCH_MAX_DISTANCE_FRACTION = 0.15
PALM_CENTER_INDICES = (0, 5, 9, 13, 17)
FINGERTIP_INDICES = (4, 8, 12, 16, 20)
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()

DETECTION_CONFIDENCE = 0.25
# Draw every raw segmentation instance at or above this confidence, even when
# the tracker has not assigned it a persistent ID yet.
SEGMENTATION_OVERLAY_CONFIDENCE = DETECTION_CONFIDENCE
MASK_THRESHOLD = 0.50
MASK_OVERLAY_ALPHA = 0.35
POSE_CONFIDENCE = 0.30
MIN_KEYPOINT_CONFIDENCE = 0.30
IMAGE_SIZE = 960
MAX_DETECTIONS = 150

# Object tracking uses a custom BoT-SORT configuration.  The camera is fixed,
# so global-motion compensation is disabled.  A longer track buffer keeps raw
# tracks alive through short hand occlusions.  Application-level palm-aware
# logical reassociation below remains the final authority on physical identity.
OBJECT_TRACKER_CONFIG = Path("botsort_small_objects.yaml")
OBJECT_TRACKER = str(OBJECT_TRACKER_CONFIG)
PERSON_TRACKER = "bytetrack.yaml"

# Palm-aware logical ID recovery.  Raw tracker IDs are treated as temporary.
# New raw IDs are matched one-to-one to existing logical objects using the
# associated palm position while held, or a smoothed velocity prediction while
# freely moving.
LOGICAL_MATCH_MIN_PIXELS = 24.0
LOGICAL_MATCH_MAX_PIXELS = 160.0
LOGICAL_MATCH_BOX_SCALE = 1.75
GRABBED_MATCH_THRESHOLD_MULTIPLIER = 1.75
MAX_VELOCITY_PREDICTION_SECONDS = 1.25
VELOCITY_EMA_ALPHA = 0.65

PALM_EXTENSION_FOREARM = 0.42

# A palm's personal object-association radius is measured from the projected
# wrist position to the projected palm position, then multiplied by this value.
# With the default palm projection, this is 1.2 * 0.42 = 0.504 forearm lengths.
PALM_REACH_MULTIPLIER = 1.5
MIN_PALM_REACH_PIXELS = 12.0

# Missing-object inference. A disappearance can become a grab only when one or
# more palms were inside their personal reach radius on the first missing frame.
MISSING_FRAMES_TO_GRAB = 4
LOST_STATE_TIMEOUT_SECONDS = 3.0
TRACK_STATE_RETENTION_SECONDS = 15.0

# Short class-aware coordinate memory used to reconnect a newly issued detector
# ID to the same logical object after a brief occlusion or tracker ID switch.
REASSOCIATE_NEW_TRACKS = True
OBJECT_COORDINATE_BANK_SECONDS = 3.0
OBJECT_COORDINATE_BANK_MAX_ENTRIES = 1200
OBJECT_MEMORY_MATCH_MIN_PIXELS = 18.0
OBJECT_MEMORY_MATCH_MAX_PIXELS = 65.0
OBJECT_MEMORY_MATCH_BOX_SCALE = 0.65

STATUS_PRINT_INTERVAL_SECONDS = 0.50
ZONE_EVENT_COOLDOWN_SECONDS = 5.0

# On STEAL zone-event trigger: live UI spotlight (bright inside circle only).
# Not written into saved event video clips.
STEAL_HIGHLIGHT_ENABLED = True
STEAL_HIGHLIGHT_DURATION_SECONDS = 1.5
STEAL_HIGHLIGHT_OVERLAY_ALPHA = 0.5
STEAL_HIGHLIGHT_CIRCLE_RADIUS = 28
STEAL_HIGHLIGHT_CIRCLE_THICKNESS = 4

WINDOW_TITLE = "YOLO11-Seg Mask-Centroid Grab + Zone Tracker"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
OPEN_TIMEOUT_MS = 5000
READ_TIMEOUT_MS = 2000

ZONES_FILE = Path("grab_zones.json")
SNAPSHOT_DIR = Path("grab_zone_snapshots")
JPEG_QUALITY = 94

VIDEO_BUFFER_SECONDS = 10.0
POST_EVENT_SECONDS = 5.0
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


def ensure_object_tracker_config() -> None:
    """Write a BoT-SORT configuration tuned for fixed-camera small objects.

    ReID is intentionally disabled here.  Generic appearance embeddings are
    usually weak for tiny, visually similar objects and add substantial cost.
    Physical identity across complete occlusion is handled by the palm-aware
    logical layer in this script.
    """
    config = """# Auto-generated by grab_zone_tracker_botsort_palm_reid.py
tracker_type: botsort
track_high_thresh: 0.20
track_low_thresh: 0.05
new_track_thresh: 0.20
track_buffer: 90
match_thresh: 0.85
fuse_score: True
gmc_method: none
proximity_thresh: 0.50
appearance_thresh: 0.80
with_reid: False
model: auto
"""
    try:
        if (
            not OBJECT_TRACKER_CONFIG.exists()
            or OBJECT_TRACKER_CONFIG.read_text(encoding="utf-8") != config
        ):
            OBJECT_TRACKER_CONFIG.write_text(config, encoding="utf-8")
            print(
                f"[TRACKER] Wrote object tracker config: "
                f"{OBJECT_TRACKER_CONFIG.resolve()}"
            )
    except OSError as error:
        raise RuntimeError(
            f"Could not create {OBJECT_TRACKER_CONFIG}: {error}"
        ) from error


# =============================================================================
# MediaPipe hand detection and palm refinement
# =============================================================================


def download_hand_landmarker_model(model_path: Path) -> None:
    if model_path.exists():
        return

    print("Downloading MediaPipe hand landmark model...")
    try:
        urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, model_path)
    except Exception as exc:
        raise RuntimeError(
            "Could not download hand_landmarker.task. "
            "Check the internet connection or download the model manually."
        ) from exc

    print(f"[CONFIG] Hand model saved to: {model_path.resolve()}")


def run_mediapipe_hand_landmarker(
    landmarker: mp.tasks.vision.HandLandmarker,
    frame: np.ndarray,
    timestamp_ms: int,
) -> list[list[tuple[int, int]]]:
    """Return 21-point hand landmark pixel lists from MediaPipe (empty if none)."""
    frame_height, frame_width = frame.shape[:2]
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    if not result.hand_landmarks:
        return []

    hand_point_sets: list[list[tuple[int, int]]] = []
    for hand_landmarks in result.hand_landmarks:
        if not hand_landmarks:
            continue
        points = [
            mediapipe_landmark_to_point(landmark, frame_width, frame_height)
            for landmark in hand_landmarks
        ]
        if len(points) >= 21:
            hand_point_sets.append(points)
    return hand_point_sets


def palm_center_from_landmarks(
    points: list[tuple[int, int]],
) -> tuple[float, float]:
    xs = [points[index][0] for index in PALM_CENTER_INDICES]
    ys = [points[index][1] for index in PALM_CENTER_INDICES]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def interaction_radius_from_landmarks(
    points: list[tuple[int, int]],
    palm_center: tuple[float, float],
) -> float:
    return max(
        mediapipe_euclidean_distance(palm_center, points[tip_index])
        for tip_index in FINGERTIP_INDICES
    )


def wrist_match_distance_limit(palm: PalmObservation) -> float:
    return max(
        MEDIAPIPE_WRIST_MATCH_MIN_DISTANCE_PIXELS,
        palm.person_height * MEDIAPIPE_WRIST_MATCH_MAX_DISTANCE_FRACTION,
    )


def build_palms_from_pose_and_mediapipe(
    pose_result: object,
    hand_landmark_sets: list[list[tuple[int, int]]],
    frame_width: int,
    frame_height: int,
) -> tuple[list[PalmObservation], dict[int, Box]]:
    """
    Build per-person palms from YOLO pose, refined by MediaPipe when hands exist.

    Each MediaPipe hand is assigned to the nearest unused pose wrist. Wrists
    without a MediaPipe hand keep skeleton extrapolation for that person/side.
    """
    palms, person_boxes = parse_tracked_palms(
        pose_result, frame_width, frame_height
    )
    if not hand_landmark_sets:
        return palms, person_boxes

    palm_by_key = {palm.key: palm for palm in palms}
    match_candidates: list[tuple[float, int, PalmKey]] = []

    for hand_index, points in enumerate(hand_landmark_sets):
        palm_center = palm_center_from_landmarks(points)
        for palm in palms:
            distance = point_distance(palm.wrist, palm_center)
            if distance <= wrist_match_distance_limit(palm):
                match_candidates.append((distance, hand_index, palm.key))

    match_candidates.sort(key=lambda item: item[0])
    used_hands: set[int] = set()
    used_palm_keys: set[PalmKey] = set()

    for _distance, hand_index, palm_key in match_candidates:
        if hand_index in used_hands or palm_key in used_palm_keys:
            continue

        points = hand_landmark_sets[hand_index]
        palm_center = palm_center_from_landmarks(points)
        palm = palm_by_key[palm_key]
        palm.palm = clamp_point(palm_center, frame_width, frame_height)
        palm.interaction_radius = interaction_radius_from_landmarks(
            points, palm_center
        )
        palm.landmark_points = list(points)
        palm.uses_mediapipe = True
        used_hands.add(hand_index)
        used_palm_keys.add(palm_key)

    return palms, person_boxes


def mediapipe_landmark_to_point(
    landmark,
    width: int,
    height: int,
) -> tuple[int, int]:
    x = int(landmark.x * width)
    y = int(landmark.y * height)
    return (
        max(0, min(width - 1, x)),
        max(0, min(height - 1, y)),
    )


def mediapipe_euclidean_distance(
    first: tuple[int, int],
    second: tuple[int, int],
) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def draw_mediapipe_hand_skeleton(
    frame: np.ndarray,
    landmark_points: list[tuple[int, int]],
    label: Optional[str] = None,
) -> None:
    if len(landmark_points) < 21:
        return

    for start_index, end_index in HAND_CONNECTIONS:
        cv2.line(
            frame,
            landmark_points[start_index],
            landmark_points[end_index],
            (80, 220, 80),
            3,
            cv2.LINE_AA,
        )

    for landmark_index, point in enumerate(landmark_points):
        is_fingertip = landmark_index in {4, 8, 12, 16, 20}
        radius = 7 if is_fingertip else 5
        cv2.circle(
            frame,
            point,
            radius,
            (40, 40, 255) if is_fingertip else (255, 180, 40),
            -1,
            cv2.LINE_AA,
        )

    if label is None:
        return

    min_x = min(point[0] for point in landmark_points)
    min_y = min(point[1] for point in landmark_points)
    cv2.putText(
        frame,
        label,
        (min_x, max(25, min_y - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_mediapipe_hand_landmarks(
    frame: np.ndarray,
    hand_landmark_sets: list[list[tuple[int, int]]],
) -> None:
    """Draw all MediaPipe hand landmark sets returned by the model."""
    if not DRAW_MEDIAPIPE_HAND_SKELETON:
        return

    for hand_index, landmark_points in enumerate(hand_landmark_sets):
        draw_mediapipe_hand_skeleton(
            frame,
            landmark_points,
            label=f"hand {hand_index + 1}",
        )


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
    skeleton_palm: Point = (0.0, 0.0)
    uses_mediapipe: bool = False
    interaction_radius: Optional[float] = None
    landmark_points: Optional[list[tuple[int, int]]] = None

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
    # Full-resolution uint8 binary instance mask in original-frame coordinates.
    mask: np.ndarray
    mask_area: int
    # Arithmetic mean of x/y coordinates of every foreground mask pixel.
    center: Point


@dataclass
class ObjectTrackState:
    # Stable logical ID shown in the UI and retained across detector ID changes.
    track_id: int
    class_id: int
    class_name: str

    # Current raw tracker ID and all raw IDs observed for this logical object.
    tracker_id: Optional[int] = None
    tracker_id_aliases: set[int] = field(default_factory=set)

    detected: bool = False
    confidence: float = 0.0
    box: Optional[Box] = None
    mask: Optional[np.ndarray] = None
    mask_area: int = 0
    detected_center: Optional[Point] = None
    effective_center: Optional[Point] = None
    last_detected_center: Optional[Point] = None
    last_detected_at: Optional[float] = None
    last_update_at: float = 0.0

    # Smoothed image-plane motion of the last visible detection.  This is used
    # only when no associated palm is available during ID recovery.
    velocity: Point = (0.0, 0.0)
    predicted_center: Optional[Point] = None
    last_recovery_source: str = "none"

    missing_frames: int = 0
    grabbed: bool = False
    grab_reason: str = "not_grabbed"

    # An object may be linked to multiple palms at once. The set is frozen on
    # the first missing frame and is not populated by palms that arrive later.
    associated_palm_keys: set[PalmKey] = field(default_factory=set)
    palm_distances: dict[PalmKey, float] = field(default_factory=dict)

    current_zone: str = "outside"
    previous_zone: str = "outside"
    # Associated palms that independently caused the current STEAL state.
    zone_trigger_palm_keys: set[PalmKey] = field(default_factory=set)
    last_zone_event_at: dict[str, float] = field(default_factory=dict)

    def reset_runtime(self) -> None:
        self.tracker_id = None
        self.tracker_id_aliases.clear()
        self.detected = False
        self.confidence = 0.0
        self.box = None
        self.mask = None
        self.mask_area = 0
        self.detected_center = None
        self.effective_center = None
        self.last_detected_center = None
        self.last_detected_at = None
        self.last_update_at = 0.0
        self.velocity = (0.0, 0.0)
        self.predicted_center = None
        self.last_recovery_source = "none"
        self.missing_frames = 0
        self.grabbed = False
        self.grab_reason = "not_grabbed"
        self.associated_palm_keys.clear()
        self.palm_distances.clear()
        self.current_zone = "outside"
        self.previous_zone = "outside"
        self.zone_trigger_palm_keys.clear()
        self.last_zone_event_at.clear()


@dataclass(frozen=True)
class ObjectCoordinateMemory:
    logical_id: int
    class_id: int
    center: Point
    recorded_at: float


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
    if USE_WEBCAM:
        capture = cv2.VideoCapture(WEBCAM_DEVICE_INDEX)
    else:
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


def extract_binary_masks(result: object) -> list[np.ndarray]:
    """Return one full-resolution uint8 mask per result row.

    ``retina_masks=True`` normally makes ``masks.data`` match the source frame.
    The resize fallback keeps this script compatible with older/newer Ultralytics
    releases or configurations that return inference-resolution masks.
    """
    masks_object = getattr(result, "masks", None)
    masks_data = getattr(masks_object, "data", None)
    if masks_data is None:
        return []

    masks_np = masks_data.detach().float().cpu().numpy()
    original_shape = getattr(result, "orig_shape", None)
    if original_shape is None:
        original_height, original_width = masks_np.shape[-2:]
    else:
        original_height, original_width = map(int, original_shape)

    binary_masks: list[np.ndarray] = []
    for probability_mask in masks_np:
        if probability_mask.shape != (original_height, original_width):
            probability_mask = cv2.resize(
                probability_mask,
                (original_width, original_height),
                interpolation=cv2.INTER_LINEAR,
            )
        binary_masks.append(
            (probability_mask >= MASK_THRESHOLD).astype(np.uint8)
        )
    return binary_masks


def centroid_from_binary_mask(mask: np.ndarray) -> Optional[Point]:
    """Compute (mean x, mean y) over all non-zero object pixels."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def parse_tracked_objects(
    result: object,
    target_classes: dict[int, str],
) -> list[ObjectObservation]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    ids_tensor = getattr(boxes, "id", None)
    if ids_tensor is None:
        # Tentative masks are still rendered by draw_all_segmentation_detections.
        return []

    binary_masks = extract_binary_masks(result)
    if not binary_masks:
        print("[WARN] Segmentation result returned boxes but no masks")
        return []

    xyxy = boxes.xyxy.detach().cpu().numpy()
    confs = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)
    track_ids = ids_tensor.detach().cpu().numpy().astype(int)

    row_count = min(
        len(xyxy), len(confs), len(classes), len(track_ids), len(binary_masks)
    )
    if row_count != len(xyxy) or row_count != len(binary_masks):
        print(
            f"[WARN] Result row mismatch: boxes={len(xyxy)} "
            f"masks={len(binary_masks)} ids={len(track_ids)}"
        )

    observations: list[ObjectObservation] = []
    for index in range(row_count):
        class_id = int(classes[index])
        if class_id not in target_classes:
            continue

        binary_mask = binary_masks[index]
        centroid = centroid_from_binary_mask(binary_mask)
        if centroid is None:
            continue

        box: Box = tuple(float(v) for v in xyxy[index])  # type: ignore
        observations.append(
            ObjectObservation(
                track_id=int(track_ids[index]),
                class_id=class_id,
                class_name=target_classes[class_id],
                confidence=float(confs[index]),
                box=box,
                mask=binary_mask,
                mask_area=int(binary_mask.sum()),
                center=centroid,
            )
        )
    return observations


def draw_all_segmentation_detections(
    frame: np.ndarray,
    result: object,
    target_classes: dict[int, str],
) -> int:
    """Render all target masks and their pixel-mean centroids.

    This intentionally does not require ``boxes.id``. New/tentative instances
    therefore appear immediately, while the logical state layer only receives
    rows that already have persistent tracker IDs.
    """
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return 0

    binary_masks = extract_binary_masks(result)
    if not binary_masks:
        return 0

    confs = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)
    ids_tensor = getattr(boxes, "id", None)
    track_ids: Optional[np.ndarray]
    if ids_tensor is None:
        track_ids = None
    else:
        track_ids = ids_tensor.detach().cpu().numpy().astype(int)

    row_count = min(len(confs), len(classes), len(binary_masks))
    drawn = 0
    for index in range(row_count):
        confidence = float(confs[index])
        class_id = int(classes[index])
        if class_id not in target_classes:
            continue
        if confidence < SEGMENTATION_OVERLAY_CONFIDENCE:
            continue

        binary_mask = binary_masks[index]
        centroid = centroid_from_binary_mask(binary_mask)
        if centroid is None:
            continue

        track_id = (
            int(track_ids[index])
            if track_ids is not None and index < len(track_ids)
            else None
        )
        color_seed = track_id if track_id is not None else (index + 1) * 101
        color = object_color(color_seed)
        mask_bool = binary_mask.astype(bool)

        # Alpha blend only foreground pixels, avoiding a full-frame overlay copy.
        original_pixels = frame[mask_bool].astype(np.float32)
        color_pixels = np.asarray(color, dtype=np.float32)
        frame[mask_bool] = np.clip(
            (1.0 - MASK_OVERLAY_ALPHA) * original_pixels
            + MASK_OVERLAY_ALPHA * color_pixels,
            0,
            255,
        ).astype(np.uint8)

        contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            cv2.drawContours(frame, contours, -1, color, 2, cv2.LINE_AA)

        center_px = tuple(int(round(value)) for value in centroid)
        cv2.drawMarker(
            frame,
            center_px,
            color,
            markerType=cv2.MARKER_CROSS,
            markerSize=14,
            thickness=2,
            line_type=cv2.LINE_AA,
        )
        label = (
            f"{target_classes[class_id]} T{track_id}"
            if track_id is not None
            else f"{target_classes[class_id]} tentative"
        )
        cv2.putText(
            frame,
            f"{label} {confidence:.2f} px={int(binary_mask.sum())} "
            f"c=({centroid[0]:.1f},{centroid[1]:.1f})",
            (center_px[0] + 8, max(18, center_px[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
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
                    skeleton_palm=palm,
                )
            )
    return palms, boxes_by_person


# =============================================================================
# Multi-instance association and state update
# =============================================================================


def palm_reach_threshold(palm: PalmObservation) -> float:
    """Return this palm's object-interaction radius in pixels."""
    if palm.uses_mediapipe and palm.interaction_radius is not None:
        return max(MIN_PALM_REACH_PIXELS, palm.interaction_radius)

    projected_distance = point_distance(palm.wrist, palm.palm)
    return max(MIN_PALM_REACH_PIXELS, PALM_REACH_MULTIPLIER * projected_distance)


def palm_label(key: PalmKey) -> str:
    return f"P{key[0]}:{key[1]}"


def palm_labels(keys: set[PalmKey]) -> str:
    if not keys:
        return "none"
    return ",".join(palm_label(key) for key in sorted(keys))


def palms_centroid(palms: list[PalmObservation]) -> Optional[Point]:
    if not palms:
        return None
    return (
        float(sum(palm.palm[0] for palm in palms) / len(palms)),
        float(sum(palm.palm[1] for palm in palms) / len(palms)),
    )


def get_object_display_positions(
    state: ObjectTrackState,
    palms_by_key: dict[PalmKey, PalmObservation],
) -> list[Point]:
    """Return per-palm markers when palms are linked; otherwise bbox/inferred."""
    palm_positions: list[Point] = []
    for key in sorted(state.associated_palm_keys):
        palm = palms_by_key.get(key)
        if palm is not None:
            palm_positions.append(palm.palm)
    if palm_positions:
        return palm_positions
    if state.detected and state.detected_center is not None:
        return [state.detected_center]
    if state.effective_center is not None:
        return [state.effective_center]
    return []


class StealHighlightManager:
    def __init__(self) -> None:
        self._expires_at_by_logical_id: dict[int, float] = {}

    def register(self, logical_id: int, now: float) -> None:
        if not STEAL_HIGHLIGHT_ENABLED:
            return
        self._expires_at_by_logical_id[logical_id] = (
            now + STEAL_HIGHLIGHT_DURATION_SECONDS
        )

    def active_logical_ids(self, now: float) -> set[int]:
        self._expires_at_by_logical_id = {
            logical_id: expires_at
            for logical_id, expires_at in self._expires_at_by_logical_id.items()
            if expires_at > now
        }
        return set(self._expires_at_by_logical_id)


def locate_object_zone(
    state: ObjectTrackState,
    palms_by_key: dict[PalmKey, PalmObservation],
    zones: dict[str, Optional[NormZone]],
    frame_width: int,
    frame_height: int,
) -> tuple[str, set[PalmKey]]:
    """Locate an object and allow either associated hand to trigger STEAL.

    The object's inferred center is still used for INITIAL/SORT/STEAL testing.
    Additionally, once an object is considered grabbed, every currently visible
    associated palm is checked independently against the STEAL zone. Therefore,
    one hand crossing the boundary is sufficient even when the multi-hand
    midpoint remains outside.
    """
    palm_steal_keys: set[PalmKey] = set()
    if state.grabbed:
        steal_zone = zones.get("steal")
        for key in state.associated_palm_keys:
            palm = palms_by_key.get(key)
            if palm is not None and point_in_zone(
                palm.palm, steal_zone, frame_width, frame_height
            ):
                palm_steal_keys.add(key)

    if palm_steal_keys:
        return "steal", palm_steal_keys

    return (
        locate_zone(
            state.effective_center, zones, frame_width, frame_height
        ),
        set(),
    )


def object_memory_match_threshold(observation: ObjectObservation) -> float:
    x1, y1, x2, y2 = observation.box
    object_scale = max(1.0, x2 - x1, y2 - y1)
    return float(np.clip(
        OBJECT_MEMORY_MATCH_BOX_SCALE * object_scale,
        OBJECT_MEMORY_MATCH_MIN_PIXELS,
        OBJECT_MEMORY_MATCH_MAX_PIXELS,
    ))


def prune_coordinate_bank(
    coordinate_bank: deque[ObjectCoordinateMemory],
    now: float,
) -> None:
    cutoff = now - OBJECT_COORDINATE_BANK_SECONDS
    while coordinate_bank and coordinate_bank[0].recorded_at < cutoff:
        coordinate_bank.popleft()
    while len(coordinate_bank) > OBJECT_COORDINATE_BANK_MAX_ENTRIES:
        coordinate_bank.popleft()


def next_available_logical_id(
    preferred_id: int,
    states: dict[int, ObjectTrackState],
) -> int:
    if preferred_id not in states:
        return preferred_id
    return max(states, default=0) + 1


def logical_match_threshold(
    observation: ObjectObservation,
    state: ObjectTrackState,
) -> float:
    """Maximum recovery distance for a new raw tracker ID."""
    x1, y1, x2, y2 = observation.box
    object_scale = max(1.0, x2 - x1, y2 - y1)
    threshold = float(np.clip(
        LOGICAL_MATCH_BOX_SCALE * object_scale,
        LOGICAL_MATCH_MIN_PIXELS,
        LOGICAL_MATCH_MAX_PIXELS,
    ))
    if state.grabbed or state.associated_palm_keys:
        threshold *= GRABBED_MATCH_THRESHOLD_MULTIPLIER
    return threshold


def predict_logical_center(
    state: ObjectTrackState,
    palms_by_key: dict[PalmKey, PalmObservation],
    now: float,
) -> tuple[Optional[Point], str]:
    """Predict where a physical object should reappear.

    Priority:
      1. Centroid of its still-visible associated palms.
      2. Existing inferred/effective position while grabbed.
      3. Constant-velocity prediction from the last visible center.
      4. Last visible center.
    """
    associated = [
        palms_by_key[key]
        for key in sorted(state.associated_palm_keys)
        if key in palms_by_key
    ]
    palm_center = palms_centroid(associated)
    if palm_center is not None:
        return palm_center, "associated_palm"

    if state.grabbed and state.effective_center is not None:
        return state.effective_center, "inferred_object"

    if state.last_detected_center is None:
        return None, "none"

    if state.last_detected_at is not None:
        dt = min(
            max(0.0, now - state.last_detected_at),
            MAX_VELOCITY_PREDICTION_SECONDS,
        )
        if dt > 0.0:
            return (
                state.last_detected_center[0] + state.velocity[0] * dt,
                state.last_detected_center[1] + state.velocity[1] * dt,
            ), "velocity"

    return state.last_detected_center, "last_position"


def update_state_velocity(
    state: ObjectTrackState,
    new_center: Point,
    now: float,
) -> None:
    """Update a smoothed image-plane velocity from visible detections."""
    if state.last_detected_center is None or state.last_detected_at is None:
        state.velocity = (0.0, 0.0)
        return

    dt = now - state.last_detected_at
    if dt <= 1e-4:
        return

    measured = (
        (new_center[0] - state.last_detected_center[0]) / dt,
        (new_center[1] - state.last_detected_center[1]) / dt,
    )
    alpha = float(np.clip(VELOCITY_EMA_ALPHA, 0.0, 1.0))
    state.velocity = (
        alpha * measured[0] + (1.0 - alpha) * state.velocity[0],
        alpha * measured[1] + (1.0 - alpha) * state.velocity[1],
    )


def resolve_observations_to_logical_states(
    states: dict[int, ObjectTrackState],
    tracker_to_logical: dict[int, int],
    coordinate_bank: deque[ObjectCoordinateMemory],
    observations: list[ObjectObservation],
    palms: list[PalmObservation],
    now: float,
) -> dict[int, ObjectObservation]:
    """Map temporary tracker IDs to stable physical/logical object IDs.

    Established raw-ID mappings are accepted first.  All previously unseen raw
    IDs are then matched globally and one-to-one against unmatched logical
    objects of the same class.  During hand occlusion the expected position is
    the associated palm centroid; otherwise a smoothed velocity prediction is
    used.  The older coordinate bank is retained only as a fallback.
    """
    prune_coordinate_bank(coordinate_bank, now)
    palms_by_key = {palm.key: palm for palm in palms}
    observation_by_logical_id: dict[int, ObjectObservation] = {}
    claimed_logical_ids: set[int] = set()
    unresolved: list[ObjectObservation] = []

    # 1) Preserve valid established raw-ID mappings.
    for observation in sorted(observations, key=lambda item: -item.confidence):
        mapped_id = tracker_to_logical.get(observation.track_id)
        mapped_state = states.get(mapped_id) if mapped_id is not None else None
        if (
            mapped_state is not None
            and mapped_state.class_id == observation.class_id
            and mapped_id not in claimed_logical_ids
        ):
            observation_by_logical_id[mapped_id] = observation
            claimed_logical_ids.add(mapped_id)
        else:
            unresolved.append(observation)

    # 2) Build all admissible observation/state pairs and solve one-to-one by
    # globally taking the lowest normalized cost first.  This avoids two nearby
    # new raw IDs both claiming the same old logical object.
    candidate_pairs: list[
        tuple[float, float, int, int, str]
    ] = []  # normalized_cost, distance, observation_index, logical_id, source

    if REASSOCIATE_NEW_TRACKS:
        for obs_index, observation in enumerate(unresolved):
            for logical_id, state in states.items():
                if logical_id in claimed_logical_ids:
                    continue
                if state.class_id != observation.class_id:
                    continue

                predicted, source = predict_logical_center(
                    state, palms_by_key, now
                )
                if predicted is None:
                    continue

                distance = point_distance(observation.center, predicted)
                threshold = logical_match_threshold(observation, state)
                if distance <= threshold:
                    # A palm prediction should win over coordinate-only recovery
                    # when both are plausible.
                    source_penalty = 0.0 if source == "associated_palm" else 0.05
                    candidate_pairs.append((
                        distance / max(threshold, 1.0) + source_penalty,
                        distance,
                        obs_index,
                        logical_id,
                        source,
                    ))

        assigned_observations: set[int] = set()
        for _, distance, obs_index, logical_id, source in sorted(candidate_pairs):
            if obs_index in assigned_observations:
                continue
            if logical_id in claimed_logical_ids:
                continue

            observation = unresolved[obs_index]
            state = states[logical_id]
            previous_tracker_id = state.tracker_id
            state.tracker_id = observation.track_id
            state.tracker_id_aliases.add(observation.track_id)
            state.predicted_center, _ = predict_logical_center(
                state, palms_by_key, now
            )
            state.last_recovery_source = source

            tracker_to_logical[observation.track_id] = logical_id
            observation_by_logical_id[logical_id] = observation
            claimed_logical_ids.add(logical_id)
            assigned_observations.add(obs_index)

            print(
                f"[ID RECOVER] class={state.class_name} "
                f"logical_id={logical_id} old_tracker_id={previous_tracker_id} "
                f"new_tracker_id={observation.track_id} "
                f"source={source} distance={distance:.1f}px"
            )

        unresolved = [
            observation
            for index, observation in enumerate(unresolved)
            if index not in assigned_observations
        ]

    # 3) Coordinate-bank fallback for any still-unmatched observations.
    remaining: list[ObjectObservation] = []
    for observation in unresolved:
        logical_id: Optional[int] = None
        recovered_distance: Optional[float] = None
        if REASSOCIATE_NEW_TRACKS:
            max_distance = object_memory_match_threshold(observation)
            best_by_logical_id: dict[int, float] = {}
            for memory in reversed(coordinate_bank):
                if memory.class_id != observation.class_id:
                    continue
                if memory.logical_id in claimed_logical_ids:
                    continue
                if memory.logical_id not in states:
                    continue
                distance = point_distance(observation.center, memory.center)
                previous = best_by_logical_id.get(memory.logical_id)
                if previous is None or distance < previous:
                    best_by_logical_id[memory.logical_id] = distance

            if best_by_logical_id:
                candidate_id, candidate_distance = min(
                    best_by_logical_id.items(), key=lambda item: item[1]
                )
                if candidate_distance <= max_distance:
                    logical_id = candidate_id
                    recovered_distance = candidate_distance

        if logical_id is not None:
            state = states[logical_id]
            previous_tracker_id = state.tracker_id
            state.tracker_id = observation.track_id
            state.tracker_id_aliases.add(observation.track_id)
            state.last_recovery_source = "coordinate_bank"
            tracker_to_logical[observation.track_id] = logical_id
            observation_by_logical_id[logical_id] = observation
            claimed_logical_ids.add(logical_id)
            print(
                f"[ID RECOVER] class={state.class_name} "
                f"logical_id={logical_id} old_tracker_id={previous_tracker_id} "
                f"new_tracker_id={observation.track_id} "
                f"source=coordinate_bank distance={recovered_distance:.1f}px"
            )
        else:
            remaining.append(observation)

    # 4) Truly unmatched detections become new logical objects.
    for observation in remaining:
        logical_id = next_available_logical_id(observation.track_id, states)
        states[logical_id] = ObjectTrackState(
            track_id=logical_id,
            class_id=observation.class_id,
            class_name=observation.class_name,
            tracker_id=observation.track_id,
            tracker_id_aliases={observation.track_id},
            predicted_center=observation.center,
            last_recovery_source="new_object",
        )
        tracker_to_logical[observation.track_id] = logical_id
        observation_by_logical_id[logical_id] = observation
        claimed_logical_ids.add(logical_id)
        print(
            f"[OBJECT NEW] class={observation.class_name} "
            f"logical_id={logical_id} tracker_id={observation.track_id} "
            f"conf={observation.confidence:.3f}"
        )

    return observation_by_logical_id


def palms_within_object_reach(
    object_center: Optional[Point],
    palms: list[PalmObservation],
) -> list[tuple[PalmObservation, float]]:
    if object_center is None:
        return []

    matches: list[tuple[PalmObservation, float]] = []
    for palm in palms:
        distance = point_distance(object_center, palm.palm)
        if distance <= palm_reach_threshold(palm):
            matches.append((palm, distance))
    matches.sort(key=lambda item: item[1])
    return matches


def is_steal_trigger_class(class_name: str) -> bool:
    normalized = class_name.strip().lower()
    return normalized in {
        name.strip().lower() for name in STEAL_TRIGGER_CLASS_NAMES
    }


def should_trigger_steal_actions(state: ObjectTrackState) -> bool:
    return (
        state.current_zone == "steal"
        and is_steal_trigger_class(state.class_name)
    )


def update_all_states(
    states: dict[int, ObjectTrackState],
    tracker_to_logical: dict[int, int],
    coordinate_bank: deque[ObjectCoordinateMemory],
    observations: list[ObjectObservation],
    palms: list[PalmObservation],
    zones: dict[str, Optional[NormZone]],
    frame_width: int,
    frame_height: int,
    now: float,
    video_buffer: RollingVideoBuffer,
    steal_highlight_manager: StealHighlightManager,
) -> None:
    observation_by_id = resolve_observations_to_logical_states(
        states=states,
        tracker_to_logical=tracker_to_logical,
        coordinate_bank=coordinate_bank,
        observations=observations,
        palms=palms,
        now=now,
    )

    palms_by_key = {palm.key: palm for palm in palms}

    for logical_id, state in list(states.items()):
        state.previous_zone = state.current_zone
        state.last_update_at = now
        observation = observation_by_id.get(logical_id)

        if observation is not None:
            previous_palms = set(state.associated_palm_keys)
            previous_reason = state.grab_reason

            state.tracker_id = observation.track_id
            state.tracker_id_aliases.add(observation.track_id)
            update_state_velocity(state, observation.center, now)
            state.detected = True
            state.confidence = observation.confidence
            state.box = observation.box
            state.mask = observation.mask
            state.mask_area = observation.mask_area
            state.detected_center = observation.center
            state.effective_center = observation.center
            state.predicted_center = observation.center
            state.last_detected_center = observation.center
            state.last_detected_at = now
            state.missing_frames = 0

            visible_matches = palms_within_object_reach(observation.center, palms)
            state.associated_palm_keys = {
                palm.key for palm, _ in visible_matches
            }
            state.palm_distances = {
                palm.key: distance for palm, distance in visible_matches
            }

            if visible_matches:
                state.grabbed = True
                state.grab_reason = "grabbed_by_direct_touch"

                # With two or more candidate hands, represent the object at the
                # mean palm position rather than assigning it to only one hand.
                # The real detection box remains available for visualization and
                # coordinate-memory recovery.
                visible_associated_palms = [
                    palm for palm, _ in visible_matches
                ]
                if len(visible_associated_palms) >= 2:
                    midpoint = palms_centroid(visible_associated_palms)
                    if midpoint is not None:
                        state.effective_center = midpoint
                if (
                    not previous_palms
                    or previous_palms != state.associated_palm_keys
                    or previous_reason != state.grab_reason
                ):
                    distance_text = ",".join(
                        f"{palm.label}={distance:.1f}px"
                        for palm, distance in visible_matches
                    )
                    print(
                        f"[GRAB] class={state.class_name} logical_id={logical_id} "
                        f"tracker_id={observation.track_id} "
                        f"status=grabbed_by_direct_touch "
                        f"palms={palm_labels(state.associated_palm_keys)} "
                        f"distances={distance_text} "
                        f"conf={observation.confidence:.3f}"
                    )
            else:
                state.grabbed = False
                state.grab_reason = "visible_not_grabbed"
                state.associated_palm_keys.clear()
                state.palm_distances.clear()

            coordinate_bank.append(
                ObjectCoordinateMemory(
                    logical_id=logical_id,
                    class_id=state.class_id,
                    center=observation.center,
                    recorded_at=now,
                )
            )

        else:
            state.detected = False
            state.confidence = 0.0
            state.box = None
            state.mask = None
            state.mask_area = 0
            state.detected_center = None
            state.missing_frames += 1
            state.predicted_center, _prediction_source = predict_logical_center(
                state, palms_by_key, now
            )

            # Freeze the disappearance candidates on the first missing frame.
            # Palms entering the area later cannot retroactively create a grab.
            if state.missing_frames == 1:
                disappearance_matches = palms_within_object_reach(
                    state.last_detected_center, palms
                )
                state.associated_palm_keys = {
                    palm.key for palm, _ in disappearance_matches
                }
                state.palm_distances = {
                    palm.key: distance
                    for palm, distance in disappearance_matches
                }

                if disappearance_matches:
                    state.grabbed = False
                    state.grab_reason = "missing_near_palms"
                    print(
                        f"[MISSING CANDIDATE] class={state.class_name} "
                        f"logical_id={logical_id} "
                        f"palms={palm_labels(state.associated_palm_keys)}"
                    )
                else:
                    state.grabbed = False
                    state.grab_reason = "lost_without_nearby_palm"
                    # No palm supported the disappearance, so stop propagating
                    # this object immediately. Its coordinate memory remains
                    # available only for short-term tracker-ID recovery.
                    state.effective_center = None
                    print(
                        f"[OBJECT LOST] class={state.class_name} "
                        f"logical_id={logical_id} reason=no_palm_in_personal_reach"
                    )

            visible_associated_palms = [
                palms_by_key[key]
                for key in sorted(state.associated_palm_keys)
                if key in palms_by_key
            ]

            if state.associated_palm_keys:
                if state.missing_frames >= MISSING_FRAMES_TO_GRAB:
                    transition = state.grab_reason != "grabbed_by_disappearance"
                    state.grabbed = True
                    state.grab_reason = "grabbed_by_disappearance"
                    centroid = palms_centroid(visible_associated_palms)
                    if centroid is not None:
                        state.effective_center = centroid
                    elif state.effective_center is None:
                        state.effective_center = state.last_detected_center

                    if transition:
                        print(
                            f"[GRAB] class={state.class_name} "
                            f"logical_id={logical_id} "
                            f"status=grabbed_by_disappearance "
                            f"palms={palm_labels(state.associated_palm_keys)} "
                            f"missing_frames={state.missing_frames}"
                        )
                else:
                    state.grabbed = False
                    state.grab_reason = "missing_near_palms"
                    state.effective_center = state.last_detected_center
            else:
                state.grabbed = False
                state.grab_reason = "lost_without_nearby_palm"
                state.effective_center = None

            if (
                state.last_detected_at is not None
                and now - state.last_detected_at > LOST_STATE_TIMEOUT_SECONDS
                and not visible_associated_palms
            ):
                state.grabbed = False
                state.grab_reason = (
                    "lost_after_palm_dropout"
                    if state.associated_palm_keys
                    else "lost_without_nearby_palm"
                )
                state.associated_palm_keys.clear()
                state.palm_distances.clear()
                state.effective_center = None

        state.current_zone, state.zone_trigger_palm_keys = locate_object_zone(
            state=state,
            palms_by_key=palms_by_key,
            zones=zones,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        if emit_zone_event(state, now) and should_trigger_steal_actions(state):
            steal_highlight_manager.register(state.track_id, now)

        if should_trigger_steal_actions(state):
            if state.zone_trigger_palm_keys:
                source = "associated_palm_in_steal_zone"
                event_palms = state.zone_trigger_palm_keys
            elif state.detected and len(state.associated_palm_keys) >= 2:
                source = "multi_palm_midpoint"
                event_palms = state.associated_palm_keys
            else:
                source = "detected_bbox" if state.detected else (
                    "assumed_palms" if state.grabbed else "last_known_position"
                )
                event_palms = state.associated_palm_keys

            video_buffer.request_steal_clip(
                class_name=state.class_name,
                object_track_id=state.track_id,
                position_source=source,
                palm_label=palm_labels(event_palms),
                now=now,
            )

    prune_coordinate_bank(coordinate_bank, now)

    # Remove stale logical states and any raw tracker mappings that point to them.
    expired_ids: set[int] = set()
    for logical_id, state in list(states.items()):
        if (
            not state.detected
            and state.last_detected_at is not None
            and now - state.last_detected_at > TRACK_STATE_RETENTION_SECONDS
        ):
            print(
                f"[OBJECT EXPIRE] class={state.class_name} "
                f"logical_id={logical_id}"
            )
            expired_ids.add(logical_id)
            del states[logical_id]

    if expired_ids:
        for raw_id, logical_id in list(tracker_to_logical.items()):
            if logical_id in expired_ids:
                del tracker_to_logical[raw_id]


def emit_zone_event(state: ObjectTrackState, now: float) -> bool:
    zone = state.current_zone
    if zone not in {"sort", "steal"}:
        return False
    if zone == "steal" and not is_steal_trigger_class(state.class_name):
        return False
    last_time = state.last_zone_event_at.get(zone, -1e9)
    entered = state.previous_zone != zone
    cooldown_elapsed = now - last_time >= ZONE_EVENT_COOLDOWN_SECONDS
    if not entered and not cooldown_elapsed:
        return False

    if state.zone_trigger_palm_keys:
        source = "associated_palm_in_steal_zone"
    elif state.detected and len(state.associated_palm_keys) >= 2:
        source = "multi_palm_midpoint"
    else:
        source = "detected_bbox" if state.detected else (
            "assumed_palms" if state.grabbed else "last_known_position"
        )
    print(
        f"[ZONE EVENT] class={state.class_name} logical_id={state.track_id} "
        f"tracker_id={state.tracker_id} zone={zone.upper()} source={source} "
        f"grabbed={state.grabbed} reason={state.grab_reason} "
        f"palms={palm_labels(state.associated_palm_keys)} "
        f"trigger_palms={palm_labels(state.zone_trigger_palm_keys)}"
    )
    state.last_zone_event_at[zone] = now
    return True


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
        reach = int(round(palm_reach_threshold(palm)))

        if palm.uses_mediapipe:
            palm_point = tuple(int(round(v)) for v in palm.palm)
            cv2.line(frame, elbow, wrist, (255, 180, 0), 2, cv2.LINE_AA)
            cv2.line(frame, wrist, palm_point, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, wrist, 4, (255, 255, 0), -1, cv2.LINE_AA)
            cv2.circle(frame, palm_point, 8, (0, 220, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, palm_point, 11, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, palm_point, reach, (80, 220, 80), 2, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"{palm.label} MP r={reach}px",
                (palm_point[0] + 8, palm_point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )
            continue

        skeleton_point = tuple(int(round(v)) for v in palm.skeleton_palm)
        cv2.line(frame, elbow, wrist, (255, 180, 0), 2, cv2.LINE_AA)
        cv2.line(frame, wrist, skeleton_point, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, wrist, 4, (255, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, skeleton_point, 7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, skeleton_point, reach, (0, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"{palm.label} SK r={reach}px",
            (skeleton_point[0] + 7, skeleton_point[1] - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )


def object_color(track_id: int) -> tuple[int, int, int]:
    # Deterministic vivid BGR color from track ID.
    return (
        70 + (track_id * 53) % 185,
        70 + (track_id * 97) % 185,
        70 + (track_id * 149) % 185,
    )


def _steal_highlight_circle_radius(state: ObjectTrackState) -> int:
    if state.box is not None:
        x1, y1, x2, y2 = state.box
        box_radius = int(
            round(0.5 * max(float(x2 - x1), float(y2 - y1)))
        )
        return int(np.clip(box_radius, 20, 72))
    return STEAL_HIGHLIGHT_CIRCLE_RADIUS


def draw_steal_highlights(
    frame: np.ndarray,
    states: dict[int, ObjectTrackState],
    palms_by_key: dict[PalmKey, PalmObservation],
    active_logical_ids: set[int],
) -> None:
    """Live UI only: dim everything outside spotlight circle(s)."""
    if not STEAL_HIGHLIGHT_ENABLED or not active_logical_ids:
        return

    height, width = frame.shape[:2]
    spotlight_mask = np.zeros((height, width), dtype=np.uint8)
    circle_outlines: list[tuple[tuple[int, int], int]] = []

    for logical_id in sorted(active_logical_ids):
        state = states.get(logical_id)
        if state is None:
            continue

        positions = get_object_display_positions(state, palms_by_key)
        if not positions:
            continue

        radius = _steal_highlight_circle_radius(state)
        for position in positions:
            center = tuple(int(round(v)) for v in position)
            cv2.circle(
                spotlight_mask,
                center,
                radius,
                255,
                -1,
                cv2.LINE_AA,
            )
            circle_outlines.append((center, radius))

    if not circle_outlines:
        return

    original = frame.copy()
    dimmed = cv2.addWeighted(
        frame,
        1.0 - STEAL_HIGHLIGHT_OVERLAY_ALPHA,
        np.zeros_like(frame),
        STEAL_HIGHLIGHT_OVERLAY_ALPHA,
        0,
    )
    mask_3 = cv2.merge([spotlight_mask, spotlight_mask, spotlight_mask])
    frame[:] = np.where(mask_3 > 0, original, dimmed)

    for center, radius in circle_outlines:
        cv2.circle(
            frame,
            center,
            radius,
            (0, 0, 255),
            STEAL_HIGHLIGHT_CIRCLE_THICKNESS,
            cv2.LINE_AA,
        )


def draw_object_state(
    frame: np.ndarray,
    state: ObjectTrackState,
    palms_by_key: dict[PalmKey, PalmObservation],
) -> None:
    color = object_color(state.track_id)
    if state.box is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in state.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{state.class_name} L{state.track_id}/T{state.tracker_id} "
            f"{state.confidence:.2f} mask_px={state.mask_area}",
            (x1, max(18, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA,
        )

    display_positions = get_object_display_positions(state, palms_by_key)
    if not display_positions:
        return

    center_color = color if state.detected else (0, 165, 255)
    visible_palm_count = sum(
        1 for key in state.associated_palm_keys if key in palms_by_key
    )
    if visible_palm_count >= 2:
        source = "multi-palm"
    elif visible_palm_count == 1:
        source = "palm"
    elif state.detected:
        source = "mask-centroid"
    else:
        source = "palm/last"

    label_anchor = tuple(int(round(v)) for v in display_positions[0])
    for position in display_positions:
        point = tuple(int(round(v)) for v in position)
        cv2.drawMarker(
            frame, point, center_color, markerType=cv2.MARKER_TILTED_CROSS,
            markerSize=15, thickness=2, line_type=cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        f"{state.class_name}#{state.track_id} {source} {state.current_zone}",
        (label_anchor[0] + 8, label_anchor[1] + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        center_color,
        1,
        cv2.LINE_AA,
    )

    if state.associated_palm_keys:
        association_text = (
            f"held/candidate: {palm_labels(state.associated_palm_keys)}"
        )
        if state.zone_trigger_palm_keys:
            association_text += (
                f" | STEAL by {palm_labels(state.zone_trigger_palm_keys)}"
            )
        cv2.putText(
            frame,
            association_text,
            (label_anchor[0] + 8, label_anchor[1] + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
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
            f"{state.class_name}#L{state.track_id}/T{state.tracker_id} "
            f"det={'Y' if state.detected else 'N'} miss={state.missing_frames} "
            f"grab={'Y' if state.grabbed else 'N'} {state.grab_reason} "
            f"palms={palm_labels(state.associated_palm_keys)} "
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
        distances = (
            "none" if not state.palm_distances else ";".join(
                f"{palm_label(key)}={distance:.1f}px"
                for key, distance in sorted(state.palm_distances.items())
            )
        )
        print(
            f"  class={state.class_name:<8} logical_id={state.track_id:<4} "
            f"tracker_id={str(state.tracker_id):<4} "
            f"det={str(state.detected):<5} conf={state.confidence:.3f} "
            f"missing={state.missing_frames:<3} grabbed={str(state.grabbed):<5} "
            f"reason={state.grab_reason:<26} "
            f"palms={palm_labels(state.associated_palm_keys):<24} "
            f"distances={distances} source={source:<9} zone={state.current_zone}"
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
    ensure_object_tracker_config()
    download_hand_landmarker_model(HAND_LANDMARKER_MODEL_PATH)
    print(f"[CONFIG] device={DEVICE} half={USE_HALF} imgsz={IMAGE_SIZE}")
    print(f"[CONFIG] detector={DETECTOR_MODEL_PATH}")
    print(f"[CONFIG] pose={POSE_MODEL_PATH}")
    print(f"[CONFIG] object_tracker={OBJECT_TRACKER}")
    print(f"[CONFIG] person_tracker={PERSON_TRACKER}")
    print(f"[CONFIG] mode={CAPTURE_MODE} stream={stream_label()}")
    print(f"[CONFIG] steal_trigger_classes={STEAL_TRIGGER_CLASS_NAMES}")
    print(
        f"[CONFIG] mediapipe_hand_skeleton={DRAW_MEDIAPIPE_HAND_SKELETON} "
        f"hand_model_min_conf={MEDIAPIPE_MODEL_MIN_CONFIDENCE:.2f} "
        f"hand_model={HAND_LANDMARKER_MODEL_PATH}"
    )

    hand_landmarker_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(HAND_LANDMARKER_MODEL_PATH.resolve())
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=MAX_MEDIAPIPE_HANDS,
        min_hand_detection_confidence=MEDIAPIPE_MODEL_MIN_CONFIDENCE,
        min_hand_presence_confidence=MEDIAPIPE_MODEL_MIN_CONFIDENCE,
        min_tracking_confidence=MEDIAPIPE_MODEL_MIN_CONFIDENCE,
    )

    detector = YOLO(DETECTOR_MODEL_PATH)
    pose_model = YOLO(POSE_MODEL_PATH)
    target_classes = resolve_target_classes(detector)
    print(
        f"[CONFIG] raw segmentation overlay confidence="
        f"{SEGMENTATION_OVERLAY_CONFIDENCE:.2f} "
        f"mask_threshold={MASK_THRESHOLD:.2f}"
    )

    states: dict[int, ObjectTrackState] = {}
    tracker_to_logical: dict[int, int] = {}
    coordinate_bank: deque[ObjectCoordinateMemory] = deque()
    zones = load_zones()
    editor = ZoneEditor(zones=zones)
    video_buffer = RollingVideoBuffer()
    steal_highlights = StealHighlightManager()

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
        # Keep masks in original-frame resolution so pixel means are exact
        # in the displayed/captured coordinate system.
        "retina_masks": True,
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
    mediapipe_timestamp_ms = -1
    hand_landmarker: Optional[mp.tasks.vision.HandLandmarker] = None

    try:
        hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(
            hand_landmarker_options
        )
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

                mediapipe_timestamp_ms = max(
                    int(time.perf_counter() * 1000),
                    mediapipe_timestamp_ms + 1,
                )
                hand_landmark_sets = run_mediapipe_hand_landmarker(
                    hand_landmarker,
                    frame,
                    mediapipe_timestamp_ms,
                )

                inference_ms = (time.perf_counter() - inference_start) * 1000.0
                observations = parse_tracked_objects(
                    detector_result, target_classes
                )
                palms, person_boxes = build_palms_from_pose_and_mediapipe(
                    pose_result,
                    hand_landmark_sets,
                    frame_width,
                    frame_height,
                )

                update_all_states(
                    states=states,
                    tracker_to_logical=tracker_to_logical,
                    coordinate_bank=coordinate_bank,
                    observations=observations,
                    palms=palms,
                    zones=editor.zones,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    now=now,
                    video_buffer=video_buffer,
                    steal_highlight_manager=steal_highlights,
                )

                display = frame.copy()
                palms_by_key = {palm.key: palm for palm in palms}
                raw_segment_count = draw_all_segmentation_detections(
                    display, detector_result, target_classes
                )
                draw_zones(display, editor)
                draw_people_and_palms(display, palms, person_boxes)
                draw_mediapipe_hand_landmarks(display, hand_landmark_sets)
                for state in states.values():
                    draw_object_state(display, state, palms_by_key)

                buffer_count, buffer_duration, cooldown, post_remaining = (
                    video_buffer.status(now)
                )

                # Saved event clips exclude the live steal spotlight overlay.
                video_buffer.add_frame(display, now)

                draw_steal_highlights(
                    display,
                    states,
                    palms_by_key,
                    steal_highlights.active_logical_ids(now),
                )

                cv2.putText(
                    display,
                    f"{store.get_status()} | inference {inference_ms:.1f}ms | "
                    f"persons {len(person_boxes)} | palms {len(palms)} | "
                    f"objects {len(observations)}/{len(states)} | "
                    f"raw masks {raw_segment_count} | "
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
                tracker_to_logical.clear()
                coordinate_bank.clear()
                print("[STATE] Cleared logical states, ID aliases, and coordinate bank")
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
        if hand_landmarker is not None:
            hand_landmarker.close()
        stop_event.set()
        capture_thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 1.0)
        video_buffer.join_writers()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLO11-seg mask-centroid grab and zone tracker",
    )
    parser.add_argument(
        "-m",
        choices=("net", "local", "web"),
        required=True,
        help=(
            "Video source: 'net' uses the networked RTSP camera, "
            "'local' uses the standalone RTSP camera, "
            "'web' uses webcam device index 0"
        ),
    )
    parser.add_argument(
        "--seg-model",
        default=DETECTOR_MODEL_PATH,
        help=(
            "YOLO segmentation checkpoint. Defaults to yolo11x-seg.pt."
        ),
    )
    parser.add_argument(
        "--target-classes",
        nargs="+",
        default=TARGET_CLASS_NAMES,
        help=(
            "Class names to segment and track. For a custom one-class model, "
            "for example: --target-classes metal_piece"
        ),
    )
    parser.add_argument(
        "--steal-classes",
        nargs="+",
        default=STEAL_TRIGGER_CLASS_NAMES,
        help=(
            "Tracked class names allowed to trigger STEAL events. For a custom "
            "model, for example: --steal-classes metal_piece"
        ),
    )
    args = parser.parse_args()
    configure_capture_mode(args.m)
    DETECTOR_MODEL_PATH = args.seg_model
    TARGET_CLASS_NAMES = list(args.target_classes)
    STEAL_TRIGGER_CLASS_NAMES = list(args.steal_classes)
    print(f"[CONFIG] stream={stream_label()}")
    main()
