"""
Single-camera grab/extraction pre-MVP.

Pipeline
--------
1. Read a static RTSP/HTTP/video stream.
2. Run a regular YOLO11 detector for a dynamically selected COCO/custom class.
3. Run YOLO11-Pose and extract the left/right wrist of the largest person.
4. Detect contact between a wrist and the target object.
5. Confirm extraction through either:
   a) visible object displacement while remaining close to the wrist, or
   b) object disappearance shortly after contact while the wrist moves away.
6. Print one console event and optionally save an annotated event frame.

Controls
--------
Q / Esc       Quit
[ / ]         Previous / next detectable class
C             Enter class-selection mode; type a class name or numeric class ID
Enter         Apply typed class selection
Backspace     Edit typed selection
R             Reset the current interaction state
P             Pause/resume processing
S             Save the current annotated frame
H             Print controls

Notes
-----
- Designed for one camera, one person, and at most one visible target instance.
- For custom weights, replace DETECTOR_MODEL_PATH. The class selector will use
  the classes embedded in that model.
- Thresholds are normalized by person-box height or frame dimensions where
  practical, which makes them less resolution-dependent.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import Optional

# Configure FFmpeg before importing cv2.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000",
)

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ============================================================================
# Configuration
# ============================================================================

# Replace with the URL shown by the phone/IP-camera application.
STREAM_URL = "rtsp://192.168.3.166:8080/h264.sdp"

DETECTOR_MODEL_PATH = "yolo11m.pt"
POSE_MODEL_PATH = "yolo11m-pose.pt"

INITIAL_TARGET_CLASS = "mouse"

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()

DETECTION_CONFIDENCE = 0.20
POSE_CONFIDENCE = 0.30
MIN_WRIST_CONFIDENCE = 0.35
IMAGE_SIZE = 960
MAX_DETECTIONS = 50

# Contact geometry. A wrist is in contact if it lies inside the target box
# expanded by this fraction, or is sufficiently close to the box.
CONTACT_BOX_EXPANSION = 0.35
CONTACT_DISTANCE_PERSON_HEIGHT = 0.12
CONTACT_CONFIRM_FRAMES = 3
CONTACT_MEMORY_SECONDS = 0.80

# Missing-object logic.
MISSING_CONFIRM_SECONDS = 0.65
MAX_CONTACT_TO_MISSING_SECONDS = 0.80
MAX_REAPPEAR_SECONDS = 1.20

# Pull-away logic. Wrist displacement is normalized by person-box height.
WRIST_PULL_PERSON_HEIGHT = 0.18

# Visible-object movement logic.
OBJECT_PULL_PERSON_HEIGHT = 0.16
MOTION_SIMILARITY_COSINE = 0.30
VISIBLE_PULL_CONFIRM_FRAMES = 3

# Interaction reset / throttling.
EVENT_COOLDOWN_SECONDS = 2.0
INTERACTION_TIMEOUT_SECONDS = 4.0

# Exponential smoothing reduces keypoint and object-box jitter.
SMOOTHING_ALPHA = 0.45

WINDOW_TITLE = "YOLO11 Grab Tracking Pre-MVP"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
OPEN_TIMEOUT_MS = 5000
READ_TIMEOUT_MS = 2000

SAVE_EVENT_IMAGES = True
EVENT_DIR = Path("grab_events")
MANUAL_FRAME_DIR = Path("saved_frames")
JPEG_QUALITY = 94

# COCO keypoint indices used by YOLO pose.
LEFT_WRIST_INDEX = 9
RIGHT_WRIST_INDEX = 10

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


# ============================================================================
# Data structures
# ============================================================================

Point = tuple[float, float]
Box = tuple[float, float, float, float]


class GrabPhase(Enum):
    SEARCHING = auto()
    CONTACT = auto()
    POSSIBLY_GRABBED = auto()
    REPORTED = auto()


@dataclass
class WristObservation:
    side: str
    point: Point
    confidence: float


@dataclass
class TargetObservation:
    box: Box
    confidence: float
    center: Point


@dataclass
class GrabState:
    phase: GrabPhase = GrabPhase.SEARCHING
    target_class_id: int = -1
    target_class_name: str = ""

    contact_frames: int = 0
    visible_pull_frames: int = 0
    associated_wrist_side: Optional[str] = None

    contact_started_at: Optional[float] = None
    last_contact_at: Optional[float] = None
    missing_started_at: Optional[float] = None
    last_seen_at: Optional[float] = None
    last_event_at: float = -1e9

    initial_object_center: Optional[Point] = None
    last_object_center: Optional[Point] = None
    last_object_box: Optional[Box] = None
    initial_wrist_point: Optional[Point] = None
    last_wrist_point: Optional[Point] = None

    smoothed_object_center: Optional[Point] = None
    smoothed_wrists: dict[str, Point] = field(default_factory=dict)

    event_counter: int = 0

    def reset_interaction(self, keep_event_time: bool = True) -> None:
        last_event_at = self.last_event_at if keep_event_time else -1e9
        event_counter = self.event_counter
        class_id = self.target_class_id
        class_name = self.target_class_name

        self.__dict__.update(GrabState().__dict__)
        self.target_class_id = class_id
        self.target_class_name = class_name
        self.last_event_at = last_event_at
        self.event_counter = event_counter

    def set_target(self, class_id: int, class_name: str) -> None:
        self.reset_interaction(keep_event_time=False)
        self.target_class_id = class_id
        self.target_class_name = class_name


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

    def get_frame(self, last_id: int) -> tuple[int, Optional[np.ndarray]]:
        with self.lock:
            if self.latest is None or self.frame_id == last_id:
                return last_id, None
            return self.frame_id, self.latest.copy()

    def set_status(self, status: str) -> None:
        with self.lock:
            self.status = status

    def get_status(self) -> str:
        with self.lock:
            return self.status


# ============================================================================
# Geometry helpers
# ============================================================================


def center_of_box(box: Box) -> Point:
    x1, y1, x2, y2 = box
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def box_height(box: Optional[Box], fallback: float) -> float:
    if box is None:
        return fallback
    return max(1.0, box[3] - box[1])


def smooth_point(previous: Optional[Point], current: Point, alpha: float) -> Point:
    if previous is None:
        return current
    return (
        alpha * current[0] + (1.0 - alpha) * previous[0],
        alpha * current[1] + (1.0 - alpha) * previous[1],
    )


def point_distance(a: Point, b: Point) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def vector(a: Point, b: Point) -> np.ndarray:
    return np.asarray([b[0] - a[0], b[1] - a[1]], dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 1e-6:
        return -1.0
    return float(np.dot(a, b) / denominator)


def expanded_box(box: Box, fraction: float, width: int, height: int) -> Box:
    x1, y1, x2, y2 = box
    dx = (x2 - x1) * fraction
    dy = (y2 - y1) * fraction
    return (
        max(0.0, x1 - dx),
        max(0.0, y1 - dy),
        min(float(width - 1), x2 + dx),
        min(float(height - 1), y2 + dy),
    )


def point_in_box(point: Point, box: Box) -> bool:
    x, y = point
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def point_to_box_distance(point: Point, box: Box) -> float:
    x, y = point
    x1, y1, x2, y2 = box
    nearest_x = min(max(x, x1), x2)
    nearest_y = min(max(y, y1), y2)
    return point_distance(point, (nearest_x, nearest_y))


# ============================================================================
# Stream capture
# ============================================================================


def open_stream() -> cv2.VideoCapture:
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


def capture_worker(store: FrameStore, stop_event: threading.Event) -> None:
    capture: Optional[cv2.VideoCapture] = None

    try:
        while not stop_event.is_set():
            if capture is None or not capture.isOpened():
                store.set_status("Connecting")
                if capture is not None:
                    capture.release()

                capture = open_stream()
                if not capture.isOpened():
                    store.set_status("Connection failed; retrying")
                    capture.release()
                    capture = None
                    stop_event.wait(0.7)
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


# ============================================================================
# YOLO result extraction
# ============================================================================


def extract_best_target(result, class_id: int) -> Optional[TargetObservation]:
    if result.boxes is None or len(result.boxes) == 0:
        return None

    xyxy = result.boxes.xyxy.detach().cpu().numpy()
    confidences = result.boxes.conf.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy().astype(int)

    candidates: list[TargetObservation] = []
    for box_array, confidence, detected_class in zip(xyxy, confidences, classes):
        if detected_class != class_id:
            continue
        box = tuple(float(value) for value in box_array)
        candidates.append(
            TargetObservation(
                box=box,
                confidence=float(confidence),
                center=center_of_box(box),
            )
        )

    if not candidates:
        return None

    # Single-instance pre-MVP: use the most confident target of this class.
    return max(candidates, key=lambda item: item.confidence)


def extract_largest_person_wrists(pose_result) -> tuple[list[WristObservation], Optional[Box]]:
    if (
        pose_result.boxes is None
        or pose_result.keypoints is None
        or len(pose_result.boxes) == 0
    ):
        return [], None

    boxes = pose_result.boxes.xyxy.detach().cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    person_index = int(np.argmax(areas))
    person_box: Box = tuple(float(value) for value in boxes[person_index])

    xy = pose_result.keypoints.xy.detach().cpu().numpy()
    conf_tensor = pose_result.keypoints.conf

    if person_index >= len(xy):
        return [], person_box

    keypoints = xy[person_index]
    if conf_tensor is None:
        confidences = np.ones((keypoints.shape[0],), dtype=np.float32)
    else:
        confidences = conf_tensor.detach().cpu().numpy()[person_index]

    wrists: list[WristObservation] = []
    for side, index in (
        ("left", LEFT_WRIST_INDEX),
        ("right", RIGHT_WRIST_INDEX),
    ):
        if index >= len(keypoints):
            continue
        confidence = float(confidences[index])
        point = (float(keypoints[index][0]), float(keypoints[index][1]))
        if confidence < MIN_WRIST_CONFIDENCE or point == (0.0, 0.0):
            continue
        wrists.append(WristObservation(side, point, confidence))

    return wrists, person_box


# ============================================================================
# Interaction logic
# ============================================================================


def nearest_contact_wrist(
    wrists: list[WristObservation],
    target_box: Box,
    person_height: float,
    frame_width: int,
    frame_height: int,
) -> tuple[Optional[WristObservation], float]:
    if not wrists:
        return None, float("inf")

    contact_box = expanded_box(
        target_box,
        CONTACT_BOX_EXPANSION,
        frame_width,
        frame_height,
    )
    distance_threshold = CONTACT_DISTANCE_PERSON_HEIGHT * person_height

    best_wrist: Optional[WristObservation] = None
    best_distance = float("inf")

    for wrist in wrists:
        distance = point_to_box_distance(wrist.point, target_box)
        is_contact = point_in_box(wrist.point, contact_box) or distance <= distance_threshold
        if is_contact and distance < best_distance:
            best_wrist = wrist
            best_distance = distance

    return best_wrist, best_distance


def get_associated_wrist(
    wrists: list[WristObservation],
    side: Optional[str],
) -> Optional[WristObservation]:
    if side is None:
        return None
    return next((wrist for wrist in wrists if wrist.side == side), None)


def event_message(
    state: GrabState,
    reason: str,
    wrist_displacement: float,
    object_displacement: Optional[float],
) -> str:
    timestamp = datetime.now().isoformat(timespec="milliseconds")
    object_text = (
        f"{object_displacement:.1f}px"
        if object_displacement is not None
        else "not-visible"
    )
    return (
        f"[GRAB EVENT] time={timestamp} class={state.target_class_name} "
        f"class_id={state.target_class_id} wrist={state.associated_wrist_side} "
        f"reason={reason} wrist_displacement={wrist_displacement:.1f}px "
        f"object_displacement={object_text} event_no={state.event_counter}"
    )


def report_event(
    state: GrabState,
    frame: np.ndarray,
    reason: str,
    wrist_displacement: float,
    object_displacement: Optional[float],
) -> None:
    now = time.monotonic()
    if now - state.last_event_at < EVENT_COOLDOWN_SECONDS:
        return

    state.event_counter += 1
    state.last_event_at = now
    state.phase = GrabPhase.REPORTED

    print(event_message(state, reason, wrist_displacement, object_displacement))

    if SAVE_EVENT_IMAGES:
        EVENT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        safe_class = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in state.target_class_name
        )
        output_path = EVENT_DIR / (
            f"grab_{safe_class}_{stamp}_event{state.event_counter:04d}.jpg"
        )
        cv2.imwrite(
            str(output_path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )
        print(f"[SAVED] {output_path}")


def update_grab_state(
    state: GrabState,
    target: Optional[TargetObservation],
    wrists: list[WristObservation],
    person_box: Optional[Box],
    frame: np.ndarray,
) -> dict[str, object]:
    now = time.monotonic()
    frame_height, frame_width = frame.shape[:2]
    person_height = box_height(person_box, fallback=frame_height * 0.55)

    # Smooth all currently valid wrist observations.
    smoothed_wrists: list[WristObservation] = []
    for wrist in wrists:
        smoothed = smooth_point(
            state.smoothed_wrists.get(wrist.side),
            wrist.point,
            SMOOTHING_ALPHA,
        )
        state.smoothed_wrists[wrist.side] = smoothed
        smoothed_wrists.append(
            WristObservation(wrist.side, smoothed, wrist.confidence)
        )

    if target is not None:
        target.center = smooth_point(
            state.smoothed_object_center,
            target.center,
            SMOOTHING_ALPHA,
        )
        state.smoothed_object_center = target.center
        state.last_seen_at = now

    diagnostics: dict[str, object] = {
        "contact_wrist": None,
        "wrist_displacement": 0.0,
        "object_displacement": 0.0,
        "missing_seconds": 0.0,
        "person_height": person_height,
    }

    # Timeout stale unfinished interactions.
    if (
        state.contact_started_at is not None
        and now - state.contact_started_at > INTERACTION_TIMEOUT_SECONDS
        and state.phase is not GrabPhase.REPORTED
    ):
        state.reset_interaction()

    # REPORTED waits for the object to return before re-arming.
    if state.phase is GrabPhase.REPORTED:
        if target is not None:
            state.reset_interaction()
        return diagnostics

    # ------------------------------------------------------------------
    # Target is visible: detect contact and visible pull.
    # ------------------------------------------------------------------
    if target is not None:
        contact_wrist, _ = nearest_contact_wrist(
            smoothed_wrists,
            target.box,
            person_height,
            frame_width,
            frame_height,
        )
        diagnostics["contact_wrist"] = contact_wrist

        if contact_wrist is not None:
            state.contact_frames += 1
            state.last_contact_at = now

            if state.contact_frames >= CONTACT_CONFIRM_FRAMES:
                if state.phase is GrabPhase.SEARCHING:
                    state.phase = GrabPhase.CONTACT
                    state.contact_started_at = now
                    state.associated_wrist_side = contact_wrist.side
                    state.initial_wrist_point = contact_wrist.point
                    state.initial_object_center = target.center
                    state.last_wrist_point = contact_wrist.point
                    state.last_object_center = target.center
                    state.last_object_box = target.box
                elif state.associated_wrist_side == contact_wrist.side:
                    state.last_wrist_point = contact_wrist.point
        else:
            state.contact_frames = max(0, state.contact_frames - 1)

        associated_wrist = get_associated_wrist(
            smoothed_wrists,
            state.associated_wrist_side,
        )

        if (
            state.phase in {GrabPhase.CONTACT, GrabPhase.POSSIBLY_GRABBED}
            and associated_wrist is not None
            and state.initial_wrist_point is not None
            and state.initial_object_center is not None
        ):
            wrist_displacement = point_distance(
                state.initial_wrist_point,
                associated_wrist.point,
            )
            object_displacement = point_distance(
                state.initial_object_center,
                target.center,
            )
            diagnostics["wrist_displacement"] = wrist_displacement
            diagnostics["object_displacement"] = object_displacement

            wrist_motion = vector(state.initial_wrist_point, associated_wrist.point)
            object_motion = vector(state.initial_object_center, target.center)
            similarity = cosine_similarity(wrist_motion, object_motion)

            wrist_near_object = (
                point_to_box_distance(associated_wrist.point, target.box)
                <= CONTACT_DISTANCE_PERSON_HEIGHT * person_height * 1.5
            )

            visible_pull = (
                object_displacement >= OBJECT_PULL_PERSON_HEIGHT * person_height
                and wrist_displacement >= WRIST_PULL_PERSON_HEIGHT * person_height
                and similarity >= MOTION_SIMILARITY_COSINE
                and wrist_near_object
            )

            if visible_pull:
                state.visible_pull_frames += 1
            else:
                state.visible_pull_frames = max(0, state.visible_pull_frames - 1)

            if state.visible_pull_frames >= VISIBLE_PULL_CONFIRM_FRAMES:
                report_event(
                    state,
                    frame,
                    reason="visible_object_pull",
                    wrist_displacement=wrist_displacement,
                    object_displacement=object_displacement,
                )

            state.last_wrist_point = associated_wrist.point
            state.last_object_center = target.center
            state.last_object_box = target.box

        # If a missing target reappears quickly near the original location,
        # treat the disappearance as temporary hand occlusion.
        if state.phase is GrabPhase.POSSIBLY_GRABBED:
            if (
                state.missing_started_at is not None
                and now - state.missing_started_at <= MAX_REAPPEAR_SECONDS
            ):
                state.reset_interaction()

        state.missing_started_at = None
        return diagnostics

    # ------------------------------------------------------------------
    # Target is missing: disappearance after contact + wrist pull-away.
    # ------------------------------------------------------------------
    state.contact_frames = 0

    recent_contact = (
        state.last_contact_at is not None
        and now - state.last_contact_at <= MAX_CONTACT_TO_MISSING_SECONDS
    )

    if state.phase is GrabPhase.CONTACT and recent_contact:
        state.phase = GrabPhase.POSSIBLY_GRABBED
        state.missing_started_at = now

    if state.phase is not GrabPhase.POSSIBLY_GRABBED:
        return diagnostics

    if state.missing_started_at is None:
        state.missing_started_at = now

    missing_seconds = now - state.missing_started_at
    diagnostics["missing_seconds"] = missing_seconds

    associated_wrist = get_associated_wrist(
        smoothed_wrists,
        state.associated_wrist_side,
    )

    if associated_wrist is None or state.initial_wrist_point is None:
        return diagnostics

    wrist_displacement = point_distance(
        state.initial_wrist_point,
        associated_wrist.point,
    )
    diagnostics["wrist_displacement"] = wrist_displacement

    if (
        missing_seconds >= MISSING_CONFIRM_SECONDS
        and wrist_displacement >= WRIST_PULL_PERSON_HEIGHT * person_height
    ):
        report_event(
            state,
            frame,
            reason="disappeared_after_contact",
            wrist_displacement=wrist_displacement,
            object_displacement=None,
        )

    return diagnostics


# ============================================================================
# Drawing and UI
# ============================================================================


def draw_box(
    frame: np.ndarray,
    box: Box,
    label: str,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    x1, y1, x2, y2 = (int(round(value)) for value in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_overlay(
    frame: np.ndarray,
    target: Optional[TargetObservation],
    wrists: list[WristObservation],
    person_box: Optional[Box],
    state: GrabState,
    diagnostics: dict[str, object],
    capture_status: str,
    inference_ms: float,
    class_input: str,
    class_input_mode: bool,
    paused: bool,
) -> np.ndarray:
    display = frame.copy()
    height, width = display.shape[:2]

    if person_box is not None:
        draw_box(display, person_box, "person", (255, 180, 0), 1)

    if target is not None:
        draw_box(
            display,
            target.box,
            f"{state.target_class_name} {target.confidence:.2f}",
            (0, 255, 0),
            2,
        )
        cx, cy = (int(target.center[0]), int(target.center[1]))
        cv2.circle(display, (cx, cy), 5, (0, 255, 0), -1)

        contact_region = expanded_box(
            target.box,
            CONTACT_BOX_EXPANSION,
            width,
            height,
        )
        x1, y1, x2, y2 = (int(value) for value in contact_region)
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 160, 255), 1)

    associated_side = state.associated_wrist_side
    for wrist in wrists:
        point = (int(wrist.point[0]), int(wrist.point[1]))
        color = (0, 0, 255) if wrist.side == associated_side else (255, 0, 255)
        cv2.circle(display, point, 7, color, -1)
        cv2.putText(
            display,
            f"{wrist.side} wrist {wrist.confidence:.2f}",
            (point[0] + 8, point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    if state.initial_object_center is not None:
        point = tuple(int(value) for value in state.initial_object_center)
        cv2.circle(display, point, 6, (255, 255, 255), 2)
        cv2.putText(
            display,
            "interaction origin",
            (point[0] + 8, point[1] + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.rectangle(display, (0, 0), (width, 125), (0, 0, 0), -1)

    lines = [
        (
            f"Target: {state.target_class_name} (ID {state.target_class_id}) | "
            f"State: {state.phase.name} | Events: {state.event_counter}"
        ),
        (
            f"Stream: {capture_status} | Inference: {inference_ms:.1f} ms | "
            f"Paused: {'YES' if paused else 'NO'}"
        ),
        (
            f"Wrist pull: {float(diagnostics['wrist_displacement']):.1f}px | "
            f"Object pull: {float(diagnostics['object_displacement']):.1f}px | "
            f"Missing: {float(diagnostics['missing_seconds']):.2f}s"
        ),
    ]

    for index, text in enumerate(lines):
        cv2.putText(
            display,
            text,
            (15, 28 + index * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 255) if index == 0 else (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    if class_input_mode:
        cv2.putText(
            display,
            f"Select class name or ID: {class_input}_",
            (15, 118),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            display,
            "[/]: class | C: type class | R: reset | P: pause | S: save | Q: quit",
            (15, height - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return display


def print_controls() -> None:
    print(
        "\nControls:\n"
        "  Q / Esc   quit\n"
        "  [ / ]     previous / next class\n"
        "  C         enter class-selection mode\n"
        "  Enter     apply typed class name or numeric ID\n"
        "  Backspace edit typed selection\n"
        "  R         reset interaction state\n"
        "  P         pause/resume\n"
        "  S         save current annotated frame\n"
        "  H         print this help\n"
    )


# ============================================================================
# Class selection
# ============================================================================


def normalize_names(names) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    return {index: str(value) for index, value in enumerate(names)}


def resolve_class(selection: str, names: dict[int, str]) -> Optional[tuple[int, str]]:
    stripped = selection.strip()
    if not stripped:
        return None

    if stripped.lstrip("-").isdigit():
        class_id = int(stripped)
        if class_id in names:
            return class_id, names[class_id]
        return None

    lowered = stripped.casefold()
    exact = [
        (class_id, name)
        for class_id, name in names.items()
        if name.casefold() == lowered
    ]
    if exact:
        return exact[0]

    partial = [
        (class_id, name)
        for class_id, name in names.items()
        if lowered in name.casefold()
    ]
    if len(partial) == 1:
        return partial[0]

    if len(partial) > 1:
        print("Ambiguous class selection:", partial)
    return None


def cycle_class(
    current_class_id: int,
    names: dict[int, str],
    direction: int,
) -> tuple[int, str]:
    class_ids = sorted(names)
    current_index = (
        class_ids.index(current_class_id)
        if current_class_id in class_ids
        else 0
    )
    next_id = class_ids[(current_index + direction) % len(class_ids)]
    return next_id, names[next_id]


# ============================================================================
# Main application
# ============================================================================


def main() -> None:
    print(f"Device: {DEVICE}; FP16: {USE_HALF}")
    print(f"Detector: {DETECTOR_MODEL_PATH}")
    print(f"Pose model: {POSE_MODEL_PATH}")
    print(f"Stream: {STREAM_URL}")

    print("Loading models...")
    detector = YOLO(DETECTOR_MODEL_PATH)
    pose_model = YOLO(POSE_MODEL_PATH)
    class_names = normalize_names(detector.names)

    initial = resolve_class(INITIAL_TARGET_CLASS, class_names)
    if initial is None:
        first_id = min(class_names)
        initial = (first_id, class_names[first_id])
        print(
            f"Initial class {INITIAL_TARGET_CLASS!r} was not found; "
            f"using {initial}."
        )

    state = GrabState()
    state.set_target(*initial)

    print("Available detector classes:")
    print(class_names)
    print_controls()

    store = FrameStore()
    stop_event = threading.Event()
    capture_thread = threading.Thread(
        target=capture_worker,
        args=(store, stop_event),
        name="CameraCapture",
        daemon=True,
    )
    capture_thread.start()

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, WINDOW_WIDTH, WINDOW_HEIGHT)

    last_frame_id = -1
    paused = False
    class_input_mode = False
    class_input = ""
    latest_display: Optional[np.ndarray] = None
    latest_raw: Optional[np.ndarray] = None

    detector_arguments = {
        "conf": DETECTION_CONFIDENCE,
        "imgsz": IMAGE_SIZE,
        "device": DEVICE,
        "half": USE_HALF,
        "max_det": MAX_DETECTIONS,
        "verbose": False,
    }
    pose_arguments = {
        "conf": POSE_CONFIDENCE,
        "imgsz": IMAGE_SIZE,
        "device": DEVICE,
        "half": USE_HALF,
        "max_det": 5,
        "verbose": False,
    }

    try:
        while not stop_event.is_set():
            new_frame_id, frame = store.get_frame(last_frame_id)

            if frame is not None and not paused:
                last_frame_id = new_frame_id
                latest_raw = frame.copy()
                inference_start = time.perf_counter()

                try:
                    detection_result = detector.predict(
                        source=frame,
                        classes=[state.target_class_id],
                        **detector_arguments,
                    )[0]
                    pose_result = pose_model.predict(
                        source=frame,
                        classes=[0],
                        **pose_arguments,
                    )[0]
                except Exception as error:
                    print(f"Inference error: {error}")
                    time.sleep(0.05)
                    continue

                inference_ms = (time.perf_counter() - inference_start) * 1000.0

                target = extract_best_target(
                    detection_result,
                    state.target_class_id,
                )
                wrists, person_box = extract_largest_person_wrists(pose_result)

                diagnostics = update_grab_state(
                    state,
                    target,
                    wrists,
                    person_box,
                    frame,
                )

                latest_display = draw_overlay(
                    frame,
                    target,
                    wrists,
                    person_box,
                    state,
                    diagnostics,
                    store.get_status(),
                    inference_ms,
                    class_input,
                    class_input_mode,
                    paused,
                )

            elif paused and latest_raw is not None and latest_display is not None:
                cv2.putText(
                    latest_display,
                    "PAUSED",
                    (latest_display.shape[1] - 140, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            if latest_display is None:
                latest_display = np.zeros(
                    (WINDOW_HEIGHT, WINDOW_WIDTH, 3),
                    dtype=np.uint8,
                )
                cv2.putText(
                    latest_display,
                    store.get_status(),
                    (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(WINDOW_TITLE, latest_display)
            key = cv2.waitKeyEx(5)
            if key < 0:
                continue

            ascii_key = key & 0xFF

            if class_input_mode:
                if ascii_key in (27,):
                    class_input_mode = False
                    class_input = ""
                elif ascii_key in (10, 13):
                    resolved = resolve_class(class_input, class_names)
                    if resolved is None:
                        print(f"Unknown or ambiguous class: {class_input!r}")
                    else:
                        state.set_target(*resolved)
                        print(
                            f"[TARGET] class={state.target_class_name} "
                            f"id={state.target_class_id}"
                        )
                    class_input_mode = False
                    class_input = ""
                elif ascii_key in (8, 127):
                    class_input = class_input[:-1]
                elif 32 <= ascii_key <= 126:
                    class_input += chr(ascii_key)
                continue

            if ascii_key in (ord("q"), 27):
                break
            if ascii_key == ord("c"):
                class_input_mode = True
                class_input = ""
            elif ascii_key == ord("["):
                state.set_target(*cycle_class(state.target_class_id, class_names, -1))
                print(f"[TARGET] {state.target_class_id}: {state.target_class_name}")
            elif ascii_key == ord("]"):
                state.set_target(*cycle_class(state.target_class_id, class_names, 1))
                print(f"[TARGET] {state.target_class_id}: {state.target_class_name}")
            elif ascii_key == ord("r"):
                state.reset_interaction()
                print("[RESET] interaction state")
            elif ascii_key == ord("p"):
                paused = not paused
                print("[PAUSE]", paused)
            elif ascii_key == ord("h"):
                print_controls()
            elif ascii_key == ord("s") and latest_display is not None:
                MANUAL_FRAME_DIR.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                path = MANUAL_FRAME_DIR / f"frame_{stamp}.jpg"
                cv2.imwrite(
                    str(path),
                    latest_display,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
                print(f"[SAVED] {path}")

    finally:
        stop_event.set()
        capture_thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 1.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
