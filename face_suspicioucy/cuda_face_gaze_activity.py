#!/usr/bin/env python3
"""Live CUDA face landmarks, coarse gaze, head pose, and activity score.

The CUDA path from the working landmark viewer is preserved:
    webcam -> OpenCV -> face-alignment/FAN on PyTorch CUDA

Added measurements for the largest visible face:
    * head yaw, pitch, and roll from solvePnP
    * coarse pupil position inside the 68-point eye polygons
    * eye-aspect ratio (eye openness)
    * camera-relative head/gaze direction
    * head angular speed, gaze shifts, and off-centre duration
    * transparent 0-100 gaze/head activity heuristic

The score is an activity heuristic, not a determination of intent, guilt, or theft.
It should not be used as the sole reason to identify or accuse a person.

Controls:
    Q / Esc  quit
    M        mirror on/off
    P        landmark points on/off
    L        contour lines on/off
    B        landmark bounding box on/off
    G        gaze and pose graphics on/off
    I        information panel on/off
    C        calibrate current neutral head/gaze position
    R        reset calibration and temporal score history
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import torch

try:
    import face_alignment
except ImportError as exc:
    raise SystemExit(
        "Missing face-alignment. Install it with:\n"
        "  python -m pip install -U face-alignment opencv-python numpy"
    ) from exc


OPEN_CONTOURS = (
    tuple(range(0, 17)),
    tuple(range(17, 22)),
    tuple(range(22, 27)),
    tuple(range(27, 31)),
    tuple(range(30, 36)),
)

CLOSED_CONTOURS = (
    tuple(range(36, 42)),
    tuple(range(42, 48)),
    tuple(range(48, 60)),
    tuple(range(60, 68)),
)

RIGHT_EYE = tuple(range(36, 42))
LEFT_EYE = tuple(range(42, 48))

# Generic 3D face model corresponding to landmark indices:
# nose tip 30, chin 8, eye corners 36/45, mouth corners 48/54.
MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)

POSE_LANDMARK_INDICES = (30, 8, 36, 45, 48, 54)


@dataclass
class CameraResult:
    cap: cv2.VideoCapture
    backend_name: str
    first_frame: np.ndarray


@dataclass
class HeadPose:
    yaw: float
    pitch: float
    roll: float
    rotation_vector: np.ndarray
    translation_vector: np.ndarray
    camera_matrix: np.ndarray
    distortion: np.ndarray


@dataclass
class EyeMeasurement:
    pupil: Optional[np.ndarray]
    centre: np.ndarray
    gaze_x: Optional[float]
    gaze_y: Optional[float]
    openness: float
    polygon: np.ndarray


@dataclass
class FaceMeasurement:
    pose: Optional[HeadPose]
    right_eye: EyeMeasurement
    left_eye: EyeMeasurement
    gaze_x: Optional[float]
    gaze_y: Optional[float]


@dataclass
class Calibration:
    ready: bool = False
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0


@dataclass
class ActivityReport:
    score: float = 0.0
    raw_score: float = 0.0
    yaw_rel: float = 0.0
    pitch_rel: float = 0.0
    roll_rel: float = 0.0
    gaze_x_rel: float = 0.0
    gaze_y_rel: float = 0.0
    head_speed: float = 0.0
    gaze_speed: float = 0.0
    transitions: int = 0
    away_duration: float = 0.0
    away_ratio: float = 0.0
    gaze_label: str = "UNKNOWN"
    head_label: str = "UNKNOWN"
    traits: list[tuple[str, float]] = field(default_factory=list)


class ActivityTracker:
    """Calibrates neutral pose and evaluates transparent temporal heuristics."""

    def __init__(self, window_seconds: float = 6.0, calibration_samples: int = 30):
        self.window_seconds = float(window_seconds)
        self.calibration_samples = int(calibration_samples)
        self.calibration = Calibration()
        self.calibration_buffer: deque[tuple[float, float, float, float, float]] = deque(
            maxlen=max(10, calibration_samples)
        )
        self.history: deque[tuple[float, float, float, float, float, float, str, bool]] = deque()
        self.score_ema = 0.0
        self.last_seen_time: Optional[float] = None
        self.away_started_at: Optional[float] = None
        self.stable_label = "CENTER"
        self.candidate_label = "CENTER"
        self.candidate_started_at = 0.0

    def reset(self) -> None:
        self.calibration = Calibration()
        self.calibration_buffer.clear()
        self.history.clear()
        self.score_ema = 0.0
        self.last_seen_time = None
        self.away_started_at = None
        self.stable_label = "CENTER"
        self.candidate_label = "CENTER"
        self.candidate_started_at = 0.0

    def add_calibration_sample(self, measurement: FaceMeasurement) -> None:
        if measurement.pose is None:
            return
        if measurement.gaze_x is None or measurement.gaze_y is None:
            return
        self.calibration_buffer.append(
            (
                measurement.pose.yaw,
                measurement.pose.pitch,
                measurement.pose.roll,
                measurement.gaze_x,
                measurement.gaze_y,
            )
        )

    def calibrate(self) -> bool:
        if len(self.calibration_buffer) < 5:
            return False
        values = np.asarray(self.calibration_buffer, dtype=np.float64)
        med = np.median(values, axis=0)
        self.calibration = Calibration(
            ready=True,
            yaw=float(med[0]),
            pitch=float(med[1]),
            roll=float(med[2]),
            gaze_x=float(med[3]),
            gaze_y=float(med[4]),
        )
        self.history.clear()
        self.away_started_at = None
        self.score_ema = 0.0
        return True

    @staticmethod
    def _ramp(value: float, start: float, full: float) -> float:
        if value <= start:
            return 0.0
        if value >= full:
            return 1.0
        return (value - start) / max(full - start, 1e-6)

    @staticmethod
    def _direction_label(gaze_x: float, gaze_y: float) -> str:
        horizontal_threshold = 0.18
        vertical_threshold = 0.22

        if abs(gaze_x) < horizontal_threshold and abs(gaze_y) < vertical_threshold:
            return "CENTER"

        if abs(gaze_x) >= abs(gaze_y):
            return "RIGHT" if gaze_x > 0 else "LEFT"
        return "DOWN" if gaze_y > 0 else "UP"

    @staticmethod
    def _head_label(yaw: float, pitch: float) -> str:
        if abs(yaw) < 12.0 and abs(pitch) < 10.0:
            return "FRONT"
        if abs(yaw) >= abs(pitch):
            return "RIGHT" if yaw > 0 else "LEFT"
        return "DOWN" if pitch > 0 else "UP"

    def _stabilize_label(self, raw_label: str, now: float) -> str:
        if raw_label == self.stable_label:
            self.candidate_label = raw_label
            self.candidate_started_at = now
            return self.stable_label

        if raw_label != self.candidate_label:
            self.candidate_label = raw_label
            self.candidate_started_at = now
            return self.stable_label

        if now - self.candidate_started_at >= 0.18:
            self.stable_label = raw_label
        return self.stable_label

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

    def update(self, measurement: FaceMeasurement, now: float) -> ActivityReport:
        self.last_seen_time = now
        self.add_calibration_sample(measurement)

        if not self.calibration.ready and len(self.calibration_buffer) >= self.calibration_samples:
            self.calibrate()

        if measurement.pose is None:
            return ActivityReport(score=self.score_ema)

        gaze_x = measurement.gaze_x if measurement.gaze_x is not None else 0.0
        gaze_y = measurement.gaze_y if measurement.gaze_y is not None else 0.0

        if self.calibration.ready:
            yaw_rel = measurement.pose.yaw - self.calibration.yaw
            pitch_rel = measurement.pose.pitch - self.calibration.pitch
            roll_rel = measurement.pose.roll - self.calibration.roll
            gaze_x_rel = gaze_x - self.calibration.gaze_x
            gaze_y_rel = gaze_y - self.calibration.gaze_y
        else:
            yaw_rel = 0.0
            pitch_rel = 0.0
            roll_rel = 0.0
            gaze_x_rel = 0.0
            gaze_y_rel = 0.0

        raw_label = self._direction_label(gaze_x_rel, gaze_y_rel)
        gaze_label = self._stabilize_label(raw_label, now)
        head_label = self._head_label(yaw_rel, pitch_rel)

        combined_away = (
            abs(yaw_rel) > 16.0
            or abs(pitch_rel) > 13.0
            or math.hypot(gaze_x_rel, gaze_y_rel) > 0.22
        )

        if combined_away:
            if self.away_started_at is None:
                self.away_started_at = now
            away_duration = now - self.away_started_at
        else:
            self.away_started_at = None
            away_duration = 0.0

        self.history.append(
            (
                now,
                yaw_rel,
                pitch_rel,
                roll_rel,
                gaze_x_rel,
                gaze_y_rel,
                gaze_label,
                combined_away,
            )
        )
        self._prune(now)

        head_speed_samples: list[float] = []
        gaze_speed_samples: list[float] = []
        transitions = 0
        previous_label: Optional[str] = None

        history_list = list(self.history)
        for previous, current in zip(history_list, history_list[1:]):
            dt = current[0] - previous[0]
            if dt <= 1e-4 or dt > 1.0:
                continue

            angular_delta = math.sqrt(
                (current[1] - previous[1]) ** 2
                + (current[2] - previous[2]) ** 2
                + 0.35 * (current[3] - previous[3]) ** 2
            )
            head_speed_samples.append(angular_delta / dt)

            gaze_delta = math.hypot(current[4] - previous[4], current[5] - previous[5])
            gaze_speed_samples.append(gaze_delta / dt)

        for item in history_list:
            label = item[6]
            if previous_label is not None and label != previous_label:
                # Centre-to-direction and direction-to-centre both count as transitions.
                transitions += 1
            previous_label = label

        if head_speed_samples:
            recent_head_speed = float(np.percentile(head_speed_samples[-12:], 70))
        else:
            recent_head_speed = 0.0

        if gaze_speed_samples:
            recent_gaze_speed = float(np.percentile(gaze_speed_samples[-12:], 70))
        else:
            recent_gaze_speed = 0.0

        away_ratio = (
            sum(1 for item in history_list if item[7]) / len(history_list)
            if history_list
            else 0.0
        )

        components: list[tuple[str, float]] = []

        yaw_points = 18.0 * self._ramp(abs(yaw_rel), 15.0, 42.0)
        pitch_points = 12.0 * self._ramp(abs(pitch_rel), 12.0, 32.0)
        roll_points = 8.0 * self._ramp(abs(roll_rel), 10.0, 28.0)
        gaze_points = 18.0 * self._ramp(math.hypot(gaze_x_rel, gaze_y_rel), 0.18, 0.65)
        speed_points = 16.0 * self._ramp(recent_head_speed, 28.0, 125.0)
        shift_points = 14.0 * self._ramp(float(transitions), 2.0, 8.0)
        away_points = 14.0 * self._ramp(away_duration, 0.7, 3.2)

        for name, points in (
            ("large head yaw", yaw_points),
            ("large head pitch", pitch_points),
            ("head roll/tilt", roll_points),
            ("eyes off neutral", gaze_points),
            ("rapid head motion", speed_points),
            ("frequent gaze shifts", shift_points),
            ("prolonged off-centre", away_points),
        ):
            if points >= 0.5:
                components.append((name, points))

        raw_score = min(
            100.0,
            yaw_points
            + pitch_points
            + roll_points
            + gaze_points
            + speed_points
            + shift_points
            + away_points,
        )

        # A moderate EMA prevents single-frame jumps while remaining responsive.
        alpha = 0.18
        self.score_ema = (1.0 - alpha) * self.score_ema + alpha * raw_score

        return ActivityReport(
            score=self.score_ema,
            raw_score=raw_score,
            yaw_rel=yaw_rel,
            pitch_rel=pitch_rel,
            roll_rel=roll_rel,
            gaze_x_rel=gaze_x_rel,
            gaze_y_rel=gaze_y_rel,
            head_speed=recent_head_speed,
            gaze_speed=recent_gaze_speed,
            transitions=transitions,
            away_duration=away_duration,
            away_ratio=away_ratio,
            gaze_label=gaze_label,
            head_label=head_label,
            traits=sorted(components, key=lambda item: item[1], reverse=True),
        )


# -----------------------------------------------------------------------------
# Camera and CUDA model setup
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CUDA face landmarks with coarse gaze and head-pose activity metrics."
    )
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--backend",
        choices=("auto", "dshow", "msmf", "v4l2", "any"),
        default="auto",
    )
    parser.add_argument(
        "--detector",
        choices=("blazeface", "sfd", "retinaface"),
        default="blazeface",
    )
    parser.add_argument(
        "--infer-max-side",
        type=int,
        default=720,
        help="Resize only for inference; 0 disables resizing.",
    )
    parser.add_argument(
        "--infer-every",
        type=int,
        default=1,
        help="Run inference every N frames and reuse the last result in between.",
    )
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Permit CPU fallback; otherwise missing CUDA is a hard error.",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=30,
        help="Valid inference samples used for automatic neutral calibration.",
    )
    parser.add_argument(
        "--history-seconds",
        type=float,
        default=6.0,
        help="Rolling window used for motion and gaze-shift traits.",
    )
    return parser.parse_args()


def backend_candidates(requested: str) -> list[tuple[str, int]]:
    mapping = {
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
        "v4l2": cv2.CAP_V4L2,
        "any": cv2.CAP_ANY,
    }

    if requested != "auto":
        return [(requested.upper(), mapping[requested])]

    system = platform.system().lower()
    if system == "windows":
        return [
            ("DSHOW", cv2.CAP_DSHOW),
            ("MSMF", cv2.CAP_MSMF),
            ("ANY", cv2.CAP_ANY),
        ]
    if system == "linux":
        return [("V4L2", cv2.CAP_V4L2), ("ANY", cv2.CAP_ANY)]
    return [("ANY", cv2.CAP_ANY)]


def configure_camera(
    cap: cv2.VideoCapture,
    width: int,
    height: int,
    fps: int,
) -> None:
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def frame_is_usable(frame: Optional[np.ndarray]) -> bool:
    if frame is None or not isinstance(frame, np.ndarray):
        return False
    if frame.ndim != 3 or frame.size == 0:
        return False
    sample = frame[
        :: max(1, frame.shape[0] // 64),
        :: max(1, frame.shape[1] // 64),
    ]
    return bool(np.max(sample) > 1 or np.std(sample) > 0.5)


def open_camera(args: argparse.Namespace) -> CameraResult:
    failures: list[str] = []

    for name, backend in backend_candidates(args.backend):
        print(f"[camera] Trying index {args.camera} with {name}...")
        cap = cv2.VideoCapture(args.camera, backend)
        if not cap.isOpened():
            failures.append(f"{name}: could not open")
            cap.release()
            continue

        configure_camera(cap, args.width, args.height, args.fps)

        first_frame = None
        good_count = 0
        for _ in range(45):
            ok, frame = cap.read()
            if ok and frame_is_usable(frame):
                first_frame = frame
                good_count += 1
                if good_count >= 3:
                    break
            time.sleep(0.02)

        if first_frame is None:
            failures.append(f"{name}: opened but returned empty/black frames")
            cap.release()
            continue

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reported_fps = cap.get(cv2.CAP_PROP_FPS)
        print(
            f"[camera] Selected {name}: {actual_w}x{actual_h}, "
            f"reported {reported_fps:.1f} FPS"
        )
        return CameraResult(cap, name, first_frame)

    detail = "\n".join(f"  - {x}" for x in failures)
    raise RuntimeError(
        f"No usable image from camera index {args.camera}.\n{detail}\n"
        "Try --camera 1. On Windows also try --backend dshow or --backend msmf."
    )


def choose_device(allow_cpu: bool) -> str:
    if torch.cuda.is_available():
        test = torch.ones((128, 128), device="cuda")
        _ = test @ test
        torch.cuda.synchronize()
        del test

        print(f"[gpu] PyTorch: {torch.__version__}")
        print(f"[gpu] PyTorch CUDA runtime: {torch.version.cuda}")
        print(f"[gpu] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[gpu] Compute capability: {torch.cuda.get_device_capability(0)}")
        return "cuda"

    if allow_cpu:
        print("[gpu] CUDA unavailable; CPU fallback enabled.")
        return "cpu"

    raise RuntimeError(
        "CUDA is unavailable in this Python environment.\n"
        "Install a CUDA-enabled PyTorch build and verify with:\n"
        "  python -c \"import torch; print(torch.cuda.is_available()); "
        "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')\""
    )


def create_model(device: str, detector: str):
    kwargs = {"back_model": True} if detector == "blazeface" else None
    print(f"[model] Loading 2D FAN on {device}; detector={detector}")
    print("[model] First launch may download pretrained weights.")

    model = face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        device=device,
        dtype=torch.float32,
        flip_input=False,
        face_detector=detector,
        face_detector_kwargs=kwargs,
        verbose=True,
        compile=False,
        max_batch_size=4,
    )
    print("[model] Ready.")
    return model


def resize_for_inference(
    frame: np.ndarray,
    max_side: int,
) -> tuple[np.ndarray, float]:
    if max_side <= 0:
        return frame, 1.0

    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return frame, 1.0

    scale = max_side / float(longest)
    resized = cv2.resize(
        frame,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def infer(model, frame_bgr: np.ndarray, max_side: int) -> list[np.ndarray]:
    infer_frame, scale = resize_for_inference(frame_bgr, max_side)
    rgb = cv2.cvtColor(infer_frame, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)

    with torch.inference_mode():
        predictions = model.get_landmarks(rgb)

    if predictions is None:
        return []

    output: list[np.ndarray] = []
    for prediction in predictions:
        points = np.asarray(prediction, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 68 or points.shape[1] < 2:
            continue
        points = points[:, :2]
        if scale != 1.0:
            points = points / scale
        output.append(points)
    return output


# -----------------------------------------------------------------------------
# Head pose and pupil-based coarse gaze
# -----------------------------------------------------------------------------


def face_area(points: np.ndarray) -> float:
    width = float(np.max(points[:, 0]) - np.min(points[:, 0]))
    height = float(np.max(points[:, 1]) - np.min(points[:, 1]))
    return max(0.0, width * height)


def estimate_head_pose(points: np.ndarray, frame_shape: tuple[int, ...]) -> Optional[HeadPose]:
    if points.shape[0] < 68:
        return None

    image_points = points[list(POSE_LANDMARK_INDICES)].astype(np.float64)
    height, width = frame_shape[:2]
    focal_length = float(width)
    centre = (width / 2.0, height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, centre[0]],
            [0.0, focal_length, centre[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    distortion = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vector, translation_vector = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    euler = cv2.RQDecomp3x3(rotation_matrix)[0]
    pitch, yaw, roll = (float(euler[0]), float(euler[1]), float(euler[2]))

    # Keep angles inside the intuitive -180..180 range.
    pitch = (pitch + 180.0) % 360.0 - 180.0
    yaw = (yaw + 180.0) % 360.0 - 180.0
    roll = (roll + 180.0) % 360.0 - 180.0

    return HeadPose(
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        rotation_vector=rotation_vector,
        translation_vector=translation_vector,
        camera_matrix=camera_matrix,
        distortion=distortion,
    )


def eye_aspect_ratio(eye: np.ndarray) -> float:
    if eye.shape != (6, 2):
        return 0.0
    horizontal = np.linalg.norm(eye[0] - eye[3])
    if horizontal < 1e-6:
        return 0.0
    vertical_a = np.linalg.norm(eye[1] - eye[5])
    vertical_b = np.linalg.norm(eye[2] - eye[4])
    return float((vertical_a + vertical_b) / (2.0 * horizontal))


def estimate_pupil(gray: np.ndarray, eye_polygon: np.ndarray) -> Optional[np.ndarray]:
    """Estimate a dark pupil centre inside one six-point eye polygon.

    This is intentionally lightweight and approximate. It uses the darkest weighted
    region inside an eroded eye mask and suppresses the upper/lower eyelid margins.
    """

    polygon = np.rint(eye_polygon).astype(np.int32)
    x, y, width, height = cv2.boundingRect(polygon)
    if width < 8 or height < 4:
        return None

    pad_x = max(2, int(round(width * 0.12)))
    pad_y = max(2, int(round(height * 0.30)))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(gray.shape[1], x + width + pad_x)
    y2 = min(gray.shape[0], y + height + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None

    crop = gray[y1:y2, x1:x2]
    local_polygon = polygon - np.array([x1, y1], dtype=np.int32)
    mask = np.zeros(crop.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, local_polygon, 255)

    kernel_size = max(1, int(round(min(width, height) * 0.08)))
    kernel_size = kernel_size * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    inner_mask = cv2.erode(mask, kernel, iterations=1)
    if cv2.countNonZero(inner_mask) < 8:
        inner_mask = mask

    # Remove eyelash-heavy borders while preserving most valid pupil locations.
    row_positions = np.where(np.any(inner_mask > 0, axis=1))[0]
    if row_positions.size:
        low = int(row_positions.min())
        high = int(row_positions.max())
        span = max(1, high - low + 1)
        top_cut = low + int(round(span * 0.16))
        bottom_cut = high - int(round(span * 0.12))
        inner_mask[:top_cut] = 0
        inner_mask[bottom_cut + 1 :] = 0

    blurred = cv2.GaussianBlur(crop, (5, 5), 0)
    valid_values = blurred[inner_mask > 0]
    if valid_values.size < 8:
        return None

    bright_reference = float(np.percentile(valid_values, 72.0))
    darkness = np.maximum(bright_reference - blurred.astype(np.float32), 0.0)
    darkness = darkness * darkness
    darkness[inner_mask == 0] = 0.0

    # Keep emphasis on the darkest fraction, reducing influence from sclera texture.
    positive = darkness[darkness > 0]
    if positive.size < 4:
        return None
    cutoff = float(np.percentile(positive, 58.0))
    darkness[darkness < cutoff] = 0.0

    total = float(np.sum(darkness))
    if total <= 1e-6:
        return None

    yy, xx = np.indices(darkness.shape, dtype=np.float32)
    pupil_x = float(np.sum(xx * darkness) / total) + x1
    pupil_y = float(np.sum(yy * darkness) / total) + y1

    if not np.isfinite(pupil_x) or not np.isfinite(pupil_y):
        return None
    return np.array([pupil_x, pupil_y], dtype=np.float32)


def normalized_eye_gaze(
    pupil: Optional[np.ndarray],
    eye_polygon: np.ndarray,
) -> tuple[Optional[float], Optional[float], np.ndarray]:
    centre = np.mean(eye_polygon, axis=0).astype(np.float32)
    if pupil is None:
        return None, None, centre

    # Define a camera-image coordinate system local to the eye.
    sorted_x = eye_polygon[np.argsort(eye_polygon[:, 0])]
    left_corner = sorted_x[0]
    right_corner = sorted_x[-1]
    x_axis = right_corner - left_corner
    eye_width = float(np.linalg.norm(x_axis))
    if eye_width < 2.0:
        return None, None, centre
    x_axis = x_axis / eye_width
    y_axis = np.array([-x_axis[1], x_axis[0]], dtype=np.float32)
    if y_axis[1] < 0:
        y_axis = -y_axis

    projected_y = (eye_polygon - centre) @ y_axis
    eye_half_height = max(1.5, float(np.max(np.abs(projected_y))))
    offset = pupil - centre

    gaze_x = float(np.dot(offset, x_axis) / (eye_width * 0.5))
    gaze_y = float(np.dot(offset, y_axis) / eye_half_height)

    # Reject implausible estimates caused by shadows or a nearly closed eye.
    if abs(gaze_x) > 1.35 or abs(gaze_y) > 1.65:
        return None, None, centre
    return gaze_x, gaze_y, centre


def measure_eye(gray: np.ndarray, points: np.ndarray, indices: tuple[int, ...]) -> EyeMeasurement:
    polygon = points[list(indices)].astype(np.float32)
    openness = eye_aspect_ratio(polygon)

    # Pupil estimates are unreliable for nearly closed eyes.
    pupil = estimate_pupil(gray, polygon) if openness >= 0.14 else None
    gaze_x, gaze_y, centre = normalized_eye_gaze(pupil, polygon)
    return EyeMeasurement(
        pupil=pupil,
        centre=centre,
        gaze_x=gaze_x,
        gaze_y=gaze_y,
        openness=openness,
        polygon=polygon,
    )


def measure_face(frame_bgr: np.ndarray, points: np.ndarray) -> FaceMeasurement:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    right_eye = measure_eye(gray, points, RIGHT_EYE)
    left_eye = measure_eye(gray, points, LEFT_EYE)
    pose = estimate_head_pose(points, frame_bgr.shape)

    valid_x = [x for x in (right_eye.gaze_x, left_eye.gaze_x) if x is not None]
    valid_y = [y for y in (right_eye.gaze_y, left_eye.gaze_y) if y is not None]
    gaze_x = float(np.median(valid_x)) if valid_x else None
    gaze_y = float(np.median(valid_y)) if valid_y else None

    return FaceMeasurement(
        pose=pose,
        right_eye=right_eye,
        left_eye=left_eye,
        gaze_x=gaze_x,
        gaze_y=gaze_y,
    )


# -----------------------------------------------------------------------------
# Drawing
# -----------------------------------------------------------------------------


def draw_landmark_map(
    image: np.ndarray,
    faces: list[np.ndarray],
    show_points: bool,
    show_lines: bool,
    show_box: bool,
    primary_index: Optional[int],
) -> None:
    for face_index, face in enumerate(faces):
        points = np.rint(face).astype(np.int32)
        is_primary = primary_index is not None and face_index == primary_index
        line_colour = (0, 255, 255) if is_primary else (0, 180, 220)
        point_colour = (0, 255, 0) if is_primary else (90, 210, 90)
        box_colour = (255, 180, 0) if is_primary else (180, 130, 0)

        if show_lines:
            for contour in OPEN_CONTOURS:
                poly = points[list(contour)].reshape((-1, 1, 2))
                cv2.polylines(image, [poly], False, line_colour, 1, cv2.LINE_AA)
            for contour in CLOSED_CONTOURS:
                poly = points[list(contour)].reshape((-1, 1, 2))
                cv2.polylines(image, [poly], True, line_colour, 1, cv2.LINE_AA)

        if show_points:
            for index, (x, y) in enumerate(points):
                cv2.circle(image, (int(x), int(y)), 2, point_colour, -1, cv2.LINE_AA)
                if is_primary and index % 5 == 0:
                    cv2.putText(
                        image,
                        str(index),
                        (int(x) + 3, int(y) - 3),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.30,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

        if show_box:
            x1, y1 = np.min(points, axis=0)
            x2, y2 = np.max(points, axis=0)
            pad_x = max(8, int((x2 - x1) * 0.08))
            pad_y = max(8, int((y2 - y1) * 0.12))
            cv2.rectangle(
                image,
                (int(x1 - pad_x), int(y1 - pad_y)),
                (int(x2 + pad_x), int(y2 + pad_y)),
                box_colour,
                2 if is_primary else 1,
                cv2.LINE_AA,
            )
            label = "PRIMARY" if is_primary else f"face {face_index + 1}"
            cv2.putText(
                image,
                label,
                (int(x1 - pad_x), max(18, int(y1 - pad_y - 5))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                box_colour,
                1,
                cv2.LINE_AA,
            )


def draw_pose_axes(image: np.ndarray, pose: HeadPose, face_width: float) -> None:
    axis_length = max(55.0, min(150.0, face_width * 0.55))
    axes = np.array(
        [
            (axis_length, 0.0, 0.0),
            (0.0, axis_length, 0.0),
            (0.0, 0.0, axis_length),
        ],
        dtype=np.float64,
    )
    origin_3d = np.array([(0.0, 0.0, 0.0)], dtype=np.float64)
    origin_2d, _ = cv2.projectPoints(
        origin_3d,
        pose.rotation_vector,
        pose.translation_vector,
        pose.camera_matrix,
        pose.distortion,
    )
    axis_2d, _ = cv2.projectPoints(
        axes,
        pose.rotation_vector,
        pose.translation_vector,
        pose.camera_matrix,
        pose.distortion,
    )

    origin = tuple(np.rint(origin_2d.reshape(-1, 2)[0]).astype(int))
    projected = np.rint(axis_2d.reshape(-1, 2)).astype(int)
    cv2.line(image, origin, tuple(projected[0]), (0, 0, 255), 2, cv2.LINE_AA)
    cv2.line(image, origin, tuple(projected[1]), (0, 255, 0), 2, cv2.LINE_AA)
    cv2.line(image, origin, tuple(projected[2]), (255, 0, 0), 2, cv2.LINE_AA)


def draw_eye_gaze(
    image: np.ndarray,
    eye: EyeMeasurement,
    calibration_offset: tuple[float, float],
) -> None:
    if eye.pupil is None or eye.gaze_x is None or eye.gaze_y is None:
        return

    centre = tuple(np.rint(eye.centre).astype(int))
    pupil = tuple(np.rint(eye.pupil).astype(int))
    cv2.circle(image, pupil, 4, (255, 255, 0), -1, cv2.LINE_AA)
    cv2.circle(image, centre, 3, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(image, centre, pupil, (255, 255, 0), 2, cv2.LINE_AA)

    gaze_x = eye.gaze_x - calibration_offset[0]
    gaze_y = eye.gaze_y - calibration_offset[1]
    arrow_end = (
        int(round(centre[0] + 34.0 * gaze_x)),
        int(round(centre[1] + 22.0 * gaze_y)),
    )
    cv2.arrowedLine(image, centre, arrow_end, (255, 0, 255), 2, cv2.LINE_AA, tipLength=0.25)


def score_label(score: float) -> str:
    if score < 25.0:
        return "LOW"
    if score < 50.0:
        return "ELEVATED"
    if score < 75.0:
        return "HIGH"
    return "VERY HIGH"


def draw_global_hud(
    image: np.ndarray,
    backend: str,
    detector: str,
    device: str,
    face_count: int,
    fps: float,
    inference_ms: float,
    tracker: ActivityTracker,
) -> None:
    processor = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    if tracker.calibration.ready:
        calibration_text = "neutral calibrated | C recalibrate | R reset"
    else:
        calibration_text = (
            f"calibrating neutral {len(tracker.calibration_buffer)}/"
            f"{tracker.calibration_samples} | look forward"
        )

    lines = [
        f"CAMERA OK | backend: {backend}",
        f"2D FAN | detector: {detector} | processor: {processor}",
        f"faces: {face_count} | display FPS: {fps:.1f} | inference: {inference_ms:.1f} ms",
        calibration_text,
        "Q quit | M mirror | P points | L lines | B box | G gaze | I panel",
    ]

    overlay = image.copy()
    box_width = min(1000, image.shape[1] - 8)
    box_height = 18 + 23 * len(lines)
    cv2.rectangle(overlay, (8, 8), (box_width, box_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.58, image, 0.42, 0.0, image)
    for row, text in enumerate(lines):
        cv2.putText(
            image,
            text,
            (18, 31 + row * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def draw_measurement_panel(
    image: np.ndarray,
    measurement: Optional[FaceMeasurement],
    report: ActivityReport,
    tracker: ActivityTracker,
) -> None:
    panel_width = min(430, max(330, image.shape[1] // 3))
    x1 = image.shape[1] - panel_width - 10
    y1 = 10
    x2 = image.shape[1] - 10
    y2 = min(image.shape[0] - 10, 430)

    overlay = image.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.64, image, 0.36, 0.0, image)

    lines: list[tuple[str, tuple[int, int, int], float]] = []
    score = report.score
    level = score_label(score)
    score_colour = (80, 230, 80) if score < 25 else (0, 220, 255) if score < 50 else (0, 140, 255) if score < 75 else (0, 0, 255)

    lines.append((f"ACTIVITY / SUSPICION HEURISTIC: {score:5.1f}", score_colour, 0.58))
    lines.append((f"level: {level}  raw frame score: {report.raw_score:5.1f}", score_colour, 0.52))

    if measurement is None or measurement.pose is None:
        lines.append(("No valid primary-face measurements", (180, 180, 255), 0.52))
    else:
        pose = measurement.pose
        lines.extend(
            [
                (f"raw yaw:   {pose.yaw:+7.2f} deg", (255, 255, 255), 0.50),
                (f"raw pitch: {pose.pitch:+7.2f} deg", (255, 255, 255), 0.50),
                (f"raw roll:  {pose.roll:+7.2f} deg", (255, 255, 255), 0.50),
                (f"relative yaw/pitch/roll: {report.yaw_rel:+.1f} / {report.pitch_rel:+.1f} / {report.roll_rel:+.1f}", (220, 220, 220), 0.47),
                (f"head direction: {report.head_label}", (0, 255, 255), 0.52),
            ]
        )

        gaze_text = (
            f"raw gaze x/y: {measurement.gaze_x:+.3f} / {measurement.gaze_y:+.3f}"
            if measurement.gaze_x is not None and measurement.gaze_y is not None
            else "raw gaze x/y: unavailable"
        )
        lines.extend(
            [
                (gaze_text, (255, 255, 255), 0.48),
                (f"relative gaze x/y: {report.gaze_x_rel:+.3f} / {report.gaze_y_rel:+.3f}", (220, 220, 220), 0.48),
                (f"gaze direction: {report.gaze_label}", (255, 0, 255), 0.52),
                (
                    f"eye openness R/L: {measurement.right_eye.openness:.3f} / {measurement.left_eye.openness:.3f}",
                    (255, 255, 255),
                    0.48,
                ),
                (f"head speed: {report.head_speed:6.1f} deg/s", (255, 255, 255), 0.48),
                (f"gaze shifts ({tracker.window_seconds:.0f}s): {report.transitions}", (255, 255, 255), 0.48),
                (f"off-centre: {report.away_duration:4.1f}s  ratio: {report.away_ratio:.2f}", (255, 255, 255), 0.48),
            ]
        )

    y = y1 + 25
    for text, colour, scale in lines:
        cv2.putText(
            image,
            text,
            (x1 + 12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            colour,
            1,
            cv2.LINE_AA,
        )
        y += 23

    if report.traits:
        y += 4
        cv2.putText(
            image,
            "active score traits:",
            (x1 + 12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (180, 220, 255),
            1,
            cv2.LINE_AA,
        )
        y += 22
        for name, points in report.traits[:5]:
            cv2.putText(
                image,
                f"{name}: +{points:.1f}",
                (x1 + 20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.47,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
            y += 21

    cv2.putText(
        image,
        "Approximate behavioural signal only; not intent detection.",
        (x1 + 12, y2 - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (150, 150, 255),
        1,
        cv2.LINE_AA,
    )


# -----------------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------------


def main() -> int:
    args = parse_args()
    if args.infer_every < 1:
        raise ValueError("--infer-every must be at least 1")
    if args.calibration_samples < 5:
        raise ValueError("--calibration-samples must be at least 5")
    if args.history_seconds < 1.0:
        raise ValueError("--history-seconds must be at least 1")

    camera = open_camera(args)
    device = choose_device(args.allow_cpu)
    model = create_model(device, args.detector)

    cap = camera.cap
    pending_frame: Optional[np.ndarray] = camera.first_frame
    mirror = not args.no_mirror
    show_points = True
    show_lines = True
    show_box = True
    show_gaze = True
    show_info = True

    tracker = ActivityTracker(
        window_seconds=args.history_seconds,
        calibration_samples=args.calibration_samples,
    )

    latest_faces: list[np.ndarray] = []
    primary_index: Optional[int] = None
    latest_measurement: Optional[FaceMeasurement] = None
    latest_report = ActivityReport()
    inference_ms = 0.0
    frame_index = 0
    failures = 0
    last_time = time.perf_counter()
    fps_ema = 0.0
    window = "CUDA Face Gaze and Activity"

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    try:
        while True:
            if pending_frame is not None:
                ok, frame = True, pending_frame
                pending_frame = None
            else:
                ok, frame = cap.read()

            if not ok or not frame_is_usable(frame):
                failures += 1
                canvas = np.zeros((args.height, args.width, 3), dtype=np.uint8)
                cv2.putText(
                    canvas,
                    f"Camera returned no usable frame ({failures})",
                    (30, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    "Try another --camera index or --backend dshow/msmf.",
                    (30, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(window, canvas)
                key = cv2.waitKey(20) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if failures >= 60:
                    raise RuntimeError("Camera failed for 60 consecutive reads")
                continue

            failures = 0
            if mirror:
                frame = cv2.flip(frame, 1)

            display = frame.copy()
            now = time.perf_counter()

            if frame_index % args.infer_every == 0:
                started = time.perf_counter()
                latest_faces = infer(model, frame, args.infer_max_side)
                if device == "cuda":
                    torch.cuda.synchronize()
                inference_ms = (time.perf_counter() - started) * 1000.0

                if latest_faces:
                    primary_index = int(np.argmax([face_area(face) for face in latest_faces]))
                    latest_measurement = measure_face(frame, latest_faces[primary_index])
                    latest_report = tracker.update(latest_measurement, now)
                else:
                    primary_index = None
                    latest_measurement = None
                    # Slowly decay score when no face is visible.
                    tracker.score_ema *= 0.96
                    latest_report = ActivityReport(score=tracker.score_ema)

            draw_landmark_map(
                display,
                latest_faces,
                show_points,
                show_lines,
                show_box,
                primary_index,
            )

            if (
                show_gaze
                and primary_index is not None
                and latest_measurement is not None
                and latest_faces
            ):
                primary_points = latest_faces[primary_index]
                face_width = float(
                    np.max(primary_points[:, 0]) - np.min(primary_points[:, 0])
                )
                if latest_measurement.pose is not None:
                    draw_pose_axes(display, latest_measurement.pose, face_width)

                if tracker.calibration.ready:
                    calibration_offset = (
                        tracker.calibration.gaze_x,
                        tracker.calibration.gaze_y,
                    )
                else:
                    calibration_offset = (0.0, 0.0)
                draw_eye_gaze(display, latest_measurement.right_eye, calibration_offset)
                draw_eye_gaze(display, latest_measurement.left_eye, calibration_offset)

            current_time = time.perf_counter()
            instant_fps = 1.0 / max(current_time - last_time, 1e-6)
            last_time = current_time
            fps_ema = instant_fps if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * instant_fps

            draw_global_hud(
                display,
                camera.backend_name,
                args.detector,
                device,
                len(latest_faces),
                fps_ema,
                inference_ms,
                tracker,
            )

            if show_info:
                draw_measurement_panel(
                    display,
                    latest_measurement,
                    latest_report,
                    tracker,
                )

            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("m"), ord("M")):
                mirror = not mirror
                latest_faces = []
                latest_measurement = None
                primary_index = None
                tracker.reset()
            elif key in (ord("p"), ord("P")):
                show_points = not show_points
            elif key in (ord("l"), ord("L")):
                show_lines = not show_lines
            elif key in (ord("b"), ord("B")):
                show_box = not show_box
            elif key in (ord("g"), ord("G")):
                show_gaze = not show_gaze
            elif key in (ord("i"), ord("I")):
                show_info = not show_info
            elif key in (ord("c"), ord("C")):
                if tracker.calibrate():
                    print("[calibration] Neutral pose/gaze recalibrated.")
                else:
                    print("[calibration] Need at least five valid gaze samples.")
            elif key in (ord("r"), ord("R")):
                tracker.reset()
                latest_report = ActivityReport()
                print("[calibration] Calibration and activity history reset.")

            frame_index += 1

    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
