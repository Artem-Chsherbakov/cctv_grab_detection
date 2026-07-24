#!/usr/bin/env python3
"""
Standalone webcam gaze/head-motion heuristic.

This script does NOT classify expressions and does NOT infer criminal intent.
Its "suspicion score" is only a configurable measure of unusual gaze/head
activity observed during a short rolling time window.

Controls
--------
q / Esc : quit
c       : recalibrate neutral head/gaze baseline
r       : reset temporal history and score
h       : show/hide help
"""

from __future__ import annotations

import argparse
import math
import os
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Iterable, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).with_name("face_landmarker.task")

# MediaPipe 478-landmark topology.
RIGHT_EYE_CONTOUR = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
LEFT_EYE_CONTOUR = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)
RIGHT_IRIS = (468, 469, 470, 471, 472)
LEFT_IRIS = (473, 474, 475, 476, 477)

# Six landmark correspondences used by a generic solvePnP head-pose estimate.
POSE_LANDMARK_IDS = (1, 152, 33, 263, 61, 291)
GENERIC_FACE_3D = np.array(
    [
        (0.0, 0.0, 0.0),        # nose tip
        (0.0, -63.6, -12.5),    # chin
        (-43.3, 32.7, -26.0),   # one outer eye corner
        (43.3, 32.7, -26.0),    # other outer eye corner
        (-28.9, -28.9, -24.1),  # one mouth corner
        (28.9, -28.9, -24.1),   # other mouth corner
    ],
    dtype=np.float64,
)


@dataclass
class ScoreConfig:
    window_seconds: float = 6.0

    # Combined head + iris gaze thresholds, in approximate degrees.
    away_horizontal_deg: float = 18.0
    away_vertical_deg: float = 14.0
    direction_horizontal_deg: float = 12.0
    direction_vertical_deg: float = 10.0

    # A direction must persist this long before it counts as a real transition.
    direction_dwell_seconds: float = 0.18

    # Heuristic component ranges. Tune these on your own benign recordings.
    away_ratio_start: float = 0.15
    away_ratio_full: float = 0.70
    prolonged_away_start_s: float = 0.8
    prolonged_away_full_s: float = 3.5
    transitions_start: int = 2
    transitions_full: int = 8
    head_speed_start_deg_s: float = 25.0
    head_speed_full_deg_s: float = 110.0
    instability_start_deg: float = 6.0
    instability_full_deg: float = 25.0

    # Maximum contribution of each transparent rule.
    max_away_ratio_points: float = 20.0
    max_prolonged_away_points: float = 20.0
    max_transition_points: float = 25.0
    max_head_speed_points: float = 20.0
    max_instability_points: float = 15.0

    score_smoothing_alpha: float = 0.13
    missing_decay_per_second: float = 12.0


@dataclass
class CalibrationState:
    required_samples: int = 45
    head_yaw: list[float] = field(default_factory=list)
    head_pitch: list[float] = field(default_factory=list)
    iris_x: list[float] = field(default_factory=list)
    iris_y: list[float] = field(default_factory=list)
    baseline: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.head_yaw.clear()
        self.head_pitch.clear()
        self.iris_x.clear()
        self.iris_y.clear()
        self.baseline = None

    @property
    def progress(self) -> float:
        return min(1.0, len(self.head_yaw) / max(1, self.required_samples))

    @property
    def calibrated(self) -> bool:
        return self.baseline is not None

    def add(self, yaw: float, pitch: float, iris_x: float, iris_y: float) -> None:
        if self.calibrated:
            return
        if not all(math.isfinite(v) for v in (yaw, pitch, iris_x, iris_y)):
            return

        self.head_yaw.append(float(yaw))
        self.head_pitch.append(float(pitch))
        self.iris_x.append(float(iris_x))
        self.iris_y.append(float(iris_y))

        if len(self.head_yaw) >= self.required_samples:
            self.baseline = np.array(
                [
                    np.median(self.head_yaw),
                    np.median(self.head_pitch),
                    np.median(self.iris_x),
                    np.median(self.iris_y),
                ],
                dtype=np.float32,
            )


@dataclass
class BehaviorSample:
    timestamp: float
    gaze_x_deg: float
    gaze_y_deg: float
    head_speed_deg_s: float
    away: bool


@dataclass
class ScoreBreakdown:
    raw_score: float
    smooth_score: float
    away_ratio_points: float
    prolonged_away_points: float
    transition_points: float
    head_speed_points: float
    instability_points: float
    away_ratio: float
    away_duration_s: float
    transitions: int
    mean_head_speed_deg_s: float
    gaze_instability_deg: float

    def reasons(self) -> list[str]:
        candidates = [
            (self.transition_points, "frequent gaze-direction changes"),
            (self.prolonged_away_points, "prolonged off-centre gaze"),
            (self.away_ratio_points, "large off-centre gaze fraction"),
            (self.head_speed_points, "rapid head movement"),
            (self.instability_points, "unstable gaze trajectory"),
        ]
        candidates.sort(reverse=True)
        return [label for value, label in candidates if value >= 4.0][:3]


class BehaviorScorer:
    def __init__(self, config: ScoreConfig) -> None:
        self.cfg = config
        self.samples: Deque[BehaviorSample] = deque()
        self.transitions: Deque[float] = deque()
        self.last_measurement: Optional[Tuple[float, float, float]] = None
        self.stable_direction = "CENTER"
        self.candidate_direction = "CENTER"
        self.candidate_since = 0.0
        self.away_since: Optional[float] = None
        self.smooth_score = 0.0
        self.last_update_time: Optional[float] = None

    def reset(self) -> None:
        self.samples.clear()
        self.transitions.clear()
        self.last_measurement = None
        self.stable_direction = "CENTER"
        self.candidate_direction = "CENTER"
        self.candidate_since = 0.0
        self.away_since = None
        self.smooth_score = 0.0
        self.last_update_time = None

    @staticmethod
    def _ramp(value: float, start: float, full: float) -> float:
        if full <= start:
            return float(value >= full)
        return float(np.clip((value - start) / (full - start), 0.0, 1.0))

    def classify_direction(self, gaze_x_deg: float, gaze_y_deg: float) -> str:
        horizontal = "CENTER"
        vertical = "CENTER"

        if gaze_x_deg <= -self.cfg.direction_horizontal_deg:
            horizontal = "LEFT"
        elif gaze_x_deg >= self.cfg.direction_horizontal_deg:
            horizontal = "RIGHT"

        if gaze_y_deg <= -self.cfg.direction_vertical_deg:
            vertical = "UP"
        elif gaze_y_deg >= self.cfg.direction_vertical_deg:
            vertical = "DOWN"

        if horizontal == "CENTER" and vertical == "CENTER":
            return "CENTER"
        if horizontal == "CENTER":
            return vertical
        if vertical == "CENTER":
            return horizontal
        return f"{vertical}-{horizontal}"

    def _update_stable_direction(self, direction: str, now: float) -> None:
        if direction != self.candidate_direction:
            self.candidate_direction = direction
            self.candidate_since = now
            return

        if direction == self.stable_direction:
            return

        if now - self.candidate_since >= self.cfg.direction_dwell_seconds:
            old_direction = self.stable_direction
            self.stable_direction = direction
            # Do not count the very first acquisition from an empty state.
            if old_direction:
                self.transitions.append(now)

    def update(self, now: float, gaze_x_deg: float, gaze_y_deg: float, yaw: float, pitch: float) -> ScoreBreakdown:
        if self.last_measurement is None:
            head_speed = 0.0
        else:
            last_t, last_yaw, last_pitch = self.last_measurement
            dt = max(now - last_t, 1e-3)
            dyaw = angle_difference_deg(yaw, last_yaw)
            dpitch = angle_difference_deg(pitch, last_pitch)
            head_speed = math.hypot(dyaw, dpitch) / dt
        self.last_measurement = (now, yaw, pitch)

        away = (
            abs(gaze_x_deg) >= self.cfg.away_horizontal_deg
            or abs(gaze_y_deg) >= self.cfg.away_vertical_deg
        )
        if away:
            if self.away_since is None:
                self.away_since = now
        else:
            self.away_since = None

        direction = self.classify_direction(gaze_x_deg, gaze_y_deg)
        self._update_stable_direction(direction, now)

        self.samples.append(
            BehaviorSample(
                timestamp=now,
                gaze_x_deg=gaze_x_deg,
                gaze_y_deg=gaze_y_deg,
                head_speed_deg_s=min(head_speed, 300.0),
                away=away,
            )
        )

        cutoff = now - self.cfg.window_seconds
        while self.samples and self.samples[0].timestamp < cutoff:
            self.samples.popleft()
        while self.transitions and self.transitions[0] < cutoff:
            self.transitions.popleft()

        away_ratio = float(np.mean([s.away for s in self.samples])) if self.samples else 0.0
        away_duration = 0.0 if self.away_since is None else now - self.away_since
        transition_count = len(self.transitions)
        mean_head_speed = (
            float(np.mean([s.head_speed_deg_s for s in self.samples])) if self.samples else 0.0
        )

        if len(self.samples) >= 3:
            gaze_x = np.array([s.gaze_x_deg for s in self.samples], dtype=np.float32)
            gaze_y = np.array([s.gaze_y_deg for s in self.samples], dtype=np.float32)
            instability = float(math.hypot(float(np.std(gaze_x)), float(np.std(gaze_y))))
        else:
            instability = 0.0

        away_ratio_points = self.cfg.max_away_ratio_points * self._ramp(
            away_ratio, self.cfg.away_ratio_start, self.cfg.away_ratio_full
        )
        prolonged_points = self.cfg.max_prolonged_away_points * self._ramp(
            away_duration,
            self.cfg.prolonged_away_start_s,
            self.cfg.prolonged_away_full_s,
        )
        transition_points = self.cfg.max_transition_points * self._ramp(
            transition_count,
            self.cfg.transitions_start,
            self.cfg.transitions_full,
        )
        speed_points = self.cfg.max_head_speed_points * self._ramp(
            mean_head_speed,
            self.cfg.head_speed_start_deg_s,
            self.cfg.head_speed_full_deg_s,
        )
        instability_points = self.cfg.max_instability_points * self._ramp(
            instability,
            self.cfg.instability_start_deg,
            self.cfg.instability_full_deg,
        )

        raw_score = float(
            np.clip(
                away_ratio_points
                + prolonged_points
                + transition_points
                + speed_points
                + instability_points,
                0.0,
                100.0,
            )
        )
        alpha = self.cfg.score_smoothing_alpha
        self.smooth_score = alpha * raw_score + (1.0 - alpha) * self.smooth_score
        self.last_update_time = now

        return ScoreBreakdown(
            raw_score=raw_score,
            smooth_score=self.smooth_score,
            away_ratio_points=away_ratio_points,
            prolonged_away_points=prolonged_points,
            transition_points=transition_points,
            head_speed_points=speed_points,
            instability_points=instability_points,
            away_ratio=away_ratio,
            away_duration_s=away_duration,
            transitions=transition_count,
            mean_head_speed_deg_s=mean_head_speed,
            gaze_instability_deg=instability,
        )

    def update_missing(self, now: float) -> None:
        if self.last_update_time is None:
            self.last_update_time = now
            return
        dt = max(0.0, now - self.last_update_time)
        self.smooth_score = max(
            0.0,
            self.smooth_score - self.cfg.missing_decay_per_second * dt,
        )
        self.last_update_time = now
        self.last_measurement = None
        self.away_since = None


@dataclass
class FaceMeasurement:
    yaw: float
    pitch: float
    roll: float
    iris_x: float
    iris_y: float
    eye_center_px: Tuple[int, int]
    face_bbox: Tuple[int, int, int, int]


def ensure_model(model_path: Path) -> Path:
    model_path = model_path.expanduser().resolve()
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe Face Landmarker model to:\n  {model_path}")
    request = urllib.request.Request(
        MODEL_URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        if len(data) < 1_000_000:
            raise RuntimeError("Downloaded model file is unexpectedly small.")
        model_path.write_bytes(data)
    except Exception as exc:
        raise RuntimeError(
            "Could not download face_landmarker.task automatically. "
            f"Download it manually from the official MediaPipe model page and place it at {model_path}."
        ) from exc
    return model_path


def landmark_xy(landmarks: Sequence, index: int, width: int, height: int) -> np.ndarray:
    point = landmarks[index]
    return np.array([point.x * width, point.y * height], dtype=np.float64)


def points_for_ids(landmarks: Sequence, indices: Iterable[int], width: int, height: int) -> np.ndarray:
    return np.stack([landmark_xy(landmarks, idx, width, height) for idx in indices], axis=0)


def estimate_eye_position(
    landmarks: Sequence,
    eye_contour: Sequence[int],
    iris_indices: Sequence[int],
    width: int,
    height: int,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    eye = points_for_ids(landmarks, eye_contour, width, height)
    iris = points_for_ids(landmarks, iris_indices, width, height)
    iris_center = iris.mean(axis=0)

    min_xy = eye.min(axis=0)
    max_xy = eye.max(axis=0)
    size = np.maximum(max_xy - min_xy, 1.0)

    # Normalized within the visible eye rectangle: 0 = left/up, 1 = right/down.
    x = float(np.clip((iris_center[0] - min_xy[0]) / size[0], 0.0, 1.0))
    y = float(np.clip((iris_center[1] - min_xy[1]) / size[1], 0.0, 1.0))
    return x, y, iris_center, eye


def rotation_matrix_to_euler_degrees(rotation: np.ndarray) -> Tuple[float, float, float]:
    sy = math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(-rotation[2, 0], sy)
        roll = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        pitch = math.atan2(-rotation[1, 2], rotation[1, 1])
        yaw = math.atan2(-rotation[2, 0], sy)
        roll = 0.0

    return tuple(math.degrees(v) for v in (yaw, pitch, roll))


def estimate_head_pose(
    landmarks: Sequence,
    width: int,
    height: int,
) -> Optional[Tuple[float, float, float]]:
    image_points = points_for_ids(landmarks, POSE_LANDMARK_IDS, width, height).astype(np.float64)

    focal_length = float(width)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    distortion = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vector, _translation_vector = cv2.solvePnP(
        GENERIC_FACE_3D,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    return rotation_matrix_to_euler_degrees(rotation_matrix)


def measure_face(landmarks: Sequence, width: int, height: int) -> Optional[FaceMeasurement]:
    if len(landmarks) < 478:
        return None

    head_pose = estimate_head_pose(landmarks, width, height)
    if head_pose is None:
        return None
    yaw, pitch, roll = head_pose

    right_x, right_y, right_iris, right_eye = estimate_eye_position(
        landmarks, RIGHT_EYE_CONTOUR, RIGHT_IRIS, width, height
    )
    left_x, left_y, left_iris, left_eye = estimate_eye_position(
        landmarks, LEFT_EYE_CONTOUR, LEFT_IRIS, width, height
    )

    iris_x = ((right_x + left_x) * 0.5 - 0.5) * 2.0
    iris_y = ((right_y + left_y) * 0.5 - 0.5) * 2.0
    eye_center = tuple(np.round((right_iris + left_iris) * 0.5).astype(int))

    all_xy = np.array([(p.x * width, p.y * height) for p in landmarks[:468]], dtype=np.float32)
    x1, y1 = np.floor(all_xy.min(axis=0)).astype(int)
    x2, y2 = np.ceil(all_xy.max(axis=0)).astype(int)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width - 1, x2), min(height - 1, y2)

    return FaceMeasurement(
        yaw=float(yaw),
        pitch=float(pitch),
        roll=float(roll),
        iris_x=float(iris_x),
        iris_y=float(iris_y),
        eye_center_px=(int(eye_center[0]), int(eye_center[1])),
        face_bbox=(x1, y1, x2, y2),
    )


def angle_difference_deg(current: float, previous: float) -> float:
    return (current - previous + 180.0) % 360.0 - 180.0


def score_label(score: float) -> str:
    if score < 25.0:
        return "LOW"
    if score < 50.0:
        return "ELEVATED"
    if score < 75.0:
        return "HIGH"
    return "VERY HIGH"


def draw_polyline(frame: np.ndarray, points: np.ndarray, closed: bool = True) -> None:
    pts = np.round(points).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], closed, (230, 230, 230), 1, cv2.LINE_AA)


def draw_landmark_overlay(frame: np.ndarray, landmarks: Sequence) -> None:
    height, width = frame.shape[:2]
    right_eye = points_for_ids(landmarks, RIGHT_EYE_CONTOUR, width, height)
    left_eye = points_for_ids(landmarks, LEFT_EYE_CONTOUR, width, height)
    right_iris = points_for_ids(landmarks, RIGHT_IRIS, width, height)
    left_iris = points_for_ids(landmarks, LEFT_IRIS, width, height)

    draw_polyline(frame, right_eye)
    draw_polyline(frame, left_eye)
    for iris in (right_iris, left_iris):
        center = tuple(np.round(iris.mean(axis=0)).astype(int))
        radius = max(2, int(np.max(np.linalg.norm(iris - iris.mean(axis=0), axis=1))))
        cv2.circle(frame, center, radius, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, center, 2, (255, 255, 255), -1, cv2.LINE_AA)


def draw_gaze_arrow(frame: np.ndarray, origin: Tuple[int, int], gaze_x_deg: float, gaze_y_deg: float) -> None:
    dx = int(np.clip(gaze_x_deg / 45.0, -1.0, 1.0) * 130)
    dy = int(np.clip(gaze_y_deg / 35.0, -1.0, 1.0) * 100)
    end = (origin[0] + dx, origin[1] + dy)
    cv2.arrowedLine(frame, origin, end, (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.18)


def put_text(
    frame: np.ndarray,
    text: str,
    position: Tuple[int, int],
    scale: float = 0.56,
    thickness: int = 1,
) -> None:
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (245, 245, 245),
        thickness,
        cv2.LINE_AA,
    )


def draw_score_panel(
    frame: np.ndarray,
    breakdown: Optional[ScoreBreakdown],
    direction: str,
    gaze_x_deg: float,
    gaze_y_deg: float,
    relative_yaw: float,
    relative_pitch: float,
    fps: float,
    scorer: BehaviorScorer,
) -> None:
    x, y = 14, 18
    panel_w, panel_h = 430, 245
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + panel_w, y + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.66, frame, 0.34, 0, frame)

    score = scorer.smooth_score
    put_text(frame, f"Gaze activity heuristic: {score:5.1f}/100  [{score_label(score)}]", (x + 12, y + 26), 0.61, 2)

    bar_x1, bar_y1 = x + 12, y + 39
    bar_x2 = x + panel_w - 12
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y1 + 15), (120, 120, 120), 1)
    fill = int((bar_x2 - bar_x1) * np.clip(score / 100.0, 0.0, 1.0))
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + fill, bar_y1 + 15), (230, 230, 230), -1)

    put_text(frame, f"Direction: {direction:>10}   combined gaze: x={gaze_x_deg:+5.1f}  y={gaze_y_deg:+5.1f}", (x + 12, y + 79))
    put_text(frame, f"Relative head: yaw={relative_yaw:+5.1f}  pitch={relative_pitch:+5.1f}   FPS={fps:4.1f}", (x + 12, y + 103))

    if breakdown is not None:
        put_text(frame, f"Away ratio: {breakdown.away_ratio:4.0%}   current away: {breakdown.away_duration_s:4.1f}s", (x + 12, y + 130))
        put_text(frame, f"Stable shifts/{scorer.cfg.window_seconds:.0f}s: {breakdown.transitions:2d}   mean head speed: {breakdown.mean_head_speed_deg_s:5.1f} deg/s", (x + 12, y + 154))
        put_text(frame, f"Gaze instability: {breakdown.gaze_instability_deg:4.1f} deg", (x + 12, y + 178))
        reasons = breakdown.reasons()
        reason_text = ", ".join(reasons) if reasons else "none"
        put_text(frame, f"Main active rules: {reason_text}", (x + 12, y + 204), 0.49)

    put_text(frame, "Prototype only: measures gaze dynamics, not intent or guilt.", (x + 12, y + 230), 0.45)


def draw_calibration_panel(frame: np.ndarray, calibration: CalibrationState) -> None:
    height, width = frame.shape[:2]
    panel_w, panel_h = min(560, width - 30), 100
    x = max(15, (width - panel_w) // 2)
    y = max(15, height - panel_h - 20)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + panel_w, y + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    put_text(frame, "Calibration: look naturally toward the camera and keep still", (x + 14, y + 28), 0.58, 2)
    put_text(frame, "Press C at any time to recalibrate", (x + 14, y + 54), 0.52)
    bar_x1, bar_x2, bar_y = x + 14, x + panel_w - 14, y + 70
    cv2.rectangle(frame, (bar_x1, bar_y), (bar_x2, bar_y + 14), (130, 130, 130), 1)
    fill = int((bar_x2 - bar_x1) * calibration.progress)
    cv2.rectangle(frame, (bar_x1, bar_y), (bar_x1 + fill, bar_y + 14), (235, 235, 235), -1)


def open_camera(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    if os.name == "nt":
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(index)
    else:
        capture = cv2.VideoCapture(index)

    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {index}.")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time gaze/head-motion heuristic using MediaPipe Face Landmarker.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--no-mirror", action="store_true", help="Do not horizontally mirror the webcam frame.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = ensure_model(args.model)
    capture = open_camera(args.camera, args.width, args.height, args.fps)

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.55,
        min_face_presence_confidence=0.55,
        min_tracking_confidence=0.55,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    scorer = BehaviorScorer(ScoreConfig())
    calibration = CalibrationState()
    show_help = True
    mirror = not args.no_mirror

    started = time.perf_counter()
    last_timestamp_ms = -1
    fps_ema = 0.0
    previous_frame_time = time.perf_counter()
    last_breakdown: Optional[ScoreBreakdown] = None

    try:
        with FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    print("Camera frame read failed; stopping.")
                    break

                if mirror:
                    frame = cv2.flip(frame, 1)

                now = time.perf_counter()
                dt = max(now - previous_frame_time, 1e-6)
                previous_frame_time = now
                instantaneous_fps = 1.0 / dt
                fps_ema = instantaneous_fps if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * instantaneous_fps

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb = np.ascontiguousarray(rgb)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int((now - started) * 1000.0)
                timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                direction = "NO FACE"
                gaze_x_deg = 0.0
                gaze_y_deg = 0.0
                relative_yaw = 0.0
                relative_pitch = 0.0

                if result.face_landmarks:
                    landmarks = result.face_landmarks[0]
                    measurement = measure_face(landmarks, frame.shape[1], frame.shape[0])

                    if measurement is not None:
                        draw_landmark_overlay(frame, landmarks)
                        x1, y1, x2, y2 = measurement.face_bbox
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (210, 210, 210), 1)

                        if not calibration.calibrated:
                            calibration.add(
                                measurement.yaw,
                                measurement.pitch,
                                measurement.iris_x,
                                measurement.iris_y,
                            )
                            scorer.update_missing(now)
                            draw_calibration_panel(frame, calibration)
                        else:
                            base_yaw, base_pitch, base_iris_x, base_iris_y = calibration.baseline
                            relative_yaw = angle_difference_deg(measurement.yaw, float(base_yaw))
                            relative_pitch = angle_difference_deg(measurement.pitch, float(base_pitch))

                            # Approximate iris displacement converted to angular contribution.
                            eye_x_deg = (measurement.iris_x - float(base_iris_x)) * 30.0
                            eye_y_deg = (measurement.iris_y - float(base_iris_y)) * 22.0

                            # Head direction carries more weight; iris residual refines it.
                            gaze_x_deg = relative_yaw + eye_x_deg
                            gaze_y_deg = relative_pitch + eye_y_deg

                            last_breakdown = scorer.update(
                                now,
                                gaze_x_deg,
                                gaze_y_deg,
                                relative_yaw,
                                relative_pitch,
                            )
                            direction = scorer.stable_direction
                            draw_gaze_arrow(frame, measurement.eye_center_px, gaze_x_deg, gaze_y_deg)
                    else:
                        scorer.update_missing(now)
                else:
                    scorer.update_missing(now)

                draw_score_panel(
                    frame,
                    last_breakdown,
                    direction,
                    gaze_x_deg,
                    gaze_y_deg,
                    relative_yaw,
                    relative_pitch,
                    fps_ema,
                    scorer,
                )

                if show_help:
                    help_text = "Q/Esc quit | C recalibrate | R reset history | H hide help"
                    put_text(frame, help_text, (15, frame.shape[0] - 16), 0.52, 1)

                cv2.imshow("Gaze activity heuristic", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    calibration.reset()
                    scorer.reset()
                    last_breakdown = None
                    print("Calibration reset.")
                elif key == ord("r"):
                    scorer.reset()
                    last_breakdown = None
                    print("Behavior history reset.")
                elif key == ord("h"):
                    show_help = not show_help
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
