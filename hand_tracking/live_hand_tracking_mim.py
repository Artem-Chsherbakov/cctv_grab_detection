from __future__ import annotations

import os
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from mmpose.apis import MMPoseInferencer


# ============================================================
# Configuration
# ============================================================

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

DEVICE = "cuda:0"

# Detector confidence.
BBOX_THRESHOLD = 0.35

# Minimum individual keypoint confidence for drawing.
KEYPOINT_THRESHOLD = 0.25

# Reject a detection if its average landmark confidence is too low.
HAND_CONFIDENCE_THRESHOLD = 0.35

# Higher = follows motion faster but shows more jitter.
# Lower = smoother but adds more lag.
SMOOTHING_ALPHA = 0.60

# Maximum center distance when associating a detection with a track.
TRACK_MATCH_DISTANCE = 220.0

# Keep drawing a temporarily lost hand for this many frames.
MAX_MISSED_FRAMES = 3

MAX_HANDS = 2


# MediaPipe/MMPose standard 21-keypoint hand topology.
HAND_CONNECTIONS = (
    # Thumb
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),

    # Index
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),

    # Middle
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),

    # Ring
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),

    # Little finger
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),

    # Palm
    (0, 17),
)


@dataclass
class HandDetection:
    points: np.ndarray       # Shape: [21, 2]
    scores: np.ndarray       # Shape: [21]
    center: np.ndarray       # Shape: [2]
    confidence: float


@dataclass
class HandTrack:
    track_id: int
    points: np.ndarray
    scores: np.ndarray
    center: np.ndarray
    confidence: float
    missed_frames: int = 0


class HandTrackManager:
    """Nearest-center association with confidence-aware EMA smoothing."""

    def __init__(
        self,
        smoothing_alpha: float,
        match_distance: float,
        max_missed_frames: int,
    ) -> None:
        self.smoothing_alpha = smoothing_alpha
        self.match_distance = match_distance
        self.max_missed_frames = max_missed_frames

        self.tracks: dict[int, HandTrack] = {}
        self.next_track_id = 1

    def _create_track(self, detection: HandDetection) -> None:
        track = HandTrack(
            track_id=self.next_track_id,
            points=detection.points.copy(),
            scores=detection.scores.copy(),
            center=detection.center.copy(),
            confidence=detection.confidence,
        )

        self.tracks[track.track_id] = track
        self.next_track_id += 1

    def _update_track(
        self,
        track: HandTrack,
        detection: HandDetection,
    ) -> None:
        alpha = self.smoothing_alpha

        new_points = track.points.copy()

        # Update confident joints normally.
        confident = detection.scores >= KEYPOINT_THRESHOLD
        new_points[confident] = (
            alpha * detection.points[confident]
            + (1.0 - alpha) * track.points[confident]
        )

        # For weak joints, trust the new estimate less.
        weak = ~confident
        weak_alpha = alpha * 0.20

        new_points[weak] = (
            weak_alpha * detection.points[weak]
            + (1.0 - weak_alpha) * track.points[weak]
        )

        track.points = new_points
        track.scores = (
            alpha * detection.scores
            + (1.0 - alpha) * track.scores
        )
        track.center = np.mean(track.points, axis=0)
        track.confidence = detection.confidence
        track.missed_frames = 0

    def update(
        self,
        detections: list[HandDetection],
    ) -> list[HandTrack]:
        for track in self.tracks.values():
            track.missed_frames += 1

        unmatched_track_ids = set(self.tracks.keys())
        unmatched_detection_ids = set(range(len(detections)))

        candidate_matches: list[tuple[float, int, int]] = []

        for track_id, track in self.tracks.items():
            for detection_id, detection in enumerate(detections):
                distance = float(
                    np.linalg.norm(track.center - detection.center)
                )

                if distance <= self.match_distance:
                    candidate_matches.append(
                        (distance, track_id, detection_id)
                    )

        # Greedy nearest-neighbour assignment.
        candidate_matches.sort(key=lambda item: item[0])

        for _, track_id, detection_id in candidate_matches:
            if track_id not in unmatched_track_ids:
                continue

            if detection_id not in unmatched_detection_ids:
                continue

            self._update_track(
                self.tracks[track_id],
                detections[detection_id],
            )

            unmatched_track_ids.remove(track_id)
            unmatched_detection_ids.remove(detection_id)

        # Create tracks for newly detected hands.
        for detection_id in unmatched_detection_ids:
            self._create_track(detections[detection_id])

        # Remove tracks that have been missing for too long.
        expired = [
            track_id
            for track_id, track in self.tracks.items()
            if track.missed_frames > self.max_missed_frames
        ]

        for track_id in expired:
            del self.tracks[track_id]

        return list(self.tracks.values())


def open_camera(index: int) -> cv2.VideoCapture:
    """Open camera 0 with Windows-specific backend fallbacks."""
    if os.name == "nt":
        camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)

        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(index, cv2.CAP_MSMF)
    else:
        camera = cv2.VideoCapture(index)

    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open webcam device {index}."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return camera


def parse_predictions(result: dict) -> list[HandDetection]:
    """Convert MMPose's prediction dictionaries into detections."""
    prediction_batches = result.get("predictions", [])

    if not prediction_batches:
        return []

    instances = prediction_batches[0]
    detections: list[HandDetection] = []

    for instance in instances:
        raw_points = instance.get("keypoints")
        raw_scores = instance.get("keypoint_scores")

        if raw_points is None:
            continue

        points = np.asarray(raw_points, dtype=np.float32)

        # Some output formats add an unnecessary instance dimension.
        if points.ndim == 3:
            points = points[0]

        if points.shape != (21, 2):
            continue

        if raw_scores is None:
            scores = np.ones(21, dtype=np.float32)
        else:
            scores = np.asarray(
                raw_scores,
                dtype=np.float32,
            ).reshape(-1)

        if scores.size != 21:
            continue

        visible_scores = scores[scores >= KEYPOINT_THRESHOLD]

        if visible_scores.size == 0:
            continue

        confidence = float(np.mean(visible_scores))

        if confidence < HAND_CONFIDENCE_THRESHOLD:
            continue

        visible_points = points[scores >= KEYPOINT_THRESHOLD]

        if visible_points.size:
            center = np.mean(visible_points, axis=0)
        else:
            center = np.mean(points, axis=0)

        detections.append(
            HandDetection(
                points=points,
                scores=scores,
                center=center,
                confidence=confidence,
            )
        )

    detections.sort(
        key=lambda detection: detection.confidence,
        reverse=True,
    )

    return detections[:MAX_HANDS]


def draw_track(
    frame: np.ndarray,
    track: HandTrack,
) -> None:
    points = np.rint(track.points).astype(np.int32)
    scores = track.scores

    # Draw skeleton links.
    for start_index, end_index in HAND_CONNECTIONS:
        if (
            scores[start_index] < KEYPOINT_THRESHOLD
            or scores[end_index] < KEYPOINT_THRESHOLD
        ):
            continue

        start = tuple(points[start_index])
        end = tuple(points[end_index])

        cv2.line(
            frame,
            start,
            end,
            (60, 230, 100),
            3,
            cv2.LINE_AA,
        )

    fingertip_indices = {4, 8, 12, 16, 20}

    # Draw joints.
    for index, point in enumerate(points):
        if scores[index] < KEYPOINT_THRESHOLD:
            continue

        radius = 7 if index in fingertip_indices else 5

        joint_color = (
            (40, 40, 255)
            if index in fingertip_indices
            else (255, 180, 40)
        )

        cv2.circle(
            frame,
            tuple(point),
            radius,
            joint_color,
            -1,
            cv2.LINE_AA,
        )

    visible = points[scores >= KEYPOINT_THRESHOLD]

    if visible.size == 0:
        return

    x1 = int(np.min(visible[:, 0]))
    y1 = int(np.min(visible[:, 1]))
    x2 = int(np.max(visible[:, 0]))
    y2 = int(np.max(visible[:, 1]))

    padding = 15

    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(frame.shape[1] - 1, x2 + padding)
    y2 = min(frame.shape[0] - 1, y2 + padding)

    # Dim stale tracks slightly by using thinner boxes.
    thickness = 2 if track.missed_frames == 0 else 1

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 220, 255),
        thickness,
        cv2.LINE_AA,
    )

    label = (
        f"Hand {track.track_id}  "
        f"{track.confidence:.2f}"
    )

    if track.missed_frames:
        label += "  predicted"

    cv2.putText(
        frame,
        label,
        (x1, max(25, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in PyTorch. Install a CUDA-enabled "
            "PyTorch build and check your NVIDIA driver."
        )

    gpu_name = torch.cuda.get_device_name(0)
    print(f"Using GPU: {gpu_name}")

    # The first run downloads the pretrained RTMPose and detector weights.
    print("Loading RTMPose-M Hand5 pipeline...")

    inferencer = MMPoseInferencer(
        pose2d="hand",
        device=DEVICE,
    )

    print("Models loaded.")

    tracker = HandTrackManager(
        smoothing_alpha=SMOOTHING_ALPHA,
        match_distance=TRACK_MATCH_DISTANCE,
        max_missed_frames=MAX_MISSED_FRAMES,
    )

    camera = open_camera(CAMERA_INDEX)

    previous_time = time.perf_counter()
    smoothed_fps = 0.0

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None:
                print("Could not read webcam frame.")
                break

            # Mirror the preview.
            frame = cv2.flip(frame, 1)

            # MMPoseInferencer returns a lazy generator.
            result_generator = inferencer(
                frame,
                bbox_thr=BBOX_THRESHOLD,
                return_vis=False,
            )

            result = next(result_generator)

            detections = parse_predictions(result)
            tracks = tracker.update(detections)

            for track in tracks:
                draw_track(frame, track)

            current_time = time.perf_counter()
            frame_time = max(current_time - previous_time, 1e-6)
            previous_time = current_time

            instantaneous_fps = 1.0 / frame_time

            if smoothed_fps == 0.0:
                smoothed_fps = instantaneous_fps
            else:
                smoothed_fps = (
                    0.90 * smoothed_fps
                    + 0.10 * instantaneous_fps
                )

            cv2.putText(
                frame,
                f"RTMPose-M Hand5 | CUDA | FPS: {smoothed_fps:.1f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                frame,
                f"GPU: {gpu_name}",
                (15, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.putText(
                frame,
                "Q / Esc: exit",
                (15, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("CUDA RTMPose Hand Tracking", frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()