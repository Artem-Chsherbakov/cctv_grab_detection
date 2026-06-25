from __future__ import annotations

import math
import os
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

# ============================================================
# Configuration
# ============================================================

CAMERA_INDEX = 1
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MAX_HANDS = 2

MODEL_PATH = Path("hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/"
    "hand_landmarker.task"
)


# MediaPipe's 21-point hand topology.
HAND_CONNECTIONS = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),

    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),

    # Middle finger
    (5, 9), (9, 10), (10, 11), (11, 12),

    # Ring finger
    (9, 13), (13, 14), (14, 15), (15, 16),

    # Little finger
    (13, 17), (17, 18), (18, 19), (19, 20),

    # Palm edge
    (0, 17),
)

# tip, distal phalanx, finger base (MCP / thumb CMC)
FINGER_GRAB_CHAINS = (
    (4, 3, 2),   # thumb
    (8, 7, 5),   # index
    (12, 11, 9), # middle
    (16, 15, 13), # ring
    (20, 19, 17), # pinky
)

PALM_CENTER_INDICES = (0, 5, 9, 13, 17)
FINGERTIP_INDICES = (4, 8, 12, 16, 20)
OVERLAP_FRACTION = 0.18
# Normalized fingertip spread: open hand ~1.0, tight grab ~0.22 (fraction of hand scale).
CLUSTER_SPREAD_OPEN_FRACTION = 1.0
CLUSTER_SPREAD_CLOSED_FRACTION = 0.9


def swap_handedness_label(label: str) -> str:
    """Mirror MediaPipe handedness so left becomes right and vice versa."""
    normalized = label.strip().lower()
    if normalized == "left":
        return "Right"
    if normalized == "right":
        return "Left"
    return label


def landmark_to_point(
    landmark,
    width: int,
    height: int,
) -> tuple[int, int]:
    x = int(landmark.x * width)
    y = int(landmark.y * height)
    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))
    return x, y


def euclidean_distance(
    first: tuple[int, int],
    second: tuple[int, int],
) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def compute_palm_center(points: list[tuple[int, int]]) -> tuple[float, float]:
    xs = [points[index][0] for index in PALM_CENTER_INDICES]
    ys = [points[index][1] for index in PALM_CENTER_INDICES]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def palm_faces_camera(
    handedness_label: str,
    thumb_tip: tuple[int, int],
    palm_center: tuple[float, float],
) -> bool:
    """
    Estimate whether the palm faces the camera using swapped handedness and
    the thumb position relative to the palm center in the mirrored preview.
    """
    thumb_on_left = thumb_tip[0] < palm_center[0]
    if handedness_label.lower() == "right":
        return thumb_on_left
    return not thumb_on_left


def finger_palm_curl_score(
    tip: tuple[int, int],
    phalanx: tuple[int, int],
    base: tuple[int, int],
    palm_center: tuple[float, float],
    overlap_threshold: float,
) -> float:
    """
    Return how strongly one finger curls toward the palm center.

    The score rises as the fingertip moves closer to the palm center or back
    toward the finger base. Overlap between tip and base yields maximum score.
    """
    tip_to_palm = euclidean_distance(tip, palm_center)
    phalanx_to_palm = euclidean_distance(phalanx, palm_center)

    if tip_to_palm >= phalanx_to_palm:
        return 0.0

    tip_to_base = euclidean_distance(tip, base)
    if tip_to_base <= overlap_threshold:
        return 1.0

    finger_length = max(euclidean_distance(base, tip), 1.0)
    base_to_palm = euclidean_distance(base, palm_center)

    curl_toward_palm = phalanx_to_palm - tip_to_palm
    max_curl_toward_palm = max(phalanx_to_palm - base_to_palm, 1.0)
    palm_proximity = max(0.0, min(1.0, curl_toward_palm / max_curl_toward_palm))

    base_proximity = max(0.0, min(1.0, 1.0 - (tip_to_base / finger_length)))

    return max(palm_proximity, base_proximity)


def fingertip_cluster_score(
    points: list[tuple[int, int]],
    hand_scale: float,
    overlap_threshold: float,
) -> float:
    """
    Return how tightly fingertip landmarks cluster together.

    Any overlapping pair yields maximum score; otherwise the average pairwise
    tip distance is mapped from an open-hand spread to a closed grab.
    """
    tips = [points[index] for index in FINGERTIP_INDICES]
    pairwise_distances: list[float] = []
    for first_index, first_tip in enumerate(tips):
        for second_tip in tips[first_index + 1:]:
            distance = euclidean_distance(first_tip, second_tip)
            pairwise_distances.append(distance)
            if distance <= overlap_threshold:
                return 1.0

    if not pairwise_distances:
        return 0.0

    average_spread = sum(pairwise_distances) / len(pairwise_distances)
    open_spread = hand_scale * CLUSTER_SPREAD_OPEN_FRACTION
    closed_spread = hand_scale * CLUSTER_SPREAD_CLOSED_FRACTION

    if average_spread <= closed_spread:
        return 1.0
    if average_spread >= open_spread:
        return 0.0

    return max(
        0.0,
        min(
            1.0,
            1.0
            - (average_spread - closed_spread) / (open_spread - closed_spread),
        ),
    )


def combine_grab_scores(palm_score: float, cluster_score: float) -> float:
    """
    Merge palm-center curl and fingertip clustering.

    Full confidence needs both signals; either alone contributes partial score.
    """
    if palm_score <= 0.0 and cluster_score <= 0.0:
        return 0.0

    agreement = min(palm_score, cluster_score)
    return max(palm_score, cluster_score) * (0.5 + 0.5 * agreement)


def compute_grab_confidence(
    points: list[tuple[int, int]],
    handedness_label: str,
) -> float:
    """
    Estimate grab confidence from palm-center curl and fingertip clustering.

    Palm curl uses the strongest single finger; clustering uses all fingertips.
    """
    palm_center = compute_palm_center(points)
    if not palm_faces_camera(handedness_label, points[4], palm_center):
        return 0.0

    hand_scale = max(euclidean_distance(points[0], points[9]), 1.0)
    overlap_threshold = hand_scale * OVERLAP_FRACTION

    palm_score = max(
        (
            finger_palm_curl_score(
                points[tip_index],
                points[phalanx_index],
                points[base_index],
                palm_center,
                overlap_threshold,
            )
            for tip_index, phalanx_index, base_index in FINGER_GRAB_CHAINS
        ),
        default=0.0,
    )
    cluster_score = fingertip_cluster_score(
        points,
        hand_scale,
        overlap_threshold,
    )
    return combine_grab_scores(palm_score, cluster_score)


def download_model(model_path: Path) -> None:
    """Download the official MediaPipe hand model if it is missing."""
    if model_path.exists():
        return

    print("Downloading MediaPipe hand landmark model...")
    try:
        urllib.request.urlretrieve(MODEL_URL, model_path)
    except Exception as exc:
        raise RuntimeError(
            "Could not download hand_landmarker.task. "
            "Check the internet connection or download the model manually."
        ) from exc

    print(f"Model saved to: {model_path.resolve()}")


def open_camera(index: int) -> cv2.VideoCapture:
    """
    Open the webcam.

    On Windows, DirectShow often gives more predictable webcam behaviour.
    Other systems fall back to OpenCV's default backend.
    """
    if os.name == "nt":
        camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)

        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(index, cv2.CAP_MSMF)
    else:
        camera = cv2.VideoCapture(index)

    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open camera index {index}. "
            "Close other camera applications or try another index."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return camera


def draw_hand(
    frame,
    landmarks,
    handedness=None,
) -> None:
    """Draw landmarks, skeleton connections and a hand label."""
    height, width = frame.shape[:2]

    points: list[tuple[int, int]] = [
        landmark_to_point(landmark, width, height)
        for landmark in landmarks
    ]

    # Draw bones first.
    for start_index, end_index in HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[start_index],
            points[end_index],
            (80, 220, 80),
            3,
            cv2.LINE_AA,
        )

    # Draw joints over the bones.
    for landmark_index, point in enumerate(points):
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

        text = f'{landmark_index}'
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_color = (0, 0, 0)  # Black text
        font_thickness = 2

        # 5. Automatically center the text label inside the circle
        text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
        text_w, text_h = text_size[0], text_size[1]
        text_origin = (point[0] - text_w // 2, point[1] + text_h // 2)

        # 6. Apply the label to the image
        cv2.putText(frame, text, text_origin, font, font_scale, font_color, font_thickness, cv2.LINE_AA)

    if handedness is not None:
        label = swap_handedness_label(handedness.category_name or "Hand")
        detection_confidence = handedness.score
        grab_confidence = compute_grab_confidence(points, label)
        final_confidence = detection_confidence * grab_confidence

        min_x = min(point[0] for point in points)
        min_y = min(point[1] for point in points)

        text = f"{label}: {final_confidence:.2f}"
        text_position = (min_x, max(25, min_y - 12))

        cv2.putText(
            frame,
            text,
            text_position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

def main() -> None:
    download_model(MODEL_PATH)
    camera = open_camera(CAMERA_INDEX)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH.resolve())
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    previous_time = time.perf_counter()
    smoothed_fps = 0.0
    previous_timestamp_ms = -1

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(
            options
        ) as landmarker:

            while True:
                ok, frame = camera.read()

                if not ok or frame is None:
                    print("Could not read a frame from the webcam.")
                    break

                # Mirror the image so it behaves like a normal webcam preview.
                frame = cv2.flip(frame, 1)

                # OpenCV uses BGR; MediaPipe expects RGB/SRGB.
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                timestamp_ms = int(time.perf_counter() * 1000)

                # MediaPipe VIDEO timestamps must increase monotonically.
                timestamp_ms = max(
                    timestamp_ms,
                    previous_timestamp_ms + 1,
                )
                previous_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

                for hand_index, hand_landmarks in enumerate(
                    result.hand_landmarks
                ):
                    handedness = None

                    if hand_index < len(result.handedness):
                        if result.handedness[hand_index]:
                            handedness = result.handedness[hand_index][0]

                    draw_hand(
                        frame,
                        hand_landmarks,
                        handedness,
                    )

                # Calculate a mildly smoothed FPS value.
                current_time = time.perf_counter()
                instantaneous_fps = 1.0 / max(
                    current_time - previous_time,
                    1e-6,
                )
                previous_time = current_time

                if smoothed_fps == 0.0:
                    smoothed_fps = instantaneous_fps
                else:
                    smoothed_fps = (
                        0.9 * smoothed_fps
                        + 0.1 * instantaneous_fps
                    )

                cv2.putText(
                    frame,
                    f"FPS: {smoothed_fps:.1f}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    frame,
                    "Press Q or Esc to exit",
                    (15, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow("Live Hand Tracking", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()