from __future__ import annotations

import argparse
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import quote

# Must be configured before importing cv2.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;3000000",
)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import sys
print("[PYTHON]", sys.executable)
print("[CV2 FILE]", cv2.__file__)
print("[CV2 VERSION]", cv2.__version__)

for line in cv2.getBuildInformation().splitlines():
    if "GUI:" in line:
        print("[CV2 GUI]", line.strip())



import numpy as np
import torch
from ultralytics import YOLO


# =============================================================================
# Default configuration
# =============================================================================

DEFAULT_CHANNELS = [5, 6, 7, 8, 9, 10, 11, 13, 14, 15]

DEFAULT_HOST = "192.168.3.11"
DEFAULT_RTSP_PORT = 554
DEFAULT_STREAM_TYPE = "sub"

OPEN_TIMEOUT_MS = 3000
READ_TIMEOUT_MS = 1500
RECONNECT_DELAY_SECONDS = 0.35

PERSON_CONFIDENCE = 0.25
HELMET_CONFIDENCE = 0.25

PERSON_IMAGE_SIZE = 640
HELMET_IMAGE_SIZE = 640

MAX_PERSON_DETECTIONS = 60
MAX_HELMET_DETECTIONS_PER_PERSON = 4

# Slightly expand each person crop so a helmet at the upper bbox boundary
# is not clipped before the second detector sees it.
PERSON_CROP_PADDING = 0.02

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()

MOSAIC_COLUMNS = 4
TILE_WIDTH = 480
TILE_HEIGHT = 270

WINDOW_TITLE = "Batched Multi-Camera Person -> Helmet Demo"


# =============================================================================
# Camera state
# =============================================================================

@dataclass(frozen=True)
class ChannelSnapshot:
    channel: int
    status: str
    frame: Optional[np.ndarray]
    frame_id: int
    processed_frame: Optional[np.ndarray]
    processed_frame_id: int


class ChannelState:
    """
    Stores only the latest captured frame and latest processed frame.

    There is intentionally no frame queue. If inference is slower than capture,
    old frames are overwritten so the demonstration stays close to live video.
    """

    def __init__(self, channel: int) -> None:
        self.channel = channel
        self.lock = threading.Lock()

        self.status = "starting"

        self.frame: Optional[np.ndarray] = None
        self.frame_id = 0

        self.processed_frame: Optional[np.ndarray] = None
        self.processed_frame_id = -1

    def set_status(self, status: str) -> None:
        with self.lock:
            self.status = status

    def set_frame(self, frame: np.ndarray) -> None:
        with self.lock:
            self.frame = frame
            self.frame_id += 1

    def set_processed(
        self,
        frame: np.ndarray,
        source_frame_id: int,
    ) -> None:
        with self.lock:
            if source_frame_id < self.processed_frame_id:
                return

            self.processed_frame = frame
            self.processed_frame_id = source_frame_id

    def snapshot(self) -> ChannelSnapshot:
        with self.lock:
            return ChannelSnapshot(
                channel=self.channel,
                status=self.status,
                frame=self.frame,
                frame_id=self.frame_id,
                processed_frame=self.processed_frame,
                processed_frame_id=self.processed_frame_id,
            )


# =============================================================================
# RTSP capture
# =============================================================================

def build_rtsp_url(
    username: str,
    password: str,
    host: str,
    port: int,
    channel: int,
    stream_type: str,
) -> str:
    encoded_username = quote(username, safe="")
    encoded_password = quote(password, safe="")

    return (
        f"rtsp://{encoded_username}:{encoded_password}"
        f"@{host}:{port}/"
        f"?chID={channel}"
        f"&streamType={stream_type}"
        f"&linkType=tcp"
    )


def open_stream(
    username: str,
    password: str,
    host: str,
    port: int,
    channel: int,
    stream_type: str,
) -> cv2.VideoCapture:
    url = build_rtsp_url(
        username=username,
        password=password,
        host=host,
        port=port,
        channel=channel,
        stream_type=stream_type,
    )

    parameters = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        OPEN_TIMEOUT_MS,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        READ_TIMEOUT_MS,
    ]

    try:
        capture = cv2.VideoCapture(
            url,
            cv2.CAP_FFMPEG,
            parameters,
        )
    except (TypeError, cv2.error):
        capture = cv2.VideoCapture(
            url,
            cv2.CAP_FFMPEG,
        )

    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def capture_worker(
    state: ChannelState,
    username: str,
    password: str,
    host: str,
    port: int,
    stream_type: str,
    stop_event: threading.Event,
) -> None:
    channel = state.channel
    capture: Optional[cv2.VideoCapture] = None

    try:
        while not stop_event.is_set():
            if capture is None or not capture.isOpened():
                if capture is not None:
                    capture.release()

                state.set_status(
                    f"ch{channel}: connecting {stream_type}"
                )

                capture = open_stream(
                    username=username,
                    password=password,
                    host=host,
                    port=port,
                    channel=channel,
                    stream_type=stream_type,
                )

                if not capture.isOpened():
                    state.set_status(f"ch{channel}: unavailable")
                    capture.release()
                    capture = None
                    stop_event.wait(RECONNECT_DELAY_SECONDS)
                    continue

                state.set_status(f"ch{channel}: connected")

            ok, frame = capture.read()

            if not ok or frame is None:
                state.set_status(
                    f"ch{channel}: read failed; reconnecting"
                )
                capture.release()
                capture = None
                stop_event.wait(RECONNECT_DELAY_SECONDS)
                continue

            state.set_frame(frame)

    finally:
        if capture is not None:
            capture.release()


# =============================================================================
# Model helpers
# =============================================================================

def normalize_class_name(name: object) -> str:
    return "".join(
        character
        for character in str(name).lower()
        if character.isalnum()
    )


def model_class_names(model: YOLO) -> dict[int, str]:
    names = model.names

    if isinstance(names, dict):
        return {
            int(class_id): str(class_name)
            for class_id, class_name in names.items()
        }

    return {
        index: str(class_name)
        for index, class_name in enumerate(names)
    }


def resolve_target_class(
    model: YOLO,
    accepted_names: set[str],
    model_description: str,
) -> int:
    """
    Resolve the person or helmet class by name.

    A single-class model is accepted regardless of its displayed class name.
    """

    names = model_class_names(model)

    if len(names) == 1:
        class_id = next(iter(names))
        print(
            f"[MODEL] {model_description}: "
            f"class {class_id}={names[class_id]!r}"
        )
        return class_id

    normalized_targets = {
        normalize_class_name(name)
        for name in accepted_names
    }

    for class_id, class_name in names.items():
        if normalize_class_name(class_name) in normalized_targets:
            print(
                f"[MODEL] {model_description}: "
                f"class {class_id}={class_name!r}"
            )
            return class_id

    raise ValueError(
        f"Could not find a suitable class in {model_description}. "
        f"Available classes: {names}"
    )


def extract_boxes(
    result: object,
    target_class_id: int,
) -> list[tuple[tuple[float, float, float, float], float]]:
    boxes = getattr(result, "boxes", None)

    if boxes is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.detach().cpu().numpy()
    confidences = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)

    output: list[
        tuple[tuple[float, float, float, float], float]
    ] = []

    for raw_box, confidence, class_id in zip(
        xyxy,
        confidences,
        classes,
    ):
        if int(class_id) != target_class_id:
            continue

        output.append(
            (
                tuple(float(value) for value in raw_box),
                float(confidence),
            )
        )

    return output


# =============================================================================
# Geometry and drawing
# =============================================================================

def clip_box(
    box: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box

    x1_int = int(np.clip(round(x1), 0, max(0, frame_width - 1)))
    y1_int = int(np.clip(round(y1), 0, max(0, frame_height - 1)))

    x2_int = int(np.clip(round(x2), x1_int + 1, frame_width))
    y2_int = int(np.clip(round(y2), y1_int + 1, frame_height))

    return x1_int, y1_int, x2_int, y2_int


def expanded_crop_box(
    box: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    padding_fraction: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box

    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)

    x_padding = box_width * padding_fraction
    y_padding = box_height * padding_fraction

    return clip_box(
        (
            x1 - x_padding,
            y1 - y_padding,
            x2 + x_padding,
            y2 + y_padding,
        ),
        frame_width,
        frame_height,
    )


def draw_labeled_box(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    x1, y1, x2, y2 = box

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        thickness,
        cv2.LINE_AA,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    text_thickness = 1

    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        text_thickness,
    )

    label_top = max(0, y1 - text_height - baseline - 6)
    label_bottom = label_top + text_height + baseline + 6

    cv2.rectangle(
        frame,
        (x1, label_top),
        (min(frame.shape[1] - 1, x1 + text_width + 8), label_bottom),
        color,
        -1,
    )

    cv2.putText(
        frame,
        label,
        (x1 + 4, label_bottom - baseline - 3),
        font,
        font_scale,
        (0, 0, 0),
        text_thickness,
        cv2.LINE_AA,
    )


@dataclass(frozen=True)
class PersonCropReference:
    frame_index: int
    offset_x: int
    offset_y: int


# =============================================================================
# Two-stage inference
# =============================================================================

def run_two_stage_batch(
    channels: list[int],
    frames: list[np.ndarray],
    person_model: YOLO,
    helmet_model: YOLO,
    person_class_id: int,
    helmet_class_id: int,
    person_imgsz: int,
    helmet_imgsz: int,
    person_confidence: float,
    helmet_confidence: float,
    helmet_batch_size: int,
) -> list[np.ndarray]:
    """
    Stage 1:
        One frame per camera in one person-model call.

    Stage 2:
        Flatten every detected-person crop across all cameras.
        Run helmet detection in batches of at most helmet_batch_size.
    """

    annotated_frames = [frame.copy() for frame in frames]

    person_counts = [0] * len(frames)
    helmet_counts = [0] * len(frames)

    person_crops: list[np.ndarray] = []
    crop_references: list[PersonCropReference] = []

    # -------------------------------------------------------------------------
    # Stage 1: person detection over the full camera-frame batch
    # -------------------------------------------------------------------------

    person_started = time.perf_counter()

    with torch.inference_mode():
        person_results = person_model.predict(
            source=frames,
            conf=person_confidence,
            imgsz=person_imgsz,
            device=DEVICE,
            half=USE_HALF,
            classes=[person_class_id],
            max_det=MAX_PERSON_DETECTIONS,
            verbose=False,
        )

    person_ms = (
        time.perf_counter() - person_started
    ) * 1000.0

    if len(person_results) != len(frames):
        raise RuntimeError(
            f"Person model returned {len(person_results)} results "
            f"for {len(frames)} input frames."
        )

    for frame_index, result in enumerate(person_results):
        source_frame = frames[frame_index]
        display = annotated_frames[frame_index]

        frame_height, frame_width = source_frame.shape[:2]

        person_boxes = extract_boxes(
            result,
            person_class_id,
        )

        for person_box, confidence in person_boxes:
            person_counts[frame_index] += 1

            person_box_pixels = clip_box(
                person_box,
                frame_width,
                frame_height,
            )

            draw_labeled_box(
                display,
                person_box_pixels,
                f"person {confidence:.2f}",
                color=(255, 180, 0),
                thickness=2,
            )

            crop_x1, crop_y1, crop_x2, crop_y2 = expanded_crop_box(
                person_box,
                frame_width,
                frame_height,
                PERSON_CROP_PADDING,
            )

            crop = source_frame[
                crop_y1:crop_y2,
                crop_x1:crop_x2,
            ]

            if crop.size == 0:
                continue

            # Ensure positive strides and continuous memory before handing
            # the array to Ultralytics.
            crop = np.ascontiguousarray(crop)

            person_crops.append(crop)
            crop_references.append(
                PersonCropReference(
                    frame_index=frame_index,
                    offset_x=crop_x1,
                    offset_y=crop_y1,
                )
            )

    # Release first-stage result tensors before the second model runs.
    del person_results

    # -------------------------------------------------------------------------
    # Stage 2: helmet detection over all person crops
    # -------------------------------------------------------------------------

    helmet_started = time.perf_counter()

    for batch_start in range(
        0,
        len(person_crops),
        max(1, helmet_batch_size),
    ):
        batch_end = min(
            batch_start + helmet_batch_size,
            len(person_crops),
        )

        crop_batch = person_crops[batch_start:batch_end]
        reference_batch = crop_references[batch_start:batch_end]

        with torch.inference_mode():
            helmet_results = helmet_model.predict(
                source=crop_batch,
                conf=helmet_confidence,
                imgsz=helmet_imgsz,
                device=DEVICE,
                half=USE_HALF,
                classes=[helmet_class_id],
                max_det=MAX_HELMET_DETECTIONS_PER_PERSON,
                verbose=False,
            )

        if len(helmet_results) != len(crop_batch):
            raise RuntimeError(
                f"Helmet model returned {len(helmet_results)} results "
                f"for {len(crop_batch)} person crops."
            )

        for result, reference in zip(
            helmet_results,
            reference_batch,
        ):
            helmet_boxes = extract_boxes(
                result,
                helmet_class_id,
            )

            display = annotated_frames[reference.frame_index]
            display_height, display_width = display.shape[:2]

            for local_box, confidence in helmet_boxes:
                local_x1, local_y1, local_x2, local_y2 = local_box

                global_box = clip_box(
                    (
                        local_x1 + reference.offset_x,
                        local_y1 + reference.offset_y,
                        local_x2 + reference.offset_x,
                        local_y2 + reference.offset_y,
                    ),
                    display_width,
                    display_height,
                )

                helmet_counts[reference.frame_index] += 1

                draw_labeled_box(
                    display,
                    global_box,
                    f"helmet {confidence:.2f}",
                    color=(0, 255, 80),
                    thickness=2,
                )

        del helmet_results

    helmet_ms = (
        time.perf_counter() - helmet_started
    ) * 1000.0

    # -------------------------------------------------------------------------
    # Per-camera status bars
    # -------------------------------------------------------------------------

    for frame_index, display in enumerate(annotated_frames):
        channel = channels[frame_index]

        header = (
            f"CH {channel} | "
            f"persons {person_counts[frame_index]} | "
            f"helmets {helmet_counts[frame_index]} | "
            f"P batch {person_ms:.1f} ms | "
            f"H batches {helmet_ms:.1f} ms"
        )

        cv2.rectangle(
            display,
            (0, 0),
            (display.shape[1], 34),
            (0, 0, 0),
            -1,
        )

        cv2.putText(
            display,
            header,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated_frames


# =============================================================================
# Mosaic
# =============================================================================

def letterbox_tile(
    image: np.ndarray,
    target_width: int,
    target_height: int,
) -> np.ndarray:
    if image is None or image.size == 0:
        return np.zeros(
            (target_height, target_width, 3),
            dtype=np.uint8,
        )

    source_height, source_width = image.shape[:2]

    scale = min(
        target_width / max(1, source_width),
        target_height / max(1, source_height),
    )

    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))

    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )

    tile = np.zeros(
        (target_height, target_width, 3),
        dtype=np.uint8,
    )

    x_offset = (target_width - resized_width) // 2
    y_offset = (target_height - resized_height) // 2

    tile[
        y_offset:y_offset + resized_height,
        x_offset:x_offset + resized_width,
    ] = resized

    return tile


def make_channel_tile(snapshot: ChannelSnapshot) -> np.ndarray:
    if snapshot.processed_frame is not None:
        base = snapshot.processed_frame

    elif snapshot.frame is not None:
        base = snapshot.frame.copy()

        cv2.putText(
            base,
            "waiting for inference",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    else:
        base = np.zeros(
            (TILE_HEIGHT, TILE_WIDTH, 3),
            dtype=np.uint8,
        )

        cv2.putText(
            base,
            snapshot.status,
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    tile = letterbox_tile(
        base,
        TILE_WIDTH,
        TILE_HEIGHT,
    )

    cv2.rectangle(
        tile,
        (0, 0),
        (TILE_WIDTH - 1, TILE_HEIGHT - 1),
        (80, 80, 80),
        1,
    )

    cv2.rectangle(
        tile,
        (0, TILE_HEIGHT - 24),
        (TILE_WIDTH, TILE_HEIGHT),
        (0, 0, 0),
        -1,
    )

    cv2.putText(
        tile,
        snapshot.status,
        (8, TILE_HEIGHT - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    return tile


def build_mosaic(
    states: dict[int, ChannelState],
    channels: list[int],
) -> np.ndarray:
    tiles = [
        make_channel_tile(states[channel].snapshot())
        for channel in channels
    ]

    row_count = math.ceil(
        len(tiles) / MOSAIC_COLUMNS
    )

    while len(tiles) < row_count * MOSAIC_COLUMNS:
        tiles.append(
            np.zeros(
                (TILE_HEIGHT, TILE_WIDTH, 3),
                dtype=np.uint8,
            )
        )

    rows: list[np.ndarray] = []

    for row_index in range(row_count):
        start = row_index * MOSAIC_COLUMNS
        end = start + MOSAIC_COLUMNS
        rows.append(np.hstack(tiles[start:end]))

    return np.vstack(rows)


# =============================================================================
# CLI
# =============================================================================

def parse_channel_list(raw_value: str) -> list[int]:
    channels: list[int] = []

    for token in raw_value.split(","):
        token = token.strip()

        if not token:
            continue

        channel = int(token)

        if channel not in channels:
            channels.append(channel)

    if not channels:
        raise argparse.ArgumentTypeError(
            "At least one channel must be provided."
        )

    return channels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Simple batched multi-camera person-to-helmet detection demo."
        )
    )

    parser.add_argument(
        "--person-model",
        required=True,
        help="Path to the tuned person detector .pt or .engine file.",
    )
    parser.add_argument(
        "--helmet-model",
        required=True,
        help="Path to the tuned helmet detector .pt or .engine file.",
    )

    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_RTSP_PORT,
    )
    parser.add_argument(
        "--channels",
        type=parse_channel_list,
        default=DEFAULT_CHANNELS,
        help="Comma-separated channels, for example 5,6,7,8,9,10.",
    )
    parser.add_argument(
        "--stream-type",
        choices=("main", "sub"),
        default=DEFAULT_STREAM_TYPE,
    )

    parser.add_argument(
        "--person-imgsz",
        type=int,
        default=PERSON_IMAGE_SIZE,
    )
    parser.add_argument(
        "--helmet-imgsz",
        type=int,
        default=HELMET_IMAGE_SIZE,
    )
    parser.add_argument(
        "--person-conf",
        type=float,
        default=PERSON_CONFIDENCE,
    )
    parser.add_argument(
        "--helmet-conf",
        type=float,
        default=HELMET_CONFIDENCE,
    )

    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Start inference before all configured channels have delivered "
            "their first frame. Otherwise the first batch waits for all feeds."
        ),
    )

    return parser.parse_args()


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    args = parse_args()
    channels: list[int] = args.channels

    username = os.environ.get("CAMERA_LOGIN")
    password = os.environ.get("CAMERA_PASSWORD")

    if not username or not password:
        raise RuntimeError(
            "Set CAMERA_LOGIN and CAMERA_PASSWORD before running the script."
        )

    print(f"[CONFIG] device={DEVICE} half={USE_HALF}")
    print(f"[CONFIG] channels={channels}")
    print(f"[CONFIG] stream={args.stream_type}")
    print(f"[CONFIG] person model={args.person_model}")
    print(f"[CONFIG] helmet model={args.helmet_model}")

    person_model = YOLO(args.person_model)
    helmet_model = YOLO(args.helmet_model)

    person_class_id = resolve_target_class(
        person_model,
        accepted_names={"person", "persona"},
        model_description="person model",
    )

    helmet_class_id = resolve_target_class(
        helmet_model,
        accepted_names={
            "helmet",
            "hardhat",
            "hard hat",
            "hard_hat",
        },
        model_description="helmet model",
    )

    states = {
        channel: ChannelState(channel)
        for channel in channels
    }

    stop_event = threading.Event()

    capture_threads = [
        threading.Thread(
            target=capture_worker,
            args=(
                states[channel],
                username,
                password,
                args.host,
                args.port,
                args.stream_type,
                stop_event,
            ),
            name=f"Capture-ch{channel}",
            daemon=True,
        )
        for channel in channels
    ]

    for thread in capture_threads:
        thread.start()

    row_count = math.ceil(
        len(channels) / MOSAIC_COLUMNS
    )

    cv2.namedWindow(
        WINDOW_TITLE,
        cv2.WINDOW_NORMAL,
    )

    cv2.resizeWindow(
        WINDOW_TITLE,
        min(1920, MOSAIC_COLUMNS * TILE_WIDTH),
        min(1000, row_count * TILE_HEIGHT),
    )

    last_processed_frame_ids = {
        channel: -1
        for channel in channels
    }

    print("[UI] Q or Esc: quit")

    try:
        while not stop_event.is_set():
            snapshots = {
                channel: states[channel].snapshot()
                for channel in channels
            }

            ready_channels = [
                channel
                for channel in channels
                if snapshots[channel].frame is not None
            ]

            all_channels_ready = (
                len(ready_channels) == len(channels)
            )

            may_run_inference = (
                bool(ready_channels)
                and (
                    args.allow_partial
                    or all_channels_ready
                )
            )

            any_new_frame = any(
                snapshots[channel].frame_id
                > last_processed_frame_ids[channel]
                for channel in ready_channels
            )

            if may_run_inference and any_new_frame:
                batch_channels = list(ready_channels)

                batch_frames = [
                    snapshots[channel].frame
                    for channel in batch_channels
                ]

                # The check above guarantees these are not None.
                concrete_frames = [
                    frame
                    for frame in batch_frames
                    if frame is not None
                ]

                try:
                    annotated_frames = run_two_stage_batch(
                        channels=batch_channels,
                        frames=concrete_frames,
                        person_model=person_model,
                        helmet_model=helmet_model,
                        person_class_id=person_class_id,
                        helmet_class_id=helmet_class_id,
                        person_imgsz=args.person_imgsz,
                        helmet_imgsz=args.helmet_imgsz,
                        person_confidence=args.person_conf,
                        helmet_confidence=args.helmet_conf,

                        # Maximum second-stage crop batch equals the number
                        # of configured camera channels.
                        helmet_batch_size=len(channels),
                    )

                    for channel, annotated in zip(
                        batch_channels,
                        annotated_frames,
                    ):
                        source_frame_id = snapshots[channel].frame_id

                        states[channel].set_processed(
                            annotated,
                            source_frame_id,
                        )

                        last_processed_frame_ids[channel] = (
                            source_frame_id
                        )

                except Exception as error:
                    print(f"[INFERENCE ERROR] {error}")
                    stop_event.wait(0.05)

            mosaic = build_mosaic(
                states,
                channels,
            )

            cv2.imshow(
                WINDOW_TITLE,
                mosaic,
            )

            key = cv2.waitKeyEx(1)

            if key >= 0 and (key & 0xFF) in (
                ord("q"),
                27,
            ):
                break

            if not any_new_frame:
                time.sleep(0.002)

    finally:
        print("[APP] stopping")

        stop_event.set()

        for thread in capture_threads:
            thread.join(
                timeout=(OPEN_TIMEOUT_MS / 1000.0) + 1.0
            )

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()