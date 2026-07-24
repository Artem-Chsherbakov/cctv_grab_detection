import os
import threading
from dataclasses import dataclass
from time import perf_counter
from typing import Optional
from urllib.parse import quote

# Must be configured before importing cv2.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp"
    "|stimeout;3000000"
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
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
    13, 14, 15, 16, 17, 18
]

INITIAL_CHANNEL_INDEX = 0
INITIAL_STREAM_TYPE = "main"


# ---------------------------------------------------------------------
# YOLO configuration
# ---------------------------------------------------------------------

# Balanced defaults for interactive processing.
# Change "m" to "x" if maximum accuracy is more important than FPS.
GENERAL_MODEL_PATH = "yolo11m.pt"
POSE_MODEL_PATH = "yolo11m-pose.pt"

CONFIDENCE_THRESHOLD = 0.40
IMAGE_SIZE = 512
MAX_DETECTIONS = 100

# None means all general COCO classes.
GENERAL_CLASSES: Optional[list[int]] = None

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()

WINDOW_TITLE = "YOLO11 NVR Viewer"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

OPEN_TIMEOUT_MS = 3000
READ_TIMEOUT_MS = 1500


if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


# =====================================================================
# Shared packet structures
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


# =====================================================================
# Shared application state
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

        # Remove output generated using the previous pose setting.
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
            raise ValueError(
                f"Unsupported stream type: {stream_type}"
            )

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

            if (
                last_frame_id is not None
                and packet.frame_id == last_frame_id
            ):
                return None

            # Inference receives a private copy because capture immediately
            # replaces the shared frame with newer frames.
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
# RTSP helpers
# =====================================================================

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


def open_stream(
    channel: int,
    stream_type: str,
) -> cv2.VideoCapture:
    url = build_rtsp_url(channel, stream_type)

    print(
        f"Opening channel {channel}, "
        f"stream={stream_type}"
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
        # Fallback for older OpenCV builds that do not support the
        # constructor parameters argument.
        capture = cv2.VideoCapture(
            url,
            cv2.CAP_FFMPEG,
        )

    # Backend-dependent; some FFmpeg builds ignore this.
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return capture


# =====================================================================
# Capture thread
# =====================================================================

def capture_worker(
    state: SharedState,
    stop_event: threading.Event,
) -> None:
    capture: Optional[cv2.VideoCapture] = None
    active_version = -1

    try:
        while not stop_event.is_set():
            (
                requested_version,
                requested_channel_index,
                requested_stream_type,
                _,
            ) = state.get_control()

            requested_channel = CHANNELS[requested_channel_index]

            needs_reopen = (
                capture is None
                or requested_version != active_version
                or not capture.isOpened()
            )

            if needs_reopen:
                if capture is not None:
                    capture.release()

                state.set_capture_status(
                    f"Connecting to channel {requested_channel} "
                    f"({requested_stream_type})"
                )

                capture = open_stream(
                    requested_channel,
                    requested_stream_type,
                )

                active_version = requested_version

                if not capture.isOpened():
                    state.set_capture_status(
                        f"Channel {requested_channel} unavailable"
                    )

                    capture.release()
                    capture = None

                    stop_event.wait(0.5)
                    continue

                state.set_capture_status(
                    f"Connected to channel {requested_channel}"
                )

            ok, frame = capture.read()

            # A channel switch may have been requested while read() was
            # blocked. In that case, discard this frame.
            if state.get_stream_version() != active_version:
                continue

            if not ok or frame is None:
                state.set_capture_status(
                    f"Frame read failed on channel "
                    f"{requested_channel}; reconnecting"
                )

                capture.release()
                capture = None

                stop_event.wait(0.2)
                continue

            state.set_frame(
                image=frame,
                stream_version=active_version,
                channel=requested_channel,
                stream_type=requested_stream_type,
            )

    finally:
        if capture is not None:
            capture.release()


# =====================================================================
# Inference thread
# =====================================================================

def inference_worker(
    state: SharedState,
    stop_event: threading.Event,
    general_model: YOLO,
    pose_model: YOLO,
) -> None:
    last_frame_id = -1

    general_predict_arguments = {
        "conf": CONFIDENCE_THRESHOLD,
        "imgsz": IMAGE_SIZE,
        "device": DEVICE,
        "half": USE_HALF,
        "max_det": MAX_DETECTIONS,
        "verbose": False,
    }

    if GENERAL_CLASSES is not None:
        general_predict_arguments["classes"] = GENERAL_CLASSES

    while not stop_event.is_set():
        frame_packet = state.get_latest_frame(last_frame_id)

        if frame_packet is None:
            stop_event.wait(0.005)
            continue

        last_frame_id = frame_packet.frame_id
        pose_enabled = state.get_pose_enabled()

        inference_start = perf_counter()

        try:
            general_result = general_model.predict(
                source=frame_packet.image,
                **general_predict_arguments,
            )[0]

            annotated_frame = general_result.plot()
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

                # Draw skeletons directly over the object detection image.
                # This avoids blending the entire camera image twice.
                annotated_frame = pose_result.plot(
                    img=annotated_frame,
                    boxes=False,
                    labels=False,
                    conf=False,
                    kpt_line=True,
                    kpt_radius=3,
                    line_width=2,
                )

        except Exception as error:
            print(f"Inference error: {error}")
            stop_event.wait(0.05)
            continue

        inference_end = perf_counter()
        inference_seconds = inference_end - inference_start

        inference_fps = (
            1.0 / inference_seconds
            if inference_seconds > 0
            else 0.0
        )

        # Do not display a result from an old channel or an obsolete pose
        # configuration.
        if (
            state.get_stream_version()
            != frame_packet.stream_version
        ):
            continue

        if state.get_pose_enabled() != pose_enabled:
            continue

        state.set_output(
            OutputPacket(
                image=annotated_frame,
                source_frame_id=frame_packet.frame_id,
                stream_version=frame_packet.stream_version,
                channel=frame_packet.channel,
                stream_type=frame_packet.stream_type,
                pose_enabled=pose_enabled,
                object_count=object_count,
                pose_count=pose_count,
                inference_fps=inference_fps,
                inference_ms=inference_seconds * 1000.0,
                completed_at=inference_end,
            )
        )


# =====================================================================
# UI helpers
# =====================================================================

def make_placeholder(
    width: int = WINDOW_WIDTH,
    height: int = WINDOW_HEIGHT,
) -> np.ndarray:
    return np.zeros(
        (height, width, 3),
        dtype=np.uint8,
    )


def draw_ui(
    image: np.ndarray,
    state: SharedState,
    channel_input: str,
    output_packet: Optional[OutputPacket],
    displaying_raw_frame: bool,
) -> np.ndarray:
    display = image

    (
        stream_version,
        channel_index,
        stream_type,
        pose_enabled,
    ) = state.get_control()

    del stream_version

    channel = CHANNELS[channel_index]

    height = display.shape[0]

    cv2.putText(
        display,
        (
            f"Channel: {channel} "
            f"({channel_index + 1}/{len(CHANNELS)}) | "
            f"Stream: {stream_type} | "
            f"Pose: {'ON' if pose_enabled else 'OFF'}"
        ),
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    capture_status = state.get_capture_status()

    cv2.putText(
        display,
        capture_status,
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if output_packet is not None and not displaying_raw_frame:
        inference_text = (
            f"Inference: {output_packet.inference_fps:.1f} FPS "
            f"({output_packet.inference_ms:.1f} ms) | "
            f"Objects: {output_packet.object_count}"
        )

        if pose_enabled:
            inference_text += (
                f" | Poses: {output_packet.pose_count}"
            )
    else:
        inference_text = "Inference pending — displaying latest raw frame"

    cv2.putText(
        display,
        inference_text,
        (15, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    if channel_input:
        cv2.putText(
            display,
            f"Go to channel: {channel_input}",
            (15, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        display,
        (
            "N/P: next/previous | Z: toggle pose | "
            "M/S: main/sub | digits+Enter: channel | Q: quit"
        ),
        (15, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return display


# =====================================================================
# Main application
# =====================================================================

def main() -> None:
    print(f"YOLO device: {DEVICE}")
    print(f"FP16 enabled: {USE_HALF}")
    print(f"General model: {GENERAL_MODEL_PATH}")
    print(f"Pose model: {POSE_MODEL_PATH}")

    print("Loading models...")

    general_model = YOLO(GENERAL_MODEL_PATH)
    pose_model = YOLO(POSE_MODEL_PATH)

    print("Models loaded")
    print("Available general classes:")
    print(general_model.names)

    state = SharedState()
    stop_event = threading.Event()

    capture_thread = threading.Thread(
        target=capture_worker,
        args=(state, stop_event),
        name="RTSPCapture",
        daemon=True,
    )

    inference_thread = threading.Thread(
        target=inference_worker,
        args=(
            state,
            stop_event,
            general_model,
            pose_model,
        ),
        name="YOLOInference",
        daemon=True,
    )

    cv2.namedWindow(
        WINDOW_TITLE,
        cv2.WINDOW_NORMAL,
    )

    cv2.resizeWindow(
        WINDOW_TITLE,
        WINDOW_WIDTH,
        WINDOW_HEIGHT,
    )

    capture_thread.start()
    inference_thread.start()

    channel_input = ""

    try:
        while not stop_event.is_set():
            (
                current_version,
                current_channel_index,
                current_stream_type,
                current_pose_enabled,
            ) = state.get_control()

            current_channel = CHANNELS[current_channel_index]

            output_packet = state.get_latest_output()
            displaying_raw_frame = False

            output_is_current = (
                output_packet is not None
                and output_packet.stream_version
                == current_version
                and output_packet.channel
                == current_channel
                and output_packet.stream_type
                == current_stream_type
                and output_packet.pose_enabled
                == current_pose_enabled
            )

            if output_is_current:
                display_frame = output_packet.image
            else:
                raw_packet = state.get_latest_frame()

                raw_is_current = (
                    raw_packet is not None
                    and raw_packet.stream_version
                    == current_version
                    and raw_packet.channel
                    == current_channel
                    and raw_packet.stream_type
                    == current_stream_type
                )

                if raw_is_current:
                    display_frame = raw_packet.image
                    displaying_raw_frame = True
                else:
                    display_frame = make_placeholder()
                    displaying_raw_frame = True

            display_frame = draw_ui(
                image=display_frame,
                state=state,
                channel_input=channel_input,
                output_packet=(
                    output_packet
                    if output_is_current
                    else None
                ),
                displaying_raw_frame=displaying_raw_frame,
            )

            cv2.imshow(
                WINDOW_TITLE,
                display_frame,
            )

            # Exactly one keyboard polling call per UI iteration.
            key = cv2.waitKeyEx(10)

            if key < 0:
                continue

            ascii_key = key & 0xFF

            if ascii_key in (ord("q"), 27):
                break

            elif ascii_key == ord("x"):
                pose_enabled = state.toggle_pose()

                print(
                    "Pose mode:",
                    "enabled" if pose_enabled else "disabled",
                )

            elif ascii_key == ord("n"):
                (
                    _,
                    channel_index,
                    _,
                    _,
                ) = state.get_control()

                state.request_channel_index(
                    channel_index + 1
                )

                channel_input = ""

            elif ascii_key == ord("p"):
                (
                    _,
                    channel_index,
                    _,
                    _,
                ) = state.get_control()

                state.request_channel_index(
                    channel_index - 1
                )

                channel_input = ""

            elif ascii_key == ord("m"):
                state.request_stream_type("main")

            elif ascii_key == ord("s"):
                state.request_stream_type("sub")

            elif ord("0") <= ascii_key <= ord("9"):
                channel_input += chr(ascii_key)

                # Channels currently use at most two digits.
                channel_input = channel_input[-2:]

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

                requested_index = CHANNELS.index(
                    requested_channel
                )

                state.request_channel_index(
                    requested_index
                )

    finally:
        print("Stopping viewer...")

        stop_event.set()

        capture_thread.join(
            timeout=(OPEN_TIMEOUT_MS / 1000.0) + 1.0
        )

        inference_thread.join(timeout=2.0)

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()