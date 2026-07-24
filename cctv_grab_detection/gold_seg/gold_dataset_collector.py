#!/usr/bin/env python3
"""
Gold nugget dataset collector for a single static RTSP camera.

Features
--------
- Connects to the static IP camera at 192.168.1.89 by default.
- Reads STATIC_CAMERA_LOGIN and STATIC_CAMERA_PASSWORD from the environment.
- Shows the live full-camera feed.
- Lets the operator select and persist a tabletop crop/ROI.
- Records the cropped ROI to MP4 and periodically sampled JPEG frames
  (--continuous-mode), or on-demand JPEG frames via Space / middle-click
  (--discrete-mode).
- Discrete captures use the same clip layout as continuous mode
  (<split>/<timestamp>_<scenario>/frames/frame_XXXXXX.jpg + session.json)
  so the annotator can pick them up unchanged.
- Organizes every recording under train / val / test.
- Stores clip metadata without storing camera credentials.

Controls
--------
C              Select or replace the crop ROI
X              Clear the current ROI
R              Start/stop recording
1 / 2 / 3      Select train / val / test (only while not recording)
S              Save a one-off cropped snapshot under snapshots/
Space / MMB    Discrete-mode: save a cropped frame into the session clip
               frames/ (same layout as continuous). While REC, uses the
               active recording clip; otherwise opens/continues a jpeg-only
               session folder named from the first capture timestamp.
H              Print controls
Q / Esc        Quit

Example
-------
export STATIC_CAMERA_LOGIN="admin"
export STATIC_CAMERA_PASSWORD="secret"

python gold_dataset_collector.py --split train --scenario clean_separated
python gold_dataset_collector.py --discrete-mode --split train --scenario hand_pick
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import cv2
import numpy as np


RTSP_PORT = 554
DEFAULT_HOST = "192.168.1.89"
DEFAULT_OUTPUT_ROOT = Path("/home/linuxoid/datasets/gold_dataset_raw")
DEFAULT_ROI_FILE = Path("gold_table_roi.json")

MAIN_WINDOW = "Gold Nugget Dataset Collector"
ROI_WINDOW = "Gold ROI Preview"
ROI_SELECT_WINDOW = "Select table ROI; Enter confirms, Esc cancels"
MAIN_DISPLAY_SIZE = (1280, 720)

OPEN_TIMEOUT_MS = 5000
READ_TIMEOUT_MS = 2500
RECONNECT_DELAY_SECONDS = 0.5

# Keep RTSP latency low and use TCP.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def local_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def build_rtsp_url(host: str) -> str:
    try:
        username = os.environ["STATIC_CAMERA_LOGIN"]
        password = os.environ["STATIC_CAMERA_PASSWORD"]
    except KeyError as exc:
        raise RuntimeError(
            f"Missing required environment variable: {exc.args[0]}"
        ) from exc

    encoded_username = quote(username, safe="")
    encoded_password = quote(password, safe="")

    return (
        f"rtsp://{encoded_username}:{encoded_password}"
        f"@{host}:{RTSP_PORT}/ch01"
    )


@dataclass
class RoiDefinition:
    x: int
    y: int
    width: int
    height: int
    source_width: int
    source_height: int

    def clamp(self, frame_width: int, frame_height: int) -> Optional["RoiDefinition"]:
        x1 = max(0, min(self.x, frame_width - 1))
        y1 = max(0, min(self.y, frame_height - 1))
        x2 = max(x1 + 1, min(self.x + self.width, frame_width))
        y2 = max(y1 + 1, min(self.y + self.height, frame_height))

        width = x2 - x1
        height = y2 - y1
        if width < 8 or height < 8:
            return None

        return RoiDefinition(
            x=x1,
            y=y1,
            width=width,
            height=height,
            source_width=frame_width,
            source_height=frame_height,
        )


@dataclass
class ClipMetadata:
    clip_id: str
    split: str
    scenario: str
    host: str
    source_path: str
    started_at_utc: str
    stopped_at_utc: Optional[str]
    roi: dict
    video_path: str
    frames_directory: str
    record_fps: float
    sample_fps: float
    video_frames_written: int
    jpeg_frames_written: int
    dropped_or_repeated_input_frames: int
    notes: str


@dataclass
class FrameStore:
    lock: threading.Lock
    latest: Optional[np.ndarray] = None
    sequence: int = 0
    status: str = "Starting"

    @classmethod
    def create(cls) -> "FrameStore":
        return cls(lock=threading.Lock())

    def put(self, frame: np.ndarray) -> None:
        with self.lock:
            self.latest = frame
            self.sequence += 1

    def get(self, previous_sequence: int) -> tuple[int, Optional[np.ndarray], str]:
        with self.lock:
            status = self.status
            if self.latest is None or self.sequence == previous_sequence:
                return previous_sequence, None, status
            return self.sequence, self.latest.copy(), status

    def set_status(self, status: str) -> None:
        with self.lock:
            self.status = status


class CaptureWorker:
    def __init__(self, url: str, store: FrameStore) -> None:
        self.url = url
        self.store = store
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._run,
            name="RTSPCapture",
            daemon=True,
        )

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 2.0)

    def _open_capture(self) -> cv2.VideoCapture:
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            OPEN_TIMEOUT_MS,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            READ_TIMEOUT_MS,
        ]
        try:
            capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, params)
        except (TypeError, cv2.error):
            capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)

        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture

    def _run(self) -> None:
        capture: Optional[cv2.VideoCapture] = None

        try:
            while not self.stop_event.is_set():
                if capture is None or not capture.isOpened():
                    self.store.set_status("Connecting")
                    if capture is not None:
                        capture.release()

                    capture = self._open_capture()
                    if not capture.isOpened():
                        self.store.set_status("Connection failed; retrying")
                        capture.release()
                        capture = None
                        self.stop_event.wait(RECONNECT_DELAY_SECONDS)
                        continue

                    self.store.set_status("Connected")

                ok, frame = capture.read()
                if not ok or frame is None:
                    self.store.set_status("Read failed; reconnecting")
                    capture.release()
                    capture = None
                    self.stop_event.wait(0.2)
                    continue

                self.store.put(frame)
        finally:
            if capture is not None:
                capture.release()


class ClipRecorder:
    def __init__(
        self,
        output_root: Path,
        host: str,
        split: str,
        scenario: str,
        roi: RoiDefinition,
        record_fps: float,
        sample_fps: float,
        jpeg_quality: int,
        notes: str,
        *,
        write_video: bool = True,
    ) -> None:
        self.output_root = output_root
        self.host = host
        self.split = split
        self.scenario = scenario.strip() or "unspecified"
        self.roi = roi
        self.write_video = bool(write_video)
        self.record_fps = max(1.0, float(record_fps)) if self.write_video else 0.0
        self.sample_fps = max(0.0, float(sample_fps))
        self.jpeg_quality = int(np.clip(jpeg_quality, 1, 100))
        self.notes = notes

        self.clip_id = f"{local_timestamp()}_{self.scenario}"
        self.clip_dir = self.output_root / self.split / self.clip_id
        self.frames_dir = self.clip_dir / "frames"
        self.video_path = self.clip_dir / "roi_video.mp4" if self.write_video else None
        self.metadata_path = self.clip_dir / "session.json"

        self.writer: Optional[cv2.VideoWriter] = None
        self.started = False
        self.started_monotonic: Optional[float] = None
        self.last_video_write_at = -1e9
        self.last_jpeg_write_at = -1e9
        self.video_frames_written = 0
        self.jpeg_frames_written = 0
        self.skipped_input_frames = 0

        self.metadata = ClipMetadata(
            clip_id=self.clip_id,
            split=self.split,
            scenario=self.scenario,
            host=self.host,
            source_path="/ch01",
            started_at_utc=utc_now_iso(),
            stopped_at_utc=None,
            roi=asdict(self.roi),
            video_path="" if self.video_path is None else str(self.video_path),
            frames_directory=str(self.frames_dir),
            record_fps=self.record_fps,
            sample_fps=self.sample_fps,
            video_frames_written=0,
            jpeg_frames_written=0,
            dropped_or_repeated_input_frames=0,
            notes=self.notes,
        )

    def start(self, first_crop: np.ndarray) -> None:
        self.clip_dir.mkdir(parents=True, exist_ok=False)
        self.frames_dir.mkdir(parents=True, exist_ok=False)

        height, width = first_crop.shape[:2]
        if width < 8 or height < 8:
            raise ValueError("Selected ROI is too small to record.")

        # Most MP4 encoders are happier with even dimensions; keep jpeg-only
        # clips on the same even geometry so annotator crops stay consistent.
        output_width = width - (width % 2)
        output_height = height - (height % 2)
        if output_width != width or output_height != height:
            self.roi.width = output_width
            self.roi.height = output_height
            self.metadata.roi = asdict(self.roi)
            width = output_width
            height = output_height

        if self.write_video:
            assert self.video_path is not None
            self.writer = cv2.VideoWriter(
                str(self.video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.record_fps,
                (width, height),
            )
            if not self.writer.isOpened():
                raise RuntimeError(
                    f"Could not open video writer for {self.video_path}"
                )

        self.started = True
        self.started_monotonic = time.monotonic()
        self._write_metadata()

    def add_frame(self, crop: np.ndarray, now: float) -> None:
        if not self.started:
            raise RuntimeError("Recorder has not been started.")
        if not self.write_video or self.writer is None:
            return

        expected_shape = (self.roi.height, self.roi.width)
        if crop.shape[:2] != expected_shape:
            crop = cv2.resize(
                crop,
                (self.roi.width, self.roi.height),
                interpolation=cv2.INTER_AREA,
            )

        video_interval = 1.0 / self.record_fps
        if now - self.last_video_write_at >= video_interval:
            self.writer.write(crop)
            self.last_video_write_at = now
            self.video_frames_written += 1
        else:
            self.skipped_input_frames += 1

        if self.sample_fps > 0:
            jpeg_interval = 1.0 / self.sample_fps
            if now - self.last_jpeg_write_at >= jpeg_interval:
                self.save_jpeg(crop, now=now)

    def save_jpeg(
        self,
        crop: np.ndarray,
        *,
        now: Optional[float] = None,
    ) -> Optional[Path]:
        """Write one annotation JPEG into the active clip frames directory."""
        if not self.started:
            raise RuntimeError("Recorder has not been started.")

        expected_shape = (self.roi.height, self.roi.width)
        if crop.shape[:2] != expected_shape:
            crop = cv2.resize(
                crop,
                (self.roi.width, self.roi.height),
                interpolation=cv2.INTER_AREA,
            )

        frame_name = f"frame_{self.jpeg_frames_written:06d}.jpg"
        output_path = self.frames_dir / frame_name
        ok = cv2.imwrite(
            str(output_path),
            crop,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not ok:
            print(f"[WARN] Could not save {output_path}")
            return None

        self.jpeg_frames_written += 1
        self.last_jpeg_write_at = time.monotonic() if now is None else float(now)
        self.metadata.jpeg_frames_written = self.jpeg_frames_written
        self._write_metadata()
        return output_path

    def stop(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None

        self.started = False
        self.metadata.stopped_at_utc = utc_now_iso()
        self.metadata.video_frames_written = self.video_frames_written
        self.metadata.jpeg_frames_written = self.jpeg_frames_written
        self.metadata.dropped_or_repeated_input_frames = self.skipped_input_frames
        self._write_metadata()

    def _write_metadata(self) -> None:
        temp_path = self.metadata_path.with_suffix(".json.tmp")
        temp_path.write_text(
            json.dumps(asdict(self.metadata), indent=2),
            encoding="utf-8",
        )
        temp_path.replace(self.metadata_path)


def load_roi(path: Path) -> Optional[RoiDefinition]:
    if not path.exists():
        return None

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return RoiDefinition(
            x=int(payload["x"]),
            y=int(payload["y"]),
            width=int(payload["width"]),
            height=int(payload["height"]),
            source_width=int(payload["source_width"]),
            source_height=int(payload["source_height"]),
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"[WARN] Could not load ROI from {path}: {exc}")
        return None


def save_roi(path: Path, roi: RoiDefinition) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(asdict(roi), indent=2),
        encoding="utf-8",
    )
    temp_path.replace(path)
    print(f"[ROI] Saved to {path.resolve()}")


def crop_frame(frame: np.ndarray, roi: RoiDefinition) -> np.ndarray:
    return frame[
        roi.y : roi.y + roi.height,
        roi.x : roi.x + roi.width,
    ]


def draw_status(
    frame: np.ndarray,
    split: str,
    scenario: str,
    status: str,
    roi: Optional[RoiDefinition],
    recording: bool,
    recorder: Optional[ClipRecorder],
    discrete_session: Optional[ClipRecorder] = None,
) -> np.ndarray:
    display = frame.copy()

    if roi is not None:
        x1, y1 = roi.x, roi.y
        x2, y2 = roi.x + roi.width, roi.y + roi.height
        color = (0, 0, 255) if recording else (0, 220, 255)
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        cv2.putText(
            display,
            "TABLE ROI",
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    panel = display.copy()
    cv2.rectangle(panel, (0, 0), (display.shape[1], 96), (0, 0, 0), -1)
    display = cv2.addWeighted(panel, 0.58, display, 0.42, 0)

    state_text = "RECORDING" if recording else "PREVIEW"
    state_color = (0, 0, 255) if recording else (0, 255, 255)

    cv2.putText(
        display,
        f"{state_text} | split={split.upper()} | scenario={scenario}",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        state_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        display,
        f"camera={status} | C crop | R record | Space/MMB snap | 1/2/3 split | S snapshot | Q quit",
        (16, 61),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    active = recorder if recording and recorder is not None else discrete_session
    if active is not None and active.started:
        detail = (
            f"video frames={active.video_frames_written} | "
            f"JPEGs={active.jpeg_frames_written}"
            if active.write_video
            else f"discrete clip={active.clip_id} | JPEGs={active.jpeg_frames_written}"
        )
        cv2.putText(
            display,
            detail,
            (16, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return display


def print_controls() -> None:
    print(
        "\nControls:\n"
        "  C             select or replace table ROI\n"
        "  X             clear ROI\n"
        "  R             start/stop recording\n"
        "  1 / 2 / 3     train / val / test split (not while recording)\n"
        "  Space / MMB   discrete-mode: save into session clip frames/\n"
        "  S             one-off snapshot under <split>/snapshots/\n"
        "  H             print controls\n"
        "  Q / Esc       quit\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect cropped gold-nugget dataset video and frames."
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="train",
        help="Initial dataset split for newly recorded clips.",
    )
    parser.add_argument(
        "--scenario",
        default="unspecified",
        help=(
            "Scenario label stored in folder names and metadata, for example "
            "'clean_separated', 'hand_occlusion_no_removal', or 'single_removal'."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--roi-file",
        type=Path,
        default=DEFAULT_ROI_FILE,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--continuous-mode",
        dest="capture_mode",
        action="store_const",
        const="continuous",
        help=(
            "While recording, sample annotation JPEGs automatically at "
            "--sample-fps (default behavior)."
        ),
    )
    mode.add_argument(
        "--discrete-mode",
        dest="capture_mode",
        action="store_const",
        const="discrete",
        help=(
            "Disable timed JPEG sampling. Save frames only when Space or the "
            "middle mouse button is pressed."
        ),
    )
    parser.set_defaults(capture_mode="continuous")
    parser.add_argument(
        "--record-fps",
        type=float,
        default=15.0,
        help="Output MP4 frame rate.",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=2.0,
        help=(
            "JPEG sampling rate for annotation in --continuous-mode. "
            "Use 0 to disable automatic JPEG extraction. Ignored in "
            "--discrete-mode."
        ),
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Free-text notes copied into every clip metadata file.",
    )
    return parser.parse_args()


def _on_mouse_capture_request(
    event: int,
    _x: int,
    _y: int,
    _flags: int,
    userdata: dict,
) -> None:
    if event == cv2.EVENT_MBUTTONDOWN:
        userdata["pending"] = True


def save_operator_frame(
    *,
    frame: np.ndarray,
    roi: RoiDefinition,
    split: str,
    scenario: str,
    output_root: Path,
    jpeg_quality: int,
    recorder: Optional[ClipRecorder],
) -> None:
    crop = crop_frame(frame, roi)
    if recorder is not None:
        path = recorder.save_jpeg(crop)
        if path is not None:
            print(
                f"[FRAME] Saved clip JPEG #{recorder.jpeg_frames_written}: {path}"
            )
        return

    snapshot_dir = output_root / split / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_dir / f"{local_timestamp()}_{scenario}.jpg"
    ok = cv2.imwrite(
        str(snapshot_path),
        crop,
        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
    )
    print(f"[SNAPSHOT] {'Saved' if ok else 'Failed'}: {snapshot_path}")


def finalize_clip_session(
    session: Optional[ClipRecorder],
    *,
    label: str = "SESSION",
) -> None:
    if session is None or not session.started:
        return
    session.stop()
    print(
        f"[{label}] Finalized: {session.clip_dir.resolve()} | "
        f"JPEGs={session.jpeg_frames_written}"
    )


def open_discrete_session(
    *,
    output_root: Path,
    host: str,
    split: str,
    scenario: str,
    roi: RoiDefinition,
    jpeg_quality: int,
    notes: str,
    first_crop: np.ndarray,
) -> ClipRecorder:
    session = ClipRecorder(
        output_root=output_root,
        host=host,
        split=split,
        scenario=scenario,
        roi=roi,
        record_fps=0.0,
        sample_fps=0.0,
        jpeg_quality=jpeg_quality,
        notes=(
            f"{notes.strip()} | discrete jpeg-only session"
            if notes.strip()
            else "discrete jpeg-only session"
        ),
        write_video=False,
    )
    session.start(first_crop)
    print(
        f"[SESSION] Discrete clip opened: {session.clip_dir.resolve()}"
    )
    return session


def ensure_discrete_session(
    session: Optional[ClipRecorder],
    *,
    output_root: Path,
    host: str,
    split: str,
    scenario: str,
    roi: RoiDefinition,
    jpeg_quality: int,
    notes: str,
    frame: np.ndarray,
) -> ClipRecorder:
    if session is not None and session.started:
        if session.split != split:
            finalize_clip_session(session, label="SESSION")
        else:
            return session
    return open_discrete_session(
        output_root=output_root,
        host=host,
        split=split,
        scenario=scenario,
        roi=roi,
        jpeg_quality=jpeg_quality,
        notes=notes,
        first_crop=crop_frame(frame, roi),
    )


def main() -> None:
    args = parse_args()
    rtsp_url = build_rtsp_url(args.host)

    split = args.split
    scenario = args.scenario.strip().replace(" ", "_") or "unspecified"
    roi = load_roi(args.roi_file)
    discrete_mode = args.capture_mode == "discrete"
    effective_sample_fps = 0.0 if discrete_mode else args.sample_fps

    store = FrameStore.create()
    worker = CaptureWorker(rtsp_url, store)
    worker.start()

    cv2.namedWindow(MAIN_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(MAIN_WINDOW, *MAIN_DISPLAY_SIZE)
    capture_request = {"pending": False}
    cv2.setMouseCallback(MAIN_WINDOW, _on_mouse_capture_request, capture_request)

    recorder: Optional[ClipRecorder] = None
    discrete_session: Optional[ClipRecorder] = None
    last_sequence = -1
    latest_frame: Optional[np.ndarray] = None

    print(f"[CONFIG] host={args.host}")
    print(f"[CONFIG] split={split}")
    print(f"[CONFIG] scenario={scenario}")
    print(f"[CONFIG] capture_mode={args.capture_mode}")
    if discrete_mode:
        print(
            "[CONFIG] JPEG frames: Space/MMB into "
            "<split>/<timestamp>_<scenario>/frames/ (annotator layout)"
        )
    else:
        print(f"[CONFIG] JPEG sample_fps={args.sample_fps}")
    print(f"[CONFIG] output={args.output_root.resolve()}")
    print("[CONFIG] Credentials are read from environment and are not saved.")
    print_controls()

    try:
        while True:
            sequence, frame, capture_status = store.get(last_sequence)
            if frame is not None:
                last_sequence = sequence
                latest_frame = frame

                frame_height, frame_width = frame.shape[:2]
                if roi is not None:
                    roi = roi.clamp(frame_width, frame_height)
                    if roi is None:
                        print("[WARN] Saved ROI is invalid for this video resolution.")

                if recorder is not None and roi is not None:
                    crop = crop_frame(frame, roi)
                    recorder.add_frame(crop, time.monotonic())

                display = draw_status(
                    frame=frame,
                    split=split,
                    scenario=scenario,
                    status=capture_status,
                    roi=roi,
                    recording=recorder is not None,
                    recorder=recorder,
                    discrete_session=discrete_session,
                )
                cv2.imshow(MAIN_WINDOW, display)

                if roi is not None:
                    preview = crop_frame(frame, roi)
                    preview_display = preview.copy()
                    if recorder is not None:
                        cv2.circle(
                            preview_display,
                            (24, 24),
                            10,
                            (0, 0, 255),
                            -1,
                            cv2.LINE_AA,
                        )
                        cv2.putText(
                            preview_display,
                            "REC",
                            (42, 31),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 0, 255),
                            2,
                            cv2.LINE_AA,
                        )
                    cv2.imshow(ROI_WINDOW, preview_display)
                    cv2.setMouseCallback(
                        ROI_WINDOW, _on_mouse_capture_request, capture_request
                    )
            elif latest_frame is None:
                placeholder = np.zeros((720, 1280, 3), dtype=np.uint8)
                cv2.putText(
                    placeholder,
                    capture_status,
                    (40, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(MAIN_WINDOW, placeholder)

            key = cv2.waitKeyEx(10)
            trigger_capture = capture_request["pending"]
            capture_request["pending"] = False
            if discrete_mode and key >= 0 and (key & 0xFF) == ord(" "):
                trigger_capture = True

            if trigger_capture:
                if discrete_mode:
                    if latest_frame is None or roi is None:
                        print("[FRAME] Select an ROI and wait for a frame first.")
                    elif recorder is not None:
                        save_operator_frame(
                            frame=latest_frame,
                            roi=roi,
                            split=split,
                            scenario=scenario,
                            output_root=args.output_root,
                            jpeg_quality=args.jpeg_quality,
                            recorder=recorder,
                        )
                    else:
                        discrete_session = ensure_discrete_session(
                            discrete_session,
                            output_root=args.output_root,
                            host=args.host,
                            split=split,
                            scenario=scenario,
                            roi=roi,
                            jpeg_quality=args.jpeg_quality,
                            notes=args.notes,
                            frame=latest_frame,
                        )
                        save_operator_frame(
                            frame=latest_frame,
                            roi=roi,
                            split=split,
                            scenario=scenario,
                            output_root=args.output_root,
                            jpeg_quality=args.jpeg_quality,
                            recorder=discrete_session,
                        )
                if key >= 0 and (key & 0xFF) == ord(" "):
                    continue

            if key < 0:
                continue

            ascii_key = key & 0xFF

            if ascii_key in (ord("q"), 27):
                break

            if ascii_key == ord("h"):
                print_controls()
                continue

            if ascii_key in (ord("1"), ord("2"), ord("3")):
                if recorder is not None:
                    print("[SPLIT] Stop recording before changing the split.")
                    continue
                finalize_clip_session(discrete_session, label="SESSION")
                discrete_session = None
                split = {
                    ord("1"): "train",
                    ord("2"): "val",
                    ord("3"): "test",
                }[ascii_key]
                print(f"[SPLIT] Current split: {split}")
                continue

            if ascii_key == ord("c"):
                if recorder is not None:
                    print("[ROI] Stop recording before changing the ROI.")
                    continue
                if latest_frame is None:
                    print("[ROI] No camera frame is available yet.")
                    continue

                # selectROI uses WINDOW_AUTOSIZE (native frame size). Scale to the
                # main window size so markup matches the live feed, then map back.
                disp_w, disp_h = MAIN_DISPLAY_SIZE
                src_h, src_w = latest_frame.shape[:2]
                scale_x = disp_w / src_w
                scale_y = disp_h / src_h
                scaled = cv2.resize(
                    latest_frame,
                    (disp_w, disp_h),
                    interpolation=cv2.INTER_AREA,
                )
                selected = cv2.selectROI(
                    ROI_SELECT_WINDOW,
                    scaled,
                    showCrosshair=True,
                    fromCenter=False,
                )
                cv2.destroyWindow(ROI_SELECT_WINDOW)
                x, y, width, height = (int(v) for v in selected)

                if width > 0 and height > 0:
                    new_roi = RoiDefinition(
                        x=int(round(x / scale_x)),
                        y=int(round(y / scale_y)),
                        width=int(round(width / scale_x)),
                        height=int(round(height / scale_y)),
                        source_width=src_w,
                        source_height=src_h,
                    ).clamp(src_w, src_h)
                    if new_roi is None:
                        print("[ROI] Selection is too small.")
                    else:
                        finalize_clip_session(discrete_session, label="SESSION")
                        discrete_session = None
                        roi = new_roi
                        save_roi(args.roi_file, roi)
                        print(
                            f"[ROI] x={roi.x} y={roi.y} "
                            f"w={roi.width} h={roi.height}"
                        )
                else:
                    print("[ROI] Selection cancelled.")
                continue

            if ascii_key == ord("x"):
                if recorder is not None:
                    print("[ROI] Stop recording before clearing the ROI.")
                    continue
                finalize_clip_session(discrete_session, label="SESSION")
                discrete_session = None
                roi = None
                try:
                    args.roi_file.unlink(missing_ok=True)
                except OSError as exc:
                    print(f"[WARN] Could not remove ROI file: {exc}")
                try:
                    cv2.destroyWindow(ROI_WINDOW)
                except cv2.error:
                    pass
                print("[ROI] Cleared.")
                continue

            if ascii_key == ord("s"):
                if latest_frame is None or roi is None:
                    print("[SNAPSHOT] Select an ROI and wait for a frame first.")
                    continue
                save_operator_frame(
                    frame=latest_frame,
                    roi=roi,
                    split=split,
                    scenario=scenario,
                    output_root=args.output_root,
                    jpeg_quality=args.jpeg_quality,
                    recorder=None,
                )
                continue

            if ascii_key == ord("r"):
                if recorder is not None:
                    recorder.stop()
                    print(
                        f"[RECORD] Stopped: {recorder.clip_dir.resolve()} | "
                        f"video_frames={recorder.video_frames_written} | "
                        f"JPEGs={recorder.jpeg_frames_written}"
                    )
                    recorder = None
                    continue

                if latest_frame is None:
                    print("[RECORD] No camera frame is available yet.")
                    continue
                if roi is None:
                    print("[RECORD] Select a crop first with C.")
                    continue

                finalize_clip_session(discrete_session, label="SESSION")
                discrete_session = None

                recorder = ClipRecorder(
                    output_root=args.output_root,
                    host=args.host,
                    split=split,
                    scenario=scenario,
                    roi=roi,
                    record_fps=args.record_fps,
                    sample_fps=effective_sample_fps,
                    jpeg_quality=args.jpeg_quality,
                    notes=args.notes,
                )
                try:
                    recorder.start(crop_frame(latest_frame, roi))
                except Exception:
                    recorder = None
                    raise

                print(
                    f"[RECORD] Started split={split} scenario={scenario} "
                    f"mode={args.capture_mode}: {recorder.clip_dir.resolve()}"
                )
                continue

    finally:
        if recorder is not None:
            recorder.stop()
            print(f"[RECORD] Finalized: {recorder.clip_dir.resolve()}")
        finalize_clip_session(discrete_session, label="SESSION")

        worker.stop()
        cv2.destroyAllWindows()
        print("[APP] Stopped cleanly.")


if __name__ == "__main__":
    main()
