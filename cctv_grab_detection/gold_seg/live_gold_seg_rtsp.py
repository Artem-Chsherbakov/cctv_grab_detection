# nuggets steal

#!/usr/bin/env python3
"""
Display live gold-nugget segmentation for one camera from the ``new`` profile.

Camera topology and credential names mirror:
    new_cams/helmet_reid_optimized.py

New-profile channels:
    1..5  static cameras 192.168.1.86 .. 192.168.1.90
    14    TVT NVR 192.168.3.11, channel 14

Credentials:
    static cameras: STATIC_CAMERA_LOGIN / STATIC_CAMERA_PASSWORD (optional)
    NVR channel 14: CAMERA_LOGIN / CAMERA_PASSWORD (required)

ROI:
    Mark a 4-point region once, then restrict inference to it.

    # 1) define the ROI (4 free clicks) and save to JSON:
    python live_gold_seg_rtsp.py --channel 4 --setup-roi

    # 2) run both instance (red) and semantic (blue) overlays:
    python live_gold_seg_rtsp.py \
        --channel 4 \
        --seg-mode --seg-model ../common_models/gold_seg/yolo26n-seg_gold_0p0989.pt \
        --sem-mode --sem-model runs/yolo26n-sem_gold/weights/best.pt \
        --stream-type main \
        --device 0

    # SEG only / SEM only (must pass --seg-mode/--no-seg-mode and
    # --sem-mode/--no-sem-mode explicitly):
    python live_gold_seg_rtsp.py --channel 4 \\
        --seg-mode --seg-model PATH --no-sem-mode
    python live_gold_seg_rtsp.py --channel 4 \\
        --no-seg-mode --sem-mode --sem-model PATH

The ROI is stored per channel as gold_roi_ch<channel>.json next to this
script (override with --roi-file). Without an ROI file, inference runs on the
full frame unless --require-roi is set.

Overlays:
    red  = instance segmentation (--seg-mode + --seg-model)
    blue = semantic segmentation (--sem-mode + --sem-model)
    magenta appears where both agree

HUD pixel counts for SEG/SEM are averaged over a sliding 5-second window
(override with --area-window-seconds). Instance count ``n`` stays live per frame.

Steal logic (ROI motion):
    While the ROI is static, amortize area px (SEG if enabled, else SEM).
    Instance count is used only in --seg-mode; SEM-only compares area alone.
    While moving, ignore metrics entirely (no amortization / HUD averaging).
    On movement, freeze the last STATIC amortized snapshot.
    When movement stops, start a fresh amortized run; after ~5s compare it to
    the previous static snapshot. Alert if area differs by >50 px or (in SEG
    mode) instance count differs by >=1. Singular SEG instances >5000 px are
    ignored.

Press Q or Escape to quit.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Optional
from urllib.parse import quote
from collections import deque

# Must be set before importing cv2. These values match the camera pipeline.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;3000000",
)

import cv2
import numpy as np
from ultralytics import YOLO


WINDOW_NAME = "Live Gold Segmentation"
RTSP_PORT = 554
OPEN_TIMEOUT_MS = 3000
READ_TIMEOUT_MS = 1500
RECONNECT_DELAY_SECONDS = 0.35

# Copied from the "new" input profile in helmet_reid_optimized.py.
NEW_STATIC_CHANNEL_HOSTS = {
    1: "192.168.1.86",
    2: "192.168.1.87",
    3: "192.168.1.88",
    4: "192.168.1.89",
    5: "192.168.1.90",
}
NEW_TVT_CHANNEL = 14
TVT_HOST = "192.168.3.11"
NEW_CHANNELS = tuple((*NEW_STATIC_CHANNEL_HOSTS.keys(), NEW_TVT_CHANNEL))

SEG_COLOR_BGR = (0, 0, 255)  # red — instance segmentation
SEM_COLOR_BGR = (255, 0, 0)  # blue — semantic segmentation
MASK_ALPHA = 0.50
TEXT_COLOR = (255, 255, 255)
TEXT_SHADOW = (0, 0, 0)
ROI_COLOR_BGR = (0, 255, 255)
ROI_POINT_COLOR_BGR = (40, 200, 255)
ROI_POINT_COUNT = 4
AREA_AVERAGE_WINDOW_SECONDS = 5.0
MAX_INSTANCE_AREA_PX = 5000
STEAL_COMPARE_SECONDS = 3.0
STEAL_AREA_DELTA_PX = 50.0
STEAL_INSTANCE_DELTA = 1
STEAL_ALERT_SECONDS = 10.0
MOTION_PIXEL_THRESHOLD = 18
MOTION_ACTIVE_RATIO = 0.008
MOTION_HOLD_SECONDS = 0.75
SCRIPT_DIR = Path(__file__).resolve().parent


@dataclass
class AreaWindow:
    """Sliding-window average of pixel areas over the last N seconds."""

    window_seconds: float = AREA_AVERAGE_WINDOW_SECONDS
    _samples: deque[tuple[float, int, int]] = field(default_factory=deque)

    def push(self, timestamp: float, seg_area_px: int, sem_area_px: int) -> None:
        self._samples.append((timestamp, int(seg_area_px), int(sem_area_px)))
        self._prune(timestamp)

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def averages(self, now: Optional[float] = None) -> tuple[float, float]:
        if now is not None:
            self._prune(now)
        if not self._samples:
            return 0.0, 0.0
        seg_sum = sum(sample[1] for sample in self._samples)
        sem_sum = sum(sample[2] for sample in self._samples)
        count = len(self._samples)
        return seg_sum / count, sem_sum / count

    @property
    def sample_count(self) -> int:
        return len(self._samples)


@dataclass
class MetricAccumulator:
    """Running average of area px (+ optional instance count) while ROI is static."""

    started_at: Optional[float] = None
    area_sum: float = 0.0
    instance_sum: float = 0.0
    sample_count: int = 0

    def reset(self) -> None:
        self.started_at = None
        self.area_sum = 0.0
        self.instance_sum = 0.0
        self.sample_count = 0

    def push(
        self,
        timestamp: float,
        area_px: float,
        instance_count: float = 0.0,
    ) -> None:
        if self.started_at is None:
            self.started_at = timestamp
        self.area_sum += float(area_px)
        self.instance_sum += float(instance_count)
        self.sample_count += 1

    def averages(self) -> tuple[float, float]:
        if self.sample_count <= 0:
            return 0.0, 0.0
        return (
            self.area_sum / self.sample_count,
            self.instance_sum / self.sample_count,
        )

    def elapsed(self, now: float) -> float:
        if self.started_at is None:
            return 0.0
        return max(0.0, now - self.started_at)

    def snapshot(self, now: float) -> Optional["StaticSnapshot"]:
        if self.sample_count <= 0 or self.started_at is None:
            return None
        avg_area, avg_n = self.averages()
        return StaticSnapshot(
            timestamp=now,
            started_at=self.started_at,
            avg_area_px=avg_area,
            avg_instances=avg_n,
            sample_count=self.sample_count,
        )


@dataclass(frozen=True)
class StaticSnapshot:
    timestamp: float
    started_at: float
    avg_area_px: float
    avg_instances: float
    sample_count: int


@dataclass(frozen=True)
class StealAlert:
    until: float
    area_lost_px: float
    instance_delta: float
    prev_area_px: float
    new_area_px: float
    prev_instances: float
    new_instances: float
    track_instances: bool
    area_label: str

    @property
    def message(self) -> str:
        area_delta = self.new_area_px - self.prev_area_px
        if area_delta < 0:
            area_claim = f"area lost {abs(area_delta):,.0f} px"
        elif area_delta > 0:
            area_claim = f"area gained {area_delta:,.0f} px"
        else:
            area_claim = "area unchanged"
        detail = (
            f"{self.area_label} {self.prev_area_px:,.0f}->{self.new_area_px:,.0f}"
        )
        if self.track_instances:
            detail += (
                f"  n {self.prev_instances:.1f}->{self.new_instances:.1f}"
            )
        return f"STEAL ALERT  {area_claim}  ({detail})"


class RoiMotionDetector:
    """Frame-diff motion inside the ROI (or full frame when no ROI)."""

    def __init__(
        self,
        *,
        pixel_threshold: int = MOTION_PIXEL_THRESHOLD,
        active_ratio: float = MOTION_ACTIVE_RATIO,
        hold_seconds: float = MOTION_HOLD_SECONDS,
    ) -> None:
        self.pixel_threshold = int(pixel_threshold)
        self.active_ratio = float(active_ratio)
        self.hold_seconds = float(hold_seconds)
        self._previous_gray: Optional[np.ndarray] = None
        self._active_until = 0.0
        self.last_ratio = 0.0

    def update(
        self,
        frame: np.ndarray,
        roi_pixels: Optional[np.ndarray],
        now: float,
    ) -> bool:
        crop, _x, _y, polygon_bool, reference_area = prepare_roi_crop(
            frame, roi_pixels
        )
        if crop.size == 0 or reference_area <= 0:
            self.last_ratio = 0.0
            return now <= self._active_until

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        previous = self._previous_gray
        self._previous_gray = gray
        if previous is None or previous.shape != gray.shape:
            self.last_ratio = 0.0
            return now <= self._active_until

        difference = cv2.absdiff(previous, gray)
        changed = difference >= self.pixel_threshold
        if polygon_bool is not None:
            changed = changed & polygon_bool
            denominator = max(1, int(np.count_nonzero(polygon_bool)))
        else:
            denominator = max(1, changed.size)
        ratio = float(np.count_nonzero(changed) / denominator)
        self.last_ratio = ratio
        if ratio >= self.active_ratio:
            self._active_until = max(self._active_until, now + self.hold_seconds)
        return now <= self._active_until


@dataclass
class StealTracker:
    """
    STATIC: amortize area px (+ instances when available).
    DYNAMIC: motion active — ignore metrics entirely; keep last frozen static.
    SETTLING: motion stopped; start a fresh amortized run, then compare.
    """

    compare_seconds: float = STEAL_COMPARE_SECONDS
    area_delta_px: float = STEAL_AREA_DELTA_PX
    instance_delta: int = STEAL_INSTANCE_DELTA
    alert_seconds: float = STEAL_ALERT_SECONDS
    track_instances: bool = True
    area_label: str = "seg"
    phase: str = "STATIC"
    accumulator: MetricAccumulator = field(default_factory=MetricAccumulator)
    previous_static: Optional[StaticSnapshot] = None
    alert: Optional[StealAlert] = None
    motion_active: bool = False

    def update(
        self,
        *,
        now: float,
        motion_active: bool,
        area_px: float,
        instance_count: float = 0.0,
    ) -> Optional[StealAlert]:
        self.motion_active = motion_active
        instances = float(instance_count) if self.track_instances else 0.0

        if motion_active:
            if self.phase != "DYNAMIC":
                # Freeze only a finished STATIC run. Any in-progress SETTLING
                # samples are discarded — nothing from a moving ROI is kept.
                if self.phase == "STATIC":
                    snapshot = self.accumulator.snapshot(now)
                    if snapshot is not None:
                        self.previous_static = snapshot
                self.phase = "DYNAMIC"
                self.accumulator.reset()
            return self._active_alert(now)

        # Motion just ended: begin amortization from a clean slate.
        if self.phase == "DYNAMIC":
            self.phase = "SETTLING"
            self.accumulator.reset()
            self.accumulator.push(now, area_px, instances)
            return self._active_alert(now)

        self.accumulator.push(now, area_px, instances)

        if self.phase == "SETTLING":
            if self.accumulator.elapsed(now) >= self.compare_seconds:
                fired = self._compare_and_promote(now)
                self.phase = "STATIC"
                return fired if fired is not None else self._active_alert(now)
            return self._active_alert(now)

        # STATIC: keep amortizing; first baseline becomes previous_static once
        # enough time has elapsed without a prior snapshot.
        if (
            self.previous_static is None
            and self.accumulator.elapsed(now) >= self.compare_seconds
        ):
            self.previous_static = self.accumulator.snapshot(now)
        return self._active_alert(now)

    def _compare_and_promote(self, now: float) -> Optional[StealAlert]:
        current = self.accumulator.snapshot(now)
        previous = self.previous_static
        if current is None:
            return None

        fired: Optional[StealAlert] = None
        if previous is not None:
            area_delta = current.avg_area_px - previous.avg_area_px
            instance_delta = current.avg_instances - previous.avg_instances
            area_differs = abs(area_delta) > self.area_delta_px
            count_differs = (
                self.track_instances
                and abs(instance_delta) >= float(self.instance_delta)
            )
            if area_differs or count_differs:
                fired = StealAlert(
                    until=now + self.alert_seconds,
                    area_lost_px=max(0.0, -area_delta),
                    instance_delta=instance_delta,
                    prev_area_px=previous.avg_area_px,
                    new_area_px=current.avg_area_px,
                    prev_instances=previous.avg_instances,
                    new_instances=current.avg_instances,
                    track_instances=self.track_instances,
                    area_label=self.area_label,
                )
                self.alert = fired

        self.previous_static = current
        return fired

    def _active_alert(self, now: float) -> Optional[StealAlert]:
        if self.alert is None:
            return None
        if now > self.alert.until:
            self.alert = None
            return None
        return self.alert

    def status_line(self, now: float) -> str:
        mode = {
            "STATIC": "STATIC recording",
            "DYNAMIC": "DYNAMIC ignored",
            "SETTLING": "SETTLING amortized",
        }.get(self.phase, self.phase)
        previous = self.previous_static
        if previous is None:
            prev_text = "none"
        elif self.track_instances:
            prev_text = (
                f"{previous.avg_area_px:,.0f}px/"
                f"n={previous.avg_instances:.1f}"
                f"@{previous.timestamp:.1f}s"
            )
        else:
            prev_text = (
                f"{previous.avg_area_px:,.0f}px"
                f"@{previous.timestamp:.1f}s"
            )
        if self.phase == "DYNAMIC":
            return f"{mode} | {self.area_label} | prev {prev_text}"
        avg_area, avg_n = self.accumulator.averages()
        elapsed = self.accumulator.elapsed(now)
        if self.phase == "SETTLING":
            remaining = max(0.0, self.compare_seconds - elapsed)
            mode = f"{mode} {remaining:.1f}s"
        run_text = f"{avg_area:,.0f}px"
        if self.track_instances:
            run_text += f" n={avg_n:.1f}"
        return (
            f"{mode} | {self.area_label} run {run_text} "
            f"({self.accumulator.sample_count}f/{elapsed:.1f}s) | "
            f"prev {prev_text}"
        )


@dataclass(frozen=True)
class CameraSpec:
    channel: int
    host: str
    style: str  # "static" | "nvr"


@dataclass(frozen=True)
class DualAnalysis:
    rendered: np.ndarray
    seg_area_px: int
    sem_area_px: int
    instance_count: int
    reference_area_px: int
    discarded_large: int = 0


class LatestFrame:
    """Thread-safe latest-frame slot and capture status."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._sequence = 0
        self._status = "starting"

    def publish(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame
            self._sequence += 1
            self._status = "connected"

    def set_status(self, status: str) -> None:
        with self._lock:
            self._status = status

    def snapshot(self) -> tuple[Optional[np.ndarray], int, str]:
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
            return frame, self._sequence, self._status


def resolve_new_camera(channel: int) -> CameraSpec:
    if channel in NEW_STATIC_CHANNEL_HOSTS:
        return CameraSpec(
            channel=channel,
            host=NEW_STATIC_CHANNEL_HOSTS[channel],
            style="static",
        )
    if channel == NEW_TVT_CHANNEL:
        return CameraSpec(channel=channel, host=TVT_HOST, style="nvr")
    valid = ", ".join(str(value) for value in NEW_CHANNELS)
    raise ValueError(f"Channel {channel} is not in the new profile ({valid})")


def credentials_for(camera: CameraSpec) -> tuple[str, str]:
    if camera.style == "static":
        return (
            os.environ.get("STATIC_CAMERA_LOGIN", ""),
            os.environ.get("STATIC_CAMERA_PASSWORD", ""),
        )

    try:
        return os.environ["CAMERA_LOGIN"], os.environ["CAMERA_PASSWORD"]
    except KeyError as error:
        raise RuntimeError(
            "Channel 14 uses the TVT NVR. Set CAMERA_LOGIN and "
            "CAMERA_PASSWORD before starting."
        ) from error


def build_rtsp_url(
    camera: CameraSpec,
    username: str,
    password: str,
    stream_type: str,
) -> str:
    if camera.style == "static":
        if username or password:
            encoded_username = quote(username, safe="")
            encoded_password = quote(password, safe="")
            return (
                f"rtsp://{encoded_username}:{encoded_password}"
                f"@{camera.host}:{RTSP_PORT}/ch01"
            )
        return f"rtsp://{camera.host}:{RTSP_PORT}/ch01"

    encoded_username = quote(username, safe="")
    encoded_password = quote(password, safe="")
    return (
        f"rtsp://{encoded_username}:{encoded_password}"
        f"@{camera.host}:{RTSP_PORT}/"
        f"?chID={camera.channel}&streamType={stream_type}&linkType=tcp"
    )


def open_stream(url: str) -> cv2.VideoCapture:
    parameters = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        OPEN_TIMEOUT_MS,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        READ_TIMEOUT_MS,
    ]
    try:
        capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG, parameters)
    except (TypeError, cv2.error):
        capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def capture_worker(
    slot: LatestFrame,
    url: str,
    stop_event: threading.Event,
) -> None:
    capture: Optional[cv2.VideoCapture] = None
    try:
        while not stop_event.is_set():
            if capture is None or not capture.isOpened():
                if capture is not None:
                    capture.release()
                slot.set_status("connecting")
                capture = open_stream(url)
                if not capture.isOpened():
                    slot.set_status("unavailable; reconnecting")
                    capture.release()
                    capture = None
                    stop_event.wait(RECONNECT_DELAY_SECONDS)
                    continue

            ok, frame = capture.read()
            if not ok or frame is None:
                slot.set_status("read failed; reconnecting")
                capture.release()
                capture = None
                stop_event.wait(RECONNECT_DELAY_SECONDS)
                continue
            slot.publish(frame)
    finally:
        if capture is not None:
            capture.release()


def masks_from_seg_result(
    result: object,
    frame_shape: tuple[int, int],
    threshold: float,
) -> list[np.ndarray]:
    masks_object = getattr(result, "masks", None)
    data = getattr(masks_object, "data", None)
    if data is None:
        return []

    height, width = frame_shape
    masks: list[np.ndarray] = []
    for tensor in data:
        raw = tensor.detach().float().cpu().numpy()
        if raw.shape != (height, width):
            raw = cv2.resize(
                raw,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
        masks.append(raw >= threshold)
    return masks


def mask_from_sem_result(
    result: object,
    frame_shape: tuple[int, int],
) -> Optional[np.ndarray]:
    """Return a boolean foreground mask from a semantic Results object."""
    semantic = getattr(result, "semantic_mask", None)
    if semantic is None:
        return None

    data = getattr(semantic, "data", semantic)
    if hasattr(data, "detach"):
        class_map = data.detach().cpu().numpy()
    else:
        class_map = np.asarray(data)

    if class_map.ndim == 3 and class_map.shape[0] == 1:
        class_map = class_map[0]
    if class_map.ndim != 2:
        return None

    height, width = frame_shape
    if class_map.shape != (height, width):
        class_map = cv2.resize(
            class_map.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

    # Binary semantic (nc=1) uses {0=bg, 1=fg}. Multi-class gold labels use
    # class id 0 for gold_nugget. Prefer binary fg when class 1 is present.
    if np.any(class_map == 1):
        return class_map == 1
    if np.any(class_map == 0):
        return class_map == 0
    return (class_map > 0) & (class_map != 255)


def put_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.70,
    color: tuple[int, int, int] = TEXT_COLOR,
) -> None:
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        TEXT_SHADOW,
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )


def put_text_corner(
    frame: np.ndarray,
    text: str,
    *,
    corner: str = "br",
    margin: int = 16,
    scale: float = 0.62,
    color: tuple[int, int, int] = (40, 40, 255),
) -> None:
    """Draw text anchored to a frame corner (tl/tr/bl/br)."""
    (text_w, text_h), baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        2,
    )
    height, width = frame.shape[:2]
    if corner == "tl":
        origin = (margin, margin + text_h)
    elif corner == "tr":
        origin = (width - margin - text_w, margin + text_h)
    elif corner == "bl":
        origin = (margin, height - margin - baseline)
    else:
        origin = (width - margin - text_w, height - margin - baseline)
    put_text(frame, text, origin, scale=scale, color=color)


def status_frame(
    status: str,
    channel: int,
    width: int,
    height: int,
) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    put_text(frame, f"Channel {channel}: {status}", (30, 55), scale=0.85)
    put_text(frame, "Waiting for RTSP frames...", (30, 95), scale=0.65)
    return frame


def display_scale_for(
    frame_shape: tuple[int, int],
    max_width: int,
    max_height: int,
) -> float:
    height, width = frame_shape
    return min(1.0, max_width / max(width, 1), max_height / max(height, 1))


def fit_for_display(
    frame: np.ndarray,
    max_width: int,
    max_height: int,
) -> np.ndarray:
    scale = display_scale_for(frame.shape[:2], max_width, max_height)
    if scale >= 1.0:
        return frame
    height, width = frame.shape[:2]
    return cv2.resize(
        frame,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def default_roi_path(channel: int) -> Path:
    return SCRIPT_DIR / f"gold_roi_ch{channel}.json"


def save_roi(path: Path, points_norm: list[tuple[float, float]], channel: int) -> None:
    payload = {
        "channel": channel,
        "point_count": len(points_norm),
        "coordinate_space": "normalized_xy",
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "points": [[float(x), float(y)] for x, y in points_norm],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_roi_norm(path: Path) -> Optional[list[tuple[float, float]]]:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"[ROI] Could not read {path}: {error}")
        return None

    raw_points = payload.get("points") if isinstance(payload, dict) else None
    if not isinstance(raw_points, list) or len(raw_points) < 3:
        print(f"[ROI] Ignoring invalid ROI file {path}")
        return None

    points: list[tuple[float, float]] = []
    for item in raw_points:
        try:
            x = float(np.clip(float(item[0]), 0.0, 1.0))
            y = float(np.clip(float(item[1]), 0.0, 1.0))
        except (TypeError, ValueError, IndexError):
            print(f"[ROI] Ignoring invalid point in {path}: {item!r}")
            return None
        points.append((x, y))
    return points


def roi_polygon_pixels(
    points_norm: list[tuple[float, float]],
    width: int,
    height: int,
) -> np.ndarray:
    pixels = [
        (
            int(round(np.clip(x, 0.0, 1.0) * (width - 1))),
            int(round(np.clip(y, 0.0, 1.0) * (height - 1))),
        )
        for x, y in points_norm
    ]
    return np.asarray(pixels, dtype=np.int32)


def prepare_roi_crop(
    frame: np.ndarray,
    roi_pixels: Optional[np.ndarray],
) -> tuple[np.ndarray, int, int, Optional[np.ndarray], int]:
    """
    Return (crop, x, y, polygon_bool_or_None, reference_area_px).
    """
    height, width = frame.shape[:2]
    frame_area = height * width

    if roi_pixels is not None and len(roi_pixels) >= 3:
        x, y, roi_w, roi_h = cv2.boundingRect(roi_pixels)
        x = max(0, x)
        y = max(0, y)
        x2 = min(width, x + roi_w)
        y2 = min(height, y + roi_h)
        if x2 <= x or y2 <= y:
            return frame[0:0, 0:0], 0, 0, None, 0

        crop = frame[y:y2, x:x2]
        polygon_mask = np.zeros((y2 - y, x2 - x), dtype=np.uint8)
        cv2.fillPoly(polygon_mask, [roi_pixels - np.asarray([x, y])], 255)
        polygon_bool = polygon_mask > 0
        return crop, x, y, polygon_bool, int(np.count_nonzero(polygon_bool))

    return frame, 0, 0, None, frame_area


def blend_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    color_bgr: tuple[int, int, int],
    alpha: float = MASK_ALPHA,
) -> None:
    if not mask.any():
        return
    pixels = canvas[mask].astype(np.float32)
    color = np.asarray(color_bgr, dtype=np.float32)
    canvas[mask] = np.clip(
        (1.0 - alpha) * pixels + alpha * color,
        0,
        255,
    ).astype(np.uint8)


def analyze_frame(
    seg_model: Optional[YOLO],
    sem_model: Optional[YOLO],
    frame: np.ndarray,
    args: argparse.Namespace,
    roi_pixels: Optional[np.ndarray],
) -> DualAnalysis:
    """
    Run enabled instance and/or semantic segmentation inside the ROI.
    """
    height, width = frame.shape[:2]
    crop, x, y, polygon_bool, reference_area = prepare_roi_crop(frame, roi_pixels)
    if crop.size == 0 or reference_area <= 0:
        return DualAnalysis(frame.copy(), 0, 0, 0, 0, 0)

    seg_result = None
    if seg_model is not None:
        seg_results = seg_model.predict(
            source=crop,
            task="segment",
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            half=args.half,
            classes=[0],
            retina_masks=True,
            verbose=False,
        )
        seg_result = seg_results[0] if seg_results else None

    sem_result = None
    if sem_model is not None:
        sem_results = sem_model.predict(
            source=crop,
            task="semantic",
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            half=args.half,
            verbose=False,
        )
        sem_result = sem_results[0] if sem_results else None

    instance_masks = (
        masks_from_seg_result(seg_result, crop.shape[:2], args.mask_threshold)
        if seg_result is not None
        else []
    )
    sem_crop_mask = (
        mask_from_sem_result(sem_result, crop.shape[:2])
        if sem_result is not None
        else None
    )

    max_instance_px = int(getattr(args, "max_instance_px", MAX_INSTANCE_AREA_PX))
    seg_union = np.zeros((height, width), dtype=bool)
    instance_count = 0
    discarded_large = 0
    for mask in instance_masks:
        if polygon_bool is not None:
            mask = mask & polygon_bool
        area_px = int(np.count_nonzero(mask))
        if area_px <= 0:
            continue
        if area_px > max_instance_px:
            discarded_large += 1
            continue
        instance_count += 1
        seg_union[y : y + mask.shape[0], x : x + mask.shape[1]] |= mask

    sem_union = np.zeros((height, width), dtype=bool)
    if sem_crop_mask is not None:
        if polygon_bool is not None:
            sem_crop_mask = sem_crop_mask & polygon_bool
        if sem_crop_mask.any():
            sem_union[y : y + sem_crop_mask.shape[0], x : x + sem_crop_mask.shape[1]] = (
                sem_crop_mask
            )

    rendered = frame.copy()
    # Draw semantic first (blue), then instance (red) so both remain visible
    # where they overlap as a mixed magenta/purple.
    blend_mask(rendered, sem_union, SEM_COLOR_BGR)
    blend_mask(rendered, seg_union, SEG_COLOR_BGR)

    return DualAnalysis(
        rendered=rendered,
        seg_area_px=int(np.count_nonzero(seg_union)),
        sem_area_px=int(np.count_nonzero(sem_union)),
        instance_count=instance_count,
        reference_area_px=reference_area,
        discarded_large=discarded_large,
    )


def draw_roi_outline(
    frame: np.ndarray,
    roi_pixels: np.ndarray,
    *,
    closed: bool = True,
) -> None:
    if len(roi_pixels) >= 2:
        cv2.polylines(
            frame,
            [roi_pixels.reshape(-1, 1, 2)],
            isClosed=closed and len(roi_pixels) >= 3,
            color=ROI_COLOR_BGR,
            thickness=2,
            lineType=cv2.LINE_AA,
        )
    for index, (px, py) in enumerate(roi_pixels):
        cv2.circle(frame, (int(px), int(py)), 5, ROI_POINT_COLOR_BGR, -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            str(index + 1),
            (int(px) + 8, int(py) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            ROI_POINT_COLOR_BGR,
            1,
            cv2.LINE_AA,
        )


def run_roi_setup(
    args: argparse.Namespace,
    camera: CameraSpec,
    rtsp_url: str,
    roi_path: Path,
) -> None:
    """Interactive 4-point ROI editor; saves normalized points to JSON."""
    print(
        "[ROI SETUP] LMB: add point (max 4) | Z: undo | C: clear | "
        "S: save | Q/Esc: quit"
    )
    slot = LatestFrame()
    stop_event = threading.Event()
    capture_thread = threading.Thread(
        target=capture_worker,
        args=(slot, rtsp_url, stop_event),
        name=f"gold-rtsp-setup-ch{camera.channel}",
        daemon=True,
    )
    capture_thread.start()

    existing = load_roi_norm(roi_path)
    points_norm: list[tuple[float, float]] = list(existing) if existing else []
    view = {"scale": 1.0, "width": 0, "height": 0}

    def on_mouse(event: int, mx: int, my: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if view["width"] == 0 or view["height"] == 0:
            return
        if len(points_norm) >= ROI_POINT_COUNT:
            print(f"[ROI SETUP] Already have {ROI_POINT_COUNT} points; Z or C first.")
            return
        scale = max(view["scale"], 1e-9)
        fx = int(round(mx / scale))
        fy = int(round(my / scale))
        nx = float(np.clip(fx / max(view["width"] - 1, 1), 0.0, 1.0))
        ny = float(np.clip(fy / max(view["height"] - 1, 1), 0.0, 1.0))
        points_norm.append((nx, ny))
        print(f"[ROI SETUP] Point {len(points_norm)}/{ROI_POINT_COUNT} at ({fx}, {fy})")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(
        WINDOW_NAME,
        min(args.display_width, 1280),
        min(args.display_height, 800),
    )
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    try:
        while True:
            frame, _sequence, status = slot.snapshot()
            if frame is None:
                display = status_frame(
                    status,
                    camera.channel,
                    min(args.display_width, 1280),
                    min(args.display_height, 720),
                )
            else:
                height, width = frame.shape[:2]
                view["width"] = width
                view["height"] = height
                view["scale"] = display_scale_for(
                    (height, width),
                    args.display_width,
                    args.display_height,
                )
                display_full = frame.copy()
                if points_norm:
                    draw_roi_outline(
                        display_full,
                        roi_polygon_pixels(points_norm, width, height),
                        closed=len(points_norm) >= ROI_POINT_COUNT,
                    )
                put_text(
                    display_full,
                    (
                        f"ROI setup CH {camera.channel} | "
                        f"points {len(points_norm)}/{ROI_POINT_COUNT}"
                    ),
                    (20, 35),
                )
                put_text(
                    display_full,
                    "LMB add | Z undo | C clear | S save | Q quit",
                    (20, 70),
                    scale=0.58,
                )
                display = display_full

            cv2.imshow(
                WINDOW_NAME,
                fit_for_display(display, args.display_width, args.display_height),
            )
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                print("[ROI SETUP] Quit without saving latest changes.")
                break
            if key == ord("c"):
                points_norm.clear()
                print("[ROI SETUP] Cleared points.")
            elif key == ord("z"):
                if points_norm:
                    removed = points_norm.pop()
                    print(f"[ROI SETUP] Removed point {len(points_norm) + 1} {removed}")
            elif key == ord("s"):
                if len(points_norm) != ROI_POINT_COUNT:
                    print(
                        f"[ROI SETUP] Need exactly {ROI_POINT_COUNT} points to save "
                        f"(have {len(points_norm)})."
                    )
                    continue
                save_roi(roi_path, points_norm, camera.channel)
                print(f"[ROI SETUP] Saved ROI to {roi_path}")
    finally:
        stop_event.set()
        capture_thread.join(timeout=5.0)
        cv2.destroyAllWindows()


def resolve_checkpoint(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} checkpoint not found: {resolved}")
    return resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one camera from helmet_reid_optimized.py's 'new' profile "
            "through YOLO instance (red) and semantic (blue) segmentation."
        )
    )
    parser.add_argument(
        "--channel",
        type=int,
        required=True,
        choices=NEW_CHANNELS,
        help="New-profile channel: static 1-5 or TVT NVR channel 14.",
    )
    parser.add_argument(
        "--seg-mode",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable (--seg-mode) or disable (--no-seg-mode) instance "
            "segmentation. Must be passed explicitly."
        ),
    )
    parser.add_argument(
        "--sem-mode",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable (--sem-mode) or disable (--no-sem-mode) semantic "
            "segmentation. Must be passed explicitly."
        ),
    )
    parser.add_argument(
        "--seg-model",
        type=Path,
        default=None,
        help=(
            "Instance-segmentation checkpoint (.pt/.engine). "
            "Required when --seg-mode is set; ignored with --setup-roi."
        ),
    )
    parser.add_argument(
        "--sem-model",
        type=Path,
        default=None,
        help=(
            "Semantic-segmentation checkpoint (.pt/.engine). "
            "Required when --sem-mode is set; ignored with --setup-roi."
        ),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Deprecated alias for --seg-model.",
    )
    parser.add_argument(
        "--setup-roi",
        action="store_true",
        help=(
            "Enter the 4-point ROI editor for this channel and save the region "
            "to JSON. No inference runs in this mode."
        ),
    )
    parser.add_argument(
        "--roi-file",
        type=Path,
        default=None,
        help=(
            "ROI JSON path. Defaults to gold_roi_ch<channel>.json next to this "
            "script. In normal mode the ROI limits inference to that region."
        ),
    )
    parser.add_argument(
        "--require-roi",
        action="store_true",
        help="In normal mode, exit if the ROI file is missing instead of "
        "running full-frame.",
    )
    parser.add_argument(
        "--stream-type",
        choices=("main", "sub"),
        default="sub",
        help="Used by NVR channel 14; static cameras always use /ch01.",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--mask-threshold", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--half",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use FP16 inference where supported.",
    )
    parser.add_argument("--display-width", type=int, default=1600)
    parser.add_argument("--display-height", type=int, default=1000)
    parser.add_argument(
        "--area-window-seconds",
        type=float,
        default=AREA_AVERAGE_WINDOW_SECONDS,
        help="Sliding window used to average SEG/SEM pixel counts (default 5s).",
    )
    parser.add_argument(
        "--steal-compare-seconds",
        type=float,
        default=STEAL_COMPARE_SECONDS,
        help="Amortized STATIC/SETTLING duration before steal compare (default 5s).",
    )
    parser.add_argument(
        "--steal-area-delta",
        type=float,
        default=STEAL_AREA_DELTA_PX,
        help="SEG area difference (px) that triggers a steal alert.",
    )
    parser.add_argument(
        "--steal-instance-delta",
        type=int,
        default=STEAL_INSTANCE_DELTA,
        help="SEG instance-count difference that triggers a steal alert.",
    )
    parser.add_argument(
        "--max-instance-px",
        type=int,
        default=MAX_INSTANCE_AREA_PX,
        help="Discard singular SEG instances larger than this many pixels.",
    )
    return parser


def validate_numeric_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf must be in [0, 1]")
    if not 0.0 <= args.iou <= 1.0:
        raise ValueError("--iou must be in [0, 1]")
    if not 0.0 <= args.mask_threshold <= 1.0:
        raise ValueError("--mask-threshold must be in [0, 1]")
    if args.area_window_seconds <= 0.0:
        raise ValueError("--area-window-seconds must be positive")
    if args.steal_compare_seconds <= 0.0:
        raise ValueError("--steal-compare-seconds must be positive")
    if args.steal_area_delta < 0.0:
        raise ValueError("--steal-area-delta must be >= 0")
    if args.steal_instance_delta < 1:
        raise ValueError("--steal-instance-delta must be >= 1")
    if args.max_instance_px <= 0:
        raise ValueError("--max-instance-px must be positive")


def main() -> None:
    args = build_parser().parse_args()
    validate_numeric_args(args)
    camera = resolve_new_camera(args.channel)
    username, password = credentials_for(camera)
    rtsp_url = build_rtsp_url(
        camera,
        username,
        password,
        args.stream_type,
    )
    roi_path = (
        args.roi_file.expanduser()
        if args.roi_file is not None
        else default_roi_path(camera.channel)
    )

    print(
        f"[CAMERA] new profile | channel={camera.channel} | "
        f"host={camera.host} | style={camera.style} | "
        f"stream={args.stream_type}"
    )

    if args.setup_roi:
        print(f"[ROI] Editing {roi_path}")
        run_roi_setup(args, camera, rtsp_url, roi_path)
        return

    if args.seg_model is None and args.model is not None:
        args.seg_model = args.model
        print("[WARN] --model is deprecated; use --seg-model.")

    if args.seg_mode is None:
        raise SystemExit(
            "Pass --seg-mode or --no-seg-mode explicitly."
        )
    if args.sem_mode is None:
        raise SystemExit(
            "Pass --sem-mode or --no-sem-mode explicitly."
        )
    if not args.seg_mode and not args.sem_mode:
        raise SystemExit(
            "At least one of --seg-mode or --sem-mode must be enabled."
        )
    if args.seg_mode and args.seg_model is None:
        raise SystemExit(
            "--seg-mode requires --seg-model <checkpoint>."
        )
    if args.sem_mode and args.sem_model is None:
        raise SystemExit(
            "--sem-mode requires --sem-model <checkpoint>."
        )

    seg_path = (
        resolve_checkpoint(args.seg_model, "Instance-seg")
        if args.seg_mode
        else None
    )
    sem_path = (
        resolve_checkpoint(args.sem_model, "Semantic")
        if args.sem_mode
        else None
    )

    roi_norm = load_roi_norm(roi_path)
    if roi_norm is None:
        if args.require_roi:
            raise SystemExit(
                f"[ROI] Required ROI not found at {roi_path}. "
                f"Run with --setup-roi first."
            )
        print(f"[ROI] No ROI at {roi_path}; running full-frame inference.")
    else:
        print(f"[ROI] Loaded {len(roi_norm)}-point ROI from {roi_path}")

    if seg_path is not None:
        print(f"[SEG] red overlay | {seg_path}")
    else:
        print("[SEG] disabled (--no-seg-mode)")
    if sem_path is not None:
        print(f"[SEM] blue overlay | {sem_path}")
    else:
        print("[SEM] disabled (--no-sem-mode)")
    print("[UI] Q / Esc: quit")

    seg_model = (
        YOLO(str(seg_path), task="segment") if seg_path is not None else None
    )
    sem_model = (
        YOLO(str(sem_path), task="semantic") if sem_path is not None else None
    )
    slot = LatestFrame()
    stop_event = threading.Event()
    capture_thread = threading.Thread(
        target=capture_worker,
        args=(slot, rtsp_url, stop_event),
        name=f"gold-rtsp-ch{camera.channel}",
        daemon=True,
    )
    capture_thread.start()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(
        WINDOW_NAME,
        min(args.display_width, 1280),
        min(args.display_height, 800),
    )

    roi_region = "ROI" if roi_norm is not None else "frame"
    last_sequence = -1
    last_render: Optional[np.ndarray] = None
    inference_fps = 0.0
    area_window = AreaWindow(window_seconds=float(args.area_window_seconds))
    motion_detector = RoiMotionDetector()
    steal_uses_seg = bool(args.seg_mode)
    steal_tracker = StealTracker(
        compare_seconds=float(args.steal_compare_seconds),
        area_delta_px=float(args.steal_area_delta),
        instance_delta=int(args.steal_instance_delta),
        alert_seconds=STEAL_ALERT_SECONDS,
        track_instances=steal_uses_seg,
        area_label="seg" if steal_uses_seg else "sem",
    )
    try:
        while True:
            frame, sequence, status = slot.snapshot()
            if frame is not None and sequence != last_sequence:
                height, width = frame.shape[:2]
                roi_pixels = (
                    roi_polygon_pixels(roi_norm, width, height)
                    if roi_norm is not None
                    else None
                )

                started = perf_counter()
                analysis = analyze_frame(
                    seg_model,
                    sem_model,
                    frame,
                    args,
                    roi_pixels,
                )
                rendered = analysis.rendered

                elapsed = max(perf_counter() - started, 1e-9)
                instant_fps = 1.0 / elapsed
                inference_fps = (
                    instant_fps
                    if inference_fps <= 0.0
                    else 0.85 * inference_fps + 0.15 * instant_fps
                )
                now = perf_counter()
                motion_active = motion_detector.update(frame, roi_pixels, now)
                steal_area_px = (
                    analysis.seg_area_px
                    if steal_uses_seg
                    else analysis.sem_area_px
                )
                steal_alert = steal_tracker.update(
                    now=now,
                    motion_active=motion_active,
                    area_px=steal_area_px,
                    instance_count=(
                        analysis.instance_count if steal_uses_seg else 0
                    ),
                )
                # HUD averages only while ROI is static; motion frames ignored.
                if not motion_active:
                    area_window.push(
                        now,
                        analysis.seg_area_px if args.seg_mode else 0,
                        analysis.sem_area_px if args.sem_mode else 0,
                    )
                avg_seg_px, avg_sem_px = area_window.averages(now)
                ref = max(analysis.reference_area_px, 1)
                seg_pct = 100.0 * avg_seg_px / ref
                sem_pct = 100.0 * avg_sem_px / ref

                if roi_pixels is not None:
                    draw_roi_outline(rendered, roi_pixels)

                hud_y = 35
                if args.seg_mode:
                    put_text(
                        rendered,
                        (
                            f"SEG(red) avg{args.area_window_seconds:g}s: "
                            f"{avg_seg_px:,.0f} px ({seg_pct:.3f}% {roi_region}) | "
                            f"n={analysis.instance_count}"
                            + (
                                f" | drop>={args.max_instance_px}px:"
                                f"{analysis.discarded_large}"
                                if analysis.discarded_large
                                else ""
                            )
                        ),
                        (20, hud_y),
                    )
                    hud_y += 35
                if args.sem_mode:
                    put_text(
                        rendered,
                        (
                            f"SEM(blue) avg{args.area_window_seconds:g}s: "
                            f"{avg_sem_px:,.0f} px ({sem_pct:.3f}% {roi_region})"
                        ),
                        (20, hud_y),
                    )
                    hud_y += 35
                put_text(
                    rendered,
                    (
                        f"CH {camera.channel} | {camera.style}/{args.stream_type} "
                        f"| {roi_region} | inference {inference_fps:.1f} FPS | {status}"
                    ),
                    (20, hud_y),
                    scale=0.58,
                )
                hud_y += 35
                phase_color = (
                    (40, 220, 40)
                    if steal_tracker.phase == "STATIC"
                    else (
                        (40, 180, 255)
                        if steal_tracker.phase == "DYNAMIC"
                        else (0, 220, 255)
                    )
                )
                put_text(
                    rendered,
                    (
                        f"{steal_tracker.status_line(now)} | "
                        f"motion={motion_detector.last_ratio:.4f}"
                        f"{' ACTIVE' if motion_active else ''}"
                    ),
                    (20, hud_y),
                    scale=0.55,
                    color=phase_color,
                )
                if steal_alert is not None:
                    put_text_corner(
                        rendered,
                        steal_alert.message,
                        corner="br",
                        scale=0.58,
                        color=(40, 40, 255),
                    )
                last_render = rendered
                last_sequence = sequence

            if last_render is None:
                display = status_frame(
                    status,
                    camera.channel,
                    min(args.display_width, 1280),
                    min(args.display_height, 720),
                )
            else:
                display = last_render.copy()
                if status != "connected":
                    put_text(
                        display,
                        f"Stream: {status}",
                        (20, display.shape[0] - 25),
                        scale=0.62,
                    )

            cv2.imshow(
                WINDOW_NAME,
                fit_for_display(
                    display,
                    args.display_width,
                    args.display_height,
                ),
            )
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            if sequence == last_sequence:
                time.sleep(0.005)
    finally:
        stop_event.set()
        capture_thread.join(timeout=5.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
