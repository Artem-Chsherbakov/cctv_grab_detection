#!/usr/bin/env python3
"""Live 68-point face landmark viewer using PyTorch CUDA.

No expression classes, gaze score, face recognition, or identity storage.

Controls:
  Q / Esc  quit
  M        mirror on/off
  P        points on/off
  L        contour lines on/off
  B        landmark bounding box on/off
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from dataclasses import dataclass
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
    tuple(range(0, 17)),    # jaw
    tuple(range(17, 22)),   # eyebrow
    tuple(range(22, 27)),   # eyebrow
    tuple(range(27, 31)),   # nose bridge
    tuple(range(30, 36)),   # nose base
)

CLOSED_CONTOURS = (
    tuple(range(36, 42)),   # eye
    tuple(range(42, 48)),   # eye
    tuple(range(48, 60)),   # outer mouth
    tuple(range(60, 68)),   # inner mouth
)


@dataclass
class CameraResult:
    cap: cv2.VideoCapture
    backend_name: str
    first_frame: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw live facial landmarks with a CUDA model."
    )
    parser.add_argument("--camera", type=int, default=0)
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
        # Real CUDA operation: this catches a CPU-only or broken installation.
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


def draw_landmark_map(
    image: np.ndarray,
    faces: list[np.ndarray],
    show_points: bool,
    show_lines: bool,
    show_box: bool,
) -> None:
    for face_number, face in enumerate(faces, start=1):
        points = np.rint(face).astype(np.int32)

        if show_lines:
            for contour in OPEN_CONTOURS:
                poly = points[list(contour)].reshape((-1, 1, 2))
                cv2.polylines(image, [poly], False, (0, 220, 255), 1, cv2.LINE_AA)
            for contour in CLOSED_CONTOURS:
                poly = points[list(contour)].reshape((-1, 1, 2))
                cv2.polylines(image, [poly], True, (0, 220, 255), 1, cv2.LINE_AA)

        if show_points:
            for index, (x, y) in enumerate(points):
                cv2.circle(image, (int(x), int(y)), 2, (0, 255, 0), -1, cv2.LINE_AA)
                if index % 5 == 0:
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
                (255, 180, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                f"face {face_number}",
                (int(x1 - pad_x), max(18, int(y1 - pad_y - 5))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 180, 0),
                1,
                cv2.LINE_AA,
            )


def draw_hud(
    image: np.ndarray,
    backend: str,
    detector: str,
    device: str,
    face_count: int,
    fps: float,
    inference_ms: float,
) -> None:
    processor = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    lines = [
        f"CAMERA OK | backend: {backend}",
        f"2D FAN | detector: {detector} | processor: {processor}",
        f"faces: {face_count} | display FPS: {fps:.1f} | inference: {inference_ms:.1f} ms",
        "Q/Esc quit | M mirror | P points | L lines | B box",
    ]

    overlay = image.copy()
    cv2.rectangle(overlay, (8, 8), (min(980, image.shape[1] - 8), 112), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.58, image, 0.42, 0.0, image)
    for row, text in enumerate(lines):
        cv2.putText(
            image,
            text,
            (18, 31 + row * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def main() -> int:
    args = parse_args()
    if args.infer_every < 1:
        raise ValueError("--infer-every must be at least 1")

    # Camera is validated before loading the model.
    camera = open_camera(args)
    device = choose_device(args.allow_cpu)
    model = create_model(device, args.detector)

    cap = camera.cap
    pending_frame: Optional[np.ndarray] = camera.first_frame
    mirror = not args.no_mirror
    show_points = True
    show_lines = True
    show_box = True
    latest_faces: list[np.ndarray] = []
    inference_ms = 0.0
    frame_index = 0
    failures = 0
    last_time = time.perf_counter()
    fps_ema = 0.0
    window = "CUDA Face Landmark Map"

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

            # The preview is always a copy of the actual camera frame.
            display = frame.copy()

            if frame_index % args.infer_every == 0:
                started = time.perf_counter()
                latest_faces = infer(model, frame, args.infer_max_side)
                if device == "cuda":
                    torch.cuda.synchronize()
                inference_ms = (time.perf_counter() - started) * 1000.0

            draw_landmark_map(
                display,
                latest_faces,
                show_points,
                show_lines,
                show_box,
            )

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_time, 1e-6)
            last_time = now
            fps_ema = instant_fps if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * instant_fps

            draw_hud(
                display,
                camera.backend_name,
                args.detector,
                device,
                len(latest_faces),
                fps_ema,
                inference_ms,
            )

            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("m"), ord("M")):
                mirror = not mirror
                latest_faces = []
            elif key in (ord("p"), ord("P")):
                show_points = not show_points
            elif key in (ord("l"), ord("L")):
                show_lines = not show_lines
            elif key in (ord("b"), ord("B")):
                show_box = not show_box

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
