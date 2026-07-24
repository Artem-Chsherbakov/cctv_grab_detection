#!/usr/bin/env python3
"""
Environment audit for the integrated workstation-security pipeline and its
planned Flask web UI.

This script is intentionally standalone and does not import the large pipeline
module itself. It parses the pipeline file, checks Python packages and runtime
capabilities, and reports PASS/WARN/FAIL without printing secret values.

Example:
    python verify_flask_ui_env.py \
        --script integrated_workstation_security_max_effort.py \
        --input-profile new \
        --host 127.0.0.1 \
        --port 8080 \
        --require-tensorrt
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.metadata
import os
import platform
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional


class Audit:
    def __init__(self) -> None:
        self.failures = 0
        self.warnings = 0

    def pass_(self, message: str) -> None:
        print(f"[PASS] {message}")

    def warn(self, message: str) -> None:
        self.warnings += 1
        print(f"[WARN] {message}")

    def fail(self, message: str) -> None:
        self.failures += 1
        print(f"[FAIL] {message}")

    def info(self, message: str) -> None:
        print(f"[INFO] {message}")


def distribution_version(*names: str) -> Optional[str]:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def import_check(
    audit: Audit,
    module_name: str,
    *,
    required: bool,
    distribution_names: tuple[str, ...] = (),
    description: str = "",
):
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        text = f"{module_name} import failed: {type(exc).__name__}: {exc}"
        if required:
            audit.fail(text)
        else:
            audit.warn(text)
        return None

    version = (
        distribution_version(*distribution_names)
        if distribution_names
        else getattr(module, "__version__", None)
    )
    suffix = f" {version}" if version else ""
    label = description or module_name
    audit.pass_(f"{label} imports successfully{suffix}")
    return module


def check_python(audit: Audit) -> None:
    audit.info(f"Executable: {sys.executable}")
    audit.info(f"Python: {platform.python_version()} ({platform.python_implementation()})")
    audit.info(f"Platform: {platform.platform()}")
    if sys.version_info >= (3, 9):
        audit.pass_("Python is new enough for Flask 3.1")
    else:
        audit.fail("Python 3.9+ is required for Flask 3.1")


def check_script(audit: Audit, script_path: Path) -> Optional[Path]:
    if not script_path.is_file():
        audit.fail(f"Pipeline script not found: {script_path}")
        return None

    try:
        source = script_path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(script_path))
    except Exception as exc:
        audit.fail(f"Pipeline script cannot be parsed: {type(exc).__name__}: {exc}")
        return None

    audit.pass_(f"Pipeline script parses successfully: {script_path.resolve()}")
    repo_root = script_path.resolve().parents[1]
    audit.info(f"Derived REPO_ROOT (matching the pipeline): {repo_root}")
    common_models = repo_root / "common_models"
    if common_models.is_dir():
        audit.pass_(f"common_models directory exists: {common_models}")
    else:
        audit.warn(f"common_models directory is absent: {common_models}")

    model_dirs = {
        "pose": common_models / "pose",
        "hard-hat": common_models / "hard_hat",
        "symbol": common_models / "symbols",
        "gold instance-seg": common_models / "gold_seg",
        "gold semantic": common_models / "gold_sem",
    }
    for label, directory in model_dirs.items():
        if directory.is_dir():
            engines = list(directory.rglob("*.engine"))
            checkpoints = list(directory.glob("*.pt"))
            audit.info(
                f"{label} models: {len(checkpoints)} .pt, {len(engines)} .engine "
                f"under {directory}"
            )
        else:
            audit.warn(f"{label} model directory is absent: {directory}")
    return repo_root


def check_packages(
    audit: Audit,
    *,
    require_torchreid: bool,
    require_tensorrt: bool,
) -> dict[str, object]:
    modules: dict[str, object] = {}
    modules["numpy"] = import_check(
        audit, "numpy", required=True, distribution_names=("numpy",)
    )
    modules["cv2"] = import_check(
        audit,
        "cv2",
        required=True,
        distribution_names=(
            "opencv-python",
            "opencv-contrib-python",
            "opencv-python-headless",
            "opencv-contrib-python-headless",
        ),
        description="OpenCV",
    )
    modules["torch"] = import_check(
        audit, "torch", required=True, distribution_names=("torch",), description="PyTorch"
    )
    modules["ultralytics"] = import_check(
        audit,
        "ultralytics",
        required=True,
        distribution_names=("ultralytics",),
        description="Ultralytics",
    )
    modules["scipy"] = import_check(
        audit,
        "scipy",
        required=False,
        distribution_names=("scipy",),
        description="SciPy (optional; script has greedy fallback)",
    )
    modules["flask"] = import_check(
        audit,
        "flask",
        required=True,
        distribution_names=("Flask",),
        description="Flask web UI",
    )
    modules["waitress"] = import_check(
        audit,
        "waitress",
        required=False,
        distribution_names=("waitress",),
        description="Waitress single-process WSGI server",
    )
    modules["torchreid"] = import_check(
        audit,
        "torchreid",
        required=require_torchreid,
        distribution_names=("torchreid", "deep-person-reid"),
        description="Torchreid / deep-person-reid",
    )
    modules["tensorrt"] = import_check(
        audit,
        "tensorrt",
        required=require_tensorrt,
        distribution_names=("tensorrt",),
        description="TensorRT Python runtime",
    )
    return modules


def check_opencv(audit: Audit, cv2_module) -> None:
    if cv2_module is None:
        return

    try:
        build = cv2_module.getBuildInformation()
    except Exception as exc:
        audit.warn(f"Could not inspect OpenCV build information: {exc}")
        return

    gui_line = next(
        (line.strip() for line in build.splitlines() if line.strip().startswith("GUI:")),
        "GUI: unknown",
    )
    ffmpeg_line = next(
        (line.strip() for line in build.splitlines() if line.strip().startswith("FFMPEG:")),
        "FFMPEG: unknown",
    )
    audit.info(f"OpenCV {gui_line}")
    audit.info(f"OpenCV {ffmpeg_line}")

    if "YES" in ffmpeg_line.upper():
        audit.pass_("OpenCV has FFmpeg support for RTSP/video I/O")
    else:
        audit.fail("OpenCV does not report FFmpeg support; RTSP capture may fail")

    try:
        import numpy as np

        image = np.zeros((32, 32, 3), dtype=np.uint8)
        ok, encoded = cv2_module.imencode(".jpg", image)
        if ok and encoded is not None and len(encoded) > 0:
            audit.pass_("OpenCV JPEG encoding works for MJPEG streaming")
        else:
            audit.fail("OpenCV JPEG encoding failed")
    except Exception as exc:
        audit.fail(f"OpenCV JPEG encoding test failed: {exc}")

    installed_opencv = []
    for dist_name in (
        "opencv-python",
        "opencv-contrib-python",
        "opencv-python-headless",
        "opencv-contrib-python-headless",
    ):
        version = distribution_version(dist_name)
        if version:
            installed_opencv.append(f"{dist_name}=={version}")
    if len(installed_opencv) > 1:
        audit.warn(
            "Multiple OpenCV distributions are installed, which can overwrite "
            f"each other: {', '.join(installed_opencv)}"
        )
    elif installed_opencv:
        audit.pass_(f"Single OpenCV distribution detected: {installed_opencv[0]}")


def check_torch(audit: Audit, torch_module) -> None:
    if torch_module is None:
        return

    audit.info(f"PyTorch CUDA build: {getattr(torch_module.version, 'cuda', None)}")
    try:
        available = bool(torch_module.cuda.is_available())
    except Exception as exc:
        audit.fail(f"torch.cuda.is_available() failed: {exc}")
        return

    if not available:
        audit.fail("CUDA is unavailable to PyTorch; the current pipeline will fall back to CPU")
        return

    audit.pass_("CUDA is available to PyTorch")
    try:
        count = torch_module.cuda.device_count()
        audit.info(f"CUDA device count: {count}")
        for index in range(count):
            props = torch_module.cuda.get_device_properties(index)
            gib = props.total_memory / (1024 ** 3)
            audit.info(
                f"GPU {index}: {props.name}; compute capability "
                f"{props.major}.{props.minor}; VRAM {gib:.2f} GiB"
            )
        tensor = torch_module.zeros((1,), device="cuda")
        _ = tensor + 1
        torch_module.cuda.synchronize()
        audit.pass_("A minimal CUDA tensor operation succeeds")
    except Exception as exc:
        audit.fail(f"CUDA smoke test failed: {type(exc).__name__}: {exc}")


def check_environment_variables(audit: Audit, input_profile: str) -> None:
    def present(name: str) -> bool:
        return bool(os.environ.get(name))

    if input_profile in {"tvt", "new"}:
        for name in ("CAMERA_LOGIN", "CAMERA_PASSWORD"):
            if present(name):
                audit.pass_(f"{name} is set")
            else:
                audit.fail(f"{name} is not set")
    if input_profile in {"new", "stat"}:
        for name in ("STATIC_CAMERA_LOGIN", "STATIC_CAMERA_PASSWORD"):
            if present(name):
                audit.pass_(f"{name} is set")
            else:
                audit.warn(
                    f"{name} is not set; this is acceptable only if static cameras "
                    "allow empty credentials"
                )


def check_port(audit: Audit, host: str, port: int) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
    except OSError as exc:
        audit.fail(f"Cannot bind web UI to {host}:{port}: {exc}")
    else:
        audit.pass_(f"Web UI port is available: {host}:{port}")
    finally:
        sock.close()


def check_pip_consistency(audit: Audit) -> None:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "check"],
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except Exception as exc:
        audit.warn(f"Could not run pip check: {exc}")
        return

    output = (result.stdout + result.stderr).strip()
    if result.returncode == 0:
        audit.pass_("pip check reports no broken package requirements")
    else:
        audit.fail(f"pip check found dependency problems:\n{output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--script",
        type=Path,
        required=True,
        help="Path to the integrated security pipeline script.",
    )
    parser.add_argument(
        "--input-profile",
        choices=("tvt", "new", "stat"),
        default="new",
        help="Camera profile whose credential variables should be checked.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--require-torchreid",
        action="store_true",
        help="Treat torchreid as mandatory (only needed when HELMET_REID is disabled).",
    )
    parser.add_argument(
        "--require-tensorrt",
        action="store_true",
        help="Treat the TensorRT Python runtime as mandatory for .engine models.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audit = Audit()

    print("=== Python and platform ===")
    check_python(audit)

    print("\n=== Pipeline file and model layout ===")
    check_script(audit, args.script)

    print("\n=== Python packages ===")
    modules = check_packages(
        audit,
        require_torchreid=args.require_torchreid,
        require_tensorrt=args.require_tensorrt,
    )

    print("\n=== OpenCV runtime ===")
    check_opencv(audit, modules.get("cv2"))

    print("\n=== CUDA runtime ===")
    check_torch(audit, modules.get("torch"))

    print("\n=== Camera credential environment ===")
    check_environment_variables(audit, args.input_profile)

    print("\n=== Web server socket ===")
    check_port(audit, args.host, args.port)

    print("\n=== Installed-package consistency ===")
    check_pip_consistency(audit)

    print("\n=== Summary ===")
    print(f"Failures: {audit.failures}")
    print(f"Warnings: {audit.warnings}")
    if audit.failures:
        print("RESULT: NOT READY")
        return 1
    if audit.warnings:
        print("RESULT: READY WITH WARNINGS")
        return 0
    print("RESULT: READY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
