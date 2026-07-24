#!/usr/bin/env python3
"""
Integrated multi-camera workstation security pipeline.

Overview cameras run pose -> helmet -> symbol-code identity inference.
Each workstation camera runs its own ROI motion + gold-mask worker. Global
workstation IDs join arbitrary overview polygons to exactly one workstation
camera. Suspicious pose candidates become actionable only through a workstation
steal incident, and incident refutation reverses every status caused by it.

The explicit site topology is configured in NEW_OVERVIEW_CHANNELS and
NEW_WORKSTATION_CHANNEL_BY_ID below.
"""

# pose and symbol models are required for overview views; hat detection is optional.


from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import re
import shutil
import sys
import threading
import traceback
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import Callable, Optional
from urllib.parse import quote

# Must be configured before importing cv2.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;3000000",
)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
print("[PYTHON]", sys.executable)
print("[CV2 FILE]", cv2.__file__)
print("[CV2 VERSION]", cv2.__version__)

for line in cv2.getBuildInformation().splitlines():
    if "GUI:" in line:
        print("[CV2 GUI]", line.strip())
import numpy as np
import torch
from ultralytics import YOLO

from pipeline_web_ui import (
    LocalFlaskServer,
    RuntimeUiFlags,
    UiEventBus,
    WebUiBridge,
)

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # Optional dependency; a deterministic greedy fallback is used.
    linear_sum_assignment = None


'''
Model checkpoints are resolved by filename under ../common_models/:
  pose     -> common_models/pose/<name>
  hard hat -> common_models/hard_hat/<name>
  symbols  -> common_models/symbols/<name>

Pose weights are downloaded into common_models/pose/ when missing.
Hat/symbol weights must already exist there; otherwise available files are listed
and the process exits.




# source zones markup (choose profile with --input)
#   python helmet_reid_optimized.py --input tvt --setup-source-zones --setup-channel 14
#   python helmet_reid_optimized.py --input new --setup-source-zones --setup-channel 1
#   python helmet_reid_optimized.py --input stat --setup-source-zones --setup-channel 1

# max effort mode

    python integrated_workstation_security_max_effort.py   --input new   --mode inference   --stream-type main   --model yolo11n-pose.engine   --secondary-inference-mode static   --symbol-preprocessing clahe   --symbol-conf 0.40   --imgsz 896   --hats-step   --detector-workers 5   --detector-batch-size 1   --frame-queue-size 1   --batch-gather-ms 0   --max-effort   --helmet-head-max-distance 0.10   --symbol-min-detections 6   --symbol-min-frames 3   --symbol-min-winner-share 0.64   --symbol-min-vote-margin 0.20   --no-gold-seg   --gold-sem   --gold-sem-model ../common_models/gold_sem/engines/yolo26n-sem_gold_0p6838.engine   --gold-imgsz 1280   --gold-device 0   --gold-half   --workstation-static-seconds 3   --workstation-static-samples 200

# webui:

    # yolo11n-pose.engine
    python integrated_workstation_security_webui_corrected.py   --input new   --mode inference   --stream-type main   --model ../common_models/pose/engines/yolo11n-pose.engine   --secondary-inference-mode static   --symbol-preprocessing clahe   --symbol-conf 0.40   --imgsz 896   --hats-step   --detector-workers 5   --detector-batch-size 1   --frame-queue-size 1   --batch-gather-ms 0   --max-effort   --helmet-head-max-distance 0.10   --symbol-min-detections 6   --symbol-min-frames 3   --symbol-min-winner-share 0.64   --symbol-min-vote-margin 0.20   --no-gold-seg   --gold-sem   --gold-seg-model ../common_models/gold_seg/engines/yolo26l-seg_gold_0p1825.engine   --gold-sem-model ../common_models/gold_sem/engines/yolo26n-sem_gold_0p6838.engine   --gold-imgsz 1280   --gold-device 0   --gold-half   --workstation-static-seconds 3   --workstation-static-samples 200  --web-host 0.0.0.0 --web-port 8080

    # yolo11x-pose.engine
    python integrated_workstation_security_webui_corrected.py   --input new   --mode inference   --stream-type main   --model ../common_models/pose/engines/yolo11x-pose.engine   --secondary-inference-mode static   --symbol-preprocessing clahe   --symbol-conf 0.40   --imgsz 992   --hats-step   --detector-workers 5   --detector-batch-size 1   --frame-queue-size 1   --batch-gather-ms 0   --max-effort   --helmet-head-max-distance 0.10   --symbol-min-detections 6   --symbol-min-frames 3   --symbol-min-winner-share 0.64   --symbol-min-vote-margin 0.20   --no-gold-seg   --gold-sem   --gold-seg-model ../common_models/gold_seg/engines/yolo26l-seg_gold_0p1825.engine   --gold-sem-model ../common_models/gold_sem/engines/yolo26n-sem_gold_0p6838.engine   --gold-imgsz 1280   --gold-device 0   --gold-half   --workstation-static-seconds 3   --workstation-static-samples 200  --web-host 0.0.0.0 --web-port 8080
    


# Skip the hat detector: crop a heuristic head zone and feed it to symbols.
python general_view_pipeline.py \
  --model yolo11m-pose.pt \
  --symbol-model yolo26n_sym_clahe_0p6293.pt \
  --symbol-preprocessing clahe \
  --no-hats-step \
  --symbol-conf 0.25 \
  --imgsz 896 \
  --detector-workers 1 \
  --detector-batch-size 1 \
  --frame-queue-size 1 \
  --no-explicit-cuda-streams


# Disable the third stage by omitting --symbol-model.
# Use --symbol-preprocessing none for an RGB-trained symbol model.

python general_view_pipeline.py \
  --model yolo11x-pose.pt \
  --hat-model yolo26n_head_hat.pt \
  --symbol-model yolo26n_sym_clahe_0p6293.pt \
  --symbol-preprocessing clahe \
  --symbol-conf 0.25 \
  --imgsz 960 \
  --batch-gather-ms 0 \
  --detector-batch-size 4 \
  --detector-workers 1 \
  --frame-queue-size 1 \
  --no-explicit-cuda-streams \
  --symbol-min-detections 6 \
  --symbol-min-frames 3 \
  --symbol-min-winner-share 0.64 \
  --symbol-min-vote-margin 0.20


'''




# =============================================================================
# Configuration
# =============================================================================
#
# Camera input profiles are selected with --input {tvt,new,stat}:
#   tvt  -> existing multicam NVR at 192.168.3.11 (query-style RTSP)
#   new  -> hybrid: five static cams 192.168.1.86-90 + TVT channel 13
#   stat -> single static camera at 192.168.1.89 (/ch01 RTSP)
#
# Zone markup uses the same --input so each profile keeps its own zone files.


def _peek_input_mode(default: str = "tvt") -> str:
    argv = sys.argv[1:]
    for index, token in enumerate(argv):
        if token == "--input" and index + 1 < len(argv):
            return argv[index + 1].strip().lower()
        if token.startswith("--input="):
            return token.split("=", 1)[1].strip().lower()
    return default


INPUT_MODE = _peek_input_mode()
if INPUT_MODE not in {"tvt", "new", "stat"}:
    raise SystemExit(f"Unsupported --input {INPUT_MODE!r}; expected tvt, new, or stat")

# TVT (legacy multicam NVR) channel indexing. Subset TVT_CHANNELS to render fewer.
TVT_SINGLE_CHANNEL = True
#TVT_CHANNELS = [13, 14]
#TVT_CHANNELS = [5, 6, 7, 8, 9, 10, 11, 13, 14, 15]
#TVT_CHANNELS = [10, 11, 14, 15]
if TVT_SINGLE_CHANNEL:
    #TVT_CHANNELS = [1]
    TVT_CHANNELS = [10, 11, 14, 15, 9]
    #TVT_CHANNELS = [14]
else:
    #TVT_CHANNELS = [10, 11, 14, 15]
    TVT_CHANNELS = [5, 6, 7, 8, 9, 10, 11, 13, 14, 15]
TVT_HOST = "192.168.3.11"
TVT_HANDOVER_ZONES_PATH = Path("handover_zones_tvt.json")
TVT_SOURCE_ZONES_PATH = Path("production_source_zones_tvt.json")
TVT_EXIT_ZONES_PATH = Path("thief_exit_zones_tvt.json")

# NEW hybrid site: logical channel IDs 1..5 map to static hosts .86-.90;
# channel 13 is the TVT NVR camera. Subset NEW_CHANNELS to render fewer.
NEW_CHANNELS = [1, 2, 3, 5, 14]  # overview cameras only; workstation cameras are mapped separately below
NEW_STATIC_CHANNEL_HOSTS = {
    1: "192.168.3.226",
    2: "192.168.3.228",
    3: "192.168.1.88",
    4: "192.168.1.89",
    5: "192.168.1.90",
}
NEW_TVT_CHANNEL = 14
NEW_HANDOVER_ZONES_PATH = Path("handover_zones_new.json")
NEW_SOURCE_ZONES_PATH = Path("production_source_zones_new.json")
NEW_EXIT_ZONES_PATH = Path("thief_exit_zones_new.json")

# STAT single static camera.
STAT_CHANNELS = [1]
STAT_HOST = "192.168.1.89"
STAT_HANDOVER_ZONES_PATH = Path("handover_zones_stat.json")
STAT_SOURCE_ZONES_PATH = Path("production_source_zones_stat.json")
STAT_EXIT_ZONES_PATH = Path("thief_exit_zones_stat.json")

RTSP_PORT = 554
DEFAULT_STREAM_TYPE = "sub"

# Active runtime camera topology (filled from --input below).
CHANNEL_HOSTS: dict[int, str] = {}
CHANNEL_URL_STYLES: dict[int, str] = {}  # "nvr" | "static"
CHANNEL_AUTH: dict[int, tuple[str, str]] = {}

if INPUT_MODE == "tvt":
    CHANNELS = list(TVT_CHANNELS)
    HOST = TVT_HOST
    CHANNEL_HOSTS = {channel: TVT_HOST for channel in CHANNELS}
    CHANNEL_URL_STYLES = {channel: "nvr" for channel in CHANNELS}
    SINGLE_CHANNEL = TVT_SINGLE_CHANNEL
    STATIC_CAM = False
    HANDOVER_ZONES_PATH = TVT_HANDOVER_ZONES_PATH
    SOURCE_ZONES_PATH = TVT_SOURCE_ZONES_PATH
    EXIT_ZONES_PATH = TVT_EXIT_ZONES_PATH
elif INPUT_MODE == "new":
    CHANNELS = list(NEW_CHANNELS)
    HOST = NEW_STATIC_CHANNEL_HOSTS.get(CHANNELS[0], TVT_HOST)
    CHANNEL_HOSTS = {}
    CHANNEL_URL_STYLES = {}
    for channel in CHANNELS:
        if channel == NEW_TVT_CHANNEL:
            CHANNEL_HOSTS[channel] = TVT_HOST
            CHANNEL_URL_STYLES[channel] = "nvr"
        else:
            CHANNEL_HOSTS[channel] = NEW_STATIC_CHANNEL_HOSTS[channel]
            CHANNEL_URL_STYLES[channel] = "static"
    SINGLE_CHANNEL = True
    STATIC_CAM = False
    HANDOVER_ZONES_PATH = NEW_HANDOVER_ZONES_PATH
    SOURCE_ZONES_PATH = NEW_SOURCE_ZONES_PATH
    EXIT_ZONES_PATH = NEW_EXIT_ZONES_PATH
else:  # stat
    CHANNELS = list(STAT_CHANNELS)
    HOST = STAT_HOST
    CHANNEL_HOSTS = {channel: STAT_HOST for channel in CHANNELS}
    CHANNEL_URL_STYLES = {channel: "static" for channel in CHANNELS}
    SINGLE_CHANNEL = True
    STATIC_CAM = True
    HANDOVER_ZONES_PATH = STAT_HANDOVER_ZONES_PATH
    SOURCE_ZONES_PATH = STAT_SOURCE_ZONES_PATH
    EXIT_ZONES_PATH = STAT_EXIT_ZONES_PATH

DETECTOR_MODEL_PATH = "yolo11n-pose.engine"
PERSON_CLASS_ID = 0
POSE_KEYPOINT_THRESHOLD = 0.30
DRAW_POSE_SKELETON = False

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMON_MODELS_DIR = REPO_ROOT / "common_models"
POSE_MODELS_DIR = COMMON_MODELS_DIR / "pose"
HAT_MODELS_DIR = COMMON_MODELS_DIR / "hard_hat"
SYMBOL_MODELS_DIR = COMMON_MODELS_DIR / "symbols"
HAT_ENGINES_DIR = HAT_MODELS_DIR / "engines"
SYMBOL_ENGINES_DIR = SYMBOL_MODELS_DIR / "engines"


# -----------------------------------------------------------------------------
# Overview/workstation split (edit this section for the installation)
# -----------------------------------------------------------------------------
# Every overview channel owns one pose/helmet/symbol worker by default.  A global
# workstation ID may appear in polygons on several overview channels, but maps to
# at most one workstation camera here.  Use channel=None for overview-only IDs:
# they still render/associate on overview views, but get no ROI markup, no camera
# worker, and no feed tile in the mosaic.
NEW_OVERVIEW_CHANNELS = tuple(NEW_CHANNELS)
NEW_WORKSTATION_CHANNEL_BY_ID: dict[int, Optional[int]] = {
    1: 4,
    2: None,
    3: None,
    4: None,
    5: None,
    6: None,
    7: None,
    8: None,
    9: None,
    10: None,
    11: None,
    12: None,
}
TVT_WORKSTATION_CHANNEL_BY_ID: dict[int, Optional[int]] = {}
STAT_WORKSTATION_CHANNEL_BY_ID: dict[int, Optional[int]] = {}

if INPUT_MODE == "new":
    WORKSTATION_CHANNEL_BY_ID: dict[int, Optional[int]] = dict(NEW_WORKSTATION_CHANNEL_BY_ID)
elif INPUT_MODE == "tvt":
    WORKSTATION_CHANNEL_BY_ID = dict(TVT_WORKSTATION_CHANNEL_BY_ID)
else:
    WORKSTATION_CHANNEL_BY_ID = dict(STAT_WORKSTATION_CHANNEL_BY_ID)

# Linked (camera-backed) workstations only. Overview-only IDs keep a None channel.
LINKED_WORKSTATION_CHANNEL_BY_ID: dict[int, int] = {
    workstation_id: channel
    for workstation_id, channel in WORKSTATION_CHANNEL_BY_ID.items()
    if channel is not None
}
if len(set(LINKED_WORKSTATION_CHANNEL_BY_ID.values())) != len(LINKED_WORKSTATION_CHANNEL_BY_ID):
    raise SystemExit("Each linked workstation ID must map to a distinct workstation channel")
if set(CHANNELS).intersection(LINKED_WORKSTATION_CHANNEL_BY_ID.values()):
    raise SystemExit(
        "Overview and workstation channel sets must be disjoint. Edit NEW_CHANNELS "
        "and NEW_WORKSTATION_CHANNEL_BY_ID."
    )


def workstation_has_feed(workstation_id: int) -> bool:
    return workstation_id in LINKED_WORKSTATION_CHANNEL_BY_ID


def workstation_feed_channel(workstation_id: int) -> Optional[int]:
    return LINKED_WORKSTATION_CHANNEL_BY_ID.get(workstation_id)

WORKSTATION_ZONES_PATH = Path(f"overview_workstation_zones_{INPUT_MODE}.json")
WORKSTATION_ROIS_PATH = Path(f"workstation_rois_{INPUT_MODE}.json")
WORKSTATION_EVENT_SNAPSHOT_DIR = Path("workstation_event_snapshots")

GOLD_SEG_MODELS_DIR = COMMON_MODELS_DIR / "gold_seg"
GOLD_SEM_MODELS_DIR = COMMON_MODELS_DIR / "gold_sem"
DEFAULT_GOLD_SEG_MODEL_NAME = "yolo26n-seg_gold_0p0989.pt"
DEFAULT_GOLD_SEM_MODEL_NAME = ""

# Broad overview association gate.  Distance is measured from the nearest useful
# person anchor (palms, wrists, torso centre, bbox centre) to the workstation
# polygon and normalized by torso length.  ~1.35 torso lengths is roughly a full
# arm plus a generous perspective/pose margin.
WORKSTATION_ASSOCIATION_MAX_TORSO_DISTANCE = 1.35
WORKSTATION_ASSOCIATION_CHANNEL_TTL_SECONDS = 1.75
WORKSTATION_ASSOCIATION_HOLD_SECONDS = 1.25

# Workstation-mask state machine.  A static snapshot is not publishable until it
# contains both three seconds and 200 independent mask evaluations.
WORKSTATION_STATIC_MIN_SECONDS = 1.5
WORKSTATION_STATIC_MIN_MASK_EVALS = 100
# Workstation steal cycle (STATIC -> DYNAMIC -> SETTLING):
# - STATIC accumulates one uninterrupted-period mean for as long as the scene
#   remains still.
# - DYNAMIC freezes that static reference and admits no reference samples.
# - Every motion stop starts a fresh SETTLING accumulator. If motion resumes,
#   only that settling accumulator is discarded; the frozen static reference
#   survives unchanged and another settling attempt begins after motion stops.
# - A completed settling compares its mean directly with the frozen static mean.
#   Only WORKSTATION_AREA_DROP_PX is used as the steal decision threshold.
# - A clear completed settling discards every period accumulator and starts a
#   brand-new STATIC period. A steal preserves the compared evidence while the
#   incident remains active.
WORKSTATION_SETTLING_SECONDS = 1.5
WORKSTATION_SLIDING_WINDOW_SECONDS = 1.0  # short sliding mean shown in UI
WORKSTATION_WINDOW_MEAN_SECONDS = 2.0  # longer sliding mean shown in UI
WORKSTATION_LAST_SETTLE_RESULT_SHOW_SECONDS = 2.0
WORKSTATION_AREA_DROP_PX = 25.0
WORKSTATION_MOTION_PIXEL_THRESHOLD = 18
WORKSTATION_MOTION_ACTIVE_RATIO = 0.008
WORKSTATION_MOTION_HOLD_SECONDS = 0.75
WORKSTATION_MAX_INSTANCE_AREA_PX = 5000
WORKSTATION_MASK_THRESHOLD = 0.50
# Reject semantic masks that cover at least 30% of the configured ROI. Such
# near-solid masks are treated as invalid inference samples, are not rendered,
# and are not admitted to any current/static/settling mean.
WORKSTATION_SEM_MAX_ROI_FRACTION = 0.30
WORKSTATION_REFUTE_FLASH_SECONDS = 1.0
WORKSTATION_STEAL_FLASH_SECONDS = 1.0
WORKSTATION_SECURITY_POSE_COOLDOWN_SECONDS = 1.0

STATUS_NEUTRAL = "neutral"
STATUS_SUSPECT = "suspect"
STATUS_THIEF = "thief"
STATUS_LABEL_COLORS = {
    STATUS_NEUTRAL: (0, 255, 255),
    STATUS_SUSPECT: (0, 165, 255),
    STATUS_THIEF: (0, 0, 255),
}

class RuntimeResetController:
    """Coordinate a live full-state reset across overview and workstation threads."""

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.RLock())
        self._generation = 0
        self._acks: dict[str, int] = {}

    def current(self) -> int:
        with self._condition:
            return self._generation

    def request(self) -> int:
        with self._condition:
            self._generation += 1
            self._acks.clear()
            self._condition.notify_all()
            return self._generation

    def acknowledge(self, worker: str, generation: int) -> None:
        with self._condition:
            if generation == self._generation:
                self._acks[str(worker)] = generation
                self._condition.notify_all()

    def wait_for(
        self,
        generation: int,
        workers: set[str],
        timeout: float = 2.0,
    ) -> set[str]:
        deadline = perf_counter() + max(0.0, float(timeout))
        with self._condition:
            while perf_counter() < deadline:
                pending = {
                    worker for worker in workers
                    if self._acks.get(worker) != generation
                }
                if not pending:
                    return set()
                self._condition.wait(timeout=min(0.05, deadline - perf_counter()))
            return {
                worker for worker in workers
                if self._acks.get(worker) != generation
            }


FULL_RESET_CONTROLLER = RuntimeResetController()


# Runtime singletons.  They are initialized in main and deliberately accessed by
# the existing overview callbacks so the original detector/tracker signatures
# remain stable.
WORKSTATION_ZONE_CONFIG = None
WORKSTATION_ROI_CONFIG = None
SECURITY_COORDINATOR = None
WORKSTATION_WORKERS: dict[int, "WorkstationAnalysisWorker"] = {}
EXIT_ZONE_CONFIG = None
THIEF_EXIT_MONITOR = None
HOTSPOT_CONFIG = None
PERSON_COLOR_CONFIG = None
RUNTIME_UI_FLAGS = RuntimeUiFlags()
UI_EVENT_BUS = UiEventBus(RUNTIME_UI_FLAGS)
WEB_UI_BRIDGE: Optional[WebUiBridge] = None


def emit_ui_event(category: str, message: str, **kwargs) -> None:
    """Emit a human-facing event without coupling inference code to Flask."""
    UI_EVENT_BUS.emit(category, message, **kwargs)


def runtime_debug_ui() -> bool:
    return RUNTIME_UI_FLAGS.get("debug_ui")


def runtime_show_hotspots() -> bool:
    return RUNTIME_UI_FLAGS.get("show_hotspots")


# Add linked workstation channels to the endpoint/credential maps without adding
# them to CHANNELS (CHANNELS is intentionally overview-only). Overview-only
# workstation IDs (channel=None) are skipped here.
for _workstation_channel in LINKED_WORKSTATION_CHANNEL_BY_ID.values():
    if INPUT_MODE == "new":
        if _workstation_channel == NEW_TVT_CHANNEL:
            CHANNEL_HOSTS[_workstation_channel] = TVT_HOST
            CHANNEL_URL_STYLES[_workstation_channel] = "nvr"
        elif _workstation_channel in NEW_STATIC_CHANNEL_HOSTS:
            CHANNEL_HOSTS[_workstation_channel] = NEW_STATIC_CHANNEL_HOSTS[_workstation_channel]
            CHANNEL_URL_STYLES[_workstation_channel] = "static"
        else:
            raise SystemExit(
                f"No NEW profile endpoint configured for workstation channel {_workstation_channel}"
            )
    elif INPUT_MODE == "tvt":
        CHANNEL_HOSTS[_workstation_channel] = TVT_HOST
        CHANNEL_URL_STYLES[_workstation_channel] = "nvr"
    else:
        CHANNEL_HOSTS[_workstation_channel] = STAT_HOST
        CHANNEL_URL_STYLES[_workstation_channel] = "static"
STATIC_ENGINE_BATCH_PATTERN = re.compile(r"_bs(?P<batch>[1-9][0-9]*)\.engine$", re.IGNORECASE)

# Runtime mode switch. This is intentionally the only switch required:
#   False -> preserve the original asynchronous OSNet multi-camera ReID mode.
#   True  -> disable OSNet appearance embeddings, retain channel-local tracking,
#            run helmet+symbol inference, and use the accumulated three-bit hat
#            code as the global cross-camera identity.
HELMET_REID = True
HELMET_MODEL_NAME = "yolo26n_head_hat.pt"
HELMET_MODEL_PATH: Optional[Path] = HAT_MODELS_DIR / HELMET_MODEL_NAME
# When True, run the hat detector on person crops and feed the closest hat to
# the symbol model. When False, skip hat detection entirely and feed a
# pose-derived heuristic head zone directly to the symbol model.
HATS_STEP = True
HELMET_CONFIDENCE = 0.50
HELMET_IMAGE_SIZE = 640
HELMET_MAX_DETECTIONS_PER_PERSON = 12

# A channel-wide one-to-one association is performed after helmet inference.
# Every physical helmet may belong to at most one person, and every person may
# receive at most one helmet. Distance is measured from the pose-derived head
# landmarks to the helmet bbox and normalized by shoulder-to-hip torso length.
# If a reliable torso cannot be recovered, the person bbox height is used.
# Rejected helmets never enter the third-stage symbol detector.
HELMET_HEAD_MAX_DISTANCE_RATIO = 0.10
HELMET_ASSOCIATION_DUPLICATE_IOU = 0.60
HELMET_ASSOCIATION_DUPLICATE_CONTAINMENT = 0.82

# Heuristic head/hat zone used when --no-hats-step is set. The square is centered
# slightly above the head-landmark centroid, shifted away from the torso anchor by
# HEURISTIC_HAT_ZONE_HEAD_TORSO_OFFSET * torso_length along the torso->head axis.
# Size is driven from shoulder width / torso length so a reasonably large hat
# region reaches the symbol model.
HEURISTIC_HAT_ZONE_SIZE_FRACTION = 0.70
HEURISTIC_HAT_ZONE_MIN_FRACTION = 0.35
HEURISTIC_HAT_ZONE_MAX_FRACTION = 0.85
HEURISTIC_HAT_ZONE_HEAD_TORSO_OFFSET = 0.05
HEURISTIC_HAT_ZONE_CLASS_NAME = "assumed_hat"
HEURISTIC_HAT_ZONE_COLOR = (144, 238, 144)  # pale green (BGR)

# Optional third stage: run a six-class symbol detector on each detected helmet.
# Inputs reproduce the training geometry: a padded hat crop is letterboxed to
# 640x640 before optional grayscale+CLAHE preprocessing. The model still receives
# three channels so pretrained/exported Ultralytics interfaces remain unchanged.
SYMBOL_MODEL_NAME = "yolo26n_sym_clahe_0p6293.pt"
SYMBOL_MODEL_ACTIVE = True
SYMBOL_CONFIDENCE = 0.25
SYMBOL_IMAGE_SIZE = 640
SYMBOL_MAX_DETECTIONS_PER_HELMET = 24
SYMBOL_HAT_PADDING_FRACTION = 0.20
SYMBOL_CLAHE_CLIP_LIMIT = 3.8
SYMBOL_CLAHE_GRID_SIZE = (8, 8)

# Hat-code semantics. Dotted means bit 1 and plain/regular means bit 0.
# square is the most-significant bit, triangle is the middle bit, and circle is
# the least-significant bit. Example: dotted square + dotted triangle + plain
# circle -> 110b -> code 6. The hat carries repeated copies of the same triplet,
# therefore up to three non-overlapping observations per group are admitted from
# one frame.
SYMBOL_GROUPS = ("square", "triangle", "circle")
SYMBOL_BIT_WEIGHTS = {"square": 4, "triangle": 2, "circle": 1}
SYMBOL_MIN_DETECTIONS_PER_GROUP = 6
SYMBOL_MIN_DISTINCT_FRAMES_PER_GROUP = 10
SYMBOL_MIN_WINNER_SHARE = 0.64
SYMBOL_MIN_NORMALIZED_MARGIN = 0.20
SYMBOL_MAX_VOTES_PER_GROUP_PER_FRAME = 3
SYMBOL_DUPLICATE_IOU = 0.55
SYMBOL_BANK_MAX_OBSERVATIONS_PER_GROUP = 120
SYMBOL_CODE_CONFIRMATION_UPDATES = 3
SYMBOL_CODE_REPLACEMENT_UPDATES = 8
SYMBOL_CODE_REPLACEMENT_CONFIDENCE_MARGIN = 0.08
HELMET_CODE_EXISTING_ASSIGNMENT_BONUS = 0.20

# Production UI is intentionally quiet. Enable this to render inferred anchors,
# keypoint indices, ReID scores, and worker/ReID diagnostics.
UI_DEBUG_MODE = True
DRAW_POSE_KEYPOINT_INDEXES = True
# Hotspot-reach behavior analysis. Source-zone contact is no longer required;
# the palm/wrist may trigger against any configured body-relative hotspot.
# Temporal dwell and hit-frame gates debounce pose jitter per local track.
SOURCE_CONTACT_MIN_FRAMES = 2
SOURCE_TO_CONCEALMENT_TIMEOUT_SECONDS = 4.0
CONCEALMENT_SHORT_DWELL_SECONDS = 0.25
CONCEALMENT_LONG_DWELL_SECONDS = 0.45
CONCEALMENT_MIN_HIT_FRAMES = 3
CONCEALMENT_EVENT_MIN_SCORE = 4
HEAD_SCAN_CONTEXT_SECONDS = 2.0
HEAD_YAW_DIRECTION_THRESHOLD = 0.18
HEAD_YAW_CHANGE_MIN_INTERVAL_SECONDS = 0.18
PALM_EXTENSION_FOREARM = 0.42
POCKET_DOWN_LEG_FRACTION = 0.18

# Normalized by shoulder-centre to hip-centre distance (torso scale).
# Concealment targets are loaded from JSON and may be edited in the web UI.
# The JSON stores segment-relative placement and distance thresholds, so changes
# survive restarts and remain stable across person scale and camera perspective.
HOTSPOT_CONFIG_PATH = Path(__file__).resolve().with_name("concealment_hotspots.json")
PERSON_COLORS_PATH = Path(__file__).resolve().with_name("person_colors.json")
SECURITY_CORRELATION_SECONDS = 5.0 * 60.0
ASSOCIATION_HISTORY_SECONDS = 5.0 * 60.0
POSE_UI_HIGHLIGHT_SECONDS = 5.0
WEB_TECH_LOG_INTERVAL_SECONDS = 2.0
SLEEVE_SEGMENT_THRESHOLD = 0.18

COCO_SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (3, 5), (4, 6), (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
)
# YOLO Pose runs at a low threshold so weak person-pose boxes can recover an existing
# trajectory. Only detections above CONFIDENCE_THRESHOLD may start a new track.
DETECTOR_LOW_CONFIDENCE = 0.12
CONFIDENCE_THRESHOLD = 0.35
# 832 uses about 1.69x as many detector pixels as 640 and is the default
# high-fidelity setting for the available additional VRAM.
IMAGE_SIZE = 960
MAX_DETECTIONS_PER_CAMERA = 60
# Low-latency scheduler settings. Frames are queued per camera instead of being
# overwritten while inference is busy. Smaller detector batches reduce the
# time between updates for each channel; tune upward if throughput improves on
# the target GPU.
CAPTURE_FRAME_QUEUE_SIZE = 2
# Use the available VRAM for a larger YOLO Pose batch. This improves aggregate GPU
# throughput, but motion-priority scheduling is still what saves work when most
# cameras are idle. The value follows CHANNELS automatically.
DETECTOR_BATCH_SIZE = 1
INFERENCE_BATCH_GATHER_SECONDS = 0.002
# Detector worker pool. Every worker owns a separate Ultralytics YOLO Pose instance
# and, when CUDA is available, a separate CUDA stream. A single coordinator
# remains the only writer to trackers, identity memory, and visualization state.
# Start with 1, then compare 2 and len(CHANNELS) using the same camera set.
DETECTOR_WORKERS = max(1, len(CHANNELS))
DETECTOR_RESULT_QUEUE_SIZE = 32
DETECTOR_USE_EXPLICIT_CUDA_STREAMS = True

# Motion-priority scheduling. Motion is measured on a very small grayscale
# preview in the capture thread, so every decoded frame can wake an idle camera
# without running YOLO on every camera continuously. Cameras with live tracks
# are always treated as active even if the person is seated or temporarily
# motionless. Idle cameras still receive heartbeat scans to catch static scenes
# and recover from imperfect motion detection.
MOTION_ANALYSIS_WIDTH = 160
MOTION_ANALYSIS_STRIDE = 2
MOTION_PIXEL_THRESHOLD = 22
MOTION_ACTIVE_RATIO = 0.006
MOTION_SCORE_ALPHA = 0.35
MOTION_ACTIVE_HOLD_SECONDS = 1.50
IDLE_CAMERA_SCAN_INTERVAL_SECONDS = 0.85
# A camera that still owns local tracks but currently has no scene motion uses
# this middle cadence. It keeps seated/occluded people alive without consuming
# the same detector budget as a camera with active movement.
TRACKED_IDLE_SCAN_INTERVAL_SECONDS = 0.30
ACTIVE_CAMERA_MIN_INTERVAL_SECONDS = 0.0
MOTION_PRIORITY_BONUS = 100.0
TRACK_PRIORITY_BONUS = 200.0
# A strongly geometry-matched track does not need a fresh OSNet embedding on
# every frame. Reusing its recent tracklet embedding lets YOLO process more
# frames while uncertain/new detections still receive ReID immediately.
REID_REFRESH_SECONDS = 3.00
REID_REUSE_MIN_IOU = 0.45
REID_REUSE_MAX_CENTER_DISTANCE = 0.035

# ReID is asynchronous and intentionally lower-frequency than detection. New,
# unresolved, recovered, or fast-moving tracks receive frequent embeddings;
# stable assigned tracks are refreshed much less often. This protects detector
# FPS while retaining enough appearance evidence for identity correction.
REID_UNASSIGNED_REFRESH_SECONDS = 0.65
REID_AMBIGUOUS_REFRESH_SECONDS = 0.85
REID_ASSIGNED_REFRESH_SECONDS = REID_REFRESH_SECONDS
REID_FAST_MOTION_REFRESH_SECONDS = 0.55
REID_FAST_MOTION_NORMALIZED_SPEED = 0.12
REID_TASK_QUEUE_SIZE = 256
REID_RESULT_QUEUE_SIZE = 512
REID_WORKER_GATHER_SECONDS = 0.010
REID_RESULT_MAX_AGE_SECONDS = 4.0

DEVICE: int | str = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()
REID_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

REID_MODEL_NAME = "osnet_x0_25"
DEFAULT_REID_WEIGHTS = Path(
    os.environ.get("REID_WEIGHTS", "../generic_reid/osnet_x0_25_msmt17.pt")
)

REID_IMAGE_HEIGHT = 256
REID_IMAGE_WIDTH = 128
REID_MIN_BOX_HEIGHT = 48
REID_MIN_BOX_WIDTH = 16
REID_HORIZONTAL_CROP_MARGIN = 0.04
# FeatureExtractor receives crops in large GPU batches. Lower this only if the
# selected ReID model or checkpoint exhausts VRAM.
REID_BATCH_SIZE = 96

OPEN_TIMEOUT_MS = 3000
READ_TIMEOUT_MS = 1500
RECONNECT_DELAY_SECONDS = 0.35

# Local tracker: motion/geometry dominate; ReID is only supporting evidence.
LOCAL_CONFIRM_HITS = 4
LOCAL_MAX_MISSES = 40
LOCAL_TRACK_TIMEOUT_SECONDS = 6.0
LOCAL_MIN_IOU = 0.02
LOCAL_MAX_CENTER_DISTANCE = 0.24
LOCAL_MATCH_MIN_SCORE = 0.20
LOCAL_REID_WEIGHT = 0.16
LOCAL_VELOCITY_ALPHA = 0.55
ACTIVE_TRACK_MAX_AGE_SECONDS = 6.5

# A second, looser association stage revives missed tracks before a new local
# track is allowed to appear over the same person.
SECONDARY_RECOVERY_BOX_SCALE = 1.40
SECONDARY_RECOVERY_MIN_IOU = 0.16
SECONDARY_RECOVERY_MAX_CENTER_DISTANCE = 0.15
SECONDARY_RECOVERY_MIN_REID = 0.52
SECONDARY_RECOVERY_MIN_SCORE = 0.34

# Ended local tracks remain recoverable on the same camera. Spatial evidence is
# gradually weakened with age while appearance remains dominant.
LOCAL_REACQUIRE_WINDOW_SECONDS = 30.0
LOCAL_REACQUIRE_REID_THRESHOLD = 0.66
LOCAL_REACQUIRE_MIN_SCORE = 0.62
LOCAL_REACQUIRE_TIME_SCALE_SECONDS = 15.0
RETIRED_TRACK_CACHE_SIZE = 256

# Duplicate detections and spatial ownership safeguards.
DUPLICATE_PERSON_IOU_THRESHOLD = 0.72
DUPLICATE_PERSON_CONTAINMENT_THRESHOLD = 0.86

# Identity guard for same-camera person overlap.  The detector/tracker may keep
# updating geometry through an overlap, but no helmet/symbol observation or
# global identity is allowed to survive that ambiguous interval.  The local
# trajectory must separate cleanly and infer a fresh stable helmet code before
# it can be rebound to a PersonEntity.  Losing identity temporarily is safer
# than transferring a suspect/thief state to the wrong body.
OVERLAP_AMBIGUITY_IOU = 0.18
OVERLAP_AMBIGUITY_CONTAINMENT = 0.45
OVERLAP_AMBIGUITY_CENTER_RATIO = 0.30
OVERLAP_ASSIGNMENT_SCORE_MARGIN = 0.08
OVERLAP_AMBIGUITY_MIN_DIRECT_IOU = 0.05
OVERLAP_AMBIGUITY_CLEAR_FRAMES = 5
OVERLAP_RECONFIRM_CLEAN_FRAMES = 3

SPATIAL_OWNER_EXPANSION = 1.40
SPATIAL_OWNER_MIN_EXPANDED_IOU = 0.25
SPATIAL_OWNER_MIN_DIRECT_IOU = 0.45
SPATIAL_OWNER_MAX_CENTER_DISTANCE = 0.08
SPATIAL_OWNER_MIN_REID = 0.55

# Cannot-link is only created for clearly distinct simultaneous people.
CANNOT_LINK_MAX_IOU = 0.05
CANNOT_LINK_MIN_CENTER_DISTANCE = 0.08

# Cameras allowed to observe the same physical person at the same time.
# This relation MUST be symmetric. Empty sets mean that, by default, camera
# fields of view are considered non-overlapping. Edit only this map to describe
# the collocated/overlapping groups in the installation, for example:
#   5: {6},
#   6: {5},
TVT_SIMULTANEOUS_VISIBILITY: dict[int, set[int]] = {}
if not TVT_SINGLE_CHANNEL:
    TVT_SIMULTANEOUS_VISIBILITY = {
        9: {15},
        15: {9},
        15: {9, 6},
        6: {15, 8},
        8: {6},

    }

# Placeholder for the new hybrid site. Populate later with overlapping camera pairs.
NEW_SIMULTANEOUS_VISIBILITY: dict[int, set[int]] = {
    2: {5},
    5: {2},
}

if INPUT_MODE == "tvt":
    SIMULTANEOUS_VISIBILITY = {
        channel: set(neighbors)
        for channel, neighbors in TVT_SIMULTANEOUS_VISIBILITY.items()
        if channel in CHANNELS
    }
elif INPUT_MODE == "new":
    SIMULTANEOUS_VISIBILITY = {
        channel: set(neighbors)
        for channel, neighbors in NEW_SIMULTANEOUS_VISIBILITY.items()
        if channel in CHANNELS
    }
else:
    SIMULTANEOUS_VISIBILITY = {}

# Active-identity leases and contradiction cleanup. Camera frames are processed
# asynchronously, so observations within this tolerance are considered
# simultaneous. A detached assignment keeps its local track alive but blocks
# immediate creation of another PersonEntity.
SIMULTANEOUS_CONFLICT_TOLERANCE_SECONDS = 2.5
IDENTITY_LEASE_SECONDS = 6.5
DETACHED_TRACK_QUARANTINE_SECONDS = 5.0
RETAIN_ASSIGNMENT_THRESHOLD = 0.64
REPLACE_ASSIGNMENT_THRESHOLD = 0.80
LEASE_REPLACEMENT_MARGIN = 0.12
IDENTITY_COMMIT_FRAMES = 3
IDENTITY_REPLACE_FRAMES = 5
SAME_CHANNEL_DUPLICATE_IOU = 0.30
SAME_CHANNEL_DUPLICATE_CONTAINMENT = 0.75
TRACK_CANNOT_LINK_TTL_SECONDS = 30.0

# Tracklet construction and crop quality.
TRACKLET_MAX_SAMPLES = 28
TRACKLET_MIN_ASSIGN_SAMPLES = 4
TRACKLET_MIN_NEW_PERSON_SAMPLES = 6
# A stable local trajectory may be identified with fewer, weaker ReID samples.
STABLE_TRACK_MIN_HITS = 10
STABLE_TRACK_MIN_AGE_SECONDS = 2.5
STABLE_TRACK_MIN_CONFIDENCE = 0.20
STABLE_TRACK_MIN_ASSIGN_SAMPLES = 2
STABLE_TRACK_MIN_NEW_PERSON_SAMPLES = 3
# If ReID is unavailable because the person is too small or occluded, a long,
# stable local trajectory may still receive a tracking-only provisional P#.
TRACKING_ONLY_IDENTITY_MIN_HITS = 16
TRACKING_ONLY_IDENTITY_MIN_AGE_SECONDS = 4.0
TRACKING_ONLY_IDENTITY_MIN_CONFIDENCE = 0.20
# Timeout changes the UI state only; it never creates a new identity by itself.
TRACKLET_MAX_UNASSIGNED_SECONDS = 60.0
TRACKLET_SAMPLE_INTERVAL_SECONDS = 0.20
# Extraction, tracklet use, and long-term memory deliberately use different
# quality gates. Weak crops can help continuity but never poison trusted banks.
REID_MIN_EXTRACTION_QUALITY = 0.18
REID_MIN_SAMPLE_QUALITY = 0.28
REID_MIN_BANK_QUALITY = 0.58

# Open-set assignment thresholds. These are intentionally distinct.
ASSIGN_SIMILARITY_THRESHOLD = 0.74
ASSIGN_SECOND_BEST_MARGIN = 0.055
# Same-camera reappearance has spatial/camera evidence and can use a lower bar.
SAME_CAMERA_REACQUIRE_THRESHOLD = 0.62
SAME_CAMERA_REACQUIRE_MARGIN = 0.025
STABLE_TRACK_ASSIGN_THRESHOLD = 0.70
STABLE_TRACK_ASSIGN_MARGIN = 0.035
# A person is only declared new when every known identity is clearly dissimilar.
NEW_PERSON_MAX_SIMILARITY = 0.52

# Prototype-bank admission and promotion.
BANK_OWN_ADMISSION_THRESHOLD = 0.70
BANK_COMPETITOR_MARGIN = 0.07
BANK_REDUNDANCY_THRESHOLD = 0.94
BANK_CANDIDATE_CLUSTER_THRESHOLD = 0.88
BANK_PROMOTION_SUPPORT = 3
BANK_MAX_TRUSTED_PER_CAMERA = 6
BANK_MAX_TRUSTED_GLOBAL = 12
BANK_MAX_CANDIDATES = 16
BANK_UPDATE_INTERVAL_SECONDS = 0.65

# Conservative entity merging. This is stricter than ordinary assignment.
MERGE_SIMILARITY_THRESHOLD = 0.82
MERGE_SECOND_BEST_MARGIN = 0.075
MERGE_MIN_SUPPORTING_SAMPLES = 3
PROVISIONAL_WINDOW_SECONDS = 20.0

# Zone use is optional. With --require-zone-handover, active cross-camera merge
# candidates must occupy reciprocal zones linked to one another.
ZONE_BBOX_OVERLAP_MIN_FRACTION = 0.02
# HANDOVER_ZONES_PATH / SOURCE_ZONES_PATH are selected with --input above.

# UI: two camera tiles plus status and validation tiles.
if SINGLE_CHANNEL:
    if len(CHANNELS) > 4:
        MOSAIC_COLUMNS = 4
        MOSAIC_ROWS = - (-len(CHANNELS) // MOSAIC_COLUMNS)
    elif len(CHANNELS) < 4 and len(CHANNELS) > 1:
        MOSAIC_COLUMNS = 2
        MOSAIC_ROWS = 2
    else:
        MOSAIC_COLUMNS = 1
        MOSAIC_ROWS = 1
else:
    MOSAIC_COLUMNS = 4
    MOSAIC_ROWS = 3
TILE_WIDTH = 960
TILE_HEIGHT = 540
UI_WAIT_MS = 1
WINDOW_TITLE = (
    "Concurrent YOLO Pose + Helmet Symbol-Code ReID"
    if HELMET_REID
    else "Concurrent YOLO Pose Worker Pool + Async OSNet Multi-Camera ReID"
)
WINDOW_WIDTH = MOSAIC_COLUMNS * TILE_WIDTH
WINDOW_HEIGHT = MOSAIC_ROWS * TILE_HEIGHT

DEFAULT_LOG_PATH = Path("strong_multicam_reid_events.csv")
SNAPSHOT_DIR = Path("strong_multicam_reid_snapshots")
THIEF_EXIT_SNAPSHOT_DIR = Path("thief_exit_snapshots")
THIEF_EXIT_BBOX_OVERLAP_MIN_FRACTION = 0.02
THIEF_EXIT_RENOTIFY_SECONDS = 10.0
RECORDINGS_DIR = Path("recordings")
RECORDING_FPS = 10.0

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


# =============================================================================
# Types and data structures
# =============================================================================

Box = tuple[float, float, float, float]
Point = tuple[float, float]
TrackKey = tuple[int, int]  # channel, local_id


@dataclass
class FramePacket:
    image: np.ndarray
    frame_id: int
    captured_at: float


@dataclass(frozen=True)
class SymbolDetection:
    box: Box
    confidence: float
    class_id: int
    class_name: str


@dataclass(frozen=True)
class SymbolVote:
    bit: int
    confidence: float
    weight: float
    observed_at: float
    class_name: str


@dataclass
class SymbolGroupEvidence:
    recent_votes: deque[SymbolVote] = field(
        default_factory=lambda: deque(
            maxlen=SYMBOL_BANK_MAX_OBSERVATIONS_PER_GROUP
        )
    )
    observed_frames: int = 0
    lifetime_plain_count: int = 0
    lifetime_dotted_count: int = 0
    lifetime_plain_weight: float = 0.0
    lifetime_dotted_weight: float = 0.0

    def add_frame_votes(self, votes: list[SymbolVote]) -> None:
        if not votes:
            return
        self.observed_frames += 1
        for vote in votes:
            self.recent_votes.append(vote)
            if vote.bit:
                self.lifetime_dotted_count += 1
                self.lifetime_dotted_weight += vote.weight
            else:
                self.lifetime_plain_count += 1
                self.lifetime_plain_weight += vote.weight

    @property
    def recent_count(self) -> int:
        return len(self.recent_votes)

    def recent_weight(self, bit: int) -> float:
        return float(sum(vote.weight for vote in self.recent_votes if vote.bit == bit))

    def recent_count_for_bit(self, bit: int) -> int:
        return sum(vote.bit == bit for vote in self.recent_votes)


@dataclass(frozen=True)
class SymbolGroupDecision:
    group: str
    bit: int
    winner_share: float
    normalized_margin: float
    confidence: float
    recent_count: int
    observed_frames: int


@dataclass
class HelmetDetection:
    box: Box
    confidence: float
    class_id: int
    class_name: str
    symbol_detections: list[SymbolDetection] = field(default_factory=list)


@dataclass
class Detection:
    box: Box
    confidence: float
    embedding: Optional[np.ndarray] = None
    quality: float = 0.0
    # Low-confidence detections may recover a track but cannot create one.
    can_start_new_track: bool = True
    # Filled by LocalPersonTracker.update(). Async ReID uses this stable local
    # trajectory key instead of trying to mutate detections from another thread.
    assigned_local_id: Optional[int] = None
    keypoints_xy: Optional[np.ndarray] = None
    keypoints_conf: Optional[np.ndarray] = None
    helmet_detections: list[HelmetDetection] = field(default_factory=list)


@dataclass
class EmbeddingSample:
    embedding: np.ndarray
    quality: float
    captured_at: float
    camera_id: int


@dataclass
class PoseDerivedPoints:
    """Channel-local body anchors inferred from the standard COCO-17 pose."""

    points: dict[str, Point] = field(default_factory=dict)
    torso_scale: float = 1.0
    yaw_proxy: Optional[float] = None
    yaw_direction: int = 0

    def get(self, name: str) -> Optional[Point]:
        return self.points.get(name)


@dataclass
class HandBehaviorState:
    source_contact_frames: int = 0
    source_zone_name: str = ""
    source_triggered_at: float = -1e9
    source_armed_until: float = -1e9
    concealment_target: str = ""
    concealment_entered_at: float = -1e9
    concealment_hit_frames: int = 0
    last_score: int = 0

    def reset_concealment(self) -> None:
        self.concealment_target = ""
        self.concealment_entered_at = -1e9
        self.concealment_hit_frames = 0
        self.last_score = 0


@dataclass
class LocalPersonTrack:
    local_id: int
    box: Box
    confidence: float
    first_seen_at: float
    last_seen_at: float
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    global_id: Optional[int] = None
    velocity: Point = (0.0, 0.0)
    samples: deque[EmbeddingSample] = field(
        default_factory=lambda: deque(maxlen=TRACKLET_MAX_SAMPLES)
    )
    last_sample_at: float = -1e9
    last_bank_update_at: float = -1e9
    inside_zone_names: set[str] = field(default_factory=set)
    zone_config_version: int = -1
    assignment_best: float = -1.0
    assignment_second: float = -1.0
    assignment_margin: float = 0.0
    assignment_state: str = "collecting"
    assignment_assigned_at: float = 0.0
    assignment_last_confirmed_at: float = 0.0
    assignment_similarity: float = -1.0
    assignment_source: str = "unassigned"
    assignment_committed: bool = False
    assignment_confirmation_streak: int = 0
    replacement_candidate_id: Optional[int] = None
    replacement_candidate_streak: int = 0
    identity_quarantine_until: float = 0.0
    detached_from_person_id: Optional[int] = None
    keypoints_xy: Optional[np.ndarray] = None
    keypoints_conf: Optional[np.ndarray] = None
    helmet_detections: list[HelmetDetection] = field(default_factory=list)
    helmet_updated_at: float = -1e9
    symbol_evidence: dict[str, SymbolGroupEvidence] = field(
        default_factory=lambda: {
            group: SymbolGroupEvidence() for group in SYMBOL_GROUPS
        }
    )
    helmet_code: Optional[int] = None
    helmet_code_bits: str = ""
    helmet_code_confidence: float = 0.0
    helmet_code_assigned_at: float = -1e9
    helmet_code_candidate: Optional[int] = None
    helmet_code_candidate_bits: str = ""
    helmet_code_candidate_confidence: float = 0.0
    helmet_code_candidate_streak: int = 0
    helmet_code_revision: int = 0
    helmet_code_logged_revision: int = 0
    helmet_code_conflict: bool = False
    helmet_code_last_observed_at: float = -1e9

    # Same-camera overlap ambiguity guard.  On entry the active global identity
    # and every local helmet/symbol vote are discarded.  They are retained only
    # below as diagnostic history and are never reused for assignment.
    overlap_ambiguous: bool = False
    overlap_ambiguous_since: float = -1e9
    overlap_clear_frames: int = 0
    overlap_clean_frames: int = 0
    overlap_peer_local_ids: set[int] = field(default_factory=set)
    overlap_reconfirming: bool = False
    overlap_generation: int = 0
    overlap_previous_person_id: Optional[int] = None
    overlap_previous_helmet_code: Optional[int] = None
    overlap_previous_helmet_bits: str = ""
    overlap_reconfirmed_at: float = -1e9

    # Channel-local temporal behavior state. The permanent review flag is also
    # copied into PersonEntity once a global identity is available.
    channel: int = -1
    derived_pose: Optional[PoseDerivedPoints] = None
    left_behavior: HandBehaviorState = field(default_factory=HandBehaviorState)
    right_behavior: HandBehaviorState = field(default_factory=HandBehaviorState)
    last_yaw_direction: int = 0
    last_yaw_change_at: float = -1e9
    last_head_scan_at: float = -1e9
    yaw_change_times: deque[float] = field(default_factory=lambda: deque(maxlen=8))
    behavior_flagged: bool = False
    behavior_flagged_at: float = -1e9
    behavior_reason: str = ""
    behavior_score: int = 0
    behavior_source_zone: str = ""
    behavior_hand: str = ""

    @property
    def identity_quarantined(self) -> bool:
        return self.overlap_ambiguous or self.overlap_reconfirming

    def add_sample(
        self,
        embedding: Optional[np.ndarray],
        quality: float,
        now: float,
        channel: int,
    ) -> None:
        if embedding is None or quality < REID_MIN_SAMPLE_QUALITY:
            return
        if now - self.last_sample_at < TRACKLET_SAMPLE_INTERVAL_SECONDS:
            return
        self.samples.append(
            EmbeddingSample(
                embedding=l2_normalize(embedding),
                quality=float(np.clip(quality, 0.0, 1.0)),
                captured_at=now,
                camera_id=channel,
            )
        )
        self.last_sample_at = now

    def query_embedding(self) -> Optional[np.ndarray]:
        if not self.samples:
            return None

        # Keep the strongest observations so a long sequence of weak, occluded
        # crops cannot wash out a few useful views. Blend a quality-weighted
        # aggregate with the tracklet medoid for robustness to outliers.
        selected = sorted(
            self.samples,
            key=lambda sample: (sample.quality, sample.captured_at),
            reverse=True,
        )[:12]
        matrix = np.stack([sample.embedding for sample in selected])
        weights = np.asarray(
            [max(0.05, sample.quality) ** 2 for sample in selected],
            dtype=np.float32,
        )
        weights /= max(float(weights.sum()), 1e-8)
        aggregate = l2_normalize((matrix * weights[:, None]).sum(axis=0))

        if len(selected) == 1:
            return aggregate

        similarity_matrix = np.clip(matrix @ matrix.T, -1.0, 1.0)
        medoid_scores = similarity_matrix @ weights
        medoid = matrix[int(np.argmax(medoid_scores))]
        return l2_normalize(0.55 * medoid + 0.45 * aggregate)

    def is_stable_for_identity(self, now: float) -> bool:
        return (
            self.hits >= STABLE_TRACK_MIN_HITS
            and now - self.first_seen_at >= STABLE_TRACK_MIN_AGE_SECONDS
            and self.confidence >= STABLE_TRACK_MIN_CONFIDENCE
            and self.misses == 0
        )

    def is_stable_tracking_only(self, now: float) -> bool:
        return (
            self.hits >= TRACKING_ONLY_IDENTITY_MIN_HITS
            and now - self.first_seen_at >= TRACKING_ONLY_IDENTITY_MIN_AGE_SECONDS
            and self.confidence >= TRACKING_ONLY_IDENTITY_MIN_CONFIDENCE
            and self.misses == 0
        )

    def sample_embeddings(self, min_quality: float = REID_MIN_SAMPLE_QUALITY) -> list[np.ndarray]:
        return [
            sample.embedding
            for sample in self.samples
            if sample.quality >= min_quality
        ]

    def best_sample(self) -> Optional[EmbeddingSample]:
        return max(self.samples, key=lambda item: item.quality, default=None)

    def latest_sample(
        self,
        min_quality: float = REID_MIN_BANK_QUALITY,
    ) -> Optional[EmbeddingSample]:
        for sample in reversed(self.samples):
            if sample.quality >= min_quality:
                return sample
        return None

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    @property
    def mean_quality(self) -> float:
        if not self.samples:
            return 0.0
        return float(np.mean([sample.quality for sample in self.samples]))


@dataclass
class RetiredLocalTrack:
    track: LocalPersonTrack
    retired_at: float


@dataclass(frozen=True)
class LocalRecoveryEvent:
    reason: str
    track: LocalPersonTrack
    score: float


@dataclass(frozen=True)
class IdentityGuardEvent:
    kind: str  # overlap_entered | overlap_cleared | identity_reconfirmed | retired_reconfirm
    channel: int
    local_id: int
    peer_local_ids: tuple[int, ...]
    previous_person_id: Optional[int]
    previous_helmet_code: Optional[int]
    other_person_ids: tuple[int, ...]
    occurred_at: float


@dataclass(frozen=True)
class ReIDTask:
    channel: int
    local_id: int
    frame_id: int
    captured_at: float
    quality: float
    crop: np.ndarray


@dataclass(frozen=True)
class ReIDResult:
    channel: int
    local_id: int
    frame_id: int
    captured_at: float
    quality: float
    embedding: np.ndarray


@dataclass(frozen=True)
class AsyncReIDSnapshot:
    queued: int
    pending: int
    completed: int
    dropped: int
    stale: int
    last_batch_size: int
    last_batch_ms: float


@dataclass(frozen=True)
class DetectorBatchTask:
    worker_id: int
    channels: tuple[int, ...]
    packets: tuple[FramePacket, ...]
    submitted_at: float
    reset_generation: int = 0


@dataclass(frozen=True)
class DetectorBatchResult:
    worker_id: int
    channels: tuple[int, ...]
    packets: tuple[FramePacket, ...]
    detections_by_channel: dict[int, list[Detection]]
    detector_ms: float
    finished_at: float
    error: Optional[str] = None
    reset_generation: int = 0


@dataclass(frozen=True)
class DetectorWorkerSnapshot:
    worker_id: int
    channels: tuple[int, ...]
    ready: bool
    busy: bool
    failed: bool
    completed_batches: int
    completed_frames: int
    last_batch_size: int
    last_batch_ms: float
    average_batch_ms: float
    error_count: int


@dataclass(frozen=True)
class HandoverZone:
    channel: int
    name: str
    points: tuple[Point, Point, Point, Point]
    links: tuple[int, ...]


@dataclass(frozen=True)
class SourceZone:
    channel: int
    name: str
    points: tuple[Point, Point, Point, Point]


@dataclass(frozen=True)
class ExitZone:
    channel: int
    name: str
    points: tuple[Point, Point, Point, Point]


@dataclass
class Prototype:
    embedding: np.ndarray
    camera_id: int
    quality: float
    support: int
    created_at: float
    last_updated_at: float
    origin_person_id: int
    contributor_sums: dict[TrackKey, np.ndarray] = field(default_factory=dict)
    contributor_counts: dict[TrackKey, int] = field(default_factory=dict)

    def add_contribution(
        self,
        track_key: TrackKey,
        embedding: np.ndarray,
        quality: float,
        now: float,
        count: int = 1,
    ) -> None:
        count = max(1, int(count))
        vector = l2_normalize(embedding)
        self.contributor_sums[track_key] = (
            self.contributor_sums.get(track_key, np.zeros_like(vector))
            + count * vector
        )
        self.contributor_counts[track_key] = (
            self.contributor_counts.get(track_key, 0) + count
        )
        self.quality = max(self.quality, float(quality))
        self.last_updated_at = now
        self.recompute()

    def absorb(self, other: "Prototype") -> None:
        for key, vector_sum in other.contributor_sums.items():
            self.contributor_sums[key] = (
                self.contributor_sums.get(key, np.zeros_like(vector_sum))
                + vector_sum
            )
            self.contributor_counts[key] = (
                self.contributor_counts.get(key, 0)
                + other.contributor_counts.get(key, 0)
            )
        self.quality = max(self.quality, other.quality)
        self.last_updated_at = max(self.last_updated_at, other.last_updated_at)
        self.recompute()

    def remove_contributor(self, track_key: TrackKey) -> int:
        removed = self.contributor_counts.pop(track_key, 0)
        self.contributor_sums.pop(track_key, None)
        self.recompute()
        return removed

    def recompute(self) -> None:
        self.support = sum(self.contributor_counts.values())
        if self.support <= 0 or not self.contributor_sums:
            return
        total = None
        for vector_sum in self.contributor_sums.values():
            total = vector_sum.copy() if total is None else total + vector_sum
        if total is not None:
            self.embedding = l2_normalize(total)


@dataclass
class PersonEntity:
    person_id: int
    created_at: float
    last_seen_at: float
    state: str = "provisional"  # provisional or confirmed
    provisional_until: float = 0.0
    trusted_prototypes: list[Prototype] = field(default_factory=list)
    candidate_prototypes: list[Prototype] = field(default_factory=list)
    active_tracks: dict[TrackKey, float] = field(default_factory=dict)
    channels: set[int] = field(default_factory=set)
    aliases: set[int] = field(default_factory=set)
    observations: int = 0
    behavior_flagged: bool = False
    behavior_flagged_at: float = -1e9
    behavior_reason: str = ""
    behavior_score: int = 0
    behavior_source_channel: Optional[int] = None
    behavior_source_zone: str = ""
    helmet_code: Optional[int] = None
    helmet_code_bits: str = ""
    helmet_code_confidence: float = 0.0
    helmet_last_channel: Optional[int] = None
    helmet_last_local_id: Optional[int] = None


@dataclass(frozen=True)
class PersonAssignment:
    person_id: Optional[int]
    decision: str
    best_similarity: float
    second_similarity: float
    margin: float


@dataclass(frozen=True)
class IdentityAssignment:
    person_id: int
    track_key: TrackKey
    assigned_at: float
    last_confirmed_at: float
    reid_similarity: float
    second_best_similarity: float
    margin: float
    sample_support: int
    track_quality: float
    track_age: float
    source: str
    committed: bool
    confidence: float

    @property
    def strength(self) -> float:
        similarity = (
            0.35
            if self.reid_similarity < 0.0
            else float(np.clip((self.reid_similarity - 0.50) / 0.50, 0.0, 1.0))
        )
        margin_score = float(np.clip(self.margin / 0.15, 0.0, 1.0))
        support_score = float(np.clip(self.sample_support / 8.0, 0.0, 1.0))
        age_score = float(np.clip(self.track_age / 6.0, 0.0, 1.0))
        source_bonus = {
            "retired_recovery": 0.10,
            "secondary_recovery": 0.07,
            "spatial_recovery": 0.06,
            "same_camera_reidentified": 0.06,
            "recognized": 0.04,
            "stable_track_recognized": 0.03,
            "new_provisional": 0.00,
            "tracking_only_provisional": -0.05,
        }.get(self.source, 0.0)
        score = (
            0.40 * similarity
            + 0.20 * margin_score
            + 0.15 * self.track_quality
            + 0.15 * support_score
            + 0.10 * age_score
            + source_bonus
            + (0.05 if self.committed else 0.0)
        )
        return float(np.clip(score, 0.0, 1.0))


@dataclass
class MergeRecord:
    timestamp: float
    canonical_person_id: int
    absorbed_person_id: int
    similarity: float
    margin: float
    support: int
    reason: str


@dataclass
class ChannelSnapshot:
    channel: int
    status: str
    frame: Optional[np.ndarray]
    frame_id: int
    processed_frame: Optional[np.ndarray]
    processed_frame_id: int
    visible_people: int
    confirmed_people: int
    inference_ms: float
    updated_at: float
    pending_frames: int
    dropped_frames: int
    capture_fps: float
    processed_fps: float
    motion_score: float
    motion_active: bool
    scheduler_skipped_frames: int


# =============================================================================
# Torchreid embedding extractor
# =============================================================================


class TorchreidEmbedder:
    def __init__(
        self,
        model_name: str,
        weights_path: Path,
        device: str,
        batch_size: int = REID_BATCH_SIZE,
    ) -> None:
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"ReID checkpoint not found: {weights_path}. "
                "Pass --reid-weights /path/to/a Torchreid OSNet checkpoint."
            )
        try:
            from torchreid.utils import FeatureExtractor
        except Exception as error:
            raise RuntimeError(
                "Torchreid is required. Install the official deep-person-reid package."
            ) from error

        self.batch_size = max(1, int(batch_size))
        self.extractor = FeatureExtractor(
            model_name=model_name,
            model_path=str(weights_path),
            image_size=(REID_IMAGE_HEIGHT, REID_IMAGE_WIDTH),
            device=device,
            verbose=True,
        )

    def extract(self, rgb_crops: list[np.ndarray]) -> list[np.ndarray]:
        if not rgb_crops:
            return []

        output: list[np.ndarray] = []
        with torch.inference_mode():
            for start_index in range(0, len(rgb_crops), self.batch_size):
                crop_batch = rgb_crops[start_index:start_index + self.batch_size]
                features = self.extractor(crop_batch)
                if isinstance(features, torch.Tensor):
                    matrix = features.detach().float().cpu().numpy()
                else:
                    matrix = np.asarray(features, dtype=np.float32)
                if matrix.ndim != 2 or matrix.shape[0] != len(crop_batch):
                    raise RuntimeError(
                        f"Unexpected ReID output shape {matrix.shape}; "
                        f"expected ({len(crop_batch)}, embedding_dim)."
                    )
                output.extend(l2_normalize(row) for row in matrix)
        return output



class AsyncReIDPipeline:
    """Bounded asynchronous OSNet worker.

    Only this worker calls Torchreid. The detector/tracker thread submits RGB
    crops and later drains completed embeddings, so tracker and registry state
    continue to have a single writer.
    """

    def __init__(
        self,
        embedder: TorchreidEmbedder,
        task_queue_size: int = REID_TASK_QUEUE_SIZE,
        result_queue_size: int = REID_RESULT_QUEUE_SIZE,
        gather_seconds: float = REID_WORKER_GATHER_SECONDS,
        result_max_age_seconds: float = REID_RESULT_MAX_AGE_SECONDS,
    ) -> None:
        self.embedder = embedder
        self.task_queue: queue.Queue[ReIDTask] = queue.Queue(
            maxsize=max(1, int(task_queue_size))
        )
        self.result_queue: queue.Queue[ReIDResult] = queue.Queue(
            maxsize=max(1, int(result_queue_size))
        )
        self.gather_seconds = max(0.0, float(gather_seconds))
        self.result_max_age_seconds = max(0.1, float(result_max_age_seconds))
        self.pending_lock = threading.Lock()
        self.pending_tracks: set[TrackKey] = set()
        self.stats_lock = threading.Lock()
        self.completed = 0
        self.dropped = 0
        self.stale = 0
        self.last_batch_size = 0
        self.last_batch_ms = 0.0
        self.thread: Optional[threading.Thread] = None

    def start(self, stop_event: threading.Event) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        self.thread = threading.Thread(
            target=self._worker,
            args=(stop_event,),
            name="AsyncOSNetWorker",
            daemon=True,
        )
        self.thread.start()

    def join(self, timeout: float = 3.0) -> None:
        if self.thread is not None:
            self.thread.join(timeout=timeout)

    def is_pending(self, track_key: TrackKey) -> bool:
        with self.pending_lock:
            return track_key in self.pending_tracks

    def submit(self, task: ReIDTask) -> bool:
        track_key = (task.channel, task.local_id)
        with self.pending_lock:
            if track_key in self.pending_tracks:
                return False
            self.pending_tracks.add(track_key)
        try:
            self.task_queue.put_nowait(task)
            return True
        except queue.Full:
            with self.pending_lock:
                self.pending_tracks.discard(track_key)
            with self.stats_lock:
                self.dropped += 1
            return False

    def _finish_pending(self, track_key: TrackKey) -> None:
        with self.pending_lock:
            self.pending_tracks.discard(track_key)

    def _worker(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set() or not self.task_queue.empty():
            try:
                first = self.task_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            tasks = [first]
            gather_deadline = perf_counter() + self.gather_seconds
            while len(tasks) < self.embedder.batch_size:
                remaining = gather_deadline - perf_counter()
                if remaining <= 0.0:
                    break
                try:
                    tasks.append(self.task_queue.get(timeout=remaining))
                except queue.Empty:
                    break

            started = perf_counter()
            try:
                embeddings = self.embedder.extract([task.crop for task in tasks])
            except Exception as error:
                print(f"[ASYNC REID ERROR] {error}")
                for task in tasks:
                    self._finish_pending((task.channel, task.local_id))
                    self.task_queue.task_done()
                stop_event.wait(0.05)
                continue

            batch_ms = (perf_counter() - started) * 1000.0
            for task, embedding in zip(tasks, embeddings):
                result = ReIDResult(
                    channel=task.channel,
                    local_id=task.local_id,
                    frame_id=task.frame_id,
                    captured_at=task.captured_at,
                    quality=task.quality,
                    embedding=embedding,
                )
                try:
                    self.result_queue.put_nowait(result)
                except queue.Full:
                    self._finish_pending((task.channel, task.local_id))
                    with self.stats_lock:
                        self.dropped += 1
                self.task_queue.task_done()

            with self.stats_lock:
                self.last_batch_size = len(tasks)
                self.last_batch_ms = batch_ms

    def drain_results(
        self,
        trackers: dict[int, "LocalPersonTracker"],
        now: float,
        max_results: int = 512,
    ) -> tuple[int, int]:
        applied = 0
        stale = 0
        for _ in range(max_results):
            try:
                result = self.result_queue.get_nowait()
            except queue.Empty:
                break

            track_key = (result.channel, result.local_id)
            self._finish_pending(track_key)
            tracker = trackers.get(result.channel)
            track = None if tracker is None else tracker.find_track(result.local_id)
            too_old = now - result.captured_at > self.result_max_age_seconds
            if track is None or too_old:
                stale += 1
            else:
                track.add_sample(
                    result.embedding,
                    result.quality,
                    result.captured_at,
                    result.channel,
                )
                applied += 1
            self.result_queue.task_done()

        if applied or stale:
            with self.stats_lock:
                self.completed += applied
                self.stale += stale
        return applied, stale

    def reset_runtime(self) -> None:
        with self.pending_lock:
            self.pending_tracks.clear()
        while True:
            try:
                self.task_queue.get_nowait()
                self.task_queue.task_done()
            except queue.Empty:
                break
        while True:
            try:
                self.result_queue.get_nowait()
                self.result_queue.task_done()
            except queue.Empty:
                break
        with self.stats_lock:
            self.completed = 0
            self.dropped = 0
            self.stale = 0
            self.last_batch_size = 0
            self.last_batch_ms = 0.0

    def snapshot(self) -> AsyncReIDSnapshot:
        with self.pending_lock:
            pending = len(self.pending_tracks)
        with self.stats_lock:
            return AsyncReIDSnapshot(
                queued=self.task_queue.qsize(),
                pending=pending,
                completed=self.completed,
                dropped=self.dropped,
                stale=self.stale,
                last_batch_size=self.last_batch_size,
                last_batch_ms=self.last_batch_ms,
            )

class DisabledReIDPipeline:
    """No-op replacement used by HELMET_REID mode.

    It preserves the coordinator/UI interface without constructing Torchreid,
    allocating an OSNet model, starting an embedding thread, or accepting crops.
    """

    def start(self, stop_event: threading.Event) -> None:
        del stop_event

    def join(self, timeout: float = 3.0) -> None:
        del timeout

    def is_pending(self, track_key: TrackKey) -> bool:
        del track_key
        return False

    def submit(self, task: ReIDTask) -> bool:
        del task
        return False

    def drain_results(
        self,
        trackers: dict[int, "LocalPersonTracker"],
        now: float,
        max_results: int = 512,
    ) -> tuple[int, int]:
        del trackers, now, max_results
        return 0, 0

    def reset_runtime(self) -> None:
        return None

    def snapshot(self) -> AsyncReIDSnapshot:
        return AsyncReIDSnapshot(
            queued=0,
            pending=0,
            completed=0,
            dropped=0,
            stale=0,
            last_batch_size=0,
            last_batch_ms=0.0,
        )


ReIDPipeline = AsyncReIDPipeline | DisabledReIDPipeline


# =============================================================================
# Zone configuration
# =============================================================================


class HandoverZoneConfig:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.version = 0
        self.zones_by_channel: dict[int, tuple[HandoverZone, ...]] = {
            channel: tuple() for channel in CHANNELS
        }
        self.missing_reciprocal_links: tuple[str, ...] = tuple()
        self.config_errors: tuple[str, ...] = tuple()
        self.ensure_template()
        self.reload()

    def ensure_template(self) -> None:
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"channels": {str(channel): [] for channel in CHANNELS}}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[ZONES] Created template: {self.path.resolve()}")

    @staticmethod
    def _parse_zone(channel: int, raw: object, index: int) -> HandoverZone:
        if not isinstance(raw, dict):
            raise ValueError(f"ch{channel} zone #{index} must be an object")
        name = str(raw.get("name", f"zone_{index + 1}")).strip()
        raw_points = raw.get("points")
        if not isinstance(raw_points, list) or len(raw_points) != 4:
            raise ValueError(f"ch{channel}/{name}: points must contain four [x,y] pairs")
        points: list[Point] = []
        for raw_point in raw_points:
            if not isinstance(raw_point, list) or len(raw_point) != 2:
                raise ValueError(f"ch{channel}/{name}: every point must be [x,y]")
            x, y = float(raw_point[0]), float(raw_point[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"ch{channel}/{name}: point {(x, y)} is outside [0,1]")
            points.append((x, y))
        contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
        if not cv2.isContourConvex(contour) or abs(float(cv2.contourArea(contour))) < 1e-6:
            raise ValueError(f"ch{channel}/{name}: polygon must be convex and non-zero")
        raw_links = raw.get("links", [])
        if not isinstance(raw_links, list):
            raise ValueError(f"ch{channel}/{name}: links must be a list")
        links: list[int] = []
        for value in raw_links:
            target = int(value)
            if target not in CHANNELS:
                raise ValueError(f"ch{channel}/{name}: channel {target} is not configured")
            if target == channel:
                raise ValueError(f"ch{channel}/{name}: self-links are not allowed")
            if target not in links:
                links.append(target)
        return HandoverZone(
            channel=channel,
            name=name,
            points=(points[0], points[1], points[2], points[3]),
            links=tuple(links),
        )

    def reload(self) -> None:
        errors: list[str] = []
        parsed: dict[int, list[HandoverZone]] = {channel: [] for channel in CHANNELS}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            channel_payload = payload.get("channels", payload)
            if not isinstance(channel_payload, dict):
                raise ValueError("top-level 'channels' must be an object")
            for channel in CHANNELS:
                raw_zones = channel_payload.get(str(channel), [])
                if not isinstance(raw_zones, list):
                    errors.append(f"ch{channel}: zones must be a list")
                    continue
                names: set[str] = set()
                for index, raw_zone in enumerate(raw_zones):
                    try:
                        zone = self._parse_zone(channel, raw_zone, index)
                    except Exception as error:
                        errors.append(str(error))
                        continue
                    if zone.name in names:
                        errors.append(f"ch{channel}: duplicate zone '{zone.name}'")
                        continue
                    names.add(zone.name)
                    parsed[channel].append(zone)
        except Exception as error:
            errors.append(f"Could not load {self.path}: {error}")

        missing: list[str] = []
        for source_channel, zones in parsed.items():
            for zone in zones:
                for target_channel in zone.links:
                    reverse_exists = any(
                        source_channel in reverse.links
                        for reverse in parsed[target_channel]
                    )
                    if not reverse_exists:
                        missing.append(
                            f"ch{source_channel}/{zone.name}->ch{target_channel}: missing reverse link"
                        )

        with self.lock:
            self.zones_by_channel = {
                channel: tuple(zones) for channel, zones in parsed.items()
            }
            self.missing_reciprocal_links = tuple(missing)
            self.config_errors = tuple(errors)
            self.version += 1

        print(
            f"[ZONES] loaded={sum(len(v) for v in parsed.values())} "
            f"errors={len(errors)} missing_reverse={len(missing)}"
        )
        for message in errors:
            print(f"[ZONE ERROR] {message}")
        for message in missing:
            print(f"[ZONE WARNING] {message}")

    def snapshot(self) -> tuple[int, dict[int, tuple[HandoverZone, ...]], tuple[str, ...], tuple[str, ...]]:
        with self.lock:
            return (
                self.version,
                dict(self.zones_by_channel),
                self.missing_reciprocal_links,
                self.config_errors,
            )

    def zones_for_channel(self, channel: int) -> tuple[HandoverZone, ...]:
        with self.lock:
            return self.zones_by_channel.get(channel, tuple())

    def effective_links(self, zone: HandoverZone) -> tuple[int, ...]:
        with self.lock:
            return tuple(
                target
                for target in zone.links
                if any(
                    zone.channel in reverse.links
                    for reverse in self.zones_by_channel.get(target, tuple())
                )
            )



class SourceZoneConfig:
    """Channel-wise production/source polygons stored separately from handover zones."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.version = 0
        self.zones_by_channel: dict[int, tuple[SourceZone, ...]] = {
            channel: tuple() for channel in CHANNELS
        }
        self.config_errors: tuple[str, ...] = tuple()
        self.ensure_template()
        self.reload()

    def ensure_template(self) -> None:
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"channels": {str(channel): [] for channel in CHANNELS}}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[SOURCE ZONES] Created template: {self.path.resolve()}")

    @staticmethod
    def _parse_zone(channel: int, raw: object, index: int) -> SourceZone:
        if not isinstance(raw, dict):
            raise ValueError(f"ch{channel} source zone #{index} must be an object")
        name = str(raw.get("name", f"source_{index + 1}")).strip()
        raw_points = raw.get("points")
        if not isinstance(raw_points, list) or len(raw_points) != 4:
            raise ValueError(
                f"ch{channel}/{name}: points must contain four [x,y] pairs"
            )
        points: list[Point] = []
        for raw_point in raw_points:
            if not isinstance(raw_point, list) or len(raw_point) != 2:
                raise ValueError(
                    f"ch{channel}/{name}: every point must be [x,y]"
                )
            x, y = float(raw_point[0]), float(raw_point[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(
                    f"ch{channel}/{name}: point {(x, y)} is outside [0,1]"
                )
            points.append((x, y))
        contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
        if (
            not cv2.isContourConvex(contour)
            or abs(float(cv2.contourArea(contour))) < 1e-6
        ):
            raise ValueError(
                f"ch{channel}/{name}: polygon must be convex and non-zero"
            )
        return SourceZone(
            channel=channel,
            name=name,
            points=(points[0], points[1], points[2], points[3]),
        )

    def reload(self) -> None:
        errors: list[str] = []
        parsed: dict[int, list[SourceZone]] = {
            channel: [] for channel in CHANNELS
        }
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            channel_payload = payload.get("channels", payload)
            if not isinstance(channel_payload, dict):
                raise ValueError("top-level 'channels' must be an object")
            for channel in CHANNELS:
                raw_zones = channel_payload.get(str(channel), [])
                if not isinstance(raw_zones, list):
                    errors.append(f"ch{channel}: source zones must be a list")
                    continue
                names: set[str] = set()
                for index, raw_zone in enumerate(raw_zones):
                    try:
                        zone = self._parse_zone(channel, raw_zone, index)
                    except Exception as error:
                        errors.append(str(error))
                        continue
                    if zone.name in names:
                        errors.append(
                            f"ch{channel}: duplicate source zone '{zone.name}'"
                        )
                        continue
                    names.add(zone.name)
                    parsed[channel].append(zone)
        except Exception as error:
            errors.append(f"Could not load {self.path}: {error}")

        with self.lock:
            self.zones_by_channel = {
                channel: tuple(zones) for channel, zones in parsed.items()
            }
            self.config_errors = tuple(errors)
            self.version += 1

        print(
            f"[SOURCE ZONES] loaded={sum(len(v) for v in parsed.values())} "
            f"errors={len(errors)}"
        )
        for message in errors:
            print(f"[SOURCE ZONE ERROR] {message}")

    def zones_for_channel(self, channel: int) -> tuple[SourceZone, ...]:
        with self.lock:
            return self.zones_by_channel.get(channel, tuple())

    def snapshot(
        self,
    ) -> tuple[int, dict[int, tuple[SourceZone, ...]], tuple[str, ...]]:
        with self.lock:
            return self.version, dict(self.zones_by_channel), self.config_errors




class ExitZoneConfig:
    """Persistent four-point overview zones used for confirmed-thief exit alerts."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.version = 0
        self.zones_by_channel: dict[int, tuple[ExitZone, ...]] = {
            channel: tuple() for channel in CHANNELS
        }
        self.config_errors: tuple[str, ...] = tuple()
        self.ensure_template()
        self.reload()

    def ensure_template(self) -> None:
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"channels": {str(channel): [] for channel in CHANNELS}}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[EXIT ZONES] Created template: {self.path.resolve()}")

    @staticmethod
    def _parse_zone(channel: int, raw: object, index: int) -> ExitZone:
        if not isinstance(raw, dict):
            raise ValueError(f"ch{channel} exit zone #{index} must be an object")
        name = str(raw.get("name", f"exit_{index + 1}")).strip()
        raw_points = raw.get("points")
        if not isinstance(raw_points, list) or len(raw_points) != 4:
            raise ValueError(f"ch{channel}/{name}: points must contain four [x,y] pairs")
        points: list[Point] = []
        for raw_point in raw_points:
            if not isinstance(raw_point, list) or len(raw_point) != 2:
                raise ValueError(f"ch{channel}/{name}: every point must be [x,y]")
            x, y = float(raw_point[0]), float(raw_point[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"ch{channel}/{name}: point {(x, y)} is outside [0,1]")
            points.append((x, y))
        contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
        if not cv2.isContourConvex(contour) or abs(float(cv2.contourArea(contour))) < 1e-6:
            raise ValueError(f"ch{channel}/{name}: polygon must be convex and non-zero")
        return ExitZone(
            channel=channel,
            name=name,
            points=(points[0], points[1], points[2], points[3]),
        )

    def reload(self) -> None:
        errors: list[str] = []
        parsed: dict[int, list[ExitZone]] = {channel: [] for channel in CHANNELS}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            channel_payload = payload.get("channels", payload)
            if not isinstance(channel_payload, dict):
                raise ValueError("top-level 'channels' must be an object")
            for channel in CHANNELS:
                raw_zones = channel_payload.get(str(channel), [])
                if not isinstance(raw_zones, list):
                    errors.append(f"ch{channel}: exit zones must be a list")
                    continue
                names: set[str] = set()
                for index, raw_zone in enumerate(raw_zones):
                    try:
                        zone = self._parse_zone(channel, raw_zone, index)
                    except Exception as error:
                        errors.append(str(error))
                        continue
                    if zone.name in names:
                        errors.append(f"ch{channel}: duplicate exit zone '{zone.name}'")
                        continue
                    names.add(zone.name)
                    parsed[channel].append(zone)
        except Exception as error:
            errors.append(f"Could not load {self.path}: {error}")

        with self.lock:
            self.zones_by_channel = {
                channel: tuple(zones) for channel, zones in parsed.items()
            }
            self.config_errors = tuple(errors)
            self.version += 1

        print(
            f"[EXIT ZONES] loaded={sum(len(v) for v in parsed.values())} "
            f"errors={len(errors)} path={self.path.resolve()}"
        )
        for message in errors:
            print(f"[EXIT ZONE ERROR] {message}")

    def zones_for_channel(self, channel: int) -> tuple[ExitZone, ...]:
        with self.lock:
            return self.zones_by_channel.get(channel, tuple())

    def snapshot(self) -> tuple[int, dict[int, tuple[ExitZone, ...]], tuple[str, ...]]:
        with self.lock:
            return self.version, dict(self.zones_by_channel), self.config_errors


# =============================================================================
# Thread-safe camera state
# =============================================================================


class ChannelState:
    def __init__(self, channel: int, frame_queue_size: int = CAPTURE_FRAME_QUEUE_SIZE) -> None:
        self.channel = channel
        self.lock = threading.Lock()
        self.status = "Starting"
        self.frame_id = 0
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_frame_at = 0.0
        self.frame_queue: deque[FramePacket] = deque(
            maxlen=max(1, int(frame_queue_size))
        )
        self.dropped_frames = 0
        self.capture_timestamps: deque[float] = deque(maxlen=120)
        self.processed_timestamps: deque[float] = deque(maxlen=120)
        self.motion_preview: Optional[np.ndarray] = None
        self.motion_score = 0.0
        self.motion_active_until = 0.0
        self.motion_frame_counter = 0
        self.last_scheduled_at = -1e9
        self.scheduler_skipped_frames = 0
        self.processed_frame_id = -1
        self.processed_frame: Optional[np.ndarray] = None
        self.visible_people = 0
        self.confirmed_people = 0
        self.inference_ms = 0.0
        self.updated_at = perf_counter()

    @staticmethod
    def _rate(timestamps: deque[float]) -> float:
        if len(timestamps) < 2:
            return 0.0
        duration = timestamps[-1] - timestamps[0]
        if duration <= 1e-6:
            return 0.0
        return float((len(timestamps) - 1) / duration)

    def set_status(self, status: str) -> None:
        with self.lock:
            self.status = status
            self.updated_at = perf_counter()

    def set_frame(self, frame: np.ndarray) -> None:
        now = perf_counter()

        # Motion analysis runs outside the state lock. The preview is tiny, and
        # evaluating every MOTION_ANALYSIS_STRIDE-th frame is enough to wake the
        # detector scheduler for fast movement without adding meaningful GPU
        # work or holding the capture-state lock during OpenCV operations.
        motion_preview: Optional[np.ndarray] = None
        with self.lock:
            self.motion_frame_counter += 1
            analyze_motion = (
                self.motion_frame_counter % max(1, MOTION_ANALYSIS_STRIDE) == 0
            )
            previous_preview = self.motion_preview
        if analyze_motion:
            frame_height, frame_width = frame.shape[:2]
            preview_width = min(MOTION_ANALYSIS_WIDTH, max(1, frame_width))
            preview_height = max(
                1, int(round(frame_height * preview_width / max(1, frame_width)))
            )
            motion_preview = cv2.resize(
                frame,
                (preview_width, preview_height),
                interpolation=cv2.INTER_AREA,
            )
            motion_preview = cv2.cvtColor(motion_preview, cv2.COLOR_BGR2GRAY)
            motion_preview = cv2.GaussianBlur(motion_preview, (5, 5), 0)

        with self.lock:
            if motion_preview is not None:
                if previous_preview is not None and previous_preview.shape == motion_preview.shape:
                    difference = cv2.absdiff(previous_preview, motion_preview)
                    changed = difference >= MOTION_PIXEL_THRESHOLD
                    raw_motion = float(np.count_nonzero(changed) / max(1, changed.size))
                    self.motion_score = (
                        MOTION_SCORE_ALPHA * raw_motion
                        + (1.0 - MOTION_SCORE_ALPHA) * self.motion_score
                    )
                    if raw_motion >= MOTION_ACTIVE_RATIO:
                        self.motion_active_until = max(
                            self.motion_active_until,
                            now + MOTION_ACTIVE_HOLD_SECONDS,
                        )
                else:
                    self.motion_score = max(self.motion_score, MOTION_ACTIVE_RATIO)
                    self.motion_active_until = now + MOTION_ACTIVE_HOLD_SECONDS
                self.motion_preview = motion_preview

            self.frame_id += 1
            self.latest_frame = frame
            self.latest_frame_at = now
            self.capture_timestamps.append(now)
            if len(self.frame_queue) == self.frame_queue.maxlen:
                # deque(maxlen=...) would silently discard the oldest packet;
                # count that event so overload is visible in the UI.
                self.dropped_frames += 1
            self.frame_queue.append(
                FramePacket(image=frame, frame_id=self.frame_id, captured_at=now)
            )
            self.updated_at = now

    def scheduling_info(self, now: float) -> tuple[int, float, bool, float, float]:
        with self.lock:
            return (
                len(self.frame_queue),
                self.motion_score,
                now <= self.motion_active_until,
                self.last_scheduled_at,
                self.latest_frame_at,
            )

    def get_latest_frame(self, now: Optional[float] = None) -> Optional[FramePacket]:
        with self.lock:
            if not self.frame_queue:
                return None
            # Live analytics values freshness over processing an old backlog.
            # Keep the newest packet and explicitly count scheduler-discarded
            # packets separately from capture-queue overflow.
            skipped = max(0, len(self.frame_queue) - 1)
            packet = self.frame_queue[-1]
            self.frame_queue.clear()
            self.scheduler_skipped_frames += skipped
            self.last_scheduled_at = perf_counter() if now is None else now
            return packet

    def get_next_frame(self) -> Optional[FramePacket]:
        with self.lock:
            if not self.frame_queue:
                return None
            # Frames returned by cv2.VideoCapture.read() are not mutated after
            # publication, so transferring the array reference avoids a costly
            # full-frame copy on every inference cycle.
            return self.frame_queue.popleft()

    def set_processed(
        self,
        frame: np.ndarray,
        source_frame_id: int,
        visible_people: int,
        confirmed_people: int,
        inference_ms: float,
    ) -> None:
        now = perf_counter()
        with self.lock:
            if source_frame_id < self.processed_frame_id:
                return
            self.processed_frame = frame
            self.processed_frame_id = source_frame_id
            self.visible_people = visible_people
            self.confirmed_people = confirmed_people
            self.inference_ms = inference_ms
            self.processed_timestamps.append(now)
            self.updated_at = now

    def reset_runtime(self) -> None:
        """Clear analytics/tracking-facing frame state without stopping capture."""
        with self.lock:
            self.frame_queue.clear()
            self.processed_frame = None
            self.processed_frame_id = -1
            self.visible_people = 0
            self.confirmed_people = 0
            self.inference_ms = 0.0
            self.processed_timestamps.clear()
            self.capture_timestamps.clear()
            self.dropped_frames = 0
            self.scheduler_skipped_frames = 0
            self.motion_preview = None
            self.motion_score = 0.0
            self.motion_active_until = 0.0
            self.motion_frame_counter = 0
            self.last_scheduled_at = -1e9
            self.updated_at = perf_counter()

    def snapshot(self) -> ChannelSnapshot:
        with self.lock:
            # The arrays are immutable after publication and replaced atomically,
            # so references are sufficient for display and avoid ten large copies
            # on every UI refresh.
            return ChannelSnapshot(
                channel=self.channel,
                status=self.status,
                frame=self.latest_frame,
                frame_id=self.frame_id,
                processed_frame=self.processed_frame,
                processed_frame_id=self.processed_frame_id,
                visible_people=self.visible_people,
                confirmed_people=self.confirmed_people,
                inference_ms=self.inference_ms,
                updated_at=self.updated_at,
                pending_frames=len(self.frame_queue),
                dropped_frames=self.dropped_frames,
                capture_fps=self._rate(self.capture_timestamps),
                processed_fps=self._rate(self.processed_timestamps),
                motion_score=self.motion_score,
                motion_active=perf_counter() <= self.motion_active_until,
                scheduler_skipped_frames=self.scheduler_skipped_frames,
            )


# =============================================================================
# Logging
# =============================================================================


class EventLogger:
    FIELDNAMES = [
        "timestamp", "event", "person_id", "channel", "local_id",
        "other_person_id", "other_channel", "other_local_id",
        "best_similarity", "second_similarity", "margin", "quality",
        "confidence", "details",
    ]

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.recent_messages: deque[str] = deque(maxlen=10)
        self.recent_events: deque[dict] = deque(maxlen=200)
        self.listeners: list = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with self.path.open("w", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.FIELDNAMES).writeheader()

    def add_listener(self, callback) -> None:
        with self.lock:
            if callback not in self.listeners:
                self.listeners.append(callback)

    def remove_listener(self, callback) -> None:
        with self.lock:
            self.listeners = [item for item in self.listeners if item is not callback]

    def log(
        self,
        event: str,
        person_id: Optional[int],
        channel: int,
        local_id: int,
        *,
        other_person_id: Optional[int] = None,
        other_channel: Optional[int] = None,
        other_local_id: Optional[int] = None,
        best_similarity: Optional[float] = None,
        second_similarity: Optional[float] = None,
        margin: Optional[float] = None,
        quality: Optional[float] = None,
        confidence: float = 0.0,
        details: str = "",
    ) -> None:
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        row = {
            "timestamp": timestamp,
            "event": event,
            "person_id": "" if person_id is None else person_id,
            "channel": channel,
            "local_id": local_id,
            "other_person_id": "" if other_person_id is None else other_person_id,
            "other_channel": "" if other_channel is None else other_channel,
            "other_local_id": "" if other_local_id is None else other_local_id,
            "best_similarity": "" if best_similarity is None else f"{best_similarity:.5f}",
            "second_similarity": "" if second_similarity is None else f"{second_similarity:.5f}",
            "margin": "" if margin is None else f"{margin:.5f}",
            "quality": "" if quality is None else f"{quality:.5f}",
            "confidence": f"{confidence:.5f}",
            "details": details,
        }
        pid_text = "P?" if person_id is None else f"P{person_id}"
        message = f"{event} {pid_text} ch{channel}/L{local_id}"
        if best_similarity is not None:
            message += f" s={best_similarity:.3f}"
        if margin is not None:
            message += f" m={margin:.3f}"
        if details:
            message += f" {details}"
        with self.lock:
            with self.path.open("a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.FIELDNAMES).writerow(row)
            self.recent_messages.appendleft(message)
            self.recent_events.appendleft(dict(row))
            listeners = list(self.listeners)
        print(f"[{timestamp}] {message}")
        for listener in listeners:
            try:
                listener(dict(row), message)
            except Exception as error:
                print(f"[EVENT LISTENER ERROR] {error}")

    def reset_runtime(self, *, truncate_file: bool = True) -> None:
        """Clear current event history while preserving listeners and log path."""
        with self.lock:
            self.recent_messages.clear()
            self.recent_events.clear()
            if truncate_file:
                with self.path.open("w", newline="", encoding="utf-8") as handle:
                    csv.DictWriter(handle, fieldnames=self.FIELDNAMES).writeheader()

    def recent(self, count: int = 6) -> list[str]:
        with self.lock:
            return list(self.recent_messages)[:count]

    def recent_event_rows(self, count: int = 50) -> list[dict]:
        with self.lock:
            return [dict(row) for row in list(self.recent_events)[:count]]

# =============================================================================
# Workstation topology, ROI analysis, and cross-view security state
# =============================================================================

IdentityKey = tuple[str, int, int]  # ("P", global_id, 0) or ("L", channel, local_id)


@dataclass(frozen=True)
class WorkstationZone:
    channel: int
    workstation_id: int
    name: str
    points: tuple[Point, ...]


@dataclass(frozen=True)
class WorkstationRoi:
    workstation_id: int
    channel: int
    points: tuple[Point, ...]


@dataclass(frozen=True)
class WorkstationAssociationCandidate:
    workstation_id: int
    identity_key: IdentityKey
    channel: int
    local_id: int
    person_id: Optional[int]
    distance_ratio: float
    confidence: float
    observed_at: float


@dataclass
class WorkstationAssociation:
    workstation_id: int
    identity_key: IdentityKey
    channel: int
    local_id: int
    person_id: Optional[int]
    distance_ratio: float
    assigned_at: float
    last_seen_at: float


@dataclass
class AssociationHistoryEntry:
    workstation_id: int
    identity_key: IdentityKey
    channel: int
    local_id: int
    person_id: Optional[int]
    started_at: float
    last_seen_at: float


@dataclass
class PoseHistoryEntry:
    identity_key: IdentityKey
    channel: int
    local_id: int
    person_id: Optional[int]
    workstation_ids: tuple[int, ...]
    observed_at: float
    reason: str
    score: int


@dataclass
class PersonSecurityRecord:
    identity_key: IdentityKey
    last_channel: int = -1
    last_local_id: int = -1
    last_person_id: Optional[int] = None
    pre_suspect_workstations: dict[int, float] = field(default_factory=dict)
    incident_levels: dict[int, str] = field(default_factory=dict)
    incident_expires_at: dict[int, float] = field(default_factory=dict)
    armed_incidents: set[int] = field(default_factory=set)
    permanent_thief: bool = False
    last_pose_candidate_at: float = -1e9
    last_reason: str = ""

    def prune_pending(self, now: float, pre_suspect_ttl: float) -> None:
        self.pre_suspect_workstations = {
            workstation_id: timestamp
            for workstation_id, timestamp in self.pre_suspect_workstations.items()
            if now - timestamp <= pre_suspect_ttl
        }
        expired = {
            incident_id
            for incident_id, expires_at in self.incident_expires_at.items()
            if now >= expires_at
            and self.incident_levels.get(incident_id) != STATUS_THIEF
        }
        for incident_id in expired:
            self.incident_levels.pop(incident_id, None)
            self.incident_expires_at.pop(incident_id, None)
            self.armed_incidents.discard(incident_id)

    def status(self, now: float, pre_suspect_ttl: float) -> str:
        self.prune_pending(now, pre_suspect_ttl)
        if self.permanent_thief or any(
            level == STATUS_THIEF for level in self.incident_levels.values()
        ):
            return STATUS_THIEF
        if self.incident_levels or self.pre_suspect_workstations:
            return STATUS_SUSPECT
        return STATUS_NEUTRAL


@dataclass(frozen=True)
class WorkstationStaticSnapshot:
    workstation_id: int
    channel: int
    started_at: float
    completed_at: float
    sample_count: int
    avg_area_px: float
    mean_mask: np.ndarray
    binary_mask: np.ndarray
    mean_gray: np.ndarray


@dataclass
class WorkstationIncident:
    incident_id: int
    workstation_id: int
    channel: int
    triggered_at: float
    baseline: WorkstationStaticSnapshot
    post_motion: WorkstationStaticSnapshot
    area_lost_px: float
    area_lost_ratio: float
    affected_keys: set[IdentityKey] = field(default_factory=set)
    sem_area_lost_px: float = 0.0
    seg_area_lost_px: float = 0.0
    refuted: bool = False
    refutation_method: str = ""
    refuted_at: float = -1e9
    expired_unmatched: bool = False
    expired_at: float = -1e9
    triggered_at_iso: str = ""


@dataclass(frozen=True)
class WorkstationMaskAnalysis:
    rendered: np.ndarray
    selected_mask: np.ndarray
    selected_area_px: int
    seg_area_px: int
    sem_area_px: int
    instance_count: int
    discarded_large: int
    roi_gray: np.ndarray
    sem_valid: bool = True
    sem_rejected: bool = False
    sem_roi_fraction: float = 0.0
    visual_state: str = "STATIC"
    refute_remaining: float = 0.0


@dataclass(frozen=True)
class WorkstationWorkerSnapshot:
    workstation_id: int
    channel: int
    status: str
    frame: Optional[np.ndarray]
    phase: str
    motion_ratio: float
    motion_active: bool
    current_area_px: float
    baseline_area_px: float
    sample_count: int
    static_elapsed: float
    incident_id: Optional[int]
    last_steal_at: Optional[str]
    window3_mean_px: float
    window5_mean_px: float
    settling_mean_px: float
    settling_elapsed: float
    settling_count: int
    last_settling_text: Optional[str]
    updated_at: float
    inference_ms: float
    current_sem_area_px: float = 0.0
    current_seg_area_px: float = 0.0
    current_seg_count: float = 0.0
    static_sem_area_px: float = 0.0
    static_seg_area_px: float = 0.0
    static_seg_count: float = 0.0
    window5_sem_area_px: float = 0.0
    window5_seg_area_px: float = 0.0
    window5_seg_count: float = 0.0
    settling_sem_area_px: float = 0.0
    settling_seg_area_px: float = 0.0
    settling_seg_count: float = 0.0
    settling_remaining: float = 0.0
    sem_delta_px: float = 0.0
    seg_delta_px: float = 0.0
    mean_area_delta_px: float = 0.0
    settling_conclusion: str = ""
    static_ready: bool = False
    static_required_samples: int = 0
    static_required_seconds: float = 0.0
    sem_enabled: bool = False
    seg_enabled: bool = False
    sem_rejected: bool = False
    sem_roi_fraction: float = 0.0
    visual_state: str = "STATIC"
    refute_remaining: float = 0.0


class WorkstationZoneConfig:
    """Arbitrary overview polygons carrying global workstation IDs."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.version = 0
        self.zones_by_channel: dict[int, tuple[WorkstationZone, ...]] = {
            channel: tuple() for channel in CHANNELS
        }
        self.config_errors: tuple[str, ...] = tuple()
        self.ensure_template()
        self.reload()

    def ensure_template(self) -> None:
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"channels": {str(channel): [] for channel in CHANNELS}}, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _parse(channel: int, raw: object, index: int) -> WorkstationZone:
        if not isinstance(raw, dict):
            raise ValueError(f"ch{channel} workstation zone #{index} must be an object")
        workstation_id = int(raw.get("workstation_id"))
        if workstation_id not in WORKSTATION_CHANNEL_BY_ID:
            raise ValueError(
                f"ch{channel} workstation_id={workstation_id} is absent from "
                "WORKSTATION_CHANNEL_BY_ID"
            )
        name = str(raw.get("name", f"ws{workstation_id}_{index + 1}")).strip()
        raw_points = raw.get("points")
        if not isinstance(raw_points, list) or len(raw_points) < 3:
            raise ValueError(f"ch{channel}/{name}: points must contain at least 3 pairs")
        points: list[Point] = []
        for item in raw_points:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError(f"ch{channel}/{name}: every point must be [x,y]")
            x, y = float(item[0]), float(item[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"ch{channel}/{name}: point {(x, y)} is outside [0,1]")
            points.append((x, y))
        contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
        if abs(float(cv2.contourArea(contour))) < 1e-6:
            raise ValueError(f"ch{channel}/{name}: polygon area is zero")
        return WorkstationZone(
            channel=channel,
            workstation_id=workstation_id,
            name=name,
            points=tuple(points),
        )

    def reload(self) -> None:
        parsed = {channel: [] for channel in CHANNELS}
        errors: list[str] = []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            raw_channels = payload.get("channels", payload)
            if not isinstance(raw_channels, dict):
                raise ValueError("top-level channels must be an object")
            for channel in CHANNELS:
                raw_zones = raw_channels.get(str(channel), [])
                if not isinstance(raw_zones, list):
                    errors.append(f"ch{channel}: zones must be a list")
                    continue
                for index, raw in enumerate(raw_zones):
                    try:
                        parsed[channel].append(self._parse(channel, raw, index))
                    except Exception as error:
                        errors.append(str(error))
        except Exception as error:
            errors.append(f"Could not load {self.path}: {error}")
        with self.lock:
            self.zones_by_channel = {
                channel: tuple(values) for channel, values in parsed.items()
            }
            self.config_errors = tuple(errors)
            self.version += 1
        print(
            f"[WORKSTATION ZONES] loaded={sum(len(v) for v in parsed.values())} "
            f"errors={len(errors)} path={self.path.resolve()}"
        )
        for error in errors:
            print(f"[WORKSTATION ZONE ERROR] {error}")

    def zones_for_channel(self, channel: int) -> tuple[WorkstationZone, ...]:
        with self.lock:
            return self.zones_by_channel.get(channel, tuple())

    def append_zone(
        self,
        channel: int,
        workstation_id: int,
        name: str,
        points: list[Point],
        *,
        replace_same_workstation: bool = False,
    ) -> None:
        payload: dict = {"channels": {str(value): [] for value in CHANNELS}}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                raw = loaded.get("channels", loaded)
                if isinstance(raw, dict):
                    payload["channels"].update(raw)
            except Exception:
                pass
        channel_zones = payload["channels"].setdefault(str(channel), [])
        if replace_same_workstation:
            channel_zones = [
                item
                for item in channel_zones
                if not isinstance(item, dict)
                or int(item.get("workstation_id", -1)) != workstation_id
            ]
        channel_zones.append(
            {
                "workstation_id": workstation_id,
                "name": name,
                "points": [[float(x), float(y)] for x, y in points],
            }
        )
        payload["channels"][str(channel)] = channel_zones
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)
        self.reload()

    def delete_last(self, channel: int, workstation_id: int) -> bool:
        if not self.path.exists():
            return False
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        raw_channels = payload.get("channels", payload)
        zones = list(raw_channels.get(str(channel), []))
        for index in range(len(zones) - 1, -1, -1):
            item = zones[index]
            if isinstance(item, dict) and int(item.get("workstation_id", -1)) == workstation_id:
                del zones[index]
                raw_channels[str(channel)] = zones
                if "channels" in payload:
                    payload["channels"] = raw_channels
                else:
                    payload = {"channels": raw_channels}
                temporary = self.path.with_suffix(self.path.suffix + ".tmp")
                temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                temporary.replace(self.path)
                self.reload()
                return True
        return False


class WorkstationRoiConfig:
    """One arbitrary ROI per global workstation ID."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.rois: dict[int, WorkstationRoi] = {}
        self.errors: tuple[str, ...] = tuple()
        self.ensure_template()
        self.reload()

    def ensure_template(self) -> None:
        if self.path.exists():
            return
        payload = {
            "workstations": {
                str(workstation_id): {
                    "channel": channel,
                    "points": [],
                }
                for workstation_id, channel in LINKED_WORKSTATION_CHANNEL_BY_ID.items()
            }
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def reload(self) -> None:
        parsed: dict[int, WorkstationRoi] = {}
        errors: list[str] = []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            raw_workstations = payload.get("workstations", payload)
            if not isinstance(raw_workstations, dict):
                raise ValueError("top-level workstations must be an object")
            for workstation_id, channel in LINKED_WORKSTATION_CHANNEL_BY_ID.items():
                raw = raw_workstations.get(str(workstation_id))
                if not isinstance(raw, dict):
                    continue
                configured_channel = int(raw.get("channel", channel))
                if configured_channel != channel:
                    errors.append(
                        f"WS{workstation_id}: ROI channel {configured_channel} does not match "
                        f"WORKSTATION_CHANNEL_BY_ID channel {channel}"
                    )
                    continue
                raw_points = raw.get("points", [])
                if not isinstance(raw_points, list) or len(raw_points) < 3:
                    continue
                points: list[Point] = []
                valid = True
                for item in raw_points:
                    try:
                        x, y = float(item[0]), float(item[1])
                    except Exception:
                        valid = False
                        break
                    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                        valid = False
                        break
                    points.append((x, y))
                if not valid:
                    errors.append(f"WS{workstation_id}: invalid ROI points")
                    continue
                parsed[workstation_id] = WorkstationRoi(
                    workstation_id=workstation_id,
                    channel=channel,
                    points=tuple(points),
                )
        except Exception as error:
            errors.append(f"Could not load {self.path}: {error}")
        with self.lock:
            self.rois = parsed
            self.errors = tuple(errors)
        print(
            f"[WORKSTATION ROIS] loaded={len(parsed)}/{len(LINKED_WORKSTATION_CHANNEL_BY_ID)} "
            f"errors={len(errors)} path={self.path.resolve()}"
        )
        for error in errors:
            print(f"[WORKSTATION ROI ERROR] {error}")

    def roi_for(self, workstation_id: int) -> Optional[WorkstationRoi]:
        with self.lock:
            return self.rois.get(workstation_id)

    def save_roi(self, workstation_id: int, points: list[Point]) -> None:
        channel = workstation_feed_channel(workstation_id)
        if channel is None:
            raise RuntimeError(
                f"WS{workstation_id} has no linked workstation channel; ROI markup is unavailable"
            )
        payload: dict = {"workstations": {}}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                raw = loaded.get("workstations", loaded)
                if isinstance(raw, dict):
                    payload["workstations"].update(raw)
            except Exception:
                pass
        payload["workstations"][str(workstation_id)] = {
            "channel": channel,
            "points": [[float(x), float(y)] for x, y in points],
            "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)
        self.reload()



class HotspotConfig:
    """Persistent, segment-relative concealment hotspot definitions."""

    REQUIRED = {
        "name", "anchor_a", "anchor_b", "along", "normal_offset",
        "threshold", "trigger_hands", "bilateral", "mirror_name", "enabled",
    }

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.lock = threading.RLock()
        self.payload: dict = {"version": 1, "hotspots": []}
        self.reload()

    @staticmethod
    def _swap_side(name: str) -> str:
        if name == "left":
            return "right"
        if name == "right":
            return "left"
        if name.startswith("left_"):
            return "right_" + name[5:]
        if name.startswith("right_"):
            return "left_" + name[6:]
        return name

    @classmethod
    def _validate_definition(cls, raw: object, index: int) -> dict:
        if not isinstance(raw, dict):
            raise ValueError(f"hotspot #{index + 1} must be an object")
        name = str(raw.get("name", "")).strip()
        if not name:
            raise ValueError(f"hotspot #{index + 1} has no name")
        anchor_a = str(raw.get("anchor_a", "")).strip()
        anchor_b = str(raw.get("anchor_b", "")).strip()
        if not anchor_a or not anchor_b:
            raise ValueError(f"hotspot {name}: anchor_a and anchor_b are required")
        threshold = float(raw.get("threshold", 0.0))
        if not 0.01 <= threshold <= 2.0:
            raise ValueError(f"hotspot {name}: threshold must be in [0.01, 2.0]")
        hands = raw.get("trigger_hands", ["left", "right"])
        if not isinstance(hands, list) or not hands:
            raise ValueError(f"hotspot {name}: trigger_hands must be a non-empty list")
        normalized_hands = []
        for hand in hands:
            hand = str(hand).lower()
            if hand not in {"left", "right"}:
                raise ValueError(f"hotspot {name}: unsupported hand {hand!r}")
            if hand not in normalized_hands:
                normalized_hands.append(hand)
        bilateral = bool(raw.get("bilateral", False))
        mirror_name = str(raw.get("mirror_name", "")).strip()
        if bilateral and not mirror_name:
            raise ValueError(f"hotspot {name}: mirror_name is required when bilateral")
        return {
            "name": name,
            "anchor_a": anchor_a,
            "anchor_b": anchor_b,
            "along": float(raw.get("along", 0.5)),
            "normal_offset": float(raw.get("normal_offset", 0.0)),
            "threshold": threshold,
            "trigger_hands": normalized_hands,
            "bilateral": bilateral,
            "mirror_name": mirror_name,
            "enabled": bool(raw.get("enabled", True)),
        }

    def reload(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Hotspot JSON is missing: {self.path}. Copy concealment_hotspots.json "
                "next to the pipeline or pass --hotspots /path/to/file.json."
            )
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("hotspot JSON must be an object")
        definitions = raw.get("hotspots", [])
        if not isinstance(definitions, list):
            raise ValueError("hotspot JSON field 'hotspots' must be a list")
        parsed = [self._validate_definition(item, i) for i, item in enumerate(definitions)]
        names: set[str] = set()
        for item in parsed:
            for name in (item["name"], item["mirror_name"] if item["bilateral"] else ""):
                if not name:
                    continue
                if name in names:
                    raise ValueError(f"duplicate resolved hotspot name: {name}")
                names.add(name)
        with self.lock:
            self.payload = {"version": int(raw.get("version", 1)), "hotspots": parsed}
        print(f"[HOTSPOTS] loaded={len(parsed)} path={self.path.resolve()}")

    def snapshot(self) -> dict:
        with self.lock:
            return json.loads(json.dumps(self.payload))

    def save_payload(self, payload: dict) -> dict:
        definitions = payload.get("hotspots", [])
        if not isinstance(definitions, list):
            raise ValueError("hotspots must be a list")
        parsed = [self._validate_definition(item, i) for i, item in enumerate(definitions)]
        names: set[str] = set()
        for item in parsed:
            resolved_names = [item["name"]]
            if item["bilateral"]:
                resolved_names.append(item["mirror_name"])
            for name in resolved_names:
                if name in names:
                    raise ValueError(f"duplicate resolved hotspot name: {name}")
                names.add(name)
        saved = {"version": int(payload.get("version", 1)), "hotspots": parsed}
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)
        self.reload()
        return self.snapshot()

    @staticmethod
    def _resolve_point(
        definition: dict,
        points: dict[str, Point],
        torso_scale: float,
        *,
        mirrored: bool,
    ) -> Optional[Point]:
        anchor_a_name = definition["anchor_a"]
        anchor_b_name = definition["anchor_b"]
        normal_offset = float(definition["normal_offset"])
        if mirrored:
            anchor_a_name = HotspotConfig._swap_side(anchor_a_name)
            anchor_b_name = HotspotConfig._swap_side(anchor_b_name)
            normal_offset = -normal_offset
        a = points.get(anchor_a_name)
        b = points.get(anchor_b_name)
        if a is None or b is None:
            return None
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        along = float(definition["along"])
        x = a[0] + along * dx
        y = a[1] + along * dy
        if length > 1e-6:
            x += normal_offset * torso_scale * (-dy / length)
            y += normal_offset * torso_scale * (dx / length)
        return float(x), float(y)

    def resolved(
        self,
        points: dict[str, Point],
        torso_scale: float,
    ) -> list[dict]:
        with self.lock:
            definitions = [dict(item) for item in self.payload["hotspots"]]
        output: list[dict] = []
        for definition in definitions:
            if not definition["enabled"]:
                continue
            point = self._resolve_point(definition, points, torso_scale, mirrored=False)
            if point is not None:
                output.append({
                    "name": definition["name"],
                    "point": point,
                    "threshold": definition["threshold"],
                    "trigger_hands": tuple(definition["trigger_hands"]),
                })
            if definition["bilateral"]:
                point = self._resolve_point(definition, points, torso_scale, mirrored=True)
                if point is not None:
                    output.append({
                        "name": definition["mirror_name"],
                        "point": point,
                        "threshold": definition["threshold"],
                        "trigger_hands": tuple(
                            self._swap_side(hand)
                            for hand in definition["trigger_hands"]
                        ),
                    })
        return output

    def apply(self, points: dict[str, Point], torso_scale: float) -> dict[str, dict]:
        resolved = self.resolved(points, torso_scale)
        for item in resolved:
            points[item["name"]] = item["point"]
        return {item["name"]: item for item in resolved}

    def threshold_map(self) -> dict[str, dict]:
        # Resolution does not require actual points for names/thresholds.
        with self.lock:
            definitions = [dict(item) for item in self.payload["hotspots"]]
        output: dict[str, dict] = {}
        for item in definitions:
            if not item["enabled"]:
                continue
            output[item["name"]] = {
                "threshold": item["threshold"],
                "trigger_hands": tuple(item["trigger_hands"]),
            }
            if item["bilateral"]:
                output[item["mirror_name"]] = {
                    "threshold": item["threshold"],
                    "trigger_hands": tuple(
                        self._swap_side(hand) for hand in item["trigger_hands"]
                    ),
                }
        return output


class PersonColorConfig:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.lock = threading.RLock()
        self.colors: dict[int, tuple[int, int, int]] = {}
        self.hex_colors: dict[int, str] = {}
        self.reload()

    def reload(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Person color dictionary is missing: {self.path}. Copy person_colors.json "
                "next to the pipeline or pass --person-colors /path/to/file.json."
            )
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("person color JSON must be an object")
        colors: dict[int, tuple[int, int, int]] = {}
        hex_colors: dict[int, str] = {}
        for key, value in raw.items():
            person_id = int(key)
            text = str(value).strip().upper()
            if not re.fullmatch(r"#[0-9A-F]{6}", text):
                raise ValueError(f"invalid color for person {person_id}: {value!r}")
            red = int(text[1:3], 16)
            green = int(text[3:5], 16)
            blue = int(text[5:7], 16)
            colors[person_id] = (blue, green, red)
            hex_colors[person_id] = text
        with self.lock:
            self.colors = colors
            self.hex_colors = hex_colors
        print(f"[PERSON COLORS] loaded={len(colors)} path={self.path.resolve()}")

    def bgr(self, person_id: Optional[int]) -> tuple[int, int, int]:
        if person_id is None:
            return (128, 128, 128)
        with self.lock:
            return self.colors.get(int(person_id), (128, 128, 128))

    def css(self, person_id: Optional[int]) -> str:
        if person_id is None:
            return "#808080"
        with self.lock:
            return self.hex_colors.get(int(person_id), "#808080")


def workstation_polygon_pixels(
    points: tuple[Point, ...] | list[Point],
    width: int,
    height: int,
) -> np.ndarray:
    return np.asarray(
        [
            [
                int(round(np.clip(x, 0.0, 1.0) * max(1, width - 1))),
                int(round(np.clip(y, 0.0, 1.0) * max(1, height - 1))),
            ]
            for x, y in points
        ],
        dtype=np.int32,
    )


def track_workstation_anchors(track: LocalPersonTrack) -> tuple[list[Point], float]:
    anchors: list[Point] = []
    torso_scale = max(8.0, 0.30 * max(1.0, track.box[3] - track.box[1]))
    if track.derived_pose is not None:
        torso_scale = max(8.0, track.derived_pose.torso_scale)
        for name in (
            "left_palm", "right_palm", "left_wrist", "right_wrist",
            "torso_center", "hip_center", "shoulder_center",
        ):
            point = track.derived_pose.get(name)
            if point is not None:
                anchors.append(point)
    anchors.append(box_center(track.box))
    return anchors, torso_scale


def track_to_workstation_distance_ratio(
    track: LocalPersonTrack,
    zone: WorkstationZone,
    frame_width: int,
    frame_height: int,
) -> float:
    polygon = workstation_polygon_pixels(zone.points, frame_width, frame_height)
    if polygon.shape[0] < 3:
        return float("inf")
    anchors, torso_scale = track_workstation_anchors(track)
    centroid = tuple(np.mean(polygon.astype(np.float32), axis=0).tolist())
    best = float("inf")
    for anchor in anchors:
        signed_distance = cv2.pointPolygonTest(
            polygon.reshape((-1, 1, 2)).astype(np.float32),
            (float(anchor[0]), float(anchor[1])),
            True,
        )
        if signed_distance >= 0.0:
            tie_breaker = euclidean_distance(anchor, centroid) / max(1.0, torso_scale)
            candidate = 0.001 * tie_breaker
        else:
            candidate = (-signed_distance) / max(1.0, torso_scale)
        best = min(best, candidate)
    return best


class SecurityCoordinator:
    """Thread-safe bridge between overview tracks and workstation incidents.

    Suspect correlations live for five minutes. A confirmed thief state is
    permanent. Association and pose histories are retained for dashboard
    navigation and for matching events in either temporal order.
    """

    PRE_STEAL_POSE_TTL_SECONDS = SECURITY_CORRELATION_SECONDS

    def __init__(self, registry: "PersonRegistry", event_logger: EventLogger) -> None:
        self.registry = registry
        self.event_logger = event_logger
        self.lock = threading.RLock()
        self.records: dict[IdentityKey, PersonSecurityRecord] = {}
        self.channel_candidates: dict[int, tuple[float, list[WorkstationAssociationCandidate]]] = {}
        self.associations: dict[int, WorkstationAssociation] = {}
        self.association_history: deque[AssociationHistoryEntry] = deque(maxlen=6000)
        self.active_history_by_workstation: dict[int, AssociationHistoryEntry] = {}
        self.pose_history: deque[PoseHistoryEntry] = deque(maxlen=3000)
        self.incidents: dict[int, WorkstationIncident] = {}
        self.active_incident_by_workstation: dict[int, int] = {}
        self.next_incident_id = 1

    def reset_runtime(self) -> None:
        with self.lock:
            self.records.clear()
            self.channel_candidates.clear()
            self.associations.clear()
            self.association_history.clear()
            self.active_history_by_workstation.clear()
            self.pose_history.clear()
            self.incidents.clear()
            self.active_incident_by_workstation.clear()
            self.next_incident_id = 1

    def incident_by_id(self, incident_id: Optional[int]) -> Optional[WorkstationIncident]:
        if incident_id is None:
            return None
        with self.lock:
            return self.incidents.get(int(incident_id))

    def _identity_key(self, track: LocalPersonTrack) -> IdentityKey:
        if track.global_id is not None:
            return ("P", int(self.registry.resolve(track.global_id)), 0)
        return ("L", int(track.channel), int(track.local_id))

    def _record_for_key(self, key: IdentityKey) -> PersonSecurityRecord:
        record = self.records.get(key)
        if record is None:
            record = PersonSecurityRecord(identity_key=key)
            self.records[key] = record
        return record

    def _prune_history(self, now: float) -> None:
        cutoff = now - ASSOCIATION_HISTORY_SECONDS
        while self.association_history and self.association_history[0].last_seen_at < cutoff:
            entry = self.association_history[0]
            if self.active_history_by_workstation.get(entry.workstation_id) is entry:
                break
            self.association_history.popleft()
        while self.pose_history and self.pose_history[0].observed_at < cutoff:
            self.pose_history.popleft()

    def _expire_pending(self, now: float) -> None:
        self._prune_history(now)
        for key, record in list(self.records.items()):
            before = (
                STATUS_THIEF if record.permanent_thief else
                (STATUS_SUSPECT if record.incident_levels or record.pre_suspect_workstations else STATUS_NEUTRAL)
            )
            expired_incidents = {
                incident_id
                for incident_id, expires_at in list(record.incident_expires_at.items())
                if now >= expires_at
                and record.incident_levels.get(incident_id) != STATUS_THIEF
            }
            record.prune_pending(now, self.PRE_STEAL_POSE_TTL_SECONDS)
            after = record.status(now, self.PRE_STEAL_POSE_TTL_SECONDS)
            if before == STATUS_SUSPECT and after == STATUS_NEUTRAL:
                self._log_identity_event(
                    "SUSPECT_TIMEOUT_CLEARED",
                    key,
                    record.last_channel,
                    record.last_local_id,
                    details=f"expired_incidents={sorted(expired_incidents)}",
                )
        for workstation_id, incident_id in list(self.active_incident_by_workstation.items()):
            incident = self.incidents.get(incident_id)
            if incident is None or incident.refuted:
                self.active_incident_by_workstation.pop(workstation_id, None)
                continue
            if now - incident.triggered_at < SECURITY_CORRELATION_SECONDS:
                continue
            matched_thief = any(
                self.records.get(key) is not None
                and self.records[key].permanent_thief
                for key in incident.affected_keys
            )
            if matched_thief:
                # Close the active correlation window but retain the incident.
                self.active_incident_by_workstation.pop(workstation_id, None)
                continue
            incident.expired_unmatched = True
            incident.expired_at = now
            for key in list(incident.affected_keys):
                record = self.records.get(key)
                if record is None:
                    continue
                if record.incident_levels.get(incident_id) != STATUS_THIEF:
                    record.incident_levels.pop(incident_id, None)
                    record.incident_expires_at.pop(incident_id, None)
                    record.armed_incidents.discard(incident_id)
            self.active_incident_by_workstation.pop(workstation_id, None)
            emit_ui_event(
                "security",
                f"WS{workstation_id} steal correlation expired with no suspicious action",
                workstation_id=workstation_id,
                channel=incident.channel,
                event_type="WORKSTATION_STEAL_TIMEOUT",
                details={"workstation_id": workstation_id},
            )

    def _promote_local_identity(self, channel: int, local_id: int, person_id: int) -> IdentityKey:
        local_key = ("L", int(channel), int(local_id))
        person_key = ("P", int(person_id), 0)
        local_record = self.records.pop(local_key, None)
        person_record = self._record_for_key(person_key)
        if local_record is not None:
            person_record.pre_suspect_workstations.update(local_record.pre_suspect_workstations)
            for incident_id, level in local_record.incident_levels.items():
                if level == STATUS_THIEF or incident_id not in person_record.incident_levels:
                    person_record.incident_levels[incident_id] = level
            person_record.incident_expires_at.update(local_record.incident_expires_at)
            person_record.armed_incidents.update(local_record.armed_incidents)
            person_record.permanent_thief |= local_record.permanent_thief
            person_record.last_pose_candidate_at = max(
                person_record.last_pose_candidate_at, local_record.last_pose_candidate_at
            )
            if local_record.last_reason:
                person_record.last_reason = local_record.last_reason
        for association in self.associations.values():
            if association.identity_key == local_key:
                association.identity_key = person_key
                association.person_id = person_id
        for entry in self.association_history:
            if entry.identity_key == local_key:
                entry.identity_key = person_key
                entry.person_id = person_id
        for entry in self.pose_history:
            if entry.identity_key == local_key:
                entry.identity_key = person_key
                entry.person_id = person_id
        for incident in self.incidents.values():
            if local_key in incident.affected_keys:
                incident.affected_keys.discard(local_key)
                incident.affected_keys.add(person_key)
        return person_key

    def invalidate_uncertain_local_track(
        self,
        channel: int,
        local_id: int,
        now: Optional[float] = None,
    ) -> None:
        """Remove local-only status/association state after identity ambiguity."""
        timestamp = perf_counter() if now is None else now
        local_key: IdentityKey = ("L", int(channel), int(local_id))
        with self.lock:
            self.records.pop(local_key, None)
            self.pose_history = deque(
                (entry for entry in self.pose_history if entry.identity_key != local_key),
                maxlen=self.pose_history.maxlen,
            )
            for workstation_id, association in list(self.associations.items()):
                if association.channel == channel and association.local_id == local_id:
                    self.associations.pop(workstation_id, None)
                    self._record_association(workstation_id, None, timestamp)
            for source_channel, (observed_at, candidates) in list(self.channel_candidates.items()):
                filtered = [
                    candidate for candidate in candidates
                    if not (candidate.channel == channel and candidate.local_id == local_id)
                ]
                self.channel_candidates[source_channel] = (observed_at, filtered)
            for incident in self.incidents.values():
                incident.affected_keys.discard(local_key)

    def register_track(self, track: LocalPersonTrack) -> IdentityKey:
        with self.lock:
            if track.identity_quarantined:
                key = ("L", int(track.channel), int(track.local_id))
            elif track.global_id is not None:
                person_id = int(self.registry.resolve(track.global_id))
                key = self._promote_local_identity(track.channel, track.local_id, person_id)
            else:
                key = ("L", int(track.channel), int(track.local_id))
            record = self._record_for_key(key)
            record.last_channel = int(track.channel)
            record.last_local_id = int(track.local_id)
            record.last_person_id = None if key[0] == "L" else key[1]
            return key

    def update_overview_channel(
        self,
        channel: int,
        tracks: list[LocalPersonTrack],
        zone_config: WorkstationZoneConfig,
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> None:
        candidates: list[WorkstationAssociationCandidate] = []
        zones = zone_config.zones_for_channel(channel)
        with self.lock:
            self._expire_pending(now)
            for track in tracks:
                track.channel = channel
                # Identity quarantine freezes helmet/symbol evidence only.  The
                # local trajectory remains a valid P? security subject and may
                # associate with a workstation while its hat code is rebuilt.
                key = self.register_track(track)
                person_id = key[1] if key[0] == "P" else None
                best_by_workstation: dict[int, float] = {}
                for zone in zones:
                    distance_ratio = track_to_workstation_distance_ratio(
                        track, zone, frame_width, frame_height
                    )
                    if distance_ratio > WORKSTATION_ASSOCIATION_MAX_TORSO_DISTANCE:
                        continue
                    best_by_workstation[zone.workstation_id] = min(
                        best_by_workstation.get(zone.workstation_id, float("inf")),
                        distance_ratio,
                    )
                for workstation_id, distance_ratio in best_by_workstation.items():
                    candidates.append(WorkstationAssociationCandidate(
                        workstation_id=workstation_id,
                        identity_key=key,
                        channel=channel,
                        local_id=track.local_id,
                        person_id=person_id,
                        distance_ratio=distance_ratio,
                        confidence=track.confidence,
                        observed_at=now,
                    ))
            self.channel_candidates[channel] = (now, candidates)
            self._recompute_associations(now)

    def _record_association(
        self,
        workstation_id: int,
        association: Optional[WorkstationAssociation],
        now: float,
    ) -> None:
        current = self.active_history_by_workstation.get(workstation_id)
        if association is None:
            if current is not None:
                current.last_seen_at = now
                self.active_history_by_workstation.pop(workstation_id, None)
            return
        if current is not None and current.identity_key == association.identity_key:
            current.last_seen_at = now
            current.channel = association.channel
            current.local_id = association.local_id
            current.person_id = association.person_id
            return
        if current is not None:
            current.last_seen_at = now
        entry = AssociationHistoryEntry(
            workstation_id=workstation_id,
            identity_key=association.identity_key,
            channel=association.channel,
            local_id=association.local_id,
            person_id=association.person_id,
            started_at=now,
            last_seen_at=now,
        )
        self.association_history.append(entry)
        self.active_history_by_workstation[workstation_id] = entry
        identity = f"P{association.person_id}" if association.person_id is not None else f"L{association.local_id}"
        emit_ui_event(
            "association",
            f"{identity} is associated with WS{workstation_id} through channel {association.channel}",
            channel=association.channel,
            local_id=association.local_id,
            person_id=association.person_id,
            workstation_id=workstation_id,
            event_type="WORKSTATION_ASSOCIATED",
            details={
                "identity": identity,
                "association_channel": association.channel,
            },
        )

    def _recompute_associations(self, now: float) -> None:
        active: list[WorkstationAssociationCandidate] = []
        for channel, (timestamp, candidates) in list(self.channel_candidates.items()):
            if now - timestamp > WORKSTATION_ASSOCIATION_CHANNEL_TTL_SECONDS:
                del self.channel_candidates[channel]
                continue
            active.extend(candidates)
        best_pairs: dict[tuple[int, IdentityKey], WorkstationAssociationCandidate] = {}
        for candidate in active:
            key = (candidate.workstation_id, candidate.identity_key)
            previous = best_pairs.get(key)
            if previous is None or candidate.distance_ratio < previous.distance_ratio:
                best_pairs[key] = candidate
        used_workstations: set[int] = set()
        used_identities: set[IdentityKey] = set()
        selected: dict[int, WorkstationAssociationCandidate] = {}

        # An overlap-retained association remains only while no current local
        # trajectory is close enough.  Identified and unidentified P? tracks are
        # equally eligible to replace it; helmet quarantine must not prevent
        # workstation/security participation.
        for candidate in sorted(
            best_pairs.values(),
            key=lambda item: (item.distance_ratio, -item.confidence, item.workstation_id),
        ):
            if candidate.workstation_id in used_workstations or candidate.identity_key in used_identities:
                continue
            used_workstations.add(candidate.workstation_id)
            used_identities.add(candidate.identity_key)
            selected[candidate.workstation_id] = candidate
        for workstation_id in WORKSTATION_CHANNEL_BY_ID:
            candidate = selected.get(workstation_id)
            current = self.associations.get(workstation_id)
            if candidate is None:
                if current is not None and now - current.last_seen_at > WORKSTATION_ASSOCIATION_HOLD_SECONDS:
                    self.associations.pop(workstation_id, None)
                    self._record_association(workstation_id, None, now)
                continue
            if current is not None and current.identity_key == candidate.identity_key:
                current.channel = candidate.channel
                current.local_id = candidate.local_id
                current.person_id = candidate.person_id
                current.distance_ratio = candidate.distance_ratio
                current.last_seen_at = now
            else:
                current = WorkstationAssociation(
                    workstation_id=workstation_id,
                    identity_key=candidate.identity_key,
                    channel=candidate.channel,
                    local_id=candidate.local_id,
                    person_id=candidate.person_id,
                    distance_ratio=candidate.distance_ratio,
                    assigned_at=now,
                    last_seen_at=now,
                )
                self.associations[workstation_id] = current
            self._record_association(workstation_id, current, now)
            self._attach_waiting_incident(workstation_id, now)

    def _attach_waiting_incident(self, workstation_id: int, now: float) -> None:
        incident_id = self.active_incident_by_workstation.get(workstation_id)
        association = self.associations.get(workstation_id)
        if incident_id is None or association is None:
            return
        incident = self.incidents.get(incident_id)
        if incident is None or incident.refuted or incident.expired_unmatched:
            return
        key = association.identity_key
        record = self._record_for_key(key)
        if record.permanent_thief:
            return
        record.incident_levels[incident_id] = STATUS_SUSPECT
        record.incident_expires_at[incident_id] = incident.triggered_at + SECURITY_CORRELATION_SECONDS
        record.armed_incidents.add(incident_id)
        incident.affected_keys.add(key)

    def association_for_workstation(self, workstation_id: int) -> Optional[WorkstationAssociation]:
        with self.lock:
            self._expire_pending(perf_counter())
            return self.associations.get(workstation_id)

    def workstation_for_identity(self, key: IdentityKey) -> Optional[int]:
        with self.lock:
            matches = [a for a in self.associations.values() if a.identity_key == key]
            return None if not matches else min(matches, key=lambda item: item.distance_ratio).workstation_id

    def workstation_for_track(self, track: LocalPersonTrack) -> Optional[int]:
        with self.lock:
            return self.workstation_for_identity(self.register_track(track))

    def recent_workstations_for_identity(
        self, key: IdentityKey, now: Optional[float] = None, seconds: float = ASSOCIATION_HISTORY_SECONDS
    ) -> list[int]:
        timestamp = perf_counter() if now is None else now
        with self.lock:
            self._prune_history(timestamp)
            result = {
                entry.workstation_id
                for entry in self.association_history
                if entry.identity_key == key and timestamp - entry.last_seen_at <= seconds
            }
            result.update(
                workstation_id
                for workstation_id, association in self.associations.items()
                if association.identity_key == key and timestamp - association.last_seen_at <= seconds
            )
            return sorted(result)

    def recent_people_for_workstation(
        self, workstation_id: int, now: Optional[float] = None, seconds: float = ASSOCIATION_HISTORY_SECONDS
    ) -> list[AssociationHistoryEntry]:
        timestamp = perf_counter() if now is None else now
        with self.lock:
            self._prune_history(timestamp)
            latest: dict[IdentityKey, AssociationHistoryEntry] = {}
            for entry in self.association_history:
                if entry.workstation_id != workstation_id or timestamp - entry.last_seen_at > seconds:
                    continue
                previous = latest.get(entry.identity_key)
                if previous is None or entry.last_seen_at > previous.last_seen_at:
                    latest[entry.identity_key] = entry
            association = self.associations.get(workstation_id)
            if association is not None:
                latest[association.identity_key] = AssociationHistoryEntry(
                    workstation_id=workstation_id,
                    identity_key=association.identity_key,
                    channel=association.channel,
                    local_id=association.local_id,
                    person_id=association.person_id,
                    started_at=association.assigned_at,
                    last_seen_at=association.last_seen_at,
                )
            return sorted(latest.values(), key=lambda item: item.last_seen_at, reverse=True)

    def recent_pose_for_identity(
        self,
        key: IdentityKey,
        now: Optional[float] = None,
        seconds: float = SECURITY_CORRELATION_SECONDS,
    ) -> Optional[PoseHistoryEntry]:
        """Return the newest hotspot-pose event for an identity on any channel."""
        timestamp = perf_counter() if now is None else now
        with self.lock:
            self._prune_history(timestamp)
            matches = [
                entry
                for entry in self.pose_history
                if entry.identity_key == key
                and timestamp - entry.observed_at <= seconds
            ]
            return None if not matches else max(matches, key=lambda item: item.observed_at)

    def pose_active_for_identity(self, key: IdentityKey, now: Optional[float] = None) -> bool:
        timestamp = perf_counter() if now is None else now
        with self.lock:
            record = self.records.get(key)
            return bool(record is not None and timestamp - record.last_pose_candidate_at <= POSE_UI_HIGHLIGHT_SECONDS)

    def status_for_track(self, track: LocalPersonTrack, now: Optional[float] = None) -> str:
        timestamp = perf_counter() if now is None else now
        with self.lock:
            self._expire_pending(timestamp)
            key = self.register_track(track)
            return self._record_for_key(key).status(timestamp, self.PRE_STEAL_POSE_TTL_SECONDS)

    def status_for_identity(self, key: IdentityKey, now: Optional[float] = None) -> str:
        timestamp = perf_counter() if now is None else now
        with self.lock:
            self._expire_pending(timestamp)
            record = self.records.get(key)
            return STATUS_NEUTRAL if record is None else record.status(timestamp, self.PRE_STEAL_POSE_TTL_SECONDS)

    def on_pose_candidate(
        self, track: LocalPersonTrack, channel: int, now: float, reason: str, score: int
    ) -> str:
        # P? tracks, including post-overlap helmet reconfirmation tracks, retain
        # local security state.  Once a stable helmet code is confirmed,
        # _promote_local_identity() migrates that state to the resulting P#.
        with self.lock:
            self._expire_pending(now)
            key = self.register_track(track)
            record = self._record_for_key(key)
            if now - record.last_pose_candidate_at < WORKSTATION_SECURITY_POSE_COOLDOWN_SECONDS:
                return record.status(now, self.PRE_STEAL_POSE_TTL_SECONDS)
            record.last_pose_candidate_at = now
            record.last_reason = reason
            active_workstation = self.workstation_for_identity(key)
            recent_workstations = self.recent_workstations_for_identity(key, now)
            self.pose_history.append(PoseHistoryEntry(
                identity_key=key,
                channel=channel,
                local_id=track.local_id,
                person_id=key[1] if key[0] == "P" else None,
                workstation_ids=tuple(recent_workstations),
                observed_at=now,
                reason=reason,
                score=score,
            ))
            if runtime_show_hotspots():
                identity = f"P{key[1]}" if key[0] == "P" else f"L{track.local_id}"
                emit_ui_event(
                    "hotspot",
                    f"ch{channel} {identity} L{track.local_id}: suspicious pose candidate; {reason}",
                    channel=channel,
                    local_id=track.local_id,
                    person_id=key[1] if key[0] == "P" else None,
                    workstation_id=active_workstation,
                    event_type="POSE_CANDIDATE",
                    details={
                        "identity": identity,
                        "reason": reason,
                    },
                )
            promoted: list[int] = []
            for incident_id in list(record.armed_incidents):
                incident = self.incidents.get(incident_id)
                if incident is None or incident.refuted or incident.expired_unmatched:
                    record.armed_incidents.discard(incident_id)
                    continue
                if now - incident.triggered_at > SECURITY_CORRELATION_SECONDS:
                    continue
                record.incident_levels[incident_id] = STATUS_THIEF
                record.incident_expires_at.pop(incident_id, None)
                record.permanent_thief = True
                incident.affected_keys.add(key)
                promoted.append(incident_id)
            if promoted:
                promoted_workstations = sorted({
                    self.incidents[incident_id].workstation_id
                    for incident_id in promoted
                    if incident_id in self.incidents
                })
                primary_workstation = (
                    promoted_workstations[0] if promoted_workstations else None
                )
                self._log_identity_event(
                    "THIEF_CONFIRMED", key, channel, track.local_id,
                    confidence=track.confidence,
                    details=(
                        f"incidents={promoted};workstation={primary_workstation};"
                        f"workstations={promoted_workstations};score={score};"
                        f"pose_after_steal=1;{reason}"
                    ),
                )
                return STATUS_THIEF
            # Suspicious inference is always evaluated, but it only causes a
            # suspect state when the person is presently associated with a WS.
            if active_workstation is None:
                return record.status(now, self.PRE_STEAL_POSE_TTL_SECONDS)
            workstations = recent_workstations or [active_workstation]
            for workstation_id in workstations:
                record.pre_suspect_workstations[workstation_id] = now
            self._log_identity_event(
                "PRE_STEAL_POSE_SUSPECT", key, channel, track.local_id,
                confidence=track.confidence,
                details=f"workstation={active_workstation};candidate_workstations={workstations};score={score}",
            )
            return STATUS_SUSPECT

    def on_workstation_steal(
        self,
        workstation_id: int,
        channel: int,
        baseline: WorkstationStaticSnapshot,
        post_motion: WorkstationStaticSnapshot,
        area_lost_px: float,
        area_lost_ratio: float,
        now: float,
        *,
        sem_area_lost_px: float = 0.0,
        seg_area_lost_px: float = 0.0,
    ) -> int:
        with self.lock:
            self._expire_pending(now)
            # Every completed loss comparison is a distinct security event.
            # The latest incident becomes the workstation's active correlation
            # window, while earlier person-level suspect/thief records remain.
            incident_id = self.next_incident_id
            self.next_incident_id += 1
            incident = WorkstationIncident(
                incident_id=incident_id,
                workstation_id=workstation_id,
                channel=channel,
                triggered_at=now,
                baseline=baseline,
                post_motion=post_motion,
                area_lost_px=area_lost_px,
                area_lost_ratio=area_lost_ratio,
                sem_area_lost_px=sem_area_lost_px,
                seg_area_lost_px=seg_area_lost_px,
                triggered_at_iso=datetime.now().astimezone().isoformat(timespec="milliseconds"),
            )
            self.incidents[incident_id] = incident
            self.active_incident_by_workstation[workstation_id] = incident_id
            recent_people = self.recent_people_for_workstation(workstation_id, now)
            recent_by_key = {entry.identity_key: entry for entry in recent_people}

            # A hotspot pose may have happened on any overview channel.  If the
            # person was associated with this workstation during the correlation
            # window, the workstation steal confirms that pose immediately.
            pose_matches: dict[IdentityKey, PoseHistoryEntry] = {}
            for key in recent_by_key:
                pose_entry = self.recent_pose_for_identity(key, now)
                if pose_entry is not None:
                    pose_matches[key] = pose_entry

            # Preserve the stronger current-near-workstation pose path as well.
            for key, record in self.records.items():
                timestamp = record.pre_suspect_workstations.get(workstation_id)
                if timestamp is None or now - timestamp > SECURITY_CORRELATION_SECONDS:
                    continue
                pose_entry = self.recent_pose_for_identity(key, now)
                if pose_entry is not None:
                    pose_matches[key] = pose_entry

            for key, pose_entry in pose_matches.items():
                record = self._record_for_key(key)
                record.incident_levels[incident_id] = STATUS_THIEF
                record.incident_expires_at.pop(incident_id, None)
                record.armed_incidents.discard(incident_id)
                record.pre_suspect_workstations.pop(workstation_id, None)
                record.permanent_thief = True
                incident.affected_keys.add(key)
                self._log_identity_event(
                    "THIEF_CONFIRMED", key, record.last_channel, record.last_local_id,
                    details=(
                        f"incident={incident_id};workstation={workstation_id};"
                        f"pose_before_steal=1;pose_channel={pose_entry.channel};"
                        "pose_location_unrestricted=1"
                    ),
                )

            # People recently associated with the workstation but without a
            # recent hotspot pose remain suspects awaiting a pose anywhere.
            for entry in recent_people:
                key = entry.identity_key
                if key in pose_matches:
                    continue
                record = self._record_for_key(key)
                if record.permanent_thief:
                    continue
                record.incident_levels[incident_id] = STATUS_SUSPECT
                record.incident_expires_at[incident_id] = now + SECURITY_CORRELATION_SECONDS
                record.armed_incidents.add(incident_id)
                incident.affected_keys.add(key)
                self._log_identity_event(
                    "POST_STEAL_SUSPECT", key, entry.channel, entry.local_id,
                    details=(
                        f"incident={incident_id};workstation={workstation_id};"
                        "awaiting_pose_anywhere=1"
                    ),
                )
            self.event_logger.log(
                "WORKSTATION_STEAL", None, channel, 0,
                confidence=min(1.0, area_lost_ratio),
                details=(
                    f"incident={incident_id};workstation={workstation_id};"
                    f"area={baseline.avg_area_px:.1f}->{post_motion.avg_area_px:.1f};"
                    f"mean_lost={area_lost_px:.1f};sem_lost={sem_area_lost_px:.1f};"
                    f"seg_lost={seg_area_lost_px:.1f};ratio={area_lost_ratio:.4f};"
                    f"affected={len(incident.affected_keys)}"
                ),
            )
            return incident_id

    def on_workstation_refutation(
        self, workstation_id: int, method: str, metrics: str, now: float
    ) -> Optional[int]:
        with self.lock:
            incident_id = self.active_incident_by_workstation.get(workstation_id)
            if incident_id is None:
                return None
            incident = self.incidents.get(incident_id)
            if incident is None or incident.refuted:
                return None
            incident.refuted = True
            incident.refutation_method = method
            incident.refuted_at = now
            for key in list(incident.affected_keys):
                record = self.records.get(key)
                if record is None or record.permanent_thief:
                    continue
                record.incident_levels.pop(incident_id, None)
                record.incident_expires_at.pop(incident_id, None)
                record.armed_incidents.discard(incident_id)
                record.pre_suspect_workstations.pop(workstation_id, None)
                self._log_identity_event(
                    "SECURITY_STATUS_REFUTED", key, record.last_channel, record.last_local_id,
                    details=f"incident={incident_id};workstation={workstation_id};method={method}",
                )
            self.active_incident_by_workstation.pop(workstation_id, None)
            self.event_logger.log(
                "WORKSTATION_STEAL_REFUTED_PIXEL" if method == "pixelwise" else "WORKSTATION_STEAL_REFUTED_AREA",
                None, incident.channel, 0,
                details=f"incident={incident_id};workstation={workstation_id};method={method};{metrics}",
            )
            return incident_id

    def active_incident_id(self, workstation_id: int) -> Optional[int]:
        with self.lock:
            self._expire_pending(perf_counter())
            return self.active_incident_by_workstation.get(workstation_id)

    def incident_for_workstation(self, workstation_id: int) -> Optional[WorkstationIncident]:
        with self.lock:
            incident_id = self.active_incident_id(workstation_id)
            return None if incident_id is None else self.incidents.get(incident_id)

    def _log_identity_event(
        self,
        event: str,
        key: IdentityKey,
        channel: int,
        local_id: int,
        *,
        confidence: float = 0.0,
        details: str = "",
    ) -> None:
        person_id = key[1] if key[0] == "P" else None
        if key[0] == "L":
            channel, local_id = key[1], key[2]
        self.event_logger.log(
            event, person_id, channel, local_id,
            confidence=confidence, details=details,
        )

    def summary_lines(self, now: Optional[float] = None) -> list[str]:
        timestamp = perf_counter() if now is None else now
        with self.lock:
            self._expire_pending(timestamp)
            lines = ["WORKSTATION SECURITY"]
            for workstation_id in sorted(WORKSTATION_CHANNEL_BY_ID):
                association = self.associations.get(workstation_id)
                incident_id = self.active_incident_by_workstation.get(workstation_id)
                if association is None:
                    person_text, status = "unassigned", STATUS_NEUTRAL
                else:
                    person_text = (
                        f"P{association.person_id}/L{association.local_id}@ch{association.channel}"
                        if association.person_id is not None else
                        f"P?/L{association.local_id}@ch{association.channel}"
                    )
                    status = self.status_for_identity(association.identity_key, timestamp)
                channel_text = (
                    f"ch{WORKSTATION_CHANNEL_BY_ID[workstation_id]}"
                    if workstation_has_feed(workstation_id) else "ch-"
                )
                lines.append(
                    f"WS{workstation_id}->{channel_text} {person_text} {status.upper()} "
                    f"incident={incident_id if incident_id is not None else '-'}"
                )
            thieves = sum(r.status(timestamp, self.PRE_STEAL_POSE_TTL_SECONDS) == STATUS_THIEF for r in self.records.values())
            suspects = sum(r.status(timestamp, self.PRE_STEAL_POSE_TTL_SECONDS) == STATUS_SUSPECT for r in self.records.values())
            lines.append(f"suspects={suspects} thieves={thieves}")
            return lines


def update_workstation_associations_for_channel(
    channel: int,
    tracker: LocalPersonTracker,
    frame_width: int,
    frame_height: int,
    registry: "PersonRegistry",
    now: float,
) -> None:
    del registry
    if SECURITY_COORDINATOR is None or WORKSTATION_ZONE_CONFIG is None:
        return
    SECURITY_COORDINATOR.update_overview_channel(
        channel,
        tracker.visible_tracks(),
        WORKSTATION_ZONE_CONFIG,
        frame_width,
        frame_height,
        now,
    )


def update_track_behavior_security(
    track: LocalPersonTrack,
    channel: int,
    source_zone_config: SourceZoneConfig,
    frame_width: int,
    frame_height: int,
    now: float,
    registry: "PersonRegistry",
    event_logger: EventLogger,
) -> None:
    """Detect a stable palm-to-hotspot reach anywhere in an overview view.

    Source-zone contact is intentionally not required.  The short dwell and
    minimum-frame gates remain as temporal debounce against one-frame pose
    jitter.  SecurityCoordinator decides whether the event is neutral, suspect,
    or thief based on workstation association and steal-event correlation.
    """
    del source_zone_config, frame_width, frame_height, event_logger
    if SECURITY_COORDINATOR is None:
        return
    track.channel = channel
    pose = track.derived_pose
    if pose is None:
        return

    update_head_scan(track, pose, now)
    recent_head_scan = now - track.last_head_scan_at <= HEAD_SCAN_CONTEXT_SECONDS

    for side, hand_state in (("left", track.left_behavior), ("right", track.right_behavior)):
        target, normalized_distance, target_threshold, cross_body = (
            nearest_concealment_target(pose, side)
        )
        if target is None:
            hand_state.reset_concealment()
            continue

        if target != hand_state.concealment_target:
            hand_state.concealment_target = target
            hand_state.concealment_entered_at = now
            hand_state.concealment_hit_frames = 1
            if runtime_show_hotspots():
                person_id = None if track.global_id is None else registry.resolve(track.global_id)
                identity = f"P{person_id}" if person_id is not None else "P?"
                emit_ui_event(
                    "hotspot",
                    f"ch{channel} {identity} L{track.local_id}: {side} palm reached {target}; "
                    f"distance={normalized_distance:.2f}, threshold={target_threshold:.2f}, "
                    "debouncing",
                    channel=channel,
                    local_id=track.local_id,
                    person_id=person_id,
                    workstation_id=SECURITY_COORDINATOR.workstation_for_track(track),
                    event_type="HOTSPOT_PROXIMITY",
                    details={
                        "identity": identity,
                        "side": side,
                        "target": target,
                        "distance": round(float(normalized_distance), 2),
                        "threshold": round(float(target_threshold), 2),
                    },
                )
        else:
            hand_state.concealment_hit_frames += 1

        dwell = max(0.0, now - hand_state.concealment_entered_at)
        if (
            dwell < CONCEALMENT_SHORT_DWELL_SECONDS
            or hand_state.concealment_hit_frames < CONCEALMENT_MIN_HIT_FRAMES
        ):
            continue

        # Reaching a configured hotspot is sufficient by itself.  Head scan,
        # cross-body geometry, and longer dwell are retained as context only.
        score = CONCEALMENT_EVENT_MIN_SCORE
        if dwell >= CONCEALMENT_LONG_DWELL_SECONDS:
            score += 1
        if recent_head_scan:
            score += 1
        if cross_body:
            score += 1
        hand_state.last_score = score

        reason = (
            f"hotspot_reach={target};hand={side};dwell={dwell:.2f}s;"
            f"head_scan={int(recent_head_scan)};cross_body={int(cross_body)};"
            f"distance={normalized_distance:.2f};threshold={target_threshold:.2f}"
        )
        track.behavior_reason = reason
        track.behavior_score = score
        track.behavior_source_zone = ""
        track.behavior_hand = side

        if runtime_show_hotspots():
            person_id = None if track.global_id is None else registry.resolve(track.global_id)
            identity = f"P{person_id}" if person_id is not None else "P?"
            emit_ui_event(
                "hotspot",
                f"ch{channel} {identity} L{track.local_id}: {side} palm reached {target}; "
                f"distance={normalized_distance:.2f}, threshold={target_threshold:.2f}, "
                "pose candidate",
                channel=channel,
                local_id=track.local_id,
                person_id=person_id,
                workstation_id=SECURITY_COORDINATOR.workstation_for_track(track),
                event_type="HOTSPOT_POSE_CANDIDATE",
                details={
                    "identity": identity,
                    "side": side,
                    "target": target,
                    "distance": round(float(normalized_distance), 2),
                    "threshold": round(float(target_threshold), 2),
                },
            )

        SECURITY_COORDINATOR.on_pose_candidate(track, channel, now, reason, score)
        hand_state.reset_concealment()
        return




def _safe_filename_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return cleaned or "zone"


def track_reaches_exit_zone(
    track: LocalPersonTrack,
    zone: ExitZone,
    frame_width: int,
    frame_height: int,
) -> bool:
    """Use bbox overlap plus foot-point containment for reliable boundary entry."""
    overlap = bbox_zone_overlap_fraction(track.box, zone, frame_width, frame_height)
    if overlap >= THIEF_EXIT_BBOX_OVERLAP_MIN_FRACTION:
        return True
    x1, _y1, x2, y2 = track.box
    foot_point = (0.5 * (x1 + x2), y2)
    polygon = zone_polygon_pixels(zone, frame_width, frame_height)
    return cv2.pointPolygonTest(
        polygon.astype(np.float32),
        (float(foot_point[0]), float(foot_point[1])),
        False,
    ) >= 0


class ThiefExitMonitor:
    """Create one alert when a confirmed thief enters an overview exit zone."""

    def __init__(self, snapshot_dir: Path) -> None:
        self.snapshot_dir = snapshot_dir
        self.lock = threading.RLock()
        self.inside_by_channel: dict[int, set[tuple[int, str]]] = {}
        self.last_notified: dict[tuple[int, int, str], float] = {}

    def reset_runtime(self) -> None:
        with self.lock:
            self.inside_by_channel.clear()
            self.last_notified.clear()

    def _save_snapshot(
        self,
        annotated: np.ndarray,
        channel: int,
        track: LocalPersonTrack,
        person_id: int,
        zone: ExitZone,
    ) -> tuple[Optional[Path], str]:
        snapshot = annotated.copy()
        draw_exit_zones(snapshot, channel, highlighted_name=zone.name)
        height, width = snapshot.shape[:2]
        x1, y1, x2, y2 = clip_box(track.box, width, height)
        identity_color = person_color(person_id)
        cv2.rectangle(
            snapshot,
            (max(0, x1 - 3), max(0, y1 - 3)),
            (min(width - 1, x2 + 3), min(height - 1, y2 + 3)),
            STATUS_LABEL_COLORS[STATUS_THIEF],
            5,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            snapshot,
            (x1, y1),
            (x2, y2),
            identity_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            snapshot,
            f"P{person_id}/L{track.local_id} THIEF",
            (x1, max(24, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            identity_color,
            2,
            cv2.LINE_AA,
        )
        banner_height = 48
        overlay = snapshot.copy()
        cv2.rectangle(
            overlay,
            (0, max(0, height - banner_height)),
            (width, height),
            (0, 0, 180),
            -1,
        )
        cv2.addWeighted(overlay, 0.72, snapshot, 0.28, 0.0, snapshot)
        message = (
            f"THIEF EXIT  CH{channel}  P{person_id}  L{track.local_id}  "
            f"ZONE {zone.name}"
        )
        cv2.putText(
            snapshot,
            message,
            (14, height - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        safe_zone = _safe_filename_component(zone.name)
        filename = (
            f"thief_exit_ch{channel}_P{person_id}_L{track.local_id}_"
            f"{safe_zone}_{timestamp}.jpg"
        )
        path = self.snapshot_dir / filename
        if not cv2.imwrite(str(path), snapshot):
            return None, filename
        return path, filename

    def process_channel(
        self,
        channel: int,
        tracker: LocalPersonTracker,
        registry: PersonRegistry,
        annotated: np.ndarray,
        now: float,
        event_logger: EventLogger,
    ) -> None:
        if EXIT_ZONE_CONFIG is None or SECURITY_COORDINATOR is None:
            return
        zones = EXIT_ZONE_CONFIG.zones_for_channel(channel)
        if not zones:
            with self.lock:
                self.inside_by_channel[channel] = set()
            return

        frame_height, frame_width = annotated.shape[:2]
        current_inside: set[tuple[int, str]] = set()
        candidates: list[tuple[LocalPersonTrack, int, ExitZone]] = []
        for track in tracker.visible_tracks():
            if not track.confirmed or track.global_id is None:
                continue
            person_id = int(registry.resolve(track.global_id))
            if SECURITY_COORDINATOR.status_for_track(track, now) != STATUS_THIEF:
                continue
            for zone in zones:
                if not track_reaches_exit_zone(track, zone, frame_width, frame_height):
                    continue
                key = (person_id, zone.name)
                current_inside.add(key)
                candidates.append((track, person_id, zone))

        with self.lock:
            previous_inside = self.inside_by_channel.get(channel, set())
            self.inside_by_channel[channel] = current_inside

        for track, person_id, zone in candidates:
            entry_key = (person_id, zone.name)
            notification_key = (person_id, channel, zone.name)
            with self.lock:
                last = self.last_notified.get(notification_key, -1e9)
                is_new_entry = entry_key not in previous_inside
                allowed = now - last >= THIEF_EXIT_RENOTIFY_SECONDS
                if not is_new_entry or not allowed:
                    continue
                self.last_notified[notification_key] = now

            path, filename = self._save_snapshot(
                annotated,
                channel,
                track,
                person_id,
                zone,
            )
            snapshot_url = f"/thief-exit-snapshots/{filename}" if path is not None else ""
            event_logger.log(
                "THIEF_EXIT",
                person_id,
                channel,
                track.local_id,
                confidence=track.confidence,
                details=(
                    f"zone={zone.name};snapshot={filename};"
                    f"snapshot_url={snapshot_url};saved={int(path is not None)}"
                ),
            )
            print(
                f"[THIEF EXIT] ch{channel} P{person_id} L{track.local_id} "
                f"zone={zone.name} snapshot={path or 'save-failed'}"
            )


def draw_overview_workstation_zones(frame: np.ndarray, channel: int) -> None:
    if WORKSTATION_ZONE_CONFIG is None:
        return
    height, width = frame.shape[:2]
    for zone in WORKSTATION_ZONE_CONFIG.zones_for_channel(channel):
        polygon = workstation_polygon_pixels(zone.points, width, height)
        association = (
            None if SECURITY_COORDINATOR is None
            else SECURITY_COORDINATOR.association_for_workstation(zone.workstation_id)
        )
        worker_snapshot = (
            WORKSTATION_WORKERS[zone.workstation_id].snapshot()
            if zone.workstation_id in WORKSTATION_WORKERS else None
        )
        incident_id = (
            None if SECURITY_COORDINATOR is None
            else SECURITY_COORDINATOR.active_incident_id(zone.workstation_id)
        )
        if association is None:
            association_text = "unassigned"
            identity_color = (120, 120, 120)
        else:
            identity_color = person_color(association.person_id)
            association_text = (
                f"P{association.person_id}/L{association.local_id}@ch{association.channel}"
                if association.person_id is not None else
                f"P?/L{association.local_id}@ch{association.channel}"
            )
        if incident_id is not None:
            outline = (0, 0, 255)
        elif association is None:
            outline = (120, 120, 120)
        elif worker_snapshot is None:
            outline = (0, 220, 0)
        elif worker_snapshot.phase == "DYNAMIC":
            outline = (0, 165, 255)
        elif worker_snapshot.phase == "SETTLING":
            outline = (0, 220, 255)
        else:
            outline = (0, 220, 0)
        cv2.polylines(frame, [polygon.reshape((-1, 1, 2))], True, outline, 3, cv2.LINE_AA)
        x, y = int(polygon[:, 0].min()), int(polygon[:, 1].min())
        cv2.circle(frame, (x + 6, max(10, y - 11)), 5, identity_color, -1, cv2.LINE_AA)
        caption_y = max(20, y - 7)
        ws_label = f"WS{zone.workstation_id}"
        cv2.putText(
            frame, ws_label, (x + 15, caption_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.54, outline, 2, cv2.LINE_AA,
        )
        (ws_width, _ws_height), _baseline = cv2.getTextSize(
            ws_label, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2
        )
        cv2.putText(
            frame, association_text, (x + 23 + ws_width, caption_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.54, identity_color, 2, cv2.LINE_AA,
        )


class WorkstationMotionDetector:
    def __init__(self) -> None:
        self.previous: Optional[np.ndarray] = None
        self.active_until = 0.0
        self.last_ratio = 0.0

    def reset(self) -> None:
        self.previous = None
        self.active_until = 0.0
        self.last_ratio = 0.0

    def update(self, crop: np.ndarray, polygon_mask: Optional[np.ndarray], now: float) -> bool:
        if crop.size == 0:
            self.last_ratio = 0.0
            return now <= self.active_until
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        previous = self.previous
        self.previous = gray
        if previous is None or previous.shape != gray.shape:
            return now <= self.active_until
        changed = cv2.absdiff(previous, gray) >= WORKSTATION_MOTION_PIXEL_THRESHOLD
        if polygon_mask is not None:
            changed &= polygon_mask
            denominator = max(1, int(np.count_nonzero(polygon_mask)))
        else:
            denominator = max(1, changed.size)
        self.last_ratio = float(np.count_nonzero(changed) / denominator)
        if self.last_ratio >= WORKSTATION_MOTION_ACTIVE_RATIO:
            self.active_until = max(self.active_until, now + WORKSTATION_MOTION_HOLD_SECONDS)
        return now <= self.active_until


class StaticPeriodAccumulator:
    def __init__(self, minimum_seconds: float, minimum_samples: int) -> None:
        self.minimum_seconds = minimum_seconds
        self.minimum_samples = minimum_samples
        self.reset()

    def reset(self) -> None:
        self.started_at: Optional[float] = None
        self.sample_count = 0
        self.area_sum = 0.0
        self.mask_sum: Optional[np.ndarray] = None
        self.gray_sum: Optional[np.ndarray] = None

    def push(self, now: float, area_px: int, mask: np.ndarray, gray: np.ndarray) -> None:
        if self.started_at is None:
            self.started_at = now
        mask_float = mask.astype(np.float32, copy=False)
        gray_float = gray.astype(np.float32, copy=False)
        if self.mask_sum is None or self.mask_sum.shape != mask_float.shape:
            self.reset()
            self.started_at = now
            self.mask_sum = np.zeros_like(mask_float, dtype=np.float32)
            self.gray_sum = np.zeros_like(gray_float, dtype=np.float32)
        assert self.mask_sum is not None and self.gray_sum is not None
        self.mask_sum += mask_float
        self.gray_sum += gray_float
        self.area_sum += float(area_px)
        self.sample_count += 1

    def elapsed(self, now: float) -> float:
        return 0.0 if self.started_at is None else max(0.0, now - self.started_at)

    def ready(self, now: float) -> bool:
        return (
            self.started_at is not None
            and self.sample_count >= self.minimum_samples
            and self.elapsed(now) >= self.minimum_seconds
        )

    def finalize(self, workstation_id: int, channel: int, now: float) -> WorkstationStaticSnapshot:
        if self.started_at is None or self.sample_count <= 0 or self.mask_sum is None or self.gray_sum is None:
            raise RuntimeError("StaticPeriodAccumulator is empty")
        mean_mask = self.mask_sum / float(self.sample_count)
        mean_gray = self.gray_sum / float(self.sample_count)
        snapshot = WorkstationStaticSnapshot(
            workstation_id=workstation_id,
            channel=channel,
            started_at=self.started_at,
            completed_at=now,
            sample_count=self.sample_count,
            avg_area_px=self.area_sum / float(self.sample_count),
            mean_mask=mean_mask,
            binary_mask=mean_mask >= 0.50,
            mean_gray=mean_gray,
        )
        self.reset()
        return snapshot


class SlidingAreaWindow:
    """Time-based sliding mean of recent area samples."""

    def __init__(self, window_seconds: float) -> None:
        self.window_seconds = float(window_seconds)
        self._samples: deque[tuple[float, float]] = deque()
        self._sum = 0.0

    def push(self, now: float, area_px: float) -> None:
        value = float(area_px)
        self._samples.append((now, value))
        self._sum += value
        self._prune(now)

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._samples and self._samples[0][0] < cutoff:
            _t, value = self._samples.popleft()
            self._sum -= float(value)

    def mean(self, now: float) -> float:
        self._prune(now)
        if not self._samples:
            return 0.0
        return self._sum / float(len(self._samples))

    def clear(self) -> None:
        self._samples.clear()
        self._sum = 0.0


def area_only_static_snapshot(
    *,
    workstation_id: int,
    channel: int,
    avg_area_px: float,
    started_at: float,
    completed_at: float,
    sample_count: int,
) -> WorkstationStaticSnapshot:
    """Build a snapshot carrying area means only (no pixel masks)."""
    empty_mask = np.zeros((1, 1), dtype=np.float32)
    empty_binary = np.zeros((1, 1), dtype=bool)
    empty_gray = np.zeros((1, 1), dtype=np.float32)
    return WorkstationStaticSnapshot(
        workstation_id=workstation_id,
        channel=channel,
        started_at=float(started_at),
        completed_at=float(completed_at),
        sample_count=int(sample_count),
        avg_area_px=float(avg_area_px),
        mean_mask=empty_mask,
        binary_mask=empty_binary,
        mean_gray=empty_gray,
    )


def format_incident_at(incident_id: Optional[int], last_steal_at: Optional[str]) -> str:
    if incident_id is None or not last_steal_at:
        return "incident=-"
    return f"incident={incident_id} at {last_steal_at}"


class WorkstationMetricSeries:
    def __init__(self) -> None:
        self.current = 0.0
        self.static_sum = 0.0
        self.static_count = 0
        self.settling_sum = 0.0
        self.settling_count = 0
        self.window5 = SlidingAreaWindow(WORKSTATION_WINDOW_MEAN_SECONDS)

    def static_mean(self) -> float:
        return 0.0 if self.static_count <= 0 else self.static_sum / self.static_count

    def settling_mean(self) -> float:
        return 0.0 if self.settling_count <= 0 else self.settling_sum / self.settling_count

    def push_window(self, now: float, value: float) -> None:
        self.current = float(value)
        self.window5.push(now, value)

    def push_static(self, value: float) -> None:
        self.static_sum += float(value)
        self.static_count += 1

    def push_settling(self, value: float) -> None:
        self.settling_sum += float(value)
        self.settling_count += 1

    def reset_static(self) -> None:
        self.static_sum = 0.0
        self.static_count = 0

    def reset_settling(self) -> None:
        self.settling_sum = 0.0
        self.settling_count = 0

    def inherit_settling_as_static(self) -> None:
        """Promote a completed settling period into the next static baseline.

        The exact settling samples become the initial samples of the new static
        period.  Current values and the independent five-second window are not
        altered.
        """
        self.static_sum = float(self.settling_sum)
        self.static_count = int(self.settling_count)
        self.reset_settling()

    def reset_periods(self) -> None:
        self.reset_static()
        self.reset_settling()

    def reset_all(self) -> None:
        self.current = 0.0
        self.reset_periods()
        self.window5.clear()


def zero_aware_gold_area(
    sem_area_px: float,
    seg_area_px: float,
    *,
    sem_enabled: bool,
    seg_enabled: bool,
    sem_valid: bool = True,
    seg_valid: bool = True,
) -> Optional[float]:
    """Fuse valid SEM/SEG areas for event inference.

    When both valid branches are non-zero their areas are averaged. If one valid
    branch is zero and the other is non-zero, the non-zero branch is used. If
    every valid enabled branch is zero, the target area is zero. Rejected SEM
    flood masks are invalid and therefore omitted rather than interpreted as
    zero gold.
    """
    enabled_values: list[float] = []
    if sem_enabled and sem_valid:
        enabled_values.append(max(0.0, float(sem_area_px)))
    if seg_enabled and seg_valid:
        enabled_values.append(max(0.0, float(seg_area_px)))
    if not enabled_values:
        return None
    non_zero = [value for value in enabled_values if value > 0.0]
    if non_zero:
        return float(np.mean(non_zero))
    return 0.0


class WorkstationStealState:
    """Persistent static reference with retryable settling attempts.

    STATIC samples accumulate for the entire uninterrupted still period.
    DYNAMIC freezes that reference. Each motion stop starts a new SETTLING
    accumulator. Interrupted settling samples are discarded while the frozen
    static reference is retained. A completed settling uses one direct rule:

        static fused mean - settling fused mean >= WORKSTATION_AREA_DROP_PX

    Every completed settling period becomes the seed of the next static period.
    The decision has no duration or sample-count readiness gate: any non-empty
    static mean is compared directly with any non-empty completed settling mean.
    STEAL and REFUTE are one-second visual conclusions only; inference continues
    immediately in the new STATIC period underneath them.
    """

    def __init__(
        self,
        workstation_id: int,
        channel: int,
        coordinator: SecurityCoordinator,
        *,
        sem_enabled: bool,
        seg_enabled: bool,
        min_static_seconds: float,
        min_static_samples: int,
    ) -> None:
        self.workstation_id = workstation_id
        self.channel = channel
        self.coordinator = coordinator
        self.sem_enabled = bool(sem_enabled)
        self.seg_enabled = bool(seg_enabled)
        self.min_static_seconds = max(0.0, float(min_static_seconds))
        self.min_static_samples = max(1, int(min_static_samples))
        self.sem = WorkstationMetricSeries()
        self.seg = WorkstationMetricSeries()
        self.seg_count = WorkstationMetricSeries()
        self.event_area = WorkstationMetricSeries()
        self.phase = "STATIC"
        self.motion_active = False
        self.static_started_at: Optional[float] = None
        self.settling_started_at: Optional[float] = None
        self.frozen_reference_ready = False
        self.reference_count = 0
        self.new_count = 0
        self.last_settling_at = -1e9
        self.last_settling_text = ""
        self.last_settling_static_px = 0.0
        self.last_settling_avg_px = 0.0
        self.last_sem_delta_px = 0.0
        self.last_seg_delta_px = 0.0
        self.last_mean_delta_px = 0.0
        self.last_conclusion = ""
        self.active_incident_id: Optional[int] = None
        self.last_steal_incident_id: Optional[int] = None
        self.last_steal_at: Optional[str] = None
        # Retained only for compatibility with older snapshots.  Steal is no
        # longer a latched workstation phase.
        self.steal_latched = False
        self.steal_flash_until = -1e9
        self.refute_flash_until = -1e9

    def reset_all(self, now: Optional[float] = None) -> None:
        timestamp = perf_counter() if now is None else float(now)
        for series in (self.sem, self.seg, self.seg_count, self.event_area):
            series.reset_all()
        self.phase = "STATIC"
        self.motion_active = False
        self.static_started_at = timestamp
        self.settling_started_at = None
        self.frozen_reference_ready = False
        self.reference_count = 0
        self.new_count = 0
        self.last_settling_at = -1e9
        self.last_settling_text = ""
        self.last_settling_static_px = 0.0
        self.last_settling_avg_px = 0.0
        self.last_sem_delta_px = 0.0
        self.last_seg_delta_px = 0.0
        self.last_mean_delta_px = 0.0
        self.last_conclusion = ""
        self.active_incident_id = None
        self.last_steal_incident_id = None
        self.last_steal_at = None
        self.steal_latched = False
        self.steal_flash_until = -1e9
        self.refute_flash_until = -1e9

    def _reset_settling_attempt(self) -> None:
        self.sem.reset_settling()
        self.seg.reset_settling()
        self.seg_count.reset_settling()
        self.event_area.reset_settling()
        self.settling_started_at = None
        self.new_count = 0

    def _start_new_static_period(self, now: float) -> None:
        """Start an empty static period (used by full runtime reset only)."""
        for series in (self.sem, self.seg, self.seg_count, self.event_area):
            series.reset_periods()
        self.phase = "STATIC"
        self.static_started_at = now
        self.settling_started_at = None
        self.frozen_reference_ready = False
        self.reference_count = 0
        self.new_count = 0
        self.steal_latched = False

    def _inherit_settling_as_static(self, now: float) -> None:
        """Begin the next static period from the completed settling samples."""
        inherited_started_at = (
            self.settling_started_at
            if self.settling_started_at is not None
            else now
        )
        for series in (self.sem, self.seg, self.seg_count, self.event_area):
            series.inherit_settling_as_static()
        self.phase = "STATIC"
        self.static_started_at = inherited_started_at
        self.settling_started_at = None
        self.frozen_reference_ready = bool(self.event_area.static_count)
        self.reference_count = self.event_area.static_count
        self.new_count = 0
        self.steal_latched = False

    def reference_mean(self) -> float:
        return self.event_area.static_mean()

    def new_mean(self) -> float:
        return self.event_area.settling_mean()

    def window3_mean(self, now: float) -> float:
        del now
        return 0.0

    def window5_mean(self, now: float) -> float:
        return self.event_area.window5.mean(now)

    def reference_elapsed(self, now: float) -> float:
        return 0.0 if self.static_started_at is None else max(0.0, now - self.static_started_at)

    def baseline_ready(self, now: float) -> bool:
        """Compatibility helper: any non-empty static mean is usable."""
        del now
        return self.event_area.static_count > 0

    def settling_elapsed(self, now: float) -> float:
        return 0.0 if self.settling_started_at is None else max(0.0, now - self.settling_started_at)

    def settling_remaining(self, now: float) -> float:
        return max(0.0, WORKSTATION_SETTLING_SECONDS - self.settling_elapsed(now))

    def refute_remaining(self, now: float) -> float:
        return max(0.0, self.refute_flash_until - now)

    def steal_remaining(self, now: float) -> float:
        return max(0.0, self.steal_flash_until - now)

    def visual_state(self, now: float) -> str:
        if now < self.steal_flash_until:
            return "STEAL"
        if now < self.refute_flash_until:
            return "REFUTE"
        return self.phase

    def last_settling_result(self, now: float) -> Optional[str]:
        if not self.last_settling_text or now - self.last_settling_at > WORKSTATION_LAST_SETTLE_RESULT_SHOW_SECONDS:
            return None
        return self.last_settling_text

    def sync_incident(self, now: float) -> None:
        """Refresh the latest security incident without controlling WS phase.

        Security incidents and person status correlation may remain active for
        minutes, but the workstation measurement cycle must continue immediately.
        """
        del now
        self.active_incident_id = self.coordinator.active_incident_id(
            self.workstation_id
        )

    def update_motion(self, active: bool, now: float) -> bool:
        old_phase = self.phase
        if active:
            if old_phase == "STATIC":
                # Any accumulated static samples form the frozen reference.
                self.frozen_reference_ready = bool(self.event_area.static_count)
            if old_phase == "SETTLING":
                # Discard only the interrupted settling attempt; preserve the
                # previous static reference exactly.
                self._reset_settling_attempt()
            self.phase = "DYNAMIC"
        elif old_phase == "DYNAMIC":
            self.phase = "SETTLING"
            self._reset_settling_attempt()
            self.settling_started_at = now
        self.motion_active = bool(active)
        changed = old_phase != self.phase
        if changed:
            emit_ui_event(
                "workstation",
                f"WS{self.workstation_id} entered {self.phase.lower()} state",
                workstation_id=self.workstation_id,
                channel=self.channel,
                event_type="WORKSTATION_PHASE_CHANGED",
                details={"phase": self.phase},
            )
        return changed

    def update_metrics(
        self,
        now: float,
        *,
        sem_area_px: float,
        seg_area_px: float,
        seg_count: float,
        sem_valid: bool = True,
        seg_valid: bool = True,
    ) -> None:
        event_area_px = zero_aware_gold_area(
            sem_area_px,
            seg_area_px,
            sem_enabled=self.sem_enabled,
            seg_enabled=self.seg_enabled,
            sem_valid=sem_valid,
            seg_valid=seg_valid,
        )
        if self.sem_enabled and sem_valid:
            self.sem.push_window(now, sem_area_px)
        if self.seg_enabled and seg_valid:
            self.seg.push_window(now, seg_area_px)
            self.seg_count.push_window(now, seg_count)
        if event_area_px is not None:
            self.event_area.push_window(now, event_area_px)

        if self.phase == "DYNAMIC":
            self._update_dynamic_deltas(event_area_px, sem_valid, seg_valid)
            self.last_conclusion = "DYNAMIC"
            return

        if self.phase == "STATIC":
            if self.static_started_at is None:
                self.static_started_at = now
            if self.sem_enabled and sem_valid:
                self.sem.push_static(sem_area_px)
            if self.seg_enabled and seg_valid:
                self.seg.push_static(seg_area_px)
                self.seg_count.push_static(seg_count)
            if event_area_px is not None:
                self.event_area.push_static(event_area_px)
            self.reference_count = self.event_area.static_count
            return

        if self.phase == "SETTLING":
            if self.settling_started_at is None:
                self.settling_started_at = now
            if self.sem_enabled and sem_valid:
                self.sem.push_settling(sem_area_px)
            if self.seg_enabled and seg_valid:
                self.seg.push_settling(seg_area_px)
                self.seg_count.push_settling(seg_count)
            if event_area_px is not None:
                self.event_area.push_settling(event_area_px)
            self.new_count = self.event_area.settling_count
            self._update_comparison()
            if self.settling_elapsed(now) >= WORKSTATION_SETTLING_SECONDS:
                self._finish_settling(now)

    def _update_dynamic_deltas(
        self,
        event_area_px: Optional[float],
        sem_valid: bool,
        seg_valid: bool,
    ) -> None:
        self.last_sem_delta_px = 0.0
        self.last_seg_delta_px = 0.0
        if self.sem_enabled and sem_valid and self.sem.static_count:
            self.last_sem_delta_px = self.sem.static_mean() - self.sem.current
        if self.seg_enabled and seg_valid and self.seg.static_count:
            self.last_seg_delta_px = self.seg.static_mean() - self.seg.current
        if event_area_px is not None and self.event_area.static_count:
            self.last_mean_delta_px = self.event_area.static_mean() - self.event_area.current

    def _update_comparison(self) -> None:
        self.last_sem_delta_px = 0.0
        self.last_seg_delta_px = 0.0
        if self.sem_enabled and self.sem.static_count and self.sem.settling_count:
            self.last_sem_delta_px = self.sem.static_mean() - self.sem.settling_mean()
        if self.seg_enabled and self.seg.static_count and self.seg.settling_count:
            self.last_seg_delta_px = self.seg.static_mean() - self.seg.settling_mean()
        has_samples = bool(self.event_area.static_count and self.event_area.settling_count)
        self.last_mean_delta_px = (
            self.event_area.static_mean() - self.event_area.settling_mean()
            if has_samples else 0.0
        )
        if not has_samples:
            self.last_conclusion = "INSUFFICIENT SAMPLES"
        elif self.last_mean_delta_px >= WORKSTATION_AREA_DROP_PX:
            self.last_conclusion = "STEAL IF MAINTAINED"
        else:
            self.last_conclusion = "CLEAR IF MAINTAINED"

    def _finish_settling(self, now: float) -> None:
        """Complete one settling attempt and immediately start new STATIC."""
        self._update_comparison()
        ref_mean = self.reference_mean()
        settling_mean = self.new_mean()
        reference_count = int(self.event_area.static_count)
        settling_count = int(self.event_area.settling_count)
        comparison_ready = bool(reference_count > 0 and settling_count > 0)
        steal = bool(
            comparison_ready
            and self.last_mean_delta_px >= WORKSTATION_AREA_DROP_PX
        )

        self.last_settling_at = now
        self.last_settling_static_px = ref_mean
        self.last_settling_avg_px = settling_mean
        if comparison_ready:
            self.last_conclusion = "STEAL" if steal else "CLEAR"
        else:
            # This is not a readiness gate.  It can happen only when no valid
            # fused sample exists on one side of the mathematical comparison.
            self.last_conclusion = "NO VALID SAMPLES"
        self.last_settling_text = (
            f"settle: static={ref_mean:.0f}px(n={reference_count}) "
            f"new={settling_mean:.0f}px(n={settling_count}) "
            f"sem_delta={self.last_sem_delta_px:+.0f}px "
            f"seg_delta={self.last_seg_delta_px:+.0f}px "
            f"mean_delta={self.last_mean_delta_px:+.0f}px "
            f"{self.last_conclusion} thr={WORKSTATION_AREA_DROP_PX:.0f}px"
        )

        incident_id: Optional[int] = None
        if steal:
            baseline = area_only_static_snapshot(
                workstation_id=self.workstation_id,
                channel=self.channel,
                avg_area_px=ref_mean,
                started_at=(
                    self.static_started_at
                    if self.static_started_at is not None
                    else now
                ),
                completed_at=now,
                sample_count=reference_count,
            )
            post_motion = area_only_static_snapshot(
                workstation_id=self.workstation_id,
                channel=self.channel,
                avg_area_px=settling_mean,
                started_at=(
                    self.settling_started_at
                    if self.settling_started_at is not None
                    else now
                ),
                completed_at=now,
                sample_count=settling_count,
            )
            lost_ratio = self.last_mean_delta_px / max(1.0, ref_mean)
            incident_id = self.coordinator.on_workstation_steal(
                self.workstation_id,
                self.channel,
                baseline,
                post_motion,
                self.last_mean_delta_px,
                lost_ratio,
                now,
                sem_area_lost_px=self.last_sem_delta_px,
                seg_area_lost_px=self.last_seg_delta_px,
            )
            self.active_incident_id = incident_id
            self.last_steal_incident_id = incident_id
            self.last_steal_at = datetime.now().astimezone().isoformat(
                timespec="milliseconds"
            )
            self.last_settling_text += (
                f" {format_incident_at(incident_id, self.last_steal_at)}"
            )
            self.steal_flash_until = now + WORKSTATION_STEAL_FLASH_SECONDS
        elif comparison_ready:
            self.refute_flash_until = now + WORKSTATION_REFUTE_FLASH_SECONDS

        # Settling-to-static inheritance is unconditional for every completed
        # settling attempt.  It happens immediately, underneath the one-second
        # red/violet visual conclusion.
        self._inherit_settling_as_static(now)

        details = (
            f"workstation={self.workstation_id};"
            f"conclusion={self.last_conclusion};"
            f"static_mean={ref_mean:.3f};"
            f"settling_mean={settling_mean:.3f};"
            f"mean_area_loss={self.last_mean_delta_px:.3f};"
            f"sem_area_loss={self.last_sem_delta_px:.3f};"
            f"seg_area_loss={self.last_seg_delta_px:.3f};"
            f"threshold={WORKSTATION_AREA_DROP_PX:.3f};"
            f"static_samples={reference_count};"
            f"settling_samples={settling_count};"
            f"incident={incident_id if incident_id is not None else ''}"
        )
        # One canonical English event reaches the CSV/recent security history
        # and is translated by the browser for the bottom UI log.
        self.coordinator.event_logger.log(
            "WORKSTATION_SETTLING_COMPLETE",
            None,
            self.channel,
            0,
            confidence=1.0 if comparison_ready else 0.0,
            details=details,
        )


def prepare_workstation_roi(
    frame: np.ndarray,
    roi: WorkstationRoi,
) -> tuple[np.ndarray, int, int, np.ndarray, np.ndarray]:
    height, width = frame.shape[:2]
    polygon = workstation_polygon_pixels(roi.points, width, height)
    x, y, roi_width, roi_height = cv2.boundingRect(polygon)
    x2 = min(width, x + roi_width)
    y2 = min(height, y + roi_height)
    crop = frame[y:y2, x:x2]
    local_polygon = polygon - np.asarray([x, y], dtype=np.int32)
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    if crop.size:
        cv2.fillPoly(mask, [local_polygon.reshape((-1, 1, 2))], 255)
    return crop, x, y, mask > 0, polygon


def workstation_seg_masks(result: object, shape: tuple[int, int]) -> list[np.ndarray]:
    masks = getattr(getattr(result, "masks", None), "data", None)
    if masks is None:
        return []
    height, width = shape
    output: list[np.ndarray] = []
    for tensor in masks:
        raw = tensor.detach().float().cpu().numpy()
        if raw.shape != (height, width):
            raw = cv2.resize(raw, (width, height), interpolation=cv2.INTER_LINEAR)
        output.append(raw >= WORKSTATION_MASK_THRESHOLD)
    return output


def workstation_sem_mask(result: object, shape: tuple[int, int]) -> Optional[np.ndarray]:
    semantic = getattr(result, "semantic_mask", None)
    if semantic is None:
        return None
    data = getattr(semantic, "data", semantic)
    class_map = data.detach().cpu().numpy() if hasattr(data, "detach") else np.asarray(data)
    if class_map.ndim == 3 and class_map.shape[0] == 1:
        class_map = class_map[0]
    if class_map.ndim != 2:
        return None
    height, width = shape
    if class_map.shape != (height, width):
        class_map = cv2.resize(class_map.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
    if np.any(class_map == 1):
        return class_map == 1
    return class_map == 0


def blend_boolean_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float = 0.50,
) -> None:
    if not np.any(mask):
        return
    pixels = canvas[mask].astype(np.float32)
    canvas[mask] = np.clip(
        (1.0 - alpha) * pixels + alpha * np.asarray(color, dtype=np.float32),
        0,
        255,
    ).astype(np.uint8)


def analyze_workstation_frame(
    frame: np.ndarray,
    roi: WorkstationRoi,
    seg_model: Optional[YOLO],
    sem_model: Optional[YOLO],
    args: argparse.Namespace,
    stage_callback: Optional[Callable[[str], None]] = None,
) -> tuple[WorkstationMaskAnalysis, np.ndarray]:
    crop, x, y, polygon_bool, polygon_full = prepare_workstation_roi(frame, roi)
    if crop.size == 0:
        empty = np.zeros((1, 1), dtype=bool)
        return WorkstationMaskAnalysis(frame.copy(), empty, 0, 0, 0, 0, 0, np.zeros((1, 1), np.uint8)), polygon_full

    seg_result = None
    if seg_model is not None:
        if stage_callback is not None:
            stage_callback("seg-inference")
        results = seg_model.predict(
            source=crop,
            task="segment",
            conf=args.gold_conf,
            iou=args.gold_iou,
            imgsz=args.gold_imgsz,
            device=args.gold_device,
            half=args.gold_half,
            classes=[0],
            retina_masks=True,
            verbose=False,
        )
        seg_result = results[0] if results else None
    sem_result = None
    if sem_model is not None:
        if stage_callback is not None:
            stage_callback("sem-inference")
        results = sem_model.predict(
            source=crop,
            task="semantic",
            conf=args.gold_conf,
            imgsz=args.gold_imgsz,
            device=args.gold_device,
            half=args.gold_half,
            verbose=False,
        )
        sem_result = results[0] if results else None

    if stage_callback is not None:
        stage_callback("mask-parsing")
    seg_union = np.zeros(crop.shape[:2], dtype=bool)
    instance_count = 0
    discarded = 0
    if seg_result is not None:
        for mask in workstation_seg_masks(seg_result, crop.shape[:2]):
            mask &= polygon_bool
            area = int(np.count_nonzero(mask))
            if area <= 0:
                continue
            if area > args.gold_max_instance_px:
                discarded += 1
                continue
            seg_union |= mask
            instance_count += 1
    sem_union = np.zeros(crop.shape[:2], dtype=bool)
    sem_valid = True
    sem_rejected = False
    sem_roi_fraction = 0.0
    if sem_result is not None:
        mask = workstation_sem_mask(sem_result, crop.shape[:2])
        if mask is not None:
            sem_union = mask & polygon_bool
            roi_area = max(1, int(np.count_nonzero(polygon_bool)))
            sem_roi_fraction = float(np.count_nonzero(sem_union) / roi_area)
            if sem_roi_fraction >= WORKSTATION_SEM_MAX_ROI_FRACTION:
                sem_valid = False
                sem_rejected = True
                sem_union.fill(False)

    selected = np.zeros(crop.shape[:2], dtype=bool)
    if seg_model is not None:
        selected |= seg_union
    if sem_model is not None:
        selected |= sem_union

    # Workstation feed mask colors are deliberately branch-specific. Render
    # SEM first in blue, then SEG in red so SEG is visually on top where masks
    # overlap. Both use alpha=0.30. The state-colored ROI is drawn later, after
    # the coordinator's current incident/association state has been refreshed.
    if stage_callback is not None:
        stage_callback("mask-rendering")
    rendered = frame.copy()
    rendered_crop = rendered[y:y + crop.shape[0], x:x + crop.shape[1]]
    if sem_model is not None:
        blend_boolean_mask(
            rendered_crop,
            sem_union,
            color=(255, 0, 0),  # blue in BGR
            alpha=0.30,
        )
    if seg_model is not None:
        blend_boolean_mask(
            rendered_crop,
            seg_union,
            color=(0, 0, 255),  # red in BGR; rendered last/on top
            alpha=0.30,
        )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = np.where(polygon_bool, gray, 0).astype(np.uint8)
    return WorkstationMaskAnalysis(
        rendered=rendered,
        selected_mask=selected,
        selected_area_px=int(np.count_nonzero(selected)),
        seg_area_px=int(np.count_nonzero(seg_union)),
        sem_area_px=int(np.count_nonzero(sem_union)),
        instance_count=instance_count,
        discarded_large=discarded,
        roi_gray=gray,
        sem_valid=sem_valid,
        sem_rejected=sem_rejected,
        sem_roi_fraction=sem_roi_fraction,
    ), polygon_full


def resolve_gold_model(
    value: str,
    directory: Path,
    default_name: str,
    label: str,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    raw = value.strip()
    if raw and raw.lower() != "auto":
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        candidate = directory / Path(raw).name
        if candidate.is_file():
            return candidate.resolve()
        raise SystemExit(f"{label} model not found: {raw}")
    engine_candidates = sorted(directory.glob("engines/*_bs1.engine"))
    engine_candidates += sorted(directory.glob("*.engine"))
    if engine_candidates:
        return engine_candidates[0].resolve()
    default_path = directory / default_name
    if default_name and default_path.is_file():
        return default_path.resolve()
    candidates = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in {".pt", ".engine", ".onnx"}
    )
    if candidates:
        return candidates[0].resolve()
    raise SystemExit(
        f"No {label} checkpoint found under {directory}. Expected {default_name or 'a model file'}."
    )


def save_workstation_snapshot_images(
    incident_id: int,
    label: str,
    snapshot: WorkstationStaticSnapshot,
) -> None:
    WORKSTATION_EVENT_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    prefix = WORKSTATION_EVENT_SNAPSHOT_DIR / f"incident_{incident_id:04d}_ws{snapshot.workstation_id}_{label}"
    cv2.imwrite(str(prefix.with_suffix(".gray.png")), np.clip(snapshot.mean_gray, 0, 255).astype(np.uint8))
    cv2.imwrite(str(prefix.with_suffix(".mask.png")), snapshot.binary_mask.astype(np.uint8) * 255)


def resolve_cuda_device_index(device: object) -> Optional[int]:
    """Return a CUDA index for Ultralytics-style device values, or None for CPU."""
    if not torch.cuda.is_available():
        return None
    if isinstance(device, int):
        return int(device)
    text = str(device).strip().lower()
    if text in {"cpu", "mps"}:
        return None
    if text.isdigit():
        return int(text)
    if text == "cuda":
        return int(torch.cuda.current_device())
    if text.startswith("cuda:") and text.split(":", 1)[1].isdigit():
        return int(text.split(":", 1)[1])
    return None


def workstation_feed_roi_color(
    workstation_id: int,
    state: WorkstationStealState,
    coordinator: SecurityCoordinator,
) -> tuple[int, int, int]:
    """Return a thin ROI outline matching the active inference state."""
    del workstation_id, coordinator
    visual = state.visual_state(perf_counter())
    if visual == "REFUTE":
        return (190, 70, 210)  # violet in BGR
    if visual == "STEAL":
        return (0, 0, 255)  # red
    if visual == "DYNAMIC":
        return (0, 165, 255)  # orange
    if visual == "SETTLING":
        return (0, 230, 255)  # yellow
    return (0, 255, 0)  # static: green


class WorkstationAnalysisWorker:
    """One RTSP capture + gold-mask model instance per workstation."""

    def __init__(
        self,
        workstation_id: int,
        channel: int,
        username: str,
        password: str,
        stream_type: str,
        roi_config: WorkstationRoiConfig,
        coordinator: SecurityCoordinator,
        event_logger: EventLogger,
        args: argparse.Namespace,
        seg_model_path: Optional[Path],
        sem_model_path: Optional[Path],
    ) -> None:
        self.workstation_id = workstation_id
        self.channel = channel
        self.username = username
        self.password = password
        self.stream_type = stream_type
        self.roi_config = roi_config
        self.coordinator = coordinator
        self.event_logger = event_logger
        self.args = args
        self.seg_model_path = seg_model_path
        self.sem_model_path = sem_model_path
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.capture_thread: Optional[threading.Thread] = None
        self.capture_condition = threading.Condition(threading.RLock())
        self.latest_capture_frame: Optional[np.ndarray] = None
        self.latest_capture_frame_id = 0
        self.latest_capture_at = 0.0
        self.capture_status = "starting"
        self.worker_stage = "created"
        self.last_error = ""
        self.last_traceback = ""
        self.last_success_at = 0.0
        self.snapshot_value = WorkstationWorkerSnapshot(
            workstation_id, channel, "starting", None, "BASELINE", 0.0, False,
            0.0, 0.0, 0, 0.0, None, None, 0.0, 0.0, 0.0, 0.0, 0, None, perf_counter(), 0.0,
        )

    def start(self, stop_event: threading.Event) -> None:
        self.capture_thread = threading.Thread(
            target=self._capture_loop,
            args=(stop_event,),
            name=f"WorkstationCapture-WS{self.workstation_id}-ch{self.channel}",
            daemon=True,
        )
        self.thread = threading.Thread(
            target=self._run_guarded,
            args=(stop_event,),
            name=f"WorkstationWorker-WS{self.workstation_id}-ch{self.channel}",
            daemon=True,
        )
        self.capture_thread.start()
        self.thread.start()

    def join(self, timeout: float = 5.0) -> None:
        if self.thread is not None:
            self.thread.join(timeout=timeout)
        if self.capture_thread is not None:
            self.capture_thread.join(timeout=timeout)

    def snapshot(self) -> WorkstationWorkerSnapshot:
        with self.lock:
            return self.snapshot_value

    def latest_capture(self) -> tuple[int, Optional[np.ndarray], float, str]:
        """Return the newest decoded workstation frame without inference overlays."""
        with self.capture_condition:
            return (
                self.latest_capture_frame_id,
                self.latest_capture_frame,
                self.latest_capture_at,
                self.capture_status,
            )

    def _set_capture_status(self, status: str) -> None:
        with self.capture_condition:
            self.capture_status = status
            self.capture_condition.notify_all()

    def _set_worker_stage(self, stage: str) -> None:
        with self.lock:
            self.worker_stage = str(stage)

    def health_snapshot(self) -> dict[str, object]:
        with self.lock:
            return {
                "analysis_thread_alive": bool(self.thread and self.thread.is_alive()),
                "capture_thread_alive": bool(self.capture_thread and self.capture_thread.is_alive()),
                "worker_stage": self.worker_stage,
                "last_error": self.last_error,
                "last_success_at": self.last_success_at,
            }

    def _publish_worker_error(self, error: BaseException, traceback_text: str) -> None:
        now = perf_counter()
        stage = self.worker_stage
        message = f"{type(error).__name__}: {error}"
        capture_frame_id, raw_frame, _capture_at, capture_status = self.latest_capture()
        del capture_frame_id
        if raw_frame is None:
            canvas = np.zeros((540, 960, 3), dtype=np.uint8)
        else:
            canvas = raw_frame.copy()
        roi = self.roi_config.roi_for(self.workstation_id)
        if roi is not None and canvas.size:
            polygon = workstation_polygon_pixels(roi.points, canvas.shape[1], canvas.shape[0])
            if polygon.shape[0] >= 3:
                cv2.polylines(
                    canvas, [polygon.reshape((-1, 1, 2))], True,
                    (0, 0, 255), 3, cv2.LINE_AA,
                )
        cv2.putText(
            canvas,
            f"WS{self.workstation_id} analysis worker crashed",
            (24, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"stage={stage} capture={capture_status}",
            (24, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            message[:110],
            (24, 108),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        with self.lock:
            self.last_error = message
            self.last_traceback = traceback_text
            self.worker_stage = "crashed"
            self.snapshot_value = replace(
                self.snapshot_value,
                status=f"error at {stage}: {message}",
                frame=canvas,
                updated_at=now,
                inference_ms=0.0,
            )
        emit_ui_event(
            "workstation",
            f"WS{self.workstation_id} analysis worker crashed at {stage}: {message}",
            workstation_id=self.workstation_id,
            channel=self.channel,
            severity="danger",
            event_type="WORKSTATION_WORKER_CRASHED",
        )

    def _run_guarded(self, stop_event: threading.Event) -> None:
        self._set_worker_stage("initializing")
        try:
            self._run(stop_event)
        except BaseException as error:
            traceback_text = traceback.format_exc()
            print(
                f"[WORKSTATION WORKER WS{self.workstation_id} CRASH] "
                f"stage={self.worker_stage}\n{traceback_text}",
                flush=True,
            )
            self._publish_worker_error(error, traceback_text)

    def _capture_loop(self, stop_event: threading.Event) -> None:
        """Decode continuously and retain only the newest frame.

        TensorRT inference used to run in the same loop as VideoCapture.read().
        During inference the backend accumulated RTSP packets, causing normal FPS
        but increasingly old workstation video. This producer thread prevents a
        backlog: older frames are overwritten and the analysis thread consumes
        the latest available frame after every inference pass.
        """
        capture: Optional[cv2.VideoCapture] = None
        channel_username, channel_password = resolve_channel_credentials(
            self.channel, self.username, self.password
        )
        try:
            while not stop_event.is_set():
                if capture is None or not capture.isOpened():
                    if capture is not None:
                        capture.release()
                    self._set_capture_status("connecting")
                    capture = open_stream(
                        channel_username,
                        channel_password,
                        self.channel,
                        self.stream_type,
                    )
                    if not capture.isOpened():
                        self._set_capture_status("unavailable; reconnecting")
                        capture.release()
                        capture = None
                        stop_event.wait(RECONNECT_DELAY_SECONDS)
                        continue
                    self._set_capture_status("connected")

                ok, frame = capture.read()
                captured_at = perf_counter()
                if not ok or frame is None:
                    self._set_capture_status("read failed; reconnecting")
                    capture.release()
                    capture = None
                    stop_event.wait(RECONNECT_DELAY_SECONDS)
                    continue

                with self.capture_condition:
                    self.latest_capture_frame = frame
                    self.latest_capture_frame_id += 1
                    self.latest_capture_at = captured_at
                    self.capture_status = "connected"
                    self.capture_condition.notify_all()
        finally:
            if capture is not None:
                capture.release()
            self._set_capture_status("stopped")

    def _wait_for_latest_capture(
        self,
        last_frame_id: int,
        stop_event: threading.Event,
    ) -> Optional[tuple[int, np.ndarray, float]]:
        with self.capture_condition:
            while (
                not stop_event.is_set()
                and (
                    self.latest_capture_frame is None
                    or self.latest_capture_frame_id == last_frame_id
                )
            ):
                self.capture_condition.wait(timeout=0.10)
            if stop_event.is_set() or self.latest_capture_frame is None:
                return None
            return (
                self.latest_capture_frame_id,
                self.latest_capture_frame,
                self.latest_capture_at,
            )

    def _publish(
        self,
        *,
        status: str,
        frame: Optional[np.ndarray],
        state: WorkstationStealState,
        motion: WorkstationMotionDetector,
        area: float,
        inference_ms: float,
        analysis: Optional[WorkstationMaskAnalysis] = None,
    ) -> None:
        now = perf_counter()
        with self.lock:
            self.last_success_at = now
            self.last_error = ""
            self.last_traceback = ""
            self.worker_stage = "published"
            self.snapshot_value = WorkstationWorkerSnapshot(
                workstation_id=self.workstation_id,
                channel=self.channel,
                status=status,
                frame=frame,
                phase=state.phase,
                motion_ratio=motion.last_ratio,
                motion_active=state.motion_active,
                current_area_px=area,
                baseline_area_px=state.reference_mean(),
                sample_count=state.reference_count,
                static_elapsed=(
                    state.reference_elapsed(now)
                    if state.phase == "STATIC"
                    else 0.0
                ),
                incident_id=state.active_incident_id,
                last_steal_at=state.last_steal_at,
                window3_mean_px=state.window3_mean(now),
                window5_mean_px=state.window5_mean(now),
                settling_mean_px=state.new_mean(),
                settling_elapsed=state.settling_elapsed(now),
                settling_count=state.new_count,
                last_settling_text=state.last_settling_result(now),
                updated_at=now,
                inference_ms=inference_ms,
                current_sem_area_px=state.sem.current,
                current_seg_area_px=state.seg.current,
                current_seg_count=state.seg_count.current,
                static_sem_area_px=state.sem.static_mean(),
                static_seg_area_px=state.seg.static_mean(),
                static_seg_count=state.seg_count.static_mean(),
                window5_sem_area_px=state.sem.window5.mean(now),
                window5_seg_area_px=state.seg.window5.mean(now),
                window5_seg_count=state.seg_count.window5.mean(now),
                settling_sem_area_px=state.sem.settling_mean(),
                settling_seg_area_px=state.seg.settling_mean(),
                settling_seg_count=state.seg_count.settling_mean(),
                settling_remaining=state.settling_remaining(now),
                sem_delta_px=state.last_sem_delta_px,
                seg_delta_px=state.last_seg_delta_px,
                mean_area_delta_px=state.last_mean_delta_px,
                settling_conclusion=state.last_conclusion,
                static_ready=state.event_area.static_count > 0,
                static_required_samples=0,
                static_required_seconds=0.0,
                sem_enabled=state.sem_enabled,
                seg_enabled=state.seg_enabled,
                sem_rejected=(analysis.sem_rejected if analysis is not None else False),
                sem_roi_fraction=(analysis.sem_roi_fraction if analysis is not None else 0.0),
                visual_state=state.visual_state(now),
                refute_remaining=state.refute_remaining(now),
            )

    def _run(self, stop_event: threading.Event) -> None:
        self._set_worker_stage("loading-roi")
        roi = self.roi_config.roi_for(self.workstation_id)
        if roi is None:
            self._publish_missing_roi()
            return
        self._set_worker_stage("loading-seg-model")
        seg_model = YOLO(str(self.seg_model_path), task="segment") if self.seg_model_path else None
        self._set_worker_stage("loading-sem-model")
        sem_model = YOLO(str(self.sem_model_path), task="semantic") if self.sem_model_path else None
        self._set_worker_stage("creating-cuda-stream")
        cuda_stream: Optional[torch.cuda.Stream] = None
        cuda_device_index = resolve_cuda_device_index(self.args.gold_device)
        if self.args.workstation_explicit_cuda_streams and cuda_device_index is not None:
            torch.cuda.set_device(cuda_device_index)
            cuda_stream = torch.cuda.Stream(device=cuda_device_index)
        print(
            f"[WORKSTATION WORKER WS{self.workstation_id}] ch{self.channel} "
            f"stream={'cuda' if cuda_stream is not None else 'default'} "
            f"infer_during_motion={self.args.workstation_infer_during_motion} "
            f"seg={self.seg_model_path or '-'} sem={self.sem_model_path or '-'}"
        )
        self._set_worker_stage("creating-state")
        state = WorkstationStealState(
            self.workstation_id,
            self.channel,
            self.coordinator,
            sem_enabled=sem_model is not None,
            seg_enabled=seg_model is not None,
            min_static_seconds=self.args.workstation_static_seconds,
            min_static_samples=self.args.workstation_static_samples,
        )
        motion = WorkstationMotionDetector()
        reset_generation = FULL_RESET_CONTROLLER.current()
        last_capture_frame_id = -1
        try:
            while not stop_event.is_set():
                current_generation = FULL_RESET_CONTROLLER.current()
                if current_generation != reset_generation:
                    state.reset_all(perf_counter())
                    motion.reset()
                    reset_generation = current_generation
                    FULL_RESET_CONTROLLER.acknowledge(
                        f"workstation-{self.workstation_id}", reset_generation
                    )
                self._set_worker_stage("waiting-for-frame")
                capture_packet = self._wait_for_latest_capture(
                    last_capture_frame_id, stop_event
                )
                if capture_packet is None:
                    continue
                last_capture_frame_id, frame, captured_at = capture_packet

                current_roi = self.roi_config.roi_for(self.workstation_id)
                if current_roi is None:
                    self._publish_missing_roi(frame)
                    stop_event.wait(0.05)
                    continue
                roi = current_roi
                self._set_worker_stage("motion-analysis")
                crop, _x, _y, polygon_bool, polygon_full = prepare_workstation_roi(frame, roi)
                now = perf_counter()
                motion_active = motion.update(crop, polygon_bool, now)
                state.update_motion(motion_active, now)

                inference_ms = 0.0
                current_area = 0.0
                # Always infer for UI/debug metrics (rolling 5s mean and
                # settling comparisons need area samples). The simplified state
                # machine will decide which means are updated/stopped.
                should_infer = True
                if should_infer:
                    started = perf_counter()
                    with torch.inference_mode():
                        if cuda_stream is not None:
                            with torch.cuda.stream(cuda_stream):
                                analysis, polygon_full = analyze_workstation_frame(
                                    frame, roi, seg_model, sem_model, self.args,
                                    stage_callback=self._set_worker_stage,
                                )
                            # Synchronize only this workstation stream. Overview and
                            # other workstation streams may continue independently.
                            cuda_stream.synchronize()
                        else:
                            analysis, polygon_full = analyze_workstation_frame(
                                frame, roi, seg_model, sem_model, self.args,
                                stage_callback=self._set_worker_stage,
                            )
                    inference_ms = (perf_counter() - started) * 1000.0
                    fused_area = zero_aware_gold_area(
                        float(analysis.sem_area_px),
                        float(analysis.seg_area_px),
                        sem_enabled=sem_model is not None,
                        seg_enabled=seg_model is not None,
                        sem_valid=analysis.sem_valid,
                        seg_valid=True,
                    )
                    current_area = (
                        state.event_area.current
                        if fused_area is None else float(fused_area)
                    )
                    self._set_worker_stage("state-update")
                    state.update_metrics(
                        now,
                        sem_area_px=float(analysis.sem_area_px),
                        seg_area_px=float(analysis.seg_area_px),
                        seg_count=float(analysis.instance_count),
                        sem_valid=analysis.sem_valid,
                        seg_valid=True,
                    )
                    if runtime_debug_ui() and now - getattr(self, "_last_object_debug_at", -1e9) >= 1.0:
                        self._last_object_debug_at = now
                        emit_ui_event(
                            "object_debug",
                            f"WS{self.workstation_id}: SEM area={analysis.sem_area_px}px; "
                            f"SEG area={analysis.seg_area_px}px; SEG count={analysis.instance_count}; "
                            f"discarded_large={analysis.discarded_large}",
                            workstation_id=self.workstation_id,
                            channel=self.channel,
                            event_type="WORKSTATION_GOLD_INFERENCE",
                            details={
                                "sem_area": int(analysis.sem_area_px),
                                "seg_area": int(analysis.seg_area_px),
                                "seg_count": int(analysis.instance_count),
                                "discarded_large": int(analysis.discarded_large),
                                "sem_rejected": bool(analysis.sem_rejected),
                                "sem_roi_fraction": round(float(analysis.sem_roi_fraction), 4),
                            },
                        )

                # Keep incident linkage current; all state/metric rendering is
                # performed by the web context panel, not on the camera frame.
                self._set_worker_stage("frame-render")
                state.sync_incident(now)
                rendered_frame = analysis.rendered if should_infer else frame.copy()
                if polygon_full.shape[0] >= 3:
                    cv2.polylines(
                        rendered_frame,
                        [polygon_full.reshape((-1, 1, 2))],
                        True,
                        workstation_feed_roi_color(
                            self.workstation_id, state, self.coordinator
                        ),
                        3,
                        cv2.LINE_AA,
                    )

                self._set_worker_stage("publishing")
                self._publish(
                    status="connected",
                    # Publish only branch masks plus the state-colored ROI.
                    # Numeric metrics remain in the right dashboard panel.
                    frame=rendered_frame,
                    state=state,
                    motion=motion,
                    area=current_area,
                    inference_ms=inference_ms,
                    analysis=analysis if should_infer else None,
                )
        except Exception:
            # Let _run_guarded capture initialization, inference, parsing,
            # rendering, and publication failures uniformly with a full
            # traceback and a visible diagnostic workstation frame.
            raise
        finally:
            if stop_event.is_set():
                self._set_worker_stage("stopped")

    def _publish_missing_roi(self, frame: Optional[np.ndarray] = None) -> None:
        canvas = frame.copy() if frame is not None else np.zeros((540, 960, 3), dtype=np.uint8)
        cv2.putText(
            canvas,
            f"WS{self.workstation_id}/ch{self.channel}: ROI missing",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        with self.lock:
            self.snapshot_value = WorkstationWorkerSnapshot(
                self.workstation_id,
                self.channel,
                "ROI missing",
                canvas,
                "DISABLED",
                0.0,
                False,
                0.0,
                0.0,
                0,
                0.0,
                None,
                None,
                0.0,
                0.0,
                0.0,
                0.0,
                0,
                None,
                perf_counter(),
                0.0,
            )


def make_workstation_tile(snapshot: WorkstationWorkerSnapshot) -> np.ndarray:
    if snapshot.frame is None:
        frame = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
        cv2.putText(
            frame,
            f"WS{snapshot.workstation_id}/ch{snapshot.channel}: {snapshot.status}",
            (30, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return frame
    return letterbox_tile(snapshot.frame, TILE_WIDTH, TILE_HEIGHT)


def make_security_tile() -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    lines = (
        ["WORKSTATION SECURITY DISABLED"]
        if SECURITY_COORDINATOR is None
        else SECURITY_COORDINATOR.summary_lines()
    )
    # Also render each workstation's steal-state phase (as on the workstation
    # feed) inside the security UI tile so you can see what each worker is
    # doing without switching tiles.
    if SECURITY_COORDINATOR is not None:
        for workstation_id in sorted(WORKSTATION_WORKERS):
            snapshot = WORKSTATION_WORKERS[workstation_id].snapshot()
            incident_text = format_incident_at(snapshot.incident_id, snapshot.last_steal_at)
            motion_text = (
                f"motion={snapshot.motion_ratio:.4f}"
                f"{' ACTIVE' if snapshot.motion_active else ''}"
            )
            lines.append(
                f"WS{workstation_id} | workstation ch{snapshot.channel} | {snapshot.phase}"
            )
            lines.append(
                f"area={snapshot.current_area_px:.0f}px "
                f"win3={snapshot.window3_mean_px:.0f}px "
                f"win5={snapshot.window5_mean_px:.0f}px "
                f"ref={snapshot.baseline_area_px:.0f}px "
                f"{motion_text} {incident_text}"
            )
            if snapshot.phase == "SETTLING":
                lines.append(
                    f"settle_avg={snapshot.settling_mean_px:.0f}px "
                    f"static={snapshot.baseline_area_px:.0f}px "
                    f"settling={snapshot.settling_elapsed:.1f}/"
                    f"{WORKSTATION_SETTLING_SECONDS:.1f}s (n={snapshot.settling_count})"
                )
            if snapshot.last_settling_text:
                lines.append(snapshot.last_settling_text)
    put_lines(tile, lines, start_y=30, line_height=27)
    return tile


@dataclass
class PolygonMarkupState:
    frame_width: int = 1
    frame_height: int = 1
    display_scale: float = 1.0
    points: list[Point] = field(default_factory=list)


def _markup_mouse_callback(event: int, x: int, y: int, _flags: int, userdata: object) -> None:
    if event != cv2.EVENT_LBUTTONDOWN or not isinstance(userdata, PolygonMarkupState):
        return
    scale = max(userdata.display_scale, 1e-9)
    frame_x = float(np.clip((x / scale) / max(1, userdata.frame_width - 1), 0.0, 1.0))
    frame_y = float(np.clip((y / scale) / max(1, userdata.frame_height - 1), 0.0, 1.0))
    userdata.points.append((frame_x, frame_y))
    print(f"[MARKUP] point {len(userdata.points)} = ({frame_x:.4f}, {frame_y:.4f})")


def _open_markup_capture(channel: int, username: str, password: str, stream_type: str) -> cv2.VideoCapture:
    channel_username, channel_password = resolve_channel_credentials(channel, username, password)
    capture = open_stream(channel_username, channel_password, channel, stream_type)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open channel {channel} for markup")
    return capture


def run_overview_workstation_markup(
    args: argparse.Namespace,
    username: str,
    password: str,
) -> None:
    if args.workstation_id not in WORKSTATION_CHANNEL_BY_ID:
        raise SystemExit("--workstation-id must be present in WORKSTATION_CHANNEL_BY_ID")
    if args.setup_channel not in CHANNELS:
        raise SystemExit(f"--setup-channel must be an overview channel: {CHANNELS}")
    feed_channel = workstation_feed_channel(args.workstation_id)
    feed_note = (
        f"feed=ch{feed_channel}"
        if feed_channel is not None
        else "feed=None (overview-only; no workstation ROI/worker)"
    )
    config = WorkstationZoneConfig(args.workstation_zones)
    capture = _open_markup_capture(args.setup_channel, username, password, args.stream_type)
    state = PolygonMarkupState()
    window = "Overview Workstation Polygon Markup"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, _markup_mouse_callback, state)
    print(
        f"[MARKUP] WS{args.workstation_id} {feed_note} | "
        "LMB add arbitrary polygon points | Z undo | C clear | S save | X delete last | Q quit"
    )
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            state.frame_height, state.frame_width = frame.shape[:2]
            display = frame.copy()
            draw_existing = WORKSTATION_ZONE_CONFIG
            del draw_existing
            height, width = display.shape[:2]
            for zone in config.zones_for_channel(args.setup_channel):
                polygon = workstation_polygon_pixels(zone.points, width, height)
                color = (0, 255, 255) if zone.workstation_id == args.workstation_id else (120, 120, 120)
                cv2.polylines(display, [polygon.reshape((-1, 1, 2))], True, color, 2)
                cv2.putText(display, f"WS{zone.workstation_id}:{zone.name}", tuple(polygon[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            if state.points:
                polygon = workstation_polygon_pixels(state.points, width, height)
                cv2.polylines(display, [polygon.reshape((-1, 1, 2))], len(state.points) >= 3, (0, 220, 0), 2)
                for index, point in enumerate(polygon):
                    cv2.circle(display, tuple(point), 5, (0, 220, 0), -1)
                    cv2.putText(display, str(index + 1), tuple(point + np.asarray([6, -6])), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
            cv2.putText(
                display,
                (
                    f"ch{args.setup_channel} -> WS{args.workstation_id} "
                    f"points={len(state.points)} {feed_note}"
                ),
                (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            scale = min(1.0, 1280 / max(1, width), 800 / max(1, height))
            state.display_scale = scale
            shown = cv2.resize(display, (int(width * scale), int(height * scale))) if scale < 1.0 else display
            cv2.imshow(window, shown)
            key = cv2.waitKey(10) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('z') and state.points:
                state.points.pop()
            elif key == ord('c'):
                state.points.clear()
            elif key == ord('x'):
                deleted = config.delete_last(args.setup_channel, args.workstation_id)
                print(f"[MARKUP] delete last: {deleted}")
            elif key == ord('s'):
                if len(state.points) < 3:
                    print("[MARKUP] At least three points are required")
                    continue
                name = args.workstation_zone_name or (
                    f"ws{args.workstation_id}_{datetime.now().strftime('%H%M%S')}"
                )
                config.append_zone(
                    args.setup_channel,
                    args.workstation_id,
                    name,
                    list(state.points),
                    replace_same_workstation=args.replace_workstation_zone,
                )
                state.points.clear()
                print(f"[MARKUP] saved {name} to {args.workstation_zones}")
    finally:
        capture.release()
        cv2.destroyAllWindows()


def run_workstation_roi_markup(
    args: argparse.Namespace,
    username: str,
    password: str,
) -> None:
    if args.workstation_id not in WORKSTATION_CHANNEL_BY_ID:
        raise SystemExit("--workstation-id must be present in WORKSTATION_CHANNEL_BY_ID")
    channel = workstation_feed_channel(args.workstation_id)
    if channel is None:
        raise SystemExit(
            f"WS{args.workstation_id} has no linked workstation camera "
            f"(WORKSTATION_CHANNEL_BY_ID[{args.workstation_id}]=None). "
            "ROI markup requires a real feed channel; use --mode markup-overview "
            "to draw the overview association polygon instead."
        )
    config = WorkstationRoiConfig(args.workstation_rois)
    capture = _open_markup_capture(channel, username, password, args.stream_type)
    state = PolygonMarkupState()
    existing = config.roi_for(args.workstation_id)
    if existing is not None:
        state.points = list(existing.points)
    window = "Workstation Nugget ROI Markup"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, _markup_mouse_callback, state)
    print("[ROI MARKUP] LMB points | Z undo | C clear | S replace/save | Q quit")
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            state.frame_height, state.frame_width = frame.shape[:2]
            display = frame.copy()
            height, width = display.shape[:2]
            if state.points:
                polygon = workstation_polygon_pixels(state.points, width, height)
                cv2.polylines(display, [polygon.reshape((-1, 1, 2))], len(state.points) >= 3, (0, 255, 255), 3)
                for index, point in enumerate(polygon):
                    cv2.circle(display, tuple(point), 5, (0, 255, 255), -1)
                    cv2.putText(display, str(index + 1), tuple(point + np.asarray([6, -6])), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            cv2.putText(display, f"WS{args.workstation_id} workstation ch{channel} ROI", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            scale = min(1.0, 1280 / max(1, width), 800 / max(1, height))
            state.display_scale = scale
            shown = cv2.resize(display, (int(width * scale), int(height * scale))) if scale < 1.0 else display
            cv2.imshow(window, shown)
            key = cv2.waitKey(10) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('z') and state.points:
                state.points.pop()
            elif key == ord('c'):
                state.points.clear()
            elif key == ord('s'):
                if len(state.points) < 3:
                    print("[ROI MARKUP] At least three points are required")
                    continue
                config.save_roi(args.workstation_id, list(state.points))
                print(f"[ROI MARKUP] saved WS{args.workstation_id} ROI to {args.workstation_rois}")
    finally:
        capture.release()
        cv2.destroyAllWindows()


# =============================================================================
# Geometry, quality, and embedding helpers
# =============================================================================


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return vector
    return vector / norm


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.clip(np.dot(l2_normalize(first), l2_normalize(second)), -1.0, 1.0))


def topk_mean(values: list[float], k: int = 3) -> float:
    if not values:
        return -1.0
    values = sorted(values, reverse=True)
    return float(np.mean(values[: min(k, len(values))]))


def box_iou(first: Box, second: Box) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    intersection = iw * ih
    if intersection <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def box_area(box: Box) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_intersection_area(first: Box, second: Box) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    return max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )


def smaller_box_containment(first: Box, second: Box) -> float:
    smaller = min(box_area(first), box_area(second))
    if smaller <= 1e-8:
        return 0.0
    return box_intersection_area(first, second) / smaller


def cameras_can_share_person(first_channel: int, second_channel: int) -> bool:
    if first_channel == second_channel:
        return False
    return (
        second_channel in SIMULTANEOUS_VISIBILITY.get(first_channel, set())
        and first_channel in SIMULTANEOUS_VISIBILITY.get(second_channel, set())
    )


def validate_simultaneous_visibility() -> list[str]:
    errors: list[str] = []
    for channel in CHANNELS:
        for other in SIMULTANEOUS_VISIBILITY.get(channel, set()):
            if other not in CHANNELS:
                errors.append(f"ch{channel} references unconfigured ch{other}")
            elif other == channel:
                errors.append(f"ch{channel} cannot be simultaneous with itself")
            elif channel not in SIMULTANEOUS_VISIBILITY.get(other, set()):
                errors.append(f"ch{channel}<->ch{other} is not symmetric")
    return errors


def box_center(box: Box) -> Point:
    x1, y1, x2, y2 = box
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


def normalized_center_distance(first: Box, second: Box, width: int, height: int) -> float:
    first_center = box_center(first)
    second_center = box_center(second)
    diagonal = max(1.0, math.hypot(width, height))
    return math.hypot(
        first_center[0] - second_center[0],
        first_center[1] - second_center[1],
    ) / diagonal


def translate_box(box: Box, dx: float, dy: float) -> Box:
    x1, y1, x2, y2 = box
    return x1 + dx, y1 + dy, x2 + dx, y2 + dy


def expanded_box(box: Box, scale: float) -> Box:
    x1, y1, x2, y2 = box
    center_x = 0.5 * (x1 + x2)
    center_y = 0.5 * (y1 + y2)
    half_width = 0.5 * max(1.0, x2 - x1) * scale
    half_height = 0.5 * max(1.0, y2 - y1) * scale
    return (
        center_x - half_width,
        center_y - half_height,
        center_x + half_width,
        center_y + half_height,
    )


def box_intersection_over_smaller(first: Box, second: Box) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    smaller = min(first_area, second_area)
    return intersection / smaller if smaller > 0.0 else 0.0


def suppress_duplicate_people(detections: list[Detection]) -> list[Detection]:
    ordered = sorted(detections, key=lambda item: item.confidence, reverse=True)
    retained: list[Detection] = []
    for detection in ordered:
        duplicate = False
        for existing in retained:
            if box_iou(detection.box, existing.box) >= DUPLICATE_PERSON_IOU_THRESHOLD:
                duplicate = True
                break
            if (
                box_intersection_over_smaller(detection.box, existing.box)
                >= DUPLICATE_PERSON_CONTAINMENT_THRESHOLD
            ):
                duplicate = True
                break
        if not duplicate:
            retained.append(detection)
    return retained


def clip_box(box: Box, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        int(np.clip(round(x1), 0, max(0, width - 1))),
        int(np.clip(round(y1), 0, max(0, height - 1))),
        int(np.clip(round(x2), 1, max(1, width))),
        int(np.clip(round(y2), 1, max(1, height))),
    )


def crop_sharpness(crop: np.ndarray) -> float:
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    variance = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    return float(np.clip(math.log1p(variance) / math.log1p(500.0), 0.0, 1.0))


def detection_quality(
    frame: np.ndarray,
    detection: Detection,
    all_boxes: list[Box],
) -> float:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = clip_box(detection.box, width, height)
    box_width, box_height = x2 - x1, y2 - y1
    if box_width <= 0 or box_height <= 0:
        return 0.0

    crop = frame[y1:y2, x1:x2]
    size_score = min(1.0, box_height / 220.0) * min(1.0, box_width / 85.0)
    edge_distance = min(x1, y1, width - x2, height - y2)
    edge_score = float(np.clip(edge_distance / max(12.0, 0.03 * min(width, height)), 0.0, 1.0))
    sharpness_score = crop_sharpness(crop)
    max_overlap = 0.0
    for other in all_boxes:
        if other is detection.box:
            continue
        max_overlap = max(max_overlap, box_iou(detection.box, other))
    non_overlap_score = 1.0 - float(np.clip(max_overlap / 0.65, 0.0, 1.0))

    return float(np.clip(
        0.30 * detection.confidence
        + 0.25 * size_score
        + 0.20 * sharpness_score
        + 0.15 * edge_score
        + 0.10 * non_overlap_score,
        0.0,
        1.0,
    ))


def extract_reid_crop(frame: np.ndarray, box: Box) -> Optional[np.ndarray]:
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = clip_box(box, frame_width, frame_height)
    box_width, box_height = x2 - x1, y2 - y1
    if box_width < REID_MIN_BOX_WIDTH or box_height < REID_MIN_BOX_HEIGHT:
        return None
    margin = int(round(REID_HORIZONTAL_CROP_MARGIN * box_width))
    if box_width - 2 * margin >= REID_MIN_BOX_WIDTH:
        x1 += margin
        x2 -= margin
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def zone_polygon_pixels(zone: HandoverZone, frame_width: int, frame_height: int) -> np.ndarray:
    return np.asarray(
        [
            [
                float(np.clip(x * frame_width, 0, max(0, frame_width - 1))),
                float(np.clip(y * frame_height, 0, max(0, frame_height - 1))),
            ]
            for x, y in zone.points
        ],
        dtype=np.float32,
    )


def bbox_zone_overlap_fraction(
    box: Box,
    zone: HandoverZone,
    frame_width: int,
    frame_height: int,
) -> float:
    x1, y1, x2, y2 = box
    box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if box_area <= 1e-6:
        return 0.0
    rectangle = np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    polygon = zone_polygon_pixels(zone, frame_width, frame_height)
    try:
        intersection_area, _ = cv2.intersectConvexConvex(rectangle, polygon)
    except cv2.error:
        return 0.0
    return float(max(0.0, intersection_area) / box_area)



def euclidean_distance(first: Point, second: Point) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def point_to_segment_distance(
    point: Point,
    start: Point,
    end: Point,
) -> tuple[float, float]:
    """Return distance and clamped projection fraction along start->end."""
    vx, vy = end[0] - start[0], end[1] - start[1]
    length_squared = vx * vx + vy * vy
    if length_squared <= 1e-8:
        return euclidean_distance(point, start), 0.0
    fraction = (
        (point[0] - start[0]) * vx + (point[1] - start[1]) * vy
    ) / length_squared
    fraction = float(np.clip(fraction, 0.0, 1.0))
    projection = (start[0] + fraction * vx, start[1] + fraction * vy)
    return euclidean_distance(point, projection), fraction


def infer_pose_points(
    keypoints_xy: Optional[np.ndarray],
    keypoints_conf: Optional[np.ndarray],
    box: Box,
    threshold: float = POSE_KEYPOINT_THRESHOLD,
) -> Optional[PoseDerivedPoints]:
    """Infer behavior anchors from a COCO-17 skeleton.

    Returned coordinates are channel-local image pixels. Missing anchors are
    omitted rather than fabricated from unrelated joints.
    """
    if keypoints_xy is None or keypoints_conf is None:
        return None
    xy = np.asarray(keypoints_xy, dtype=np.float32)
    confidence = np.asarray(keypoints_conf, dtype=np.float32).reshape(-1)
    if xy.ndim != 2 or xy.shape[0] < 17 or xy.shape[1] < 2:
        return None

    def valid(index: int) -> bool:
        if index >= len(confidence) or float(confidence[index]) < threshold:
            return False
        x, y = float(xy[index, 0]), float(xy[index, 1])
        return math.isfinite(x) and math.isfinite(y)

    def raw(index: int) -> Point:
        return float(xy[index, 0]), float(xy[index, 1])

    def midpoint(first: int, second: int) -> Optional[Point]:
        if not (valid(first) and valid(second)):
            return None
        a, b = raw(first), raw(second)
        return 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])

    x1, y1, x2, y2 = box
    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)
    box_center_x = 0.5 * (x1 + x2)

    shoulder_center = midpoint(5, 6)
    hip_center = midpoint(11, 12)
    if shoulder_center is None:
        shoulder_center = (box_center_x, y1 + 0.28 * box_height)
    if hip_center is None:
        hip_center = (box_center_x, y1 + 0.58 * box_height)

    torso_scale = euclidean_distance(shoulder_center, hip_center)
    if torso_scale < 0.08 * box_height:
        torso_scale = 0.30 * box_height
    torso_scale = max(8.0, torso_scale)

    points: dict[str, Point] = {
        "shoulder_center": shoulder_center,
        "hip_center": hip_center,
        "torso_center": (
            0.5 * (shoulder_center[0] + hip_center[0]),
            0.5 * (shoulder_center[1] + hip_center[1]),
        ),
    }

    raw_names = {
        "nose": 0,
        "left_ear": 3,
        "right_ear": 4,
        "left_shoulder": 5,
        "right_shoulder": 6,
        "left_elbow": 7,
        "right_elbow": 8,
        "left_wrist": 9,
        "right_wrist": 10,
        "left_hip": 11,
        "right_hip": 12,
        "left_knee": 13,
        "right_knee": 14,
        "left_ankle": 15,
        "right_ankle": 16,
    }
    for name, index in raw_names.items():
        if valid(index):
            points[name] = raw(index)

    for side, elbow_index, wrist_index in (
        ("left", 7, 9),
        ("right", 8, 10),
    ):
        if valid(wrist_index):
            wrist = raw(wrist_index)
            palm = wrist
            if valid(elbow_index):
                elbow = raw(elbow_index)
                palm = (
                    wrist[0] + PALM_EXTENSION_FOREARM * (wrist[0] - elbow[0]),
                    wrist[1] + PALM_EXTENSION_FOREARM * (wrist[1] - elbow[1]),
                )
            points[f"{side}_palm"] = palm

    knee_center = midpoint(13, 14)
    if knee_center is not None:
        points["knee_center"] = knee_center

    # All concealment points, including the original pocket/chest/collar/boot
    # set, are resolved from the persistent JSON definitions.
    if HOTSPOT_CONFIG is not None:
        HOTSPOT_CONFIG.apply(points, torso_scale)

    yaw_proxy: Optional[float] = None
    yaw_direction = 0
    if valid(0) and valid(3) and valid(4):
        left_ear, right_ear, nose_point = raw(3), raw(4), raw(0)
        ear_center = (
            0.5 * (left_ear[0] + right_ear[0]),
            0.5 * (left_ear[1] + right_ear[1]),
        )
        ear_width = euclidean_distance(left_ear, right_ear)
        if ear_width >= 3.0:
            yaw_proxy = (nose_point[0] - ear_center[0]) / ear_width
            if yaw_proxy <= -HEAD_YAW_DIRECTION_THRESHOLD:
                yaw_direction = -1
            elif yaw_proxy >= HEAD_YAW_DIRECTION_THRESHOLD:
                yaw_direction = 1

    return PoseDerivedPoints(
        points=points,
        torso_scale=torso_scale,
        yaw_proxy=yaw_proxy,
        yaw_direction=yaw_direction,
    )


def point_in_source_zone(
    point: Point,
    zone: SourceZone,
    frame_width: int,
    frame_height: int,
) -> bool:
    polygon = zone_polygon_pixels(zone, frame_width, frame_height)
    return cv2.pointPolygonTest(
        polygon.astype(np.float32),
        (float(point[0]), float(point[1])),
        False,
    ) >= 0


def source_zone_for_hand(
    pose: PoseDerivedPoints,
    side: str,
    zones: tuple[SourceZone, ...],
    frame_width: int,
    frame_height: int,
) -> Optional[str]:
    candidate_points = [
        pose.get(f"{side}_palm"),
        pose.get(f"{side}_wrist"),
    ]
    for zone in zones:
        for point in candidate_points:
            if point is not None and point_in_source_zone(
                point, zone, frame_width, frame_height
            ):
                return zone.name
    return None


def update_head_scan(track: LocalPersonTrack, pose: PoseDerivedPoints, now: float) -> None:
    direction = pose.yaw_direction
    if direction == 0:
        return
    previous = track.last_yaw_direction
    if (
        previous != 0
        and direction != previous
        and now - track.last_yaw_change_at
        >= HEAD_YAW_CHANGE_MIN_INTERVAL_SECONDS
    ):
        track.last_yaw_change_at = now
        track.last_head_scan_at = now
        track.yaw_change_times.append(now)
    track.last_yaw_direction = direction


def nearest_concealment_target(
    pose: PoseDerivedPoints,
    side: str,
) -> tuple[Optional[str], float, float, bool]:
    """Return target, normalized distance, threshold, and cross-body flag."""
    palm = pose.get(f"{side}_palm") or pose.get(f"{side}_wrist")
    if palm is None:
        return None, float("inf"), 0.0, False
    torso = max(1.0, pose.torso_scale)
    candidates: list[tuple[float, float, str, float, bool]] = []
    threshold_map = {} if HOTSPOT_CONFIG is None else HOTSPOT_CONFIG.threshold_map()
    for target_name, metadata in threshold_map.items():
        if side not in metadata["trigger_hands"]:
            continue
        target = pose.get(target_name)
        if target is None:
            continue
        threshold = float(metadata["threshold"])
        normalized = euclidean_distance(palm, target) / torso
        cross_body = (
            (side == "left" and target_name.startswith("right_"))
            or (side == "right" and target_name.startswith("left_"))
        )
        if normalized <= threshold:
            candidates.append((normalized / threshold, normalized, target_name, threshold, cross_body))
    opposite = "right" if side == "left" else "left"
    opposite_elbow = pose.get(f"{opposite}_elbow")
    opposite_wrist = pose.get(f"{opposite}_wrist")
    if opposite_elbow is not None and opposite_wrist is not None:
        distance, fraction = point_to_segment_distance(palm, opposite_elbow, opposite_wrist)
        normalized = distance / torso
        if normalized <= SLEEVE_SEGMENT_THRESHOLD and 0.12 <= fraction <= 0.92:
            candidates.append((
                normalized / SLEEVE_SEGMENT_THRESHOLD,
                normalized,
                f"{opposite}_sleeve",
                SLEEVE_SEGMENT_THRESHOLD,
                True,
            ))
    if not candidates:
        return None, float("inf"), 0.0, False
    _relative, normalized, target_name, threshold, cross_body = min(candidates)
    return target_name, normalized, threshold, cross_body


def track_is_behavior_flagged(
    track: LocalPersonTrack,
    registry: "PersonRegistry",
) -> bool:
    if track.behavior_flagged:
        return True
    if track.global_id is None:
        return False
    person_id = registry.resolve(track.global_id)
    entity = registry.entities.get(person_id)
    return bool(entity is not None and entity.behavior_flagged)


def update_track_behavior(
    track: LocalPersonTrack,
    channel: int,
    source_zone_config: SourceZoneConfig,
    frame_width: int,
    frame_height: int,
    now: float,
    registry: "PersonRegistry",
    event_logger: EventLogger,
) -> None:
    """Advance hotspot-reach behavior detection for one local track."""
    if SECURITY_COORDINATOR is not None:
        update_track_behavior_security(
            track, channel, source_zone_config, frame_width, frame_height,
            now, registry, event_logger,
        )
        return
    del source_zone_config, frame_width, frame_height
    track.channel = channel
    pose = track.derived_pose
    if pose is None:
        return

    update_head_scan(track, pose, now)
    if track_is_behavior_flagged(track, registry):
        track.behavior_flagged = True
        return
    recent_head_scan = now - track.last_head_scan_at <= HEAD_SCAN_CONTEXT_SECONDS

    for side, hand_state in (("left", track.left_behavior), ("right", track.right_behavior)):
        target, normalized_distance, target_threshold, cross_body = (
            nearest_concealment_target(pose, side)
        )
        if target is None:
            hand_state.reset_concealment()
            continue
        if target != hand_state.concealment_target:
            hand_state.concealment_target = target
            hand_state.concealment_entered_at = now
            hand_state.concealment_hit_frames = 1
        else:
            hand_state.concealment_hit_frames += 1
        dwell = max(0.0, now - hand_state.concealment_entered_at)
        if (
            dwell < CONCEALMENT_SHORT_DWELL_SECONDS
            or hand_state.concealment_hit_frames < CONCEALMENT_MIN_HIT_FRAMES
        ):
            continue

        score = CONCEALMENT_EVENT_MIN_SCORE
        if dwell >= CONCEALMENT_LONG_DWELL_SECONDS:
            score += 1
        if recent_head_scan:
            score += 1
        if cross_body:
            score += 1
        reason = (
            f"hotspot_reach={target};hand={side};dwell={dwell:.2f}s;"
            f"head_scan={int(recent_head_scan)};cross_body={int(cross_body)};"
            f"distance={normalized_distance:.2f};threshold={target_threshold:.2f}"
        )
        track.behavior_flagged = True
        track.behavior_flagged_at = now
        track.behavior_reason = reason
        track.behavior_score = score
        track.behavior_source_zone = ""
        track.behavior_hand = side
        person_id = None if track.global_id is None else registry.resolve(track.global_id)
        if person_id is not None:
            registry.mark_behavior_flag(
                person_id=person_id,
                channel=channel,
                now=now,
                reason=reason,
                score=score,
                source_zone="",
            )
        event_logger.log(
            "CONCEALMENT_REVIEW_FLAG",
            person_id,
            channel,
            track.local_id,
            confidence=track.confidence,
            details=f"score={score} {reason}",
        )
        return



def parse_symbol_class(class_name: str) -> Optional[tuple[str, int]]:
    """Map a six-class detector label to (shape group, binary bit).

    The preferred names are plain_square/dotted_square,
    plain_triangle/dotted_triangle, and plain_circle/dotted_circle. Bare shape
    names are treated as plain. Several common aliases are accepted so an
    exported model does not need an exact spelling convention.
    """
    normalized = "".join(
        character if character.isalnum() else "_"
        for character in class_name.strip().lower()
    )
    tokens = {token for token in normalized.split("_") if token}

    group: Optional[str] = None
    aliases = {
        "square": {"square", "sq", "box"},
        "triangle": {"triangle", "tri"},
        "circle": {"circle", "circ", "round"},
    }
    for candidate, candidate_aliases in aliases.items():
        if tokens.intersection(candidate_aliases) or candidate in normalized:
            group = candidate
            break
    if group is None:
        return None

    explicitly_plain = (
        bool(tokens.intersection({"plain", "regular", "normal", "solid", "clean", "undotted"}))
        or "no_dot" in normalized
        or "nodot" in normalized
        or "without_dot" in normalized
    )
    explicitly_dotted = (
        bool(tokens.intersection({"dotted", "dot", "dots", "spotted"}))
        or "dotted" in normalized
    )
    bit = 0 if explicitly_plain else int(explicitly_dotted)
    return group, bit


def _deduplicate_symbol_group(
    candidates: list[tuple[SymbolDetection, int]],
) -> list[tuple[SymbolDetection, int]]:
    retained: list[tuple[SymbolDetection, int]] = []
    for detection, bit in sorted(
        candidates,
        key=lambda item: item[0].confidence,
        reverse=True,
    ):
        if any(
            box_iou(detection.box, existing.box) >= SYMBOL_DUPLICATE_IOU
            for existing, _existing_bit in retained
        ):
            continue
        retained.append((detection, bit))
        if len(retained) >= SYMBOL_MAX_VOTES_PER_GROUP_PER_FRAME:
            break
    return retained


def _best_symbol_helmet(track: LocalPersonTrack) -> Optional[HelmetDetection]:
    candidates = [
        helmet
        for helmet in track.helmet_detections
        if helmet_can_contain_symbols(helmet) and helmet.symbol_detections
    ]
    if not candidates:
        return None

    def evidence_key(helmet: HelmetDetection) -> tuple[int, int, float, float]:
        recognized = [
            symbol
            for symbol in helmet.symbol_detections
            if parse_symbol_class(symbol.class_name) is not None
        ]
        covered_groups = {
            parsed[0]
            for symbol in recognized
            if (parsed := parse_symbol_class(symbol.class_name)) is not None
        }
        confidence_sum = sum(
            symbol.confidence
            for symbol in sorted(
                recognized,
                key=lambda item: item.confidence,
                reverse=True,
            )[: 3 * len(SYMBOL_GROUPS)]
        )
        return (
            len(covered_groups),
            min(len(recognized), 3 * len(SYMBOL_GROUPS)),
            confidence_sum,
            helmet.confidence,
        )

    return max(candidates, key=evidence_key)


def symbol_group_decision(
    group: str,
    evidence: SymbolGroupEvidence,
) -> Optional[SymbolGroupDecision]:
    if evidence.recent_count < SYMBOL_MIN_DETECTIONS_PER_GROUP:
        return None
    if evidence.observed_frames < SYMBOL_MIN_DISTINCT_FRAMES_PER_GROUP:
        return None

    plain_weight = evidence.recent_weight(0)
    dotted_weight = evidence.recent_weight(1)
    total_weight = plain_weight + dotted_weight
    if total_weight <= 1e-9:
        return None

    bit = int(dotted_weight > plain_weight)
    winner_weight = max(plain_weight, dotted_weight)
    loser_weight = min(plain_weight, dotted_weight)
    winner_share = winner_weight / total_weight
    normalized_margin = (winner_weight - loser_weight) / total_weight
    if winner_share < SYMBOL_MIN_WINNER_SHARE:
        return None
    if normalized_margin < SYMBOL_MIN_NORMALIZED_MARGIN:
        return None

    count_support = min(
        1.0,
        evidence.recent_count / max(1.0, 2.0 * SYMBOL_MIN_DETECTIONS_PER_GROUP),
    )
    frame_support = min(
        1.0,
        evidence.observed_frames
        / max(1.0, 2.0 * SYMBOL_MIN_DISTINCT_FRAMES_PER_GROUP),
    )
    confidence = float(np.clip(
        0.55 * winner_share
        + 0.25 * normalized_margin
        + 0.10 * count_support
        + 0.10 * frame_support,
        0.0,
        1.0,
    ))
    return SymbolGroupDecision(
        group=group,
        bit=bit,
        winner_share=winner_share,
        normalized_margin=normalized_margin,
        confidence=confidence,
        recent_count=evidence.recent_count,
        observed_frames=evidence.observed_frames,
    )


def infer_helmet_binary_code(
    track: LocalPersonTrack,
) -> Optional[tuple[int, str, float, dict[str, SymbolGroupDecision]]]:
    decisions: dict[str, SymbolGroupDecision] = {}
    for group in SYMBOL_GROUPS:
        decision = symbol_group_decision(group, track.symbol_evidence[group])
        if decision is None:
            return None
        decisions[group] = decision

    code = sum(
        SYMBOL_BIT_WEIGHTS[group] * decisions[group].bit
        for group in SYMBOL_GROUPS
    )
    bits = "".join(str(decisions[group].bit) for group in SYMBOL_GROUPS)
    confidence = min(decision.confidence for decision in decisions.values())
    return int(code), bits, float(confidence), decisions


def update_track_symbol_evidence(
    track: LocalPersonTrack,
    now: float,
) -> bool:
    """Accumulate one frame of symbol evidence and update the stable local code.

    Returns True only when the published local code is first assigned or changed.
    Frames without a useful hat/symbol observation do not reset an existing
    candidate streak, which makes the process tolerant to turns and occlusion.
    """
    if not HELMET_REID or not SYMBOL_MODEL_ACTIVE:
        return False
    helmet = _best_symbol_helmet(track)
    if helmet is None:
        return False

    grouped: dict[str, list[tuple[SymbolDetection, int]]] = {
        group: [] for group in SYMBOL_GROUPS
    }
    parsed_candidates: list[tuple[SymbolDetection, str, int]] = []
    for symbol in helmet.symbol_detections:
        parsed = parse_symbol_class(symbol.class_name)
        if parsed is None:
            continue
        group, bit = parsed
        parsed_candidates.append((symbol, group, bit))

    # Cross-class NMS: one physical glyph may occasionally be emitted as two
    # classes. Only its strongest interpretation is admitted to the bank.
    globally_retained: list[tuple[SymbolDetection, str, int]] = []
    for symbol, group, bit in sorted(
        parsed_candidates,
        key=lambda item: item[0].confidence,
        reverse=True,
    ):
        if any(
            box_iou(symbol.box, existing.box) >= SYMBOL_DUPLICATE_IOU
            for existing, _existing_group, _existing_bit in globally_retained
        ):
            continue
        globally_retained.append((symbol, group, bit))
    for symbol, group, bit in globally_retained:
        grouped[group].append((symbol, bit))

    admitted_any = False
    for group, candidates in grouped.items():
        retained = _deduplicate_symbol_group(candidates)
        votes: list[SymbolVote] = []
        for symbol, bit in retained:
            raw_confidence = float(np.clip(symbol.confidence, 0.0, 1.0))
            helmet_confidence = float(np.clip(helmet.confidence, 0.0, 1.0))
            # Squaring the symbol confidence sharply reduces the effect of weak
            # false positives while preserving repeated high-confidence votes.
            weight = raw_confidence * raw_confidence * max(0.25, helmet_confidence)
            votes.append(
                SymbolVote(
                    bit=bit,
                    confidence=raw_confidence,
                    weight=weight,
                    observed_at=now,
                    class_name=symbol.class_name,
                )
            )
        if votes:
            track.symbol_evidence[group].add_frame_votes(votes)
            admitted_any = True

    if not admitted_any:
        return False
    track.helmet_code_last_observed_at = now

    inferred = infer_helmet_binary_code(track)
    if inferred is None:
        return False
    code, bits, confidence, _decisions = inferred

    if track.helmet_code == code:
        track.helmet_code_bits = bits
        track.helmet_code_confidence = float(
            np.clip(0.80 * track.helmet_code_confidence + 0.20 * confidence, 0.0, 1.0)
        )
        track.helmet_code_candidate = None
        track.helmet_code_candidate_bits = ""
        track.helmet_code_candidate_confidence = 0.0
        track.helmet_code_candidate_streak = 0
        return False

    if track.helmet_code_candidate == code:
        track.helmet_code_candidate_streak += 1
        track.helmet_code_candidate_confidence = max(
            track.helmet_code_candidate_confidence,
            confidence,
        )
    else:
        track.helmet_code_candidate = code
        track.helmet_code_candidate_bits = bits
        track.helmet_code_candidate_confidence = confidence
        track.helmet_code_candidate_streak = 1

    required_updates = (
        SYMBOL_CODE_CONFIRMATION_UPDATES
        if track.helmet_code is None
        else SYMBOL_CODE_REPLACEMENT_UPDATES
    )
    confidence_is_sufficient = (
        track.helmet_code is None
        or track.helmet_code_candidate_confidence
        >= track.helmet_code_confidence
        + SYMBOL_CODE_REPLACEMENT_CONFIDENCE_MARGIN
    )
    if (
        track.helmet_code_candidate_streak < required_updates
        or not confidence_is_sufficient
    ):
        return False

    track.helmet_code = code
    track.helmet_code_bits = bits
    track.helmet_code_confidence = track.helmet_code_candidate_confidence
    track.helmet_code_assigned_at = now
    track.helmet_code_revision += 1
    track.helmet_code_conflict = False
    track.helmet_code_candidate = None
    track.helmet_code_candidate_bits = ""
    track.helmet_code_candidate_confidence = 0.0
    track.helmet_code_candidate_streak = 0
    return True


def symbol_evidence_debug_text(track: LocalPersonTrack) -> str:
    parts: list[str] = []
    for group in SYMBOL_GROUPS:
        evidence = track.symbol_evidence[group]
        plain_weight = evidence.recent_weight(0)
        dotted_weight = evidence.recent_weight(1)
        winner = "D" if dotted_weight > plain_weight else "P"
        parts.append(
            f"{group[0].upper()}:{winner} "
            f"{plain_weight:.2f}/{dotted_weight:.2f} "
            f"n={evidence.recent_count} f={evidence.observed_frames}"
        )
    return " | ".join(parts)


def reset_track_helmet_identity_for_reconfirmation(
    track: LocalPersonTrack,
    now: float,
    *,
    remember_previous: bool = True,
) -> tuple[Optional[int], Optional[int]]:
    """Discard every transferable identity clue from a local trajectory.

    This is deliberately destructive.  A local track that has participated in
    an overlap or geometry-only resurrection must rebuild its own symbol bank
    and stable helmet code from fresh, unambiguous observations.
    """
    previous_person_id = track.global_id
    previous_helmet_code = track.helmet_code
    if remember_previous:
        track.overlap_previous_person_id = previous_person_id
        track.overlap_previous_helmet_code = previous_helmet_code
        track.overlap_previous_helmet_bits = track.helmet_code_bits

    track.global_id = None
    track.assignment_state = "overlap_identity_quarantine"
    track.assignment_source = "overlap_identity_quarantine"
    track.assignment_committed = False
    track.assignment_confirmation_streak = 0
    track.assignment_similarity = -1.0
    track.assignment_best = -1.0
    track.assignment_second = -1.0
    track.assignment_margin = 0.0
    track.replacement_candidate_id = None
    track.replacement_candidate_streak = 0

    track.symbol_evidence = {
        group: SymbolGroupEvidence() for group in SYMBOL_GROUPS
    }
    track.helmet_code = None
    track.helmet_code_bits = ""
    track.helmet_code_confidence = 0.0
    track.helmet_code_assigned_at = -1e9
    track.helmet_code_candidate = None
    track.helmet_code_candidate_bits = ""
    track.helmet_code_candidate_confidence = 0.0
    track.helmet_code_candidate_streak = 0
    track.helmet_code_conflict = False
    track.helmet_code_last_observed_at = -1e9

    # Do not let a pose started by one body finish on another body after the
    # tracker has crossed an overlap.  Permanent person-level history remains
    # in SecurityCoordinator; only the uncertain local temporal state is reset.
    track.left_behavior = HandBehaviorState()
    track.right_behavior = HandBehaviorState()
    track.behavior_flagged = False
    track.behavior_flagged_at = -1e9
    track.behavior_reason = ""
    track.behavior_score = 0
    track.behavior_source_zone = ""
    track.behavior_hand = ""
    track.identity_quarantine_until = max(track.identity_quarantine_until, now)
    return previous_person_id, previous_helmet_code


def overlap_center_distance_ratio(first: Box, second: Box) -> float:
    first_center = box_center(first)
    second_center = box_center(second)
    first_height = max(1.0, first[3] - first[1])
    second_height = max(1.0, second[3] - second[1])
    scale = max(1.0, min(first_height, second_height))
    return math.hypot(
        first_center[0] - second_center[0],
        first_center[1] - second_center[1],
    ) / scale


# =============================================================================
# Local tracker with Hungarian assignment and constant-velocity prediction
# =============================================================================


class LocalPersonTracker:
    def __init__(self, channel: int) -> None:
        self.channel = channel
        self.next_local_id = 1
        self.tracks: dict[int, LocalPersonTrack] = {}
        self.retired_tracks: deque[RetiredLocalTrack] = deque(
            maxlen=RETIRED_TRACK_CACHE_SIZE
        )
        self.total_secondary_recoveries = 0
        self.total_retired_recoveries = 0
        self.total_low_confidence_recoveries = 0
        self.identity_guard_events: deque[IdentityGuardEvent] = deque(maxlen=512)
        self._active_overlap_pairs: set[tuple[int, int]] = set()
        self._pending_assignment_pairs: set[tuple[int, int]] = set()

    def reset_runtime(self) -> None:
        self.next_local_id = 1
        self.tracks.clear()
        self.retired_tracks.clear()
        self.total_secondary_recoveries = 0
        self.total_retired_recoveries = 0
        self.total_low_confidence_recoveries = 0
        self.identity_guard_events.clear()
        self._active_overlap_pairs.clear()
        self._pending_assignment_pairs.clear()

    def drain_identity_guard_events(self) -> list[IdentityGuardEvent]:
        events = list(self.identity_guard_events)
        self.identity_guard_events.clear()
        return events

    @staticmethod
    def _assignment_competition_pairs(
        track_ids: list[int],
        scores: np.ndarray,
        valid: np.ndarray,
    ) -> set[tuple[int, int]]:
        """Find tracks competing almost equally for the same detection.

        This catches identity danger one step before the updated person boxes
        necessarily overlap.  It is intentionally conservative in helmet mode.
        """
        pairs: set[tuple[int, int]] = set()
        if scores.size == 0:
            return pairs
        for col in range(scores.shape[1]):
            candidates = [
                (float(scores[row, col]), track_ids[row])
                for row in range(scores.shape[0])
                if valid[row, col]
            ]
            if len(candidates) < 2:
                continue
            best_score = max(score for score, _track_id in candidates)
            close = sorted(
                track_id for score, track_id in candidates
                if best_score - score <= OVERLAP_ASSIGNMENT_SCORE_MARGIN
            )
            for left_index in range(len(close)):
                for right_index in range(left_index + 1, len(close)):
                    pairs.add((close[left_index], close[right_index]))
        return pairs

    @staticmethod
    def _overlap_pair_is_ambiguous(
        first: LocalPersonTrack,
        second: LocalPersonTrack,
    ) -> bool:
        iou = box_iou(first.box, second.box)
        containment = smaller_box_containment(first.box, second.box)
        center_ratio = overlap_center_distance_ratio(first.box, second.box)
        return (
            iou >= OVERLAP_AMBIGUITY_IOU
            or containment >= OVERLAP_AMBIGUITY_CONTAINMENT
            or (
                iou >= OVERLAP_AMBIGUITY_MIN_DIRECT_IOU
                and center_ratio <= OVERLAP_AMBIGUITY_CENTER_RATIO
            )
        )

    def _enter_identity_quarantine(
        self,
        track: LocalPersonTrack,
        peers: set[int],
        peer_person_ids: tuple[int, ...],
        now: float,
        kind: str = "overlap_entered",
    ) -> None:
        previous_person_id, previous_code = (track.global_id, track.helmet_code)
        if not track.overlap_ambiguous:
            reset_track_helmet_identity_for_reconfirmation(track, now)
            track.overlap_ambiguous = kind == "overlap_entered"
            track.overlap_reconfirming = True
            track.overlap_ambiguous_since = now
            track.overlap_generation += 1
            track.overlap_clear_frames = 0
            track.overlap_clean_frames = 0
            self.identity_guard_events.append(IdentityGuardEvent(
                kind=kind,
                channel=self.channel,
                local_id=track.local_id,
                peer_local_ids=tuple(sorted(peers)),
                previous_person_id=previous_person_id,
                previous_helmet_code=previous_code,
                other_person_ids=peer_person_ids,
                occurred_at=now,
            ))
        track.overlap_peer_local_ids.update(peers)

    def _update_overlap_ambiguity(self, now: float) -> None:
        visible = [
            track for track in self.tracks.values()
            if track.misses == 0 and now - track.last_seen_at <= ACTIVE_TRACK_MAX_AGE_SECONDS
        ]
        visible_ids = {track.local_id for track in visible}
        current_pairs: set[tuple[int, int]] = {
            pair for pair in self._pending_assignment_pairs
            if pair[0] in visible_ids and pair[1] in visible_ids
        }
        self._pending_assignment_pairs = set()
        peers_by_local: dict[int, set[int]] = {track.local_id: set() for track in visible}
        for left_id, right_id in current_pairs:
            peers_by_local[left_id].add(right_id)
            peers_by_local[right_id].add(left_id)
        pair_identity_snapshot: dict[tuple[int, int], tuple[Optional[int], Optional[int]]] = {}
        for pair in current_pairs:
            left = self.tracks.get(pair[0])
            right = self.tracks.get(pair[1])
            if left is not None and right is not None:
                pair_identity_snapshot[pair] = (left.global_id, right.global_id)

        for left_index in range(len(visible)):
            for right_index in range(left_index + 1, len(visible)):
                left = visible[left_index]
                right = visible[right_index]
                if not self._overlap_pair_is_ambiguous(left, right):
                    continue
                pair = tuple(sorted((left.local_id, right.local_id)))
                current_pairs.add(pair)
                peers_by_local[left.local_id].add(right.local_id)
                peers_by_local[right.local_id].add(left.local_id)
                pair_identity_snapshot[pair] = (left.global_id, right.global_id)

        # Capture both old person IDs before either track is detached.  This lets
        # the registry retain a permanent cannot-link across the ambiguous gap.
        for pair in sorted(current_pairs - self._active_overlap_pairs):
            left_id, right_id = pair
            left = self.tracks.get(left_id)
            right = self.tracks.get(right_id)
            if left is None or right is None:
                continue
            left_person, right_person = pair_identity_snapshot.get(pair, (None, None))
            self._enter_identity_quarantine(
                left, {right_id},
                tuple(pid for pid in (right_person,) if pid is not None),
                now,
            )
            self._enter_identity_quarantine(
                right, {left_id},
                tuple(pid for pid in (left_person,) if pid is not None),
                now,
            )

        for track in visible:
            peers = peers_by_local.get(track.local_id, set())
            if peers:
                if not track.overlap_ambiguous:
                    peer_person_ids = tuple(
                        pid
                        for peer_id in sorted(peers)
                        for pid in [self.tracks.get(peer_id).global_id if self.tracks.get(peer_id) else None]
                        if pid is not None
                    )
                    self._enter_identity_quarantine(
                        track, peers, peer_person_ids, now
                    )
                track.overlap_ambiguous = True
                track.overlap_reconfirming = True
                track.overlap_peer_local_ids.update(peers)
                track.overlap_clear_frames = 0
                track.overlap_clean_frames = 0
                continue

            if track.overlap_ambiguous:
                track.overlap_clear_frames += 1
                if track.overlap_clear_frames >= OVERLAP_AMBIGUITY_CLEAR_FRAMES:
                    track.overlap_ambiguous = False
                    track.overlap_reconfirming = True
                    track.overlap_clean_frames = 0
                    old_peers = tuple(sorted(track.overlap_peer_local_ids))
                    track.overlap_peer_local_ids.clear()
                    track.assignment_state = "post_overlap_reconfirming"
                    self.identity_guard_events.append(IdentityGuardEvent(
                        kind="overlap_cleared",
                        channel=self.channel,
                        local_id=track.local_id,
                        peer_local_ids=old_peers,
                        previous_person_id=track.overlap_previous_person_id,
                        previous_helmet_code=track.overlap_previous_helmet_code,
                        other_person_ids=tuple(),
                        occurred_at=now,
                    ))
                continue

            if track.overlap_reconfirming:
                track.overlap_clean_frames += 1

        self._active_overlap_pairs = current_pairs

    def _update_safe_symbol_evidence(self, now: float) -> None:
        for track in self.visible_tracks():
            if track.overlap_ambiguous:
                continue
            if (
                track.overlap_reconfirming
                and track.overlap_clean_frames < OVERLAP_RECONFIRM_CLEAN_FRAMES
            ):
                continue
            update_track_symbol_evidence(track, now)
            if track.overlap_reconfirming and track.helmet_code is not None:
                track.overlap_reconfirming = False
                track.overlap_reconfirmed_at = now
                track.assignment_state = "helmet_reconfirmed_after_overlap"
                self.identity_guard_events.append(IdentityGuardEvent(
                    kind="identity_reconfirmed",
                    channel=self.channel,
                    local_id=track.local_id,
                    peer_local_ids=tuple(),
                    previous_person_id=track.overlap_previous_person_id,
                    previous_helmet_code=track.overlap_previous_helmet_code,
                    other_person_ids=tuple(),
                    occurred_at=now,
                ))

    def _predicted_box(self, track: LocalPersonTrack, now: float) -> Box:
        dt = min(max(0.0, now - track.last_seen_at), 2.5)
        return translate_box(track.box, track.velocity[0] * dt, track.velocity[1] * dt)

    def _extrapolate_keypoints(
        self,
        detection: Detection,
        now: float,
    ) -> Optional[PoseDerivedPoints]:
        del now
        return infer_pose_points(
            detection.keypoints_xy,
            detection.keypoints_conf,
            detection.box,
        )


    def _update_track_from_detection(
        self,
        track: LocalPersonTrack,
        detection: Detection,
        now: float,
    ) -> None:
        old_center = box_center(track.box)
        new_center = box_center(detection.box)
        dt = max(1e-3, now - track.last_seen_at)
        measured_velocity = (
            (new_center[0] - old_center[0]) / dt,
            (new_center[1] - old_center[1]) / dt,
        )
        alpha = LOCAL_VELOCITY_ALPHA
        track.velocity = (
            alpha * measured_velocity[0] + (1.0 - alpha) * track.velocity[0],
            alpha * measured_velocity[1] + (1.0 - alpha) * track.velocity[1],
        )


        track.derived_pose = self._extrapolate_keypoints(detection, now)
        track.channel = self.channel
        track.helmet_detections = list(detection.helmet_detections)
        track.helmet_updated_at = now

        track.box = detection.box
        track.confidence = detection.confidence

        
            
        if detection.keypoints_xy is not None:
            track.keypoints_xy = detection.keypoints_xy.copy()
            track.keypoints_conf = (
                detection.keypoints_conf.copy()
                if detection.keypoints_conf is not None
                else None
            )
        track.last_seen_at = now
        track.hits += 1
        track.misses = 0
        track.add_sample(
            detection.embedding,
            detection.quality,
            now,
            self.channel,
        )
        detection.assigned_local_id = track.local_id

    def _match_score(
        self,
        track: LocalPersonTrack,
        detection: Detection,
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> Optional[float]:
        predicted_box = self._predicted_box(track, now)
        iou = box_iou(predicted_box, detection.box)
        center_distance = normalized_center_distance(
            predicted_box, detection.box, frame_width, frame_height
        )
        if iou < LOCAL_MIN_IOU and center_distance > LOCAL_MAX_CENTER_DISTANCE:
            return None
        center_score = max(0.0, 1.0 - center_distance / LOCAL_MAX_CENTER_DISTANCE)
        geometric_score = 0.68 * iou + 0.32 * center_score

        track_embedding = track.query_embedding()
        if track_embedding is None or detection.embedding is None:
            return geometric_score
        appearance = max(0.0, cosine_similarity(track_embedding, detection.embedding))
        return (1.0 - LOCAL_REID_WEIGHT) * geometric_score + LOCAL_REID_WEIGHT * appearance

    def _secondary_recovery_score(
        self,
        track: LocalPersonTrack,
        detection: Detection,
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> Optional[float]:
        predicted = self._predicted_box(track, now)
        expanded_iou = box_iou(
            expanded_box(predicted, SECONDARY_RECOVERY_BOX_SCALE),
            detection.box,
        )
        center_distance = normalized_center_distance(
            predicted, detection.box, frame_width, frame_height
        )
        center_score = max(
            0.0,
            1.0 - center_distance / SECONDARY_RECOVERY_MAX_CENTER_DISTANCE,
        )
        track_embedding = track.query_embedding()
        reid = -1.0
        if track_embedding is not None and detection.embedding is not None:
            reid = cosine_similarity(track_embedding, detection.embedding)

        plausible = (
            expanded_iou >= SECONDARY_RECOVERY_MIN_IOU
            or center_distance <= SECONDARY_RECOVERY_MAX_CENTER_DISTANCE
            or reid >= 0.72
        )
        if not plausible:
            return None
        if reid >= 0.0 and reid < SECONDARY_RECOVERY_MIN_REID and expanded_iou < 0.28:
            return None

        return (
            0.55 * expanded_iou
            + 0.25 * center_score
            + 0.20 * max(0.0, reid)
        )

    def _retired_recovery_score(
        self,
        retired: RetiredLocalTrack,
        detection: Detection,
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> Optional[float]:
        age = now - retired.retired_at
        if age < 0.0 or age > LOCAL_REACQUIRE_WINDOW_SECONDS:
            return None

        track = retired.track
        predicted = self._predicted_box(track, now)
        distance = normalized_center_distance(
            predicted, detection.box, frame_width, frame_height
        )
        allowed_distance = min(0.45, 0.16 + 0.010 * age)
        spatial_score = max(0.0, 1.0 - distance / max(allowed_distance, 1e-6))
        overlap = box_iou(
            expanded_box(predicted, 1.45 + min(age / 60.0, 0.35)),
            detection.box,
        )
        time_score = math.exp(-age / LOCAL_REACQUIRE_TIME_SCALE_SECONDS)

        query = track.query_embedding()
        reid = -1.0
        if query is not None and detection.embedding is not None:
            reid = cosine_similarity(query, detection.embedding)

        if reid >= 0.0:
            score = 0.65 * reid + 0.25 * max(spatial_score, overlap) + 0.10 * time_score
            if reid < LOCAL_REACQUIRE_REID_THRESHOLD and not (
                age <= 3.0 and overlap >= 0.22 and reid >= 0.52
            ):
                return None
            return score

        # No embedding: only permit a very recent, strong spatial resurrection.
        if age <= 2.0 and overlap >= 0.35:
            return 0.80 * overlap + 0.20 * time_score
        return None

    @staticmethod
    def _solve_assignment(
        scores: np.ndarray,
        valid: np.ndarray,
    ) -> list[tuple[int, int]]:
        if scores.size == 0:
            return []
        if linear_sum_assignment is not None:
            cost = np.where(valid, 1.0 - scores, 1e6)
            rows, cols = linear_sum_assignment(cost)
            return [
                (int(row), int(col))
                for row, col in zip(rows, cols)
                if valid[row, col]
            ]

        candidates: list[tuple[float, int, int]] = []
        for row in range(scores.shape[0]):
            for col in range(scores.shape[1]):
                if valid[row, col]:
                    candidates.append((float(scores[row, col]), row, col))
        matched_rows: set[int] = set()
        matched_cols: set[int] = set()
        result: list[tuple[int, int]] = []
        for _score, row, col in sorted(candidates, reverse=True):
            if row in matched_rows or col in matched_cols:
                continue
            matched_rows.add(row)
            matched_cols.add(col)
            result.append((row, col))
        return result

    def _prune_retired(self, now: float) -> None:
        while self.retired_tracks and (
            now - self.retired_tracks[0].retired_at > LOCAL_REACQUIRE_WINDOW_SECONDS
        ):
            self.retired_tracks.popleft()

    def update(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> tuple[
        list[LocalPersonTrack],
        list[LocalPersonTrack],
        list[LocalRecoveryEvent],
    ]:
        self._prune_retired(now)
        detections = suppress_duplicate_people(detections)
        recovery_events: list[LocalRecoveryEvent] = []

        track_ids = list(self.tracks)
        scores = np.zeros((len(track_ids), len(detections)), dtype=np.float32)
        valid = np.zeros_like(scores, dtype=bool)

        for row, track_id in enumerate(track_ids):
            track = self.tracks[track_id]
            for col, detection in enumerate(detections):
                score = self._match_score(
                    track, detection, frame_width, frame_height, now
                )
                if score is not None and score >= LOCAL_MATCH_MIN_SCORE:
                    scores[row, col] = score
                    valid[row, col] = True

        if HELMET_REID:
            self._pending_assignment_pairs = self._assignment_competition_pairs(
                track_ids, scores, valid
            )

        matched_track_ids: set[int] = set()
        matched_detection_indices: set[int] = set()
        for row, col in self._solve_assignment(scores, valid):
            track_id = track_ids[row]
            track = self.tracks.get(track_id)
            if track is None:
                continue
            detection = detections[col]
            self._update_track_from_detection(track, detection, now)
            matched_track_ids.add(track_id)
            matched_detection_indices.add(col)

        # Second association stage: unmatched detections must try missed tracks
        # with expanded geometry before any new local identity can be created.
        remaining_track_ids = [
            track_id for track_id in track_ids if track_id not in matched_track_ids
        ]
        remaining_detection_indices = [
            index for index in range(len(detections))
            if index not in matched_detection_indices
        ]
        secondary_scores = np.zeros(
            (len(remaining_track_ids), len(remaining_detection_indices)),
            dtype=np.float32,
        )
        secondary_valid = np.zeros_like(secondary_scores, dtype=bool)
        for row, track_id in enumerate(remaining_track_ids):
            track = self.tracks[track_id]
            for col, detection_index in enumerate(remaining_detection_indices):
                detection = detections[detection_index]
                score = self._secondary_recovery_score(
                    track, detection, frame_width, frame_height, now
                )
                if score is not None and score >= SECONDARY_RECOVERY_MIN_SCORE:
                    secondary_scores[row, col] = score
                    secondary_valid[row, col] = True

        for row, col in self._solve_assignment(secondary_scores, secondary_valid):
            track_id = remaining_track_ids[row]
            detection_index = remaining_detection_indices[col]
            if track_id in matched_track_ids or detection_index in matched_detection_indices:
                continue
            track = self.tracks.get(track_id)
            if track is None:
                continue
            detection = detections[detection_index]
            score = float(secondary_scores[row, col])
            self._update_track_from_detection(track, detection, now)
            matched_track_ids.add(track_id)
            matched_detection_indices.add(detection_index)
            self.total_secondary_recoveries += 1
            if not detection.can_start_new_track:
                self.total_low_confidence_recoveries += 1
            recovery_events.append(LocalRecoveryEvent("secondary", track, score))

        # Try recently retired same-camera tracks before making a new local ID.
        retired_candidates = list(self.retired_tracks)
        unmatched_detection_indices = [
            index for index in range(len(detections))
            if index not in matched_detection_indices
        ]
        resurrection_scores = np.zeros(
            (len(retired_candidates), len(unmatched_detection_indices)),
            dtype=np.float32,
        )
        resurrection_valid = np.zeros_like(resurrection_scores, dtype=bool)
        for row, retired in enumerate(retired_candidates):
            for col, detection_index in enumerate(unmatched_detection_indices):
                score = self._retired_recovery_score(
                    retired,
                    detections[detection_index],
                    frame_width,
                    frame_height,
                    now,
                )
                if score is not None and score >= LOCAL_REACQUIRE_MIN_SCORE:
                    resurrection_scores[row, col] = score
                    resurrection_valid[row, col] = True

        resurrected_local_ids: set[int] = set()
        for row, col in self._solve_assignment(resurrection_scores, resurrection_valid):
            retired = retired_candidates[row]
            detection_index = unmatched_detection_indices[col]
            if detection_index in matched_detection_indices:
                continue
            track = retired.track
            if track.local_id in self.tracks or track.local_id in resurrected_local_ids:
                continue
            detection = detections[detection_index]
            score = float(resurrection_scores[row, col])
            if HELMET_REID:
                previous_person_id, previous_code = (track.global_id, track.helmet_code)
                reset_track_helmet_identity_for_reconfirmation(track, now)
                track.overlap_ambiguous = False
                track.overlap_reconfirming = True
                track.overlap_clean_frames = 0
                track.overlap_peer_local_ids.clear()
                self.identity_guard_events.append(IdentityGuardEvent(
                    kind="retired_reconfirm",
                    channel=self.channel,
                    local_id=track.local_id,
                    peer_local_ids=tuple(),
                    previous_person_id=previous_person_id,
                    previous_helmet_code=previous_code,
                    other_person_ids=tuple(),
                    occurred_at=now,
                ))
            self._update_track_from_detection(track, detection, now)
            track.assignment_state = (
                "retired_reconfirming" if HELMET_REID else "same_camera_reacquired"
            )
            self.tracks[track.local_id] = track
            resurrected_local_ids.add(track.local_id)
            matched_track_ids.add(track.local_id)
            matched_detection_indices.add(detection_index)
            self.total_retired_recoveries += 1
            if not detection.can_start_new_track:
                self.total_low_confidence_recoveries += 1
            recovery_events.append(LocalRecoveryEvent("retired", track, score))

        if resurrected_local_ids:
            self.retired_tracks = deque(
                (
                    retired for retired in self.retired_tracks
                    if retired.track.local_id not in resurrected_local_ids
                ),
                maxlen=RETIRED_TRACK_CACHE_SIZE,
            )

        ended_tracks: list[LocalPersonTrack] = []
        for track_id, track in list(self.tracks.items()):
            if track_id in matched_track_ids:
                continue
            track.misses += 1
            if (
                track.misses > LOCAL_MAX_MISSES
                or now - track.last_seen_at > LOCAL_TRACK_TIMEOUT_SECONDS
            ):
                ended_tracks.append(track)
                self.retired_tracks.append(
                    RetiredLocalTrack(track=track, retired_at=now)
                )
                del self.tracks[track_id]

        # Low-confidence detections are recovery-only and may never start a new
        # local track or, indirectly, a new PersonEntity.
        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detection_indices:
                continue
            if not detection.can_start_new_track:
                continue
            local_id = self.next_local_id
            self.next_local_id += 1
            track = LocalPersonTrack(
                local_id=local_id,
                box=detection.box,
                confidence=detection.confidence,
                first_seen_at=now,
                last_seen_at=now,
                keypoints_xy=(
                    detection.keypoints_xy.copy()
                    if detection.keypoints_xy is not None
                    else None
                ),
                keypoints_conf=(
                    detection.keypoints_conf.copy()
                    if detection.keypoints_conf is not None
                    else None
                ),
                channel=self.channel,
                helmet_detections=list(detection.helmet_detections),
                helmet_updated_at=now,
            )
            track.derived_pose = self._extrapolate_keypoints(detection, now)
            track.add_sample(
                detection.embedding,
                detection.quality,
                now,
                self.channel,
            )
            detection.assigned_local_id = local_id
            self.tracks[local_id] = track
            emit_ui_event(
                "track",
                f"Channel {self.channel} reports new local track L{local_id}",
                channel=self.channel,
                local_id=local_id,
                event_type="LOCAL_TRACK_CREATED",
                details={"channel": self.channel, "local_id": local_id},
            )

        newly_confirmed: list[LocalPersonTrack] = []
        for track in self.tracks.values():
            if (
                not track.confirmed
                and track.hits >= LOCAL_CONFIRM_HITS
                and (HELMET_REID or track.sample_count >= 2)
            ):
                track.confirmed = True
                newly_confirmed.append(track)

        # Geometry is updated first for the entire camera.  Only then can we
        # know whether any helmet crop belongs to an unambiguous local body.
        # This ordering prevents the first overlapping frame from contaminating
        # either symbol bank.
        if HELMET_REID:
            self._update_overlap_ambiguity(now)
            self._update_safe_symbol_evidence(now)

        return newly_confirmed, ended_tracks, recovery_events

    def find_track(self, local_id: int) -> Optional[LocalPersonTrack]:
        track = self.tracks.get(local_id)
        if track is not None:
            return track
        for retired in reversed(self.retired_tracks):
            if retired.track.local_id == local_id:
                return retired.track
        return None

    def visible_tracks(self) -> list[LocalPersonTrack]:
        return [track for track in self.tracks.values() if track.misses == 0]

    def confirmed_tracks(self) -> list[LocalPersonTrack]:
        return [track for track in self.tracks.values() if track.confirmed]

# =============================================================================
# Persistent person registry with staged prototype memory
# =============================================================================


class PersonRegistry:
    def __init__(
        self,
        assign_threshold: float,
        assign_margin: float,
        new_person_max_similarity: float,
        merge_threshold: float,
        merge_margin: float,
    ) -> None:
        self.lock = threading.RLock()
        self.assign_threshold = assign_threshold
        self.assign_margin = assign_margin
        self.new_person_max_similarity = new_person_max_similarity
        self.merge_threshold = merge_threshold
        self.merge_margin = merge_margin

        # Helmet codes are three-bit identities (0..7). In helmet-ReID mode
        # P<number> is the numeric code itself, so non-helmet/provisional IDs
        # (if ever used) start above the reserved range.
        self.next_person_id = 8 if HELMET_REID else 1
        self.parent: dict[int, int] = {}
        self.entities: dict[int, PersonEntity] = {}
        self.helmet_code_to_person: dict[int, int] = {}
        self.cannot_link_pairs: set[frozenset[int]] = set()
        self.track_cannot_links: dict[frozenset[TrackKey], float] = {}
        self.merge_history: list[MergeRecord] = []

        self.total_created = 0
        self.total_recognized = 0
        self.total_merges = 0
        self.total_deferred = 0
        self.total_candidate_promotions = 0
        self.total_rejected_bank_updates = 0
        self.total_assignment_detaches = 0
        self.total_conflict_passes = 0
        self.total_identity_replacements = 0
        self.total_helmet_code_entities = 0
        self.total_helmet_code_conflicts = 0

    def reset_runtime(self) -> None:
        with self.lock:
            self.next_person_id = 8 if HELMET_REID else 1
            self.parent.clear()
            self.entities.clear()
            self.helmet_code_to_person.clear()
            self.cannot_link_pairs.clear()
            self.track_cannot_links.clear()
            self.merge_history.clear()
            self.total_created = 0
            self.total_recognized = 0
            self.total_merges = 0
            self.total_deferred = 0
            self.total_candidate_promotions = 0
            self.total_rejected_bank_updates = 0
            self.total_assignment_detaches = 0
            self.total_conflict_passes = 0
            self.total_identity_replacements = 0
            self.total_helmet_code_entities = 0
            self.total_helmet_code_conflicts = 0

    def resolve(self, person_id: int) -> int:
        with self.lock:
            parent = self.parent.setdefault(person_id, person_id)
            if parent != person_id:
                self.parent[person_id] = self.resolve(parent)
            return self.parent[person_id]

    def helmet_code_for_person(self, person_id: int) -> Optional[int]:
        with self.lock:
            entity = self.entities.get(self.resolve(person_id))
            return None if entity is None else entity.helmet_code

    def _helmet_entity_for_code(
        self,
        code: int,
        bits: str,
        confidence: float,
        now: float,
    ) -> tuple[PersonEntity, bool]:
        mapped_id = self.helmet_code_to_person.get(code)
        if mapped_id is not None:
            mapped_id = self.resolve(mapped_id)
            entity = self.entities.get(mapped_id)
            if entity is not None:
                self.helmet_code_to_person[code] = mapped_id
                entity.helmet_code_bits = bits
                entity.helmet_code_confidence = max(
                    entity.helmet_code_confidence,
                    confidence,
                )
                return entity, False

        person_id = int(code)
        existing = self.entities.get(person_id)
        if existing is not None:
            if existing.helmet_code not in {None, code}:
                raise RuntimeError(
                    f"Helmet identity collision: P{person_id} already owns "
                    f"code={existing.helmet_code}, cannot assign code={code}"
                )
            existing.helmet_code = code
            existing.helmet_code_bits = bits
            existing.helmet_code_confidence = max(
                existing.helmet_code_confidence, confidence
            )
            self.helmet_code_to_person[code] = person_id
            return existing, False
        self.parent[person_id] = person_id
        entity = PersonEntity(
            person_id=person_id,
            created_at=now,
            last_seen_at=now,
            state="confirmed",
            provisional_until=0.0,
            helmet_code=code,
            helmet_code_bits=bits,
            helmet_code_confidence=confidence,
        )
        self.entities[person_id] = entity
        self.helmet_code_to_person[code] = person_id
        self.total_created += 1
        self.total_helmet_code_entities += 1
        return entity, True

    @staticmethod
    def _helmet_candidates_compatible(
        first: tuple[int, LocalPersonTrack, float],
        second: tuple[int, LocalPersonTrack, float],
    ) -> bool:
        first_channel = first[0]
        second_channel = second[0]
        if first_channel == second_channel:
            return False
        return cameras_can_share_person(first_channel, second_channel)

    def _helmet_candidate_strength(
        self,
        channel: int,
        track: LocalPersonTrack,
        code: int,
    ) -> float:
        group_support = min(
            (
                min(
                    1.0,
                    track.symbol_evidence[group].recent_count
                    / max(1.0, 2.0 * SYMBOL_MIN_DETECTIONS_PER_GROUP),
                )
                for group in SYMBOL_GROUPS
            ),
            default=0.0,
        )
        age_support = min(1.0, track.hits / 20.0)
        existing_bonus = 0.0
        if track.global_id is not None:
            current = self.entities.get(self.resolve(track.global_id))
            if current is not None and current.helmet_code == code:
                existing_bonus = HELMET_CODE_EXISTING_ASSIGNMENT_BONUS
        return float(
            0.72 * track.helmet_code_confidence
            + 0.18 * group_support
            + 0.10 * age_support
            + existing_bonus
        )

    def _best_helmet_candidate_subset(
        self,
        candidates: list[tuple[int, LocalPersonTrack, float]],
    ) -> set[TrackKey]:
        best_keys: set[TrackKey] = set()
        best_score = -1e9
        best_tiebreak: tuple[TrackKey, ...] = tuple()
        for size in range(1, len(candidates) + 1):
            for subset in combinations(candidates, size):
                if not all(
                    self._helmet_candidates_compatible(first, second)
                    for first, second in combinations(subset, 2)
                ):
                    continue
                keys = tuple(sorted((channel, track.local_id) for channel, track, _ in subset))
                score = sum(strength for _channel, _track, strength in subset)
                score += 0.015 * len(subset)
                if score > best_score + 1e-9 or (
                    abs(score - best_score) <= 1e-9
                    and (not best_tiebreak or keys < best_tiebreak)
                ):
                    best_score = score
                    best_keys = set(keys)
                    best_tiebreak = keys
        return best_keys

    def _unbind_helmet_track(
        self,
        channel: int,
        track: LocalPersonTrack,
        state: str,
    ) -> Optional[int]:
        previous_id: Optional[int] = None
        if track.global_id is not None:
            previous_id = self.resolve(track.global_id)
            entity = self.entities.get(previous_id)
            if entity is not None:
                entity.active_tracks.pop((channel, track.local_id), None)
                entity.channels = {key[0] for key in entity.active_tracks}
        track.global_id = None
        track.assignment_state = state
        track.assignment_source = state
        track.assignment_committed = False
        track.assignment_confirmation_streak = 0
        track.helmet_code_conflict = state == "helmet_code_conflict"
        return previous_id

    def reconcile_helmet_code_assignments(
        self,
        trackers: dict[int, "LocalPersonTracker"],
        now: float,
        event_logger: Optional[EventLogger] = None,
    ) -> None:
        """Bind stable local hat codes to global identities under camera constraints."""
        with self.lock:
            # Remove old leases before resolving the current set. A track must be
            # visually fresh to occupy a code on a camera. Helmet-code entities
            # are additionally restricted to tracks currently visible in the
            # local trackers, so their channel set always describes the present
            # location rather than a missed-track grace period.
            visible_binding_by_key: dict[TrackKey, Optional[int]] = {}
            fresh_visible_keys: set[TrackKey] = set()
            for channel, tracker in trackers.items():
                for track in tracker.visible_tracks():
                    if now - track.last_seen_at > ACTIVE_TRACK_MAX_AGE_SECONDS:
                        continue
                    key = (channel, track.local_id)
                    fresh_visible_keys.add(key)
                    visible_binding_by_key[key] = (
                        None
                        if track.global_id is None or track.identity_quarantined
                        else self.resolve(track.global_id)
                    )
            for entity in self.entities.values():
                entity.active_tracks = {
                    key: seen_at
                    for key, seen_at in entity.active_tracks.items()
                    if now - seen_at <= ACTIVE_TRACK_MAX_AGE_SECONDS
                    and (
                        entity.helmet_code is None
                        or (
                            key in fresh_visible_keys
                            and visible_binding_by_key.get(key) == entity.person_id
                        )
                    )
                }
                entity.channels = {key[0] for key in entity.active_tracks}

            candidates_by_code: dict[
                int, list[tuple[int, LocalPersonTrack, float]]
            ] = {}
            all_candidates: list[tuple[int, LocalPersonTrack, int]] = []
            for channel, tracker in trackers.items():
                for track in tracker.visible_tracks():
                    if (
                        not track.confirmed
                        or track.helmet_code is None
                        or track.identity_quarantined
                    ):
                        continue
                    if now - track.last_seen_at > ACTIVE_TRACK_MAX_AGE_SECONDS:
                        continue
                    code = int(track.helmet_code)
                    strength = self._helmet_candidate_strength(channel, track, code)
                    candidates_by_code.setdefault(code, []).append(
                        (channel, track, strength)
                    )
                    all_candidates.append((channel, track, code))

            selected_by_code: dict[int, set[TrackKey]] = {
                code: self._best_helmet_candidate_subset(candidates)
                for code, candidates in candidates_by_code.items()
            }

            # First detach rejected candidates so selected assignments cannot
            # coexist with a stale contradictory lease.
            for channel, track, code in all_candidates:
                key = (channel, track.local_id)
                if key in selected_by_code.get(code, set()):
                    continue
                previous_state = track.assignment_state
                previous_id = self._unbind_helmet_track(
                    channel,
                    track,
                    "helmet_code_conflict",
                )
                if previous_state != "helmet_code_conflict":
                    self.total_helmet_code_conflicts += 1
                    if event_logger is not None:
                        event_logger.log(
                            "HELMET_CODE_CONFLICT",
                            previous_id,
                            channel,
                            track.local_id,
                            confidence=track.helmet_code_confidence,
                            details=(
                                f"code={code} bits={track.helmet_code_bits} "
                                "same-channel duplicate or disallowed simultaneous camera"
                            ),
                        )

            for code, candidates in candidates_by_code.items():
                selected_keys = selected_by_code.get(code, set())
                if not selected_keys:
                    continue
                representative = max(
                    (item for item in candidates if (item[0], item[1].local_id) in selected_keys),
                    key=lambda item: item[2],
                )
                entity, created = self._helmet_entity_for_code(
                    code,
                    representative[1].helmet_code_bits,
                    representative[1].helmet_code_confidence,
                    now,
                )
                if created and event_logger is not None:
                    event_logger.log(
                        "HELMET_PERSON_CREATED",
                        entity.person_id,
                        representative[0],
                        representative[1].local_id,
                        confidence=representative[1].helmet_code_confidence,
                        details=f"code={code} bits={representative[1].helmet_code_bits}",
                    )

                for channel, track, strength in candidates:
                    key = (channel, track.local_id)
                    if key not in selected_keys:
                        continue
                    previous_id = (
                        None if track.global_id is None else self.resolve(track.global_id)
                    )
                    previous_state = track.assignment_state
                    if previous_id is not None and previous_id != entity.person_id:
                        previous_entity = self.entities.get(previous_id)
                        if previous_entity is not None:
                            previous_entity.active_tracks.pop(key, None)
                            previous_entity.channels = {
                                active_key[0]
                                for active_key in previous_entity.active_tracks
                            }

                    prior_channels = set(entity.channels)
                    self._bind_track(
                        track,
                        entity.person_id,
                        channel,
                        now,
                        "helmet_code",
                        track.helmet_code_confidence,
                        -1.0,
                        track.helmet_code_confidence,
                    )
                    track.assignment_committed = True
                    track.helmet_code_conflict = False
                    entity.state = "confirmed"
                    entity.helmet_code = code
                    entity.helmet_code_bits = track.helmet_code_bits
                    entity.helmet_code_confidence = max(
                        entity.helmet_code_confidence,
                        track.helmet_code_confidence,
                    )
                    entity.helmet_last_channel = channel
                    entity.helmet_last_local_id = track.local_id
                    entity.observations += 1

                    newly_bound = previous_id != entity.person_id
                    returned_from_conflict = previous_state == "helmet_code_conflict"
                    entered_new_channel = channel not in prior_channels
                    if event_logger is not None and (
                        newly_bound or returned_from_conflict or entered_new_channel
                    ):
                        event_logger.log(
                            "HELMET_CODE_ASSIGNED",
                            entity.person_id,
                            channel,
                            track.local_id,
                            best_similarity=strength,
                            confidence=track.helmet_code_confidence,
                            details=(
                                f"code={code} bits={track.helmet_code_bits} "
                                f"active_channels={sorted(entity.channels)}"
                            ),
                        )

    def mark_behavior_flag(
        self,
        person_id: int,
        channel: int,
        now: float,
        reason: str,
        score: int,
        source_zone: str,
    ) -> None:
        with self.lock:
            person_id = self.resolve(person_id)
            entity = self.entities.get(person_id)
            if entity is None:
                return
            entity.behavior_flagged = True
            if entity.behavior_flagged_at < 0.0:
                entity.behavior_flagged_at = now
                entity.behavior_reason = reason
                entity.behavior_score = score
                entity.behavior_source_channel = channel
                entity.behavior_source_zone = source_zone
            else:
                entity.behavior_score = max(entity.behavior_score, score)

    def _canonical_entities(self) -> list[PersonEntity]:
        return [
            entity
            for person_id, entity in self.entities.items()
            if self.resolve(person_id) == person_id
        ]

    @staticmethod
    def _prototype_scores(query: np.ndarray, prototypes: list[Prototype]) -> list[float]:
        return [cosine_similarity(query, prototype.embedding) for prototype in prototypes]

    @staticmethod
    def _mode_aware_score(scores: list[float], best_weight: float) -> float:
        if not scores:
            return -1.0
        best = max(scores)
        support = topk_mean(scores, k=3)
        return best_weight * best + (1.0 - best_weight) * support

    def _entity_score(
        self,
        query: np.ndarray,
        entity: PersonEntity,
        query_camera: int,
    ) -> float:
        trusted = entity.trusted_prototypes
        if trusted:
            all_scores = self._prototype_scores(query, trusted)
            all_score = self._mode_aware_score(all_scores, best_weight=0.75)
            same_camera = [p for p in trusted if p.camera_id == query_camera]
            if same_camera:
                camera_score = self._mode_aware_score(
                    self._prototype_scores(query, same_camera),
                    best_weight=0.85,
                )
                return 0.75 * camera_score + 0.25 * all_score
            return all_score

        # Provisional identities can be matched using candidate prototypes, but
        # those candidates are never used to update other confirmed banks.
        if entity.state == "provisional" and entity.candidate_prototypes:
            return self._mode_aware_score(
                self._prototype_scores(query, entity.candidate_prototypes),
                best_weight=0.80,
            )
        return -1.0

    @staticmethod
    def _entity_has_camera_prototype(entity: PersonEntity, camera_id: int) -> bool:
        return any(
            prototype.camera_id == camera_id
            for prototype in (
                entity.trusted_prototypes or entity.candidate_prototypes
            )
        )

    def _entity_support_count(
        self,
        sample_embeddings: list[np.ndarray],
        entity: PersonEntity,
        query_camera: int,
        threshold: float,
    ) -> int:
        return sum(
            self._entity_score(sample, entity, query_camera) >= threshold
            for sample in sample_embeddings
        )

    @staticmethod
    def _all_entity_prototypes(entity: PersonEntity) -> list[Prototype]:
        return (
            list(entity.trusted_prototypes)
            if entity.trusted_prototypes
            else list(entity.candidate_prototypes)
        )

    def _symmetric_entity_similarity(
        self,
        first: PersonEntity,
        second: PersonEntity,
    ) -> float:
        first_prototypes = self._all_entity_prototypes(first)
        second_prototypes = self._all_entity_prototypes(second)
        if not first_prototypes or not second_prototypes:
            return -1.0

        # Entity merging is triggered by a matching appearance mode (for example
        # a rear-view prototype shared by two otherwise front/back-separated
        # banks). Reliability comes from the independent multi-frame support
        # requirement, not from averaging unrelated pose modes together.
        return max(
            cosine_similarity(first_prototype.embedding, second_prototype.embedding)
            for first_prototype in first_prototypes
            for second_prototype in second_prototypes
        )

    def _assignment_physically_possible(
        self,
        entity: PersonEntity,
        channel: int,
        track_key: TrackKey,
        now: float,
    ) -> bool:
        for key, seen_at in entity.active_tracks.items():
            if key == track_key:
                continue
            if now - seen_at > SIMULTANEOUS_CONFLICT_TOLERANCE_SECONDS:
                continue
            active_channel = key[0]
            if active_channel == channel:
                return False
            if not cameras_can_share_person(active_channel, channel):
                return False
        return True

    def _active_same_camera_conflict(
        self,
        entity: PersonEntity,
        channel: int,
        track_key: TrackKey,
        now: float,
    ) -> bool:
        return not self._assignment_physically_possible(
            entity, channel, track_key, now
        )

    def _rank_entities(
        self,
        query: np.ndarray,
        channel: int,
        track_key: TrackKey,
        now: float,
    ) -> list[tuple[int, float]]:
        ranked: list[tuple[int, float]] = []
        for entity in self._canonical_entities():
            if not self._assignment_physically_possible(
                entity, channel, track_key, now
            ):
                continue
            score = self._entity_score(query, entity, channel)
            if score > -1.0:
                ranked.append((entity.person_id, score))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked

    def _new_prototype(
        self,
        embedding: np.ndarray,
        camera_id: int,
        quality: float,
        support: int,
        now: float,
        origin_person_id: int,
        contributor_track: Optional[TrackKey] = None,
    ) -> Prototype:
        prototype = Prototype(
            embedding=l2_normalize(embedding),
            camera_id=camera_id,
            quality=float(np.clip(quality, 0.0, 1.0)),
            support=0,
            created_at=now,
            last_updated_at=now,
            origin_person_id=origin_person_id,
        )
        if contributor_track is not None:
            prototype.add_contribution(
                contributor_track, embedding, quality, now, count=max(1, support)
            )
        else:
            prototype.support = max(1, support)
        return prototype

    def _bind_track(
        self,
        track: LocalPersonTrack,
        person_id: int,
        channel: int,
        now: float,
        source: str,
        best: float = -1.0,
        second: float = -1.0,
        margin: float = 0.0,
    ) -> int:
        person_id = self.resolve(person_id)
        previous_id = track.global_id
        if previous_id is None or self.resolve(previous_id) != person_id:
            track.assignment_assigned_at = now
            track.assignment_confirmation_streak = 1
        else:
            track.assignment_confirmation_streak += 1
        track.global_id = person_id
        track.assignment_last_confirmed_at = now
        track.assignment_similarity = best
        track.assignment_second = second
        track.assignment_margin = margin
        track.assignment_source = source
        track.assignment_state = source
        track.assignment_committed = (
            track.assignment_committed
            or track.assignment_confirmation_streak >= IDENTITY_COMMIT_FRAMES
        )
        track.replacement_candidate_id = None
        track.replacement_candidate_streak = 0
        track.detached_from_person_id = None
        entity = self.entities.get(person_id)
        if entity is not None:
            entity.active_tracks[(channel, track.local_id)] = now
            entity.channels.add(channel)
            entity.last_seen_at = now
            if track.behavior_flagged:
                entity.behavior_flagged = True
                if entity.behavior_flagged_at < 0.0:
                    entity.behavior_flagged_at = track.behavior_flagged_at
                    entity.behavior_reason = track.behavior_reason
                    entity.behavior_score = track.behavior_score
                    entity.behavior_source_channel = channel
                    entity.behavior_source_zone = track.behavior_source_zone
            elif entity.behavior_flagged:
                track.behavior_flagged = True
                track.behavior_flagged_at = entity.behavior_flagged_at
                track.behavior_reason = entity.behavior_reason
                track.behavior_score = entity.behavior_score
                track.behavior_source_zone = entity.behavior_source_zone
        return person_id

    def _identity_assignment(
        self,
        channel: int,
        track: LocalPersonTrack,
        now: float,
    ) -> Optional[IdentityAssignment]:
        if track.global_id is None:
            return None
        return IdentityAssignment(
            person_id=self.resolve(track.global_id),
            track_key=(channel, track.local_id),
            assigned_at=track.assignment_assigned_at or track.first_seen_at,
            # Physical simultaneity follows the local track's current visual
            # presence, not whether the latest crop cleared a ReID threshold.
            last_confirmed_at=max(
                track.assignment_last_confirmed_at, track.last_seen_at
            ),
            reid_similarity=track.assignment_similarity,
            second_best_similarity=track.assignment_second,
            margin=track.assignment_margin,
            sample_support=track.sample_count,
            track_quality=track.mean_quality,
            track_age=max(0.0, now - track.first_seen_at),
            source=track.assignment_source,
            committed=track.assignment_committed,
            confidence=track.confidence,
        )

    def _create_provisional_person(
        self,
        track: LocalPersonTrack,
        channel: int,
        now: float,
        *,
        creation_state: str = "provisional_new",
    ) -> int:
        query = track.query_embedding()
        person_id = self.next_person_id
        self.next_person_id += 1
        self.parent[person_id] = person_id
        initial_support = max(1, min(track.sample_count, BANK_PROMOTION_SUPPORT))
        entity = PersonEntity(
            person_id=person_id,
            created_at=now,
            last_seen_at=now,
            state="provisional",
            provisional_until=now + PROVISIONAL_WINDOW_SECONDS,
            active_tracks={(channel, track.local_id): now},
            channels={channel},
            observations=track.sample_count,
        )
        if query is not None:
            entity.candidate_prototypes.append(
                self._new_prototype(
                    embedding=query,
                    camera_id=channel,
                    quality=track.mean_quality,
                    support=initial_support,
                    now=now,
                    origin_person_id=person_id,
                    contributor_track=(channel, track.local_id),
                )
            )
        self.entities[person_id] = entity
        self.total_created += 1
        self._bind_track(
            track, person_id, channel, now, creation_state, -1.0, -1.0, 0.0
        )
        return person_id

    def _add_cannot_link(self, first_id: int, second_id: int) -> None:
        first_root = self.resolve(first_id)
        second_root = self.resolve(second_id)
        if first_root != second_root:
            self.cannot_link_pairs.add(frozenset((first_root, second_root)))

    def are_cannot_linked(self, first_id: int, second_id: int) -> bool:
        first_root = self.resolve(first_id)
        second_root = self.resolve(second_id)
        return frozenset((first_root, second_root)) in self.cannot_link_pairs

    def _add_track_cannot_link(
        self, first: TrackKey, second: TrackKey, now: float
    ) -> None:
        if first == second:
            return
        self.track_cannot_links[frozenset((first, second))] = (
            now + TRACK_CANNOT_LINK_TTL_SECONDS
        )

    def _prune_track_cannot_links(
        self, trackers: dict[int, LocalPersonTracker], now: float
    ) -> None:
        active_keys = {
            (channel, track.local_id)
            for channel, tracker in trackers.items()
            for track in tracker.tracks.values()
        }
        self.track_cannot_links = {
            pair: expires_at
            for pair, expires_at in self.track_cannot_links.items()
            if expires_at >= now and all(key in active_keys for key in pair)
        }

    def update_cannot_links(
        self,
        trackers: dict[int, LocalPersonTracker],
        frame_sizes: dict[int, tuple[int, int]],
        now: Optional[float] = None,
    ) -> None:
        now = perf_counter() if now is None else now
        with self.lock:
            self._prune_track_cannot_links(trackers, now)
            for channel, tracker in trackers.items():
                frame_size = frame_sizes.get(channel)
                if frame_size is None:
                    continue
                frame_width, frame_height = frame_size
                visible = [
                    track
                    for track in tracker.visible_tracks()
                    if track.confirmed and track.global_id is not None
                ]
                for left_index in range(len(visible)):
                    for right_index in range(left_index + 1, len(visible)):
                        left_track = visible[left_index]
                        right_track = visible[right_index]
                        left_key = (channel, left_track.local_id)
                        right_key = (channel, right_track.local_id)
                        overlap = box_iou(left_track.box, right_track.box)
                        containment = smaller_box_containment(
                            left_track.box, right_track.box
                        )
                        center_distance = normalized_center_distance(
                            left_track.box,
                            right_track.box,
                            frame_width,
                            frame_height,
                        )
                        clearly_distinct = (
                            overlap <= CANNOT_LINK_MAX_IOU
                            and containment < SAME_CHANNEL_DUPLICATE_CONTAINMENT
                            and center_distance >= CANNOT_LINK_MIN_CENTER_DISTANCE
                        )
                        if not clearly_distinct:
                            continue
                        self._add_track_cannot_link(left_key, right_key, now)

                        left_id = self.resolve(left_track.global_id)  # type: ignore[arg-type]
                        right_id = self.resolve(right_track.global_id)  # type: ignore[arg-type]
                        if left_id == right_id:
                            continue
                        left_entity = self.entities.get(left_id)
                        right_entity = self.entities.get(right_id)
                        # Escalate to a persistent person-level cannot-link only
                        # when both identities are independently confirmed and
                        # both assignment edges have committed.
                        if (
                            left_entity is not None
                            and right_entity is not None
                            and left_entity.state == "confirmed"
                            and right_entity.state == "confirmed"
                            and left_track.assignment_committed
                            and right_track.assignment_committed
                        ):
                            self._add_cannot_link(left_id, right_id)

    def register_overlap_identity_guard(
        self,
        event: IdentityGuardEvent,
        now: Optional[float] = None,
    ) -> None:
        timestamp = event.occurred_at if now is None else now
        with self.lock:
            for peer_local_id in event.peer_local_ids:
                self._add_track_cannot_link(
                    (event.channel, event.local_id),
                    (event.channel, peer_local_id),
                    timestamp,
                )
            if event.previous_person_id is not None:
                for other_person_id in event.other_person_ids:
                    if other_person_id != event.previous_person_id:
                        self._add_cannot_link(
                            event.previous_person_id, other_person_id
                        )

    def _same_camera_spatial_owner(
        self,
        track: LocalPersonTrack,
        channel: int,
        tracker: LocalPersonTracker,
    ) -> tuple[Optional[int], float]:
        query = track.query_embedding()
        best_person_id: Optional[int] = None
        best_score = -1.0
        for other in tracker.tracks.values():
            if other.local_id == track.local_id or other.global_id is None:
                continue
            other_person_id = self.resolve(other.global_id)
            expanded_iou = box_iou(
                expanded_box(other.box, SPATIAL_OWNER_EXPANSION),
                track.box,
            )
            direct_iou = box_iou(other.box, track.box)
            # Frame-normalized distance is approximated from the current boxes;
            # the tracker-level second pass already provides the stricter motion
            # association before this registry-level safety net is reached.
            other_center = box_center(other.box)
            track_center = box_center(track.box)
            other_scale = max(
                1.0,
                other.box[2] - other.box[0],
                other.box[3] - other.box[1],
            )
            center_distance = math.hypot(
                other_center[0] - track_center[0],
                other_center[1] - track_center[1],
            ) / other_scale
            reid = -1.0
            other_query = other.query_embedding()
            if query is not None and other_query is not None:
                reid = cosine_similarity(query, other_query)

            plausible = (
                expanded_iou >= SPATIAL_OWNER_MIN_EXPANDED_IOU
                and (
                    other.misses > 0
                    or direct_iou >= SPATIAL_OWNER_MIN_DIRECT_IOU
                    or reid >= SPATIAL_OWNER_MIN_REID
                    or center_distance <= SPATIAL_OWNER_MAX_CENTER_DISTANCE
                )
            )
            if not plausible:
                continue
            score = 0.55 * expanded_iou + 0.25 * direct_iou + 0.20 * max(0.0, reid)
            if score > best_score:
                best_score = score
                best_person_id = other_person_id
        return best_person_id, best_score

    def _has_same_camera_spatial_blocker(
        self,
        track: LocalPersonTrack,
        tracker: LocalPersonTracker,
    ) -> bool:
        query = track.query_embedding()
        for other in tracker.tracks.values():
            if other.local_id == track.local_id:
                continue
            expanded_iou = box_iou(
                expanded_box(other.box, SPATIAL_OWNER_EXPANSION),
                track.box,
            )
            direct_iou = box_iou(other.box, track.box)
            other_center = box_center(other.box)
            track_center = box_center(track.box)
            other_scale = max(
                1.0,
                other.box[2] - other.box[0],
                other.box[3] - other.box[1],
            )
            center_distance = math.hypot(
                other_center[0] - track_center[0],
                other_center[1] - track_center[1],
            ) / other_scale
            reid = -1.0
            other_query = other.query_embedding()
            if query is not None and other_query is not None:
                reid = cosine_similarity(query, other_query)
            if (
                expanded_iou >= SPATIAL_OWNER_MIN_EXPANDED_IOU
                and (
                    other.misses > 0
                    or direct_iou >= SPATIAL_OWNER_MIN_DIRECT_IOU
                    or center_distance <= SPATIAL_OWNER_MAX_CENTER_DISTANCE
                    or reid >= SPATIAL_OWNER_MIN_REID
                )
            ):
                return True
        return False

    @staticmethod
    def _assignment_pair_compatible(
        first: IdentityAssignment,
        second: IdentityAssignment,
    ) -> bool:
        first_channel = first.track_key[0]
        second_channel = second.track_key[0]
        if first_channel == second_channel:
            return False
        if (
            abs(first.last_confirmed_at - second.last_confirmed_at)
            > SIMULTANEOUS_CONFLICT_TOLERANCE_SECONDS
        ):
            return True
        return cameras_can_share_person(first_channel, second_channel)

    def _best_feasible_assignments(
        self, assignments: list[IdentityAssignment]
    ) -> set[TrackKey]:
        if len(assignments) <= 1:
            return {assignment.track_key for assignment in assignments}
        best_keys: set[TrackKey] = set()
        best_score = -1.0
        # Active duplicates are normally very small sets. Exhaustive subset
        # selection gives the globally strongest physically feasible set.
        for size in range(1, len(assignments) + 1):
            for subset in combinations(assignments, size):
                if not all(
                    self._assignment_pair_compatible(first, second)
                    for first, second in combinations(subset, 2)
                ):
                    continue
                score = sum(item.strength for item in subset) + 0.015 * len(subset)
                if score > best_score:
                    best_score = score
                    best_keys = {item.track_key for item in subset}
        return best_keys

    def _rollback_track_contributions(
        self, person_id: int, track_key: TrackKey
    ) -> int:
        person_id = self.resolve(person_id)
        entity = self.entities.get(person_id)
        if entity is None:
            return 0
        removed = 0
        retained_trusted: list[Prototype] = []
        for prototype in entity.trusted_prototypes:
            removed += prototype.remove_contributor(track_key)
            if prototype.support > 0:
                retained_trusted.append(prototype)
        entity.trusted_prototypes = retained_trusted
        retained_candidates: list[Prototype] = []
        for prototype in entity.candidate_prototypes:
            removed += prototype.remove_contributor(track_key)
            if prototype.support > 0:
                retained_candidates.append(prototype)
        entity.candidate_prototypes = retained_candidates
        return removed

    def _detach_assignment(
        self,
        channel: int,
        track: LocalPersonTrack,
        now: float,
        reason: str,
        event_logger: Optional[EventLogger] = None,
    ) -> None:
        if track.global_id is None:
            return
        person_id = self.resolve(track.global_id)
        track_key = (channel, track.local_id)
        entity = self.entities.get(person_id)
        if entity is not None:
            entity.active_tracks.pop(track_key, None)
            entity.channels = {key[0] for key in entity.active_tracks}
        removed_contributions = self._rollback_track_contributions(
            person_id, track_key
        )
        track.detached_from_person_id = person_id
        track.global_id = None
        track.assignment_state = "detached_conflict"
        track.assignment_source = "detached_conflict"
        track.assignment_committed = False
        track.assignment_confirmation_streak = 0
        track.replacement_candidate_id = None
        track.replacement_candidate_streak = 0
        track.identity_quarantine_until = now + DETACHED_TRACK_QUARANTINE_SECONDS
        self.total_assignment_detaches += 1

        # A tracking-only provisional entity can become empty after its sole
        # erroneous edge is detached. Remove that empty shell from the bank.
        if (
            entity is not None
            and entity.state == "provisional"
            and not entity.active_tracks
            and not entity.trusted_prototypes
            and not entity.candidate_prototypes
        ):
            self.entities.pop(person_id, None)
            self.parent.pop(person_id, None)

        if event_logger is not None:
            event_logger.log(
                "IDENTITY_DETACHED",
                person_id,
                channel,
                track.local_id,
                best_similarity=track.assignment_similarity,
                second_similarity=track.assignment_second,
                margin=track.assignment_margin,
                quality=track.mean_quality,
                confidence=track.confidence,
                details=(
                    f"reason={reason} quarantine={DETACHED_TRACK_QUARANTINE_SECONDS:.1f}s "
                    f"rolled_back={removed_contributions}"
                ),
            )

    def resolve_active_identity_conflicts(
        self,
        trackers: dict[int, LocalPersonTracker],
        now: float,
        event_logger: Optional[EventLogger] = None,
    ) -> int:
        with self.lock:
            grouped: dict[int, list[tuple[int, LocalPersonTrack, IdentityAssignment]]] = {}
            for channel, tracker in trackers.items():
                for track in tracker.visible_tracks():
                    if not track.confirmed or track.global_id is None:
                        continue
                    assignment = self._identity_assignment(channel, track, now)
                    if assignment is None:
                        continue
                    grouped.setdefault(assignment.person_id, []).append(
                        (channel, track, assignment)
                    )

            detached = 0
            for person_id, entries in grouped.items():
                if len(entries) <= 1:
                    continue
                keep_keys = self._best_feasible_assignments(
                    [assignment for _, _, assignment in entries]
                )
                for channel, track, assignment in entries:
                    if assignment.track_key in keep_keys:
                        continue
                    reason = "incompatible_camera_duplicate"
                    same_channel_kept = [
                        kept_track
                        for kept_channel, kept_track, kept_assignment in entries
                        if kept_assignment.track_key in keep_keys
                        and kept_channel == channel
                    ]
                    if same_channel_kept:
                        overlap = max(
                            box_iou(track.box, kept.box) for kept in same_channel_kept
                        )
                        containment = max(
                            smaller_box_containment(track.box, kept.box)
                            for kept in same_channel_kept
                        )
                        if (
                            overlap >= SAME_CHANNEL_DUPLICATE_IOU
                            or containment >= SAME_CHANNEL_DUPLICATE_CONTAINMENT
                        ):
                            reason = "same_channel_duplicate_fragment"
                        else:
                            reason = "same_channel_distinct_people"
                            for kept in same_channel_kept:
                                self._add_track_cannot_link(
                                    (channel, track.local_id),
                                    (channel, kept.local_id),
                                    now,
                                )
                    self._detach_assignment(
                        channel, track, now, reason, event_logger
                    )
                    detached += 1
            self.total_conflict_passes += 1
            return detached

    def assign_or_defer(
        self,
        track: LocalPersonTrack,
        channel: int,
        now: float,
        tracker: LocalPersonTracker,
    ) -> PersonAssignment:
        track_key = (channel, track.local_id)
        with self.lock:
            query = track.query_embedding()

            if track.global_id is not None:
                person_id = self.resolve(track.global_id)
                track.global_id = person_id
                current_entity = self.entities.get(person_id)
                current_score = (
                    -1.0
                    if query is None or current_entity is None
                    else self._entity_score(query, current_entity, channel)
                )

                # The local trajectory renews its identity lease while it is
                # visibly active, even when occlusion makes the current ReID
                # crop weak. ReID controls replacement and memory admission,
                # not basic physical occupancy of an already assigned track.
                track.assignment_last_confirmed_at = now
                if current_score >= RETAIN_ASSIGNMENT_THRESHOLD:
                    track.assignment_similarity = current_score
                track.assignment_confirmation_streak += 1
                track.assignment_committed = (
                    track.assignment_committed
                    or track.assignment_confirmation_streak >= IDENTITY_COMMIT_FRAMES
                )
                if current_entity is not None:
                    current_entity.active_tracks[track_key] = now
                    current_entity.channels.add(channel)
                    current_entity.last_seen_at = now

                # Identity replacement uses a much stricter threshold and must
                # remain the same best alternative for several updates.
                if query is not None:
                    alternatives = [
                        item for item in self._rank_entities(query, channel, track_key, now)
                        if item[0] != person_id
                    ]
                    if alternatives:
                        replacement_id, replacement_score = alternatives[0]
                        if (
                            replacement_score >= REPLACE_ASSIGNMENT_THRESHOLD
                            and replacement_score
                            >= max(0.0, current_score) + LEASE_REPLACEMENT_MARGIN
                        ):
                            if track.replacement_candidate_id == replacement_id:
                                track.replacement_candidate_streak += 1
                            else:
                                track.replacement_candidate_id = replacement_id
                                track.replacement_candidate_streak = 1
                            if track.replacement_candidate_streak >= IDENTITY_REPLACE_FRAMES:
                                old_entity = self.entities.get(person_id)
                                if old_entity is not None:
                                    old_entity.active_tracks.pop(track_key, None)
                                    old_entity.channels = {
                                        key[0] for key in old_entity.active_tracks
                                    }
                                self._rollback_track_contributions(person_id, track_key)
                                self._bind_track(
                                    track, replacement_id, channel, now,
                                    "identity_replaced", replacement_score,
                                    current_score, replacement_score - current_score,
                                )
                                self.total_identity_replacements += 1
                                return PersonAssignment(
                                    replacement_id, "identity_replaced",
                                    replacement_score, current_score,
                                    replacement_score - current_score,
                                )
                        else:
                            track.replacement_candidate_id = None
                            track.replacement_candidate_streak = 0
                return PersonAssignment(
                    person_id, "already_assigned", current_score, -1.0,
                    track.assignment_margin,
                )

            # Helmet mode has exactly one identity source: this local track's
            # independently confirmed three-bit helmet code. Until then it stays
            # P?; tracking-only/provisional person IDs are forbidden.
            if HELMET_REID:
                track.assignment_state = (
                    "identity_ambiguous" if track.overlap_ambiguous
                    else "reconfirming_helmet" if track.overlap_reconfirming
                    else "collecting_helmet"
                )
                self.total_deferred += 1
                return PersonAssignment(
                    None, track.assignment_state, -1.0, -1.0, 0.0
                )

            # Geometry-only identity inheritance is forbidden in helmet mode.
            # A local fragment must infer its own stable helmet/symbol code.
            owner_id: Optional[int] = None
            owner_score = -1.0
            if not HELMET_REID and not track.identity_quarantined:
                owner_id, owner_score = self._same_camera_spatial_owner(
                    track, channel, tracker
                )
            if owner_id is not None:
                # A fragment detached from this exact owner must not reconnect
                # every frame while the stronger same-camera track is still
                # present. It remains a local P? duplicate until that owner
                # disappears, after which normal ReID recovery may proceed.
                if track.detached_from_person_id == owner_id:
                    track.assignment_state = "duplicate_suppressed"
                    self.total_deferred += 1
                    return PersonAssignment(
                        None, "duplicate_suppressed", owner_score, -1.0, owner_score
                    )
                entity = self.entities.get(owner_id)
                if entity is not None:
                    self._bind_track(
                        track, owner_id, channel, now, "spatial_recovery",
                        owner_score, -1.0, owner_score,
                    )
                    return PersonAssignment(
                        owner_id,
                        "spatial_recovery",
                        owner_score,
                        -1.0,
                        owner_score,
                    )

            # Far-away or seated people can be locally stable while never
            # producing a crop that clears the ReID sample gate. Give such a
            # trajectory a provisional tracking identity, but no prototype;
            # later high-quality observations can seed its candidate bank.
            if query is None:
                spatially_blocked = self._has_same_camera_spatial_blocker(track, tracker)
                quarantine_active = now < track.identity_quarantine_until
                if (
                    track.is_stable_tracking_only(now)
                    and not spatially_blocked
                    and not quarantine_active
                ):
                    person_id = self._create_provisional_person(
                        track,
                        channel,
                        now,
                        creation_state="tracking_only_provisional",
                    )
                    return PersonAssignment(
                        person_id,
                        "tracking_only_provisional",
                        -1.0,
                        -1.0,
                        0.0,
                    )
                track.assignment_state = (
                    "detached_quarantine"
                    if quarantine_active
                    else ("spatially_blocked" if spatially_blocked else "collecting_low_quality")
                )
                self.total_deferred += 1
                return PersonAssignment(None, track.assignment_state, -1.0, -1.0, 0.0)

            ranked = self._rank_entities(query, channel, track_key, now)
            best_id, best = ranked[0] if ranked else (None, -1.0)
            second = ranked[1][1] if len(ranked) > 1 else -1.0
            margin = best - second if best_id is not None else 0.0
            track.assignment_best = best
            track.assignment_second = second
            track.assignment_margin = margin

            stable_track = track.is_stable_for_identity(now)
            enough_for_assignment = (
                track.sample_count >= TRACKLET_MIN_ASSIGN_SAMPLES
                or (
                    stable_track
                    and track.sample_count >= STABLE_TRACK_MIN_ASSIGN_SAMPLES
                )
            )
            enough_for_new = (
                track.sample_count >= TRACKLET_MIN_NEW_PERSON_SAMPLES
                or (
                    stable_track
                    and track.sample_count >= STABLE_TRACK_MIN_NEW_PERSON_SAMPLES
                )
            )
            timed_out = now - track.first_seen_at >= TRACKLET_MAX_UNASSIGNED_SECONDS

            assignment_threshold = self.assign_threshold
            assignment_margin = self.assign_margin
            if best_id is not None:
                candidate_entity = self.entities[best_id]
                if self._entity_has_camera_prototype(candidate_entity, channel):
                    assignment_threshold = SAME_CAMERA_REACQUIRE_THRESHOLD
                    assignment_margin = SAME_CAMERA_REACQUIRE_MARGIN
                elif stable_track:
                    assignment_threshold = min(
                        assignment_threshold,
                        STABLE_TRACK_ASSIGN_THRESHOLD,
                    )
                    assignment_margin = min(
                        assignment_margin,
                        STABLE_TRACK_ASSIGN_MARGIN,
                    )

            if (
                enough_for_assignment
                and best_id is not None
                and best >= assignment_threshold
                and (len(ranked) == 1 or margin >= assignment_margin)
            ):
                if assignment_threshold == SAME_CAMERA_REACQUIRE_THRESHOLD:
                    assignment_source = "same_camera_reidentified"
                elif stable_track and assignment_threshold <= STABLE_TRACK_ASSIGN_THRESHOLD:
                    assignment_source = "stable_track_recognized"
                else:
                    assignment_source = "recognized"
                self._bind_track(
                    track, best_id, channel, now, assignment_source,
                    best, second, margin,
                )
                self.total_recognized += 1
                return PersonAssignment(
                    best_id,
                    assignment_source,
                    best,
                    second,
                    margin,
                )

            clear_unknown = best_id is None or best < self.new_person_max_similarity
            spatially_blocked = self._has_same_camera_spatial_blocker(track, tracker)
            quarantine_active = now < track.identity_quarantine_until
            if (
                enough_for_new
                and clear_unknown
                and not spatially_blocked
                and not quarantine_active
            ):
                person_id = self._create_provisional_person(
                    track, channel, now, creation_state="new_provisional"
                )
                return PersonAssignment(person_id, "new_provisional", best, second, margin)

            if quarantine_active:
                track.assignment_state = "detached_quarantine"
                self.total_deferred += 1
                return PersonAssignment(
                    None, "detached_quarantine", best, second, margin
                )

            if spatially_blocked:
                track.assignment_state = "spatially_blocked"
                self.total_deferred += 1
                return PersonAssignment(
                    None, "spatially_blocked", best, second, margin
                )

            # Time is not evidence of novelty. Ambiguous tracks remain P? until
            # appearance or spatial evidence resolves them.
            if timed_out:
                track.assignment_state = "ambiguous_timeout"
                self.total_deferred += 1
                return PersonAssignment(None, "ambiguous_timeout", best, second, margin)

            track.assignment_state = "ambiguous" if enough_for_assignment else "collecting"
            self.total_deferred += 1
            return PersonAssignment(None, track.assignment_state, best, second, margin)

    def _nearest_prototype(
        self,
        embedding: np.ndarray,
        prototypes: list[Prototype],
        camera_id: Optional[int] = None,
    ) -> tuple[Optional[Prototype], float]:
        candidates = [
            prototype
            for prototype in prototypes
            if camera_id is None or prototype.camera_id == camera_id
        ]
        if not candidates:
            return None, -1.0
        scored = [
            (cosine_similarity(embedding, prototype.embedding), prototype)
            for prototype in candidates
        ]
        score, prototype = max(scored, key=lambda item: item[0])
        return prototype, score

    def _trim_trusted_bank(self, entity: PersonEntity) -> None:
        by_camera: dict[int, list[Prototype]] = {}
        for prototype in entity.trusted_prototypes:
            by_camera.setdefault(prototype.camera_id, []).append(prototype)

        retained: list[Prototype] = []
        for camera_id, prototypes in by_camera.items():
            prototypes.sort(
                key=lambda item: (item.support, item.quality, item.last_updated_at),
                reverse=True,
            )
            retained.extend(prototypes[:BANK_MAX_TRUSTED_PER_CAMERA])
        retained.sort(
            key=lambda item: (item.support, item.quality, item.last_updated_at),
            reverse=True,
        )
        entity.trusted_prototypes = retained[:BANK_MAX_TRUSTED_GLOBAL]

    def _promote_candidates(self, entity: PersonEntity) -> int:
        promoted = 0
        remaining: list[Prototype] = []
        for candidate in entity.candidate_prototypes:
            if (
                candidate.support >= BANK_PROMOTION_SUPPORT
                and candidate.quality >= REID_MIN_BANK_QUALITY
            ):
                nearest, nearest_score = self._nearest_prototype(
                    candidate.embedding,
                    entity.trusted_prototypes,
                    camera_id=candidate.camera_id,
                )
                if nearest is not None and nearest_score >= BANK_REDUNDANCY_THRESHOLD:
                    nearest.absorb(candidate)
                else:
                    entity.trusted_prototypes.append(candidate)
                promoted += 1
            else:
                remaining.append(candidate)
        entity.candidate_prototypes = remaining[:BANK_MAX_CANDIDATES]
        if promoted:
            self.total_candidate_promotions += promoted
            self._trim_trusted_bank(entity)
            if entity.state == "provisional" and entity.trusted_prototypes:
                entity.state = "confirmed"
        return promoted

    def _candidate_bank_update(
        self,
        entity: PersonEntity,
        embedding: np.ndarray,
        camera_id: int,
        quality: float,
        now: float,
        track_key: TrackKey,
    ) -> str:
        nearest_trusted, trusted_score = self._nearest_prototype(
            embedding, entity.trusted_prototypes, camera_id=camera_id
        )
        if nearest_trusted is not None and trusted_score >= BANK_REDUNDANCY_THRESHOLD:
            nearest_trusted.add_contribution(
                track_key, embedding, quality, now
            )
            return "trusted_updated"

        nearest_candidate, candidate_score = self._nearest_prototype(
            embedding, entity.candidate_prototypes, camera_id=camera_id
        )
        if nearest_candidate is not None and candidate_score >= BANK_CANDIDATE_CLUSTER_THRESHOLD:
            nearest_candidate.add_contribution(
                track_key, embedding, quality, now
            )
            return "candidate_supported"

        entity.candidate_prototypes.append(
            self._new_prototype(
                embedding=embedding,
                camera_id=camera_id,
                quality=quality,
                support=1,
                now=now,
                origin_person_id=entity.person_id,
                contributor_track=track_key,
            )
        )
        if len(entity.candidate_prototypes) > BANK_MAX_CANDIDATES:
            entity.candidate_prototypes.sort(
                key=lambda item: (item.support, item.quality, item.last_updated_at),
                reverse=True,
            )
            entity.candidate_prototypes = entity.candidate_prototypes[:BANK_MAX_CANDIDATES]
        return "candidate_added"

    def observe_track(
        self,
        track: LocalPersonTrack,
        channel: int,
        now: float,
    ) -> str:
        query = track.query_embedding()
        if track.global_id is None or query is None:
            return "ignored"
        with self.lock:
            person_id = self.resolve(track.global_id)
            track.global_id = person_id
            entity = self.entities.get(person_id)
            if entity is None:
                return "missing_entity"

            entity.active_tracks[(channel, track.local_id)] = now
            entity.channels.add(channel)
            entity.last_seen_at = now
            entity.observations += 1

            if now - track.last_bank_update_at < BANK_UPDATE_INTERVAL_SECONDS:
                return "rate_limited"
            latest_sample = track.latest_sample(REID_MIN_BANK_QUALITY)
            if latest_sample is None:
                self.total_rejected_bank_updates += 1
                return "low_quality"

            own_score = self._entity_score(latest_sample.embedding, entity, channel)
            competing_scores = [
                self._entity_score(latest_sample.embedding, other, channel)
                for other in self._canonical_entities()
                if other.person_id != person_id
            ]
            competitor = max(competing_scores, default=-1.0)
            has_own_memory = bool(
                entity.trusted_prototypes or entity.candidate_prototypes
            )

            # A tracking-only provisional identity has no ReID prototype yet.
            # Its first later high-quality observation may seed the candidate
            # bank unless it already looks like another known person.
            if not has_own_memory and entity.state == "provisional":
                if competitor >= self.assign_threshold:
                    self.total_rejected_bank_updates += 1
                    return f"seed_rejected competitor={competitor:.3f}"
                result = self._candidate_bank_update(
                    entity=entity,
                    embedding=latest_sample.embedding,
                    camera_id=channel,
                    quality=latest_sample.quality,
                    now=now,
                    track_key=(channel, track.local_id),
                )
                track.last_bank_update_at = now
                promoted = self._promote_candidates(entity)
                if promoted:
                    result += f" promoted={promoted}"
                return "seeded_" + result

            margin = own_score - competitor

            # Provisional identities may collect their own continuous-track
            # evidence before a trusted prototype exists, but once they have a
            # candidate mode it must remain separated from competitors.
            own_ok = (
                entity.state == "provisional"
                or own_score >= BANK_OWN_ADMISSION_THRESHOLD
            )
            if not own_ok or margin < BANK_COMPETITOR_MARGIN:
                self.total_rejected_bank_updates += 1
                return f"rejected own={own_score:.3f} margin={margin:.3f}"

            result = self._candidate_bank_update(
                entity=entity,
                embedding=latest_sample.embedding,
                camera_id=channel,
                quality=latest_sample.quality,
                now=now,
                track_key=(channel, track.local_id),
            )
            track.last_bank_update_at = now
            promoted = self._promote_candidates(entity)
            if promoted:
                result += f" promoted={promoted}"
            return result

    def mark_track_lost(self, channel: int, track: LocalPersonTrack) -> None:
        if track.global_id is None:
            return
        with self.lock:
            person_id = self.resolve(track.global_id)
            entity = self.entities.get(person_id)
            if entity is None:
                return
            entity.active_tracks.pop((channel, track.local_id), None)
            entity.channels = {key[0] for key in entity.active_tracks}

    def prune_active_references(self, now: float) -> None:
        with self.lock:
            for entity in self.entities.values():
                entity.active_tracks = {
                    key: seen_at
                    for key, seen_at in entity.active_tracks.items()
                    if now - seen_at <= ACTIVE_TRACK_MAX_AGE_SECONDS
                }
                entity.channels = {key[0] for key in entity.active_tracks}

    def _merge_has_active_conflict(
        self,
        first_id: int,
        second_id: int,
        trackers: dict[int, LocalPersonTracker],
    ) -> bool:
        first_observations: list[tuple[int, float]] = []
        second_observations: list[tuple[int, float]] = []
        for channel, tracker in trackers.items():
            for track in tracker.visible_tracks():
                if track.global_id is None:
                    continue
                root = self.resolve(track.global_id)
                if root == first_id:
                    first_observations.append((channel, track.last_seen_at))
                elif root == second_id:
                    second_observations.append((channel, track.last_seen_at))
        for first_channel, first_seen in first_observations:
            for second_channel, second_seen in second_observations:
                if (
                    abs(first_seen - second_seen)
                    > SIMULTANEOUS_CONFLICT_TOLERANCE_SECONDS
                ):
                    continue
                if first_channel == second_channel:
                    return True
                if not cameras_can_share_person(first_channel, second_channel):
                    return True
        return False

    def evaluate_merge(
        self,
        source_track: LocalPersonTrack,
        source_channel: int,
        target_track: LocalPersonTrack,
        target_channel: int,
        trackers: dict[int, LocalPersonTracker],
        now: float,
        reason: str,
    ) -> tuple[bool, Optional[int], float, float, int, str]:
        if source_track.global_id is None or target_track.global_id is None:
            return False, None, -1.0, 0.0, 0, "unassigned"
        source_id = self.resolve(source_track.global_id)
        target_id = self.resolve(target_track.global_id)
        if source_id == target_id:
            return False, source_id, 1.0, 1.0, 0, "already_same"
        if self.are_cannot_linked(source_id, target_id):
            return False, None, -1.0, 0.0, 0, "cannot_link"
        if self._merge_has_active_conflict(source_id, target_id, trackers):
            self._add_cannot_link(source_id, target_id)
            return False, None, -1.0, 0.0, 0, "active_same_camera_conflict"

        source_entity = self.entities[source_id]
        target_entity = self.entities[target_id]
        source_query = source_track.query_embedding()
        target_query = target_track.query_embedding()
        if source_query is None or target_query is None:
            return False, None, -1.0, 0.0, 0, "no_query"

        forward = self._entity_score(source_query, target_entity, source_channel)
        reverse = self._entity_score(target_query, source_entity, target_channel)
        similarity = min(forward, reverse)

        source_samples = source_track.sample_embeddings(REID_MIN_BANK_QUALITY)
        target_samples = target_track.sample_embeddings(REID_MIN_BANK_QUALITY)
        support_forward = self._entity_support_count(
            source_samples, target_entity, source_channel, self.merge_threshold
        )
        support_reverse = self._entity_support_count(
            target_samples, source_entity, target_channel, self.merge_threshold
        )
        support = max(support_forward, support_reverse)

        # Compare the weaker side against alternative entities to establish a
        # best-vs-second-best merge margin.
        alternatives: list[float] = []
        for other in self._canonical_entities():
            if other.person_id in {source_id, target_id}:
                continue
            alternatives.append(
                max(
                    self._entity_score(source_query, other, source_channel),
                    self._entity_score(target_query, other, target_channel),
                )
            )
        second = max(alternatives, default=-1.0)
        margin = similarity - second

        if similarity < self.merge_threshold:
            return False, None, similarity, margin, support, "below_merge_threshold"
        if alternatives and margin < self.merge_margin:
            return False, None, similarity, margin, support, "ambiguous_merge"
        if support < MERGE_MIN_SUPPORTING_SAMPLES:
            return False, None, similarity, margin, support, "insufficient_support"

        # Prefer preserving a confirmed identity over a provisional one; then
        # preserve the older identity.
        if source_entity.state == "confirmed" and target_entity.state != "confirmed":
            canonical, absorbed = source_id, target_id
        elif target_entity.state == "confirmed" and source_entity.state != "confirmed":
            canonical, absorbed = target_id, source_id
        elif source_entity.created_at <= target_entity.created_at:
            canonical, absorbed = source_id, target_id
        else:
            canonical, absorbed = target_id, source_id

        canonical_id = self.merge_into(
            canonical,
            absorbed,
            trackers,
            now,
            similarity,
            margin,
            support,
            reason,
        )
        return True, canonical_id, similarity, margin, support, "merged"

    def merge_into(
        self,
        canonical_id: int,
        absorbed_id: int,
        trackers: dict[int, LocalPersonTracker],
        now: float,
        similarity: float,
        margin: float,
        support: int,
        reason: str,
    ) -> int:
        with self.lock:
            canonical_id = self.resolve(canonical_id)
            absorbed_id = self.resolve(absorbed_id)
            if canonical_id == absorbed_id:
                return canonical_id
            canonical = self.entities[canonical_id]
            absorbed = self.entities[absorbed_id]

            canonical.trusted_prototypes.extend(absorbed.trusted_prototypes)
            canonical.candidate_prototypes.extend(absorbed.candidate_prototypes)
            canonical.active_tracks.update(absorbed.active_tracks)
            canonical.channels.update(absorbed.channels)
            canonical.aliases.add(absorbed_id)
            canonical.aliases.update(absorbed.aliases)
            canonical.last_seen_at = max(canonical.last_seen_at, absorbed.last_seen_at, now)
            canonical.observations += absorbed.observations
            if absorbed.behavior_flagged:
                canonical.behavior_flagged = True
                if (
                    canonical.behavior_flagged_at < 0.0
                    or (
                        absorbed.behavior_flagged_at >= 0.0
                        and absorbed.behavior_flagged_at
                        < canonical.behavior_flagged_at
                    )
                ):
                    canonical.behavior_flagged_at = absorbed.behavior_flagged_at
                    canonical.behavior_reason = absorbed.behavior_reason
                    canonical.behavior_score = absorbed.behavior_score
                    canonical.behavior_source_channel = (
                        absorbed.behavior_source_channel
                    )
                    canonical.behavior_source_zone = (
                        absorbed.behavior_source_zone
                    )
                else:
                    canonical.behavior_score = max(
                        canonical.behavior_score,
                        absorbed.behavior_score,
                    )
            if absorbed.state == "confirmed":
                canonical.state = "confirmed"
            canonical.provisional_until = max(
                canonical.provisional_until,
                absorbed.provisional_until,
            )
            self._promote_candidates(canonical)
            self._trim_trusted_bank(canonical)

            self.parent[absorbed_id] = canonical_id
            del self.entities[absorbed_id]
            self.total_merges += 1
            self.merge_history.append(
                MergeRecord(
                    timestamp=now,
                    canonical_person_id=canonical_id,
                    absorbed_person_id=absorbed_id,
                    similarity=similarity,
                    margin=margin,
                    support=support,
                    reason=reason,
                )
            )

            updated_cannot_links: set[frozenset[int]] = set()
            for pair in self.cannot_link_pairs:
                roots = {
                    canonical_id if value == absorbed_id else self.resolve(value)
                    for value in pair
                }
                if len(roots) == 2:
                    updated_cannot_links.add(frozenset(roots))
            self.cannot_link_pairs = updated_cannot_links

            for tracker in trackers.values():
                for track in tracker.tracks.values():
                    if track.global_id is not None:
                        track.global_id = self.resolve(track.global_id)
            return canonical_id

    def try_window_bank_merge(
        self,
        track: LocalPersonTrack,
        channel: int,
        trackers: dict[int, LocalPersonTracker],
        now: float,
    ) -> tuple[bool, Optional[int], Optional[int], float, float, int, str]:
        if track.global_id is None:
            return False, None, None, -1.0, 0.0, 0, "unassigned"
        source_id = self.resolve(track.global_id)
        source = self.entities.get(source_id)
        if source is None:
            return False, None, None, -1.0, 0.0, 0, "missing_source"
        if now > source.provisional_until:
            return False, source_id, None, -1.0, 0.0, 0, "window_expired"

        source_samples = track.sample_embeddings(REID_MIN_BANK_QUALITY)
        if len(source_samples) < MERGE_MIN_SUPPORTING_SAMPLES:
            return False, source_id, None, -1.0, 0.0, len(source_samples), "insufficient_samples"

        ranked: list[tuple[int, float]] = []
        for target in self._canonical_entities():
            if target.person_id == source_id:
                continue
            if self.are_cannot_linked(source_id, target.person_id):
                continue
            if self._merge_has_active_conflict(source_id, target.person_id, trackers):
                continue
            bank_score = self._symmetric_entity_similarity(source, target)
            tracklet_scores = [
                self._entity_score(sample, target, channel)
                for sample in source_samples
            ]
            tracklet_score = topk_mean(tracklet_scores, k=3)
            score = max(bank_score, tracklet_score)
            if score > -1.0:
                ranked.append((target.person_id, score))
        ranked.sort(key=lambda item: item[1], reverse=True)
        if not ranked:
            return False, source_id, None, -1.0, 0.0, 0, "no_candidates"

        target_id, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        margin = best - second
        target = self.entities[target_id]
        support = self._entity_support_count(
            source_samples, target, channel, self.merge_threshold
        )

        if best < self.merge_threshold:
            return False, source_id, target_id, best, margin, support, "below_merge_threshold"
        if len(ranked) > 1 and margin < self.merge_margin:
            return False, source_id, target_id, best, margin, support, "ambiguous_merge"
        if support < MERGE_MIN_SUPPORTING_SAMPLES:
            return False, source_id, target_id, best, margin, support, "insufficient_support"

        # The older identity is preserved, which makes this suitable for the
        # front-view/back-view duplicate-person correction window.
        if target.created_at <= source.created_at:
            canonical_id, absorbed_id = target_id, source_id
        else:
            canonical_id, absorbed_id = source_id, target_id
        canonical_id = self.merge_into(
            canonical_id,
            absorbed_id,
            trackers,
            now,
            best,
            margin,
            support,
            "provisional_bank_window",
        )
        return True, canonical_id, absorbed_id, best, margin, support, "merged"

    def try_provisional_merges(
        self,
        trackers: dict[int, LocalPersonTracker],
        now: float,
        event_logger: EventLogger,
    ) -> None:
        # Only active provisional identities are considered; this prevents an
        # unconstrained all-history clustering pass from creating chain merges.
        active_tracks: list[tuple[int, LocalPersonTrack]] = []
        for channel, tracker in trackers.items():
            for track in tracker.visible_tracks():
                if track.confirmed and track.global_id is not None:
                    active_tracks.append((channel, track))

        seen_pairs: set[tuple[int, int]] = set()
        for left_index in range(len(active_tracks)):
            left_channel, left_track = active_tracks[left_index]
            for right_index in range(left_index + 1, len(active_tracks)):
                right_channel, right_track = active_tracks[right_index]
                if left_channel == right_channel:
                    continue
                left_id = self.resolve(left_track.global_id)  # type: ignore[arg-type]
                right_id = self.resolve(right_track.global_id)  # type: ignore[arg-type]
                if left_id == right_id:
                    continue
                pair = tuple(sorted((left_id, right_id)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                left_entity = self.entities[left_id]
                right_entity = self.entities[right_id]
                if (
                    left_entity.state == "confirmed"
                    and right_entity.state == "confirmed"
                ):
                    continue
                if now > max(left_entity.provisional_until, right_entity.provisional_until):
                    continue
                merged, canonical_id, similarity, margin, support, reason = self.evaluate_merge(
                    left_track,
                    left_channel,
                    right_track,
                    right_channel,
                    trackers,
                    now,
                    reason="provisional_window",
                )
                if merged and canonical_id is not None:
                    event_logger.log(
                        "PROVISIONAL_MERGE",
                        canonical_id,
                        right_channel,
                        right_track.local_id,
                        other_person_id=(right_id if canonical_id == left_id else left_id),
                        other_channel=left_channel,
                        other_local_id=left_track.local_id,
                        best_similarity=similarity,
                        margin=margin,
                        quality=min(left_track.mean_quality, right_track.mean_quality),
                        confidence=right_track.confidence,
                        details=f"support={support}",
                    )

    def stats(self) -> dict[str, int]:
        with self.lock:
            entities = self._canonical_entities()
            return {
                "entities": len(entities),
                "confirmed": sum(entity.state == "confirmed" for entity in entities),
                "provisional": sum(entity.state == "provisional" for entity in entities),
                "trusted": sum(len(entity.trusted_prototypes) for entity in entities),
                "candidates": sum(len(entity.candidate_prototypes) for entity in entities),
                "active": sum(bool(entity.channels) for entity in entities),
                "recognized": self.total_recognized,
                "merges": self.total_merges,
                "deferred": self.total_deferred,
                "promotions": self.total_candidate_promotions,
                "cannot_links": len(self.cannot_link_pairs),
                "track_cannot_links": len(self.track_cannot_links),
                "detaches": self.total_assignment_detaches,
                "conflict_passes": self.total_conflict_passes,
                "replacements": self.total_identity_replacements,
                "helmet_codes": sum(
                    entity.helmet_code is not None for entity in entities
                ),
                "helmet_code_conflicts": self.total_helmet_code_conflicts,
            }

# =============================================================================
# Cross-camera active matching and optional zone gating
# =============================================================================


class CrossCameraMatcher:
    def __init__(
        self,
        minimum_bbox_overlap: float,
        require_zone: bool,
    ) -> None:
        self.minimum_bbox_overlap = minimum_bbox_overlap
        self.require_zone = require_zone
        self.total_matches = 0
        self.total_rejections = 0

    def reset_runtime(self) -> None:
        self.total_matches = 0
        self.total_rejections = 0

    def update_zone_occupancy(
        self,
        trackers: dict[int, LocalPersonTracker],
        frame_sizes: dict[int, tuple[int, int]],
        zone_config: HandoverZoneConfig,
    ) -> None:
        version, zones_by_channel, _, _ = zone_config.snapshot()
        for channel, tracker in trackers.items():
            size = frame_sizes.get(channel)
            if size is None:
                continue
            width, height = size
            zones = zones_by_channel.get(channel, tuple())
            for track in tracker.visible_tracks():
                if track.zone_config_version != version:
                    track.inside_zone_names.clear()
                    track.zone_config_version = version
                track.inside_zone_names = {
                    zone.name
                    for zone in zones
                    if bbox_zone_overlap_fraction(track.box, zone, width, height)
                    >= self.minimum_bbox_overlap
                }

    @staticmethod
    def _track_links_to(
        channel: int,
        track: LocalPersonTrack,
        target_channel: int,
        zone_config: HandoverZoneConfig,
    ) -> bool:
        for zone in zone_config.zones_for_channel(channel):
            if zone.name not in track.inside_zone_names:
                continue
            if target_channel in zone_config.effective_links(zone):
                return True
        return False

    def _zone_pair_allowed(
        self,
        left_channel: int,
        left_track: LocalPersonTrack,
        right_channel: int,
        right_track: LocalPersonTrack,
        zone_config: HandoverZoneConfig,
    ) -> bool:
        if not self.require_zone:
            return True
        return (
            self._track_links_to(left_channel, left_track, right_channel, zone_config)
            and self._track_links_to(right_channel, right_track, left_channel, zone_config)
        )

    def match(
        self,
        trackers: dict[int, LocalPersonTracker],
        registry: PersonRegistry,
        zone_config: HandoverZoneConfig,
        now: float,
        event_logger: EventLogger,
    ) -> None:
        active: list[tuple[int, LocalPersonTrack]] = []
        for channel, tracker in trackers.items():
            for track in tracker.visible_tracks():
                if (
                    track.confirmed
                    and track.global_id is not None
                    and track.query_embedding() is not None
                ):
                    active.append((channel, track))

        ranked: dict[int, list[tuple[float, int]]] = {}
        for first_index, (first_channel, first_track) in enumerate(active):
            candidates: list[tuple[float, int]] = []
            first_embedding = first_track.query_embedding()
            if first_embedding is None:
                continue
            for second_index, (second_channel, second_track) in enumerate(active):
                if first_index == second_index or first_channel == second_channel:
                    continue
                if not cameras_can_share_person(first_channel, second_channel):
                    continue
                if registry.resolve(first_track.global_id) == registry.resolve(second_track.global_id):  # type: ignore[arg-type]
                    continue
                if not self._zone_pair_allowed(
                    first_channel,
                    first_track,
                    second_channel,
                    second_track,
                    zone_config,
                ):
                    continue
                second_embedding = second_track.query_embedding()
                if second_embedding is None:
                    continue
                candidates.append((cosine_similarity(first_embedding, second_embedding), second_index))
            candidates.sort(key=lambda item: item[0], reverse=True)
            ranked[first_index] = candidates

        accepted: list[tuple[float, int, int]] = []
        seen: set[tuple[int, int]] = set()
        for first_index, candidates in ranked.items():
            if not candidates:
                continue
            best, second_index = candidates[0]
            second_score = candidates[1][0] if len(candidates) > 1 else -1.0
            if best < registry.merge_threshold:
                continue
            if len(candidates) > 1 and best - second_score < registry.merge_margin:
                continue
            reverse = ranked.get(second_index, [])
            if not reverse or reverse[0][1] != first_index:
                continue
            reverse_best = reverse[0][0]
            reverse_second = reverse[1][0] if len(reverse) > 1 else -1.0
            if reverse_best < registry.merge_threshold:
                continue
            if len(reverse) > 1 and reverse_best - reverse_second < registry.merge_margin:
                continue
            pair = tuple(sorted((first_index, second_index)))
            if pair in seen:
                continue
            seen.add(pair)
            accepted.append((min(best, reverse_best), pair[0], pair[1]))

        for _direct_similarity, left_index, right_index in sorted(accepted, reverse=True):
            left_channel, left_track = active[left_index]
            right_channel, right_track = active[right_index]
            left_id = registry.resolve(left_track.global_id)  # type: ignore[arg-type]
            right_id = registry.resolve(right_track.global_id)  # type: ignore[arg-type]
            if left_id == right_id:
                continue
            merged, canonical_id, similarity, margin, support, reason = registry.evaluate_merge(
                left_track,
                left_channel,
                right_track,
                right_channel,
                trackers,
                now,
                reason="active_cross_camera",
            )
            if not merged or canonical_id is None:
                self.total_rejections += 1
                continue
            self.total_matches += 1
            event_logger.log(
                "HANDOVER_MATCH",
                canonical_id,
                right_channel,
                right_track.local_id,
                other_person_id=(right_id if canonical_id == left_id else left_id),
                other_channel=left_channel,
                other_local_id=left_track.local_id,
                best_similarity=similarity,
                margin=margin,
                quality=min(left_track.mean_quality, right_track.mean_quality),
                confidence=right_track.confidence,
                details=f"support={support} zones_required={self.require_zone}",
            )


# =============================================================================
# RTSP capture
# =============================================================================


def build_rtsp_url(
    username: str,
    password: str,
    channel: int,
    stream_type: str,
) -> str:
    host = CHANNEL_HOSTS.get(channel, HOST)
    style = CHANNEL_URL_STYLES.get(channel, "static" if STATIC_CAM else "nvr")
    if style == "static":
        # Standalone camera path. Empty credentials mean no-auth RTSP.
        if username or password:
            encoded_username = quote(username, safe="")
            encoded_password = quote(password, safe="")
            return (
                f"rtsp://{encoded_username}:{encoded_password}"
                f"@{host}:{RTSP_PORT}/ch01"
            )
        return f"rtsp://{host}:{RTSP_PORT}/ch01"

    encoded_username = quote(username, safe="")
    encoded_password = quote(password, safe="")
    return (
        f"rtsp://{encoded_username}:{encoded_password}"
        f"@{host}:{RTSP_PORT}/"
        f"?chID={channel}&streamType={stream_type}&linkType=tcp"
    )


def resolve_channel_credentials(
    channel: int,
    fallback_username: str,
    fallback_password: str,
) -> tuple[str, str]:
    return CHANNEL_AUTH.get(channel, (fallback_username, fallback_password))


def populate_channel_auth(
    *,
    nvr_username: str,
    nvr_password: str,
    static_username: str,
    static_password: str,
) -> None:
    CHANNEL_AUTH.clear()
    for channel in sorted(set(CHANNELS) | set(LINKED_WORKSTATION_CHANNEL_BY_ID.values())):
        style = CHANNEL_URL_STYLES.get(channel, "nvr")
        if style == "static":
            CHANNEL_AUTH[channel] = (static_username, static_password)
        else:
            CHANNEL_AUTH[channel] = (nvr_username, nvr_password)



def open_stream(
    username: str,
    password: str,
    channel: int,
    stream_type: str,
) -> cv2.VideoCapture:
    url = build_rtsp_url(username, password, channel, stream_type)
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
    channel_state: ChannelState,
    username: str,
    password: str,
    stream_type: str,
    stop_event: threading.Event,
) -> None:
    channel = channel_state.channel
    channel_username, channel_password = resolve_channel_credentials(
        channel, username, password
    )
    capture: Optional[cv2.VideoCapture] = None
    try:
        while not stop_event.is_set():
            if capture is None or not capture.isOpened():
                if capture is not None:
                    capture.release()
                channel_state.set_status(f"ch{channel}: connecting {stream_type}")
                capture = open_stream(
                    channel_username, channel_password, channel, stream_type
                )
                if not capture.isOpened():
                    channel_state.set_status(f"ch{channel}: unavailable")
                    capture.release()
                    capture = None
                    stop_event.wait(RECONNECT_DELAY_SECONDS)
                    continue
                channel_state.set_status(f"ch{channel}: connected")

            ok, frame = capture.read()
            if not ok or frame is None:
                channel_state.set_status(f"ch{channel}: read failed; reconnecting")
                capture.release()
                capture = None
                stop_event.wait(RECONNECT_DELAY_SECONDS)
                continue
            channel_state.set_frame(frame)
    finally:
        if capture is not None:
            capture.release()

# =============================================================================
# Detection, embedding extraction, inference, and rendering
# =============================================================================


def common_models_task_dir(task: str) -> Path:
    if task == "pose":
        return POSE_MODELS_DIR
    if task in {"hat", "hard_hat", "helmet"}:
        return HAT_MODELS_DIR
    if task in {"symbol", "symbols"}:
        return SYMBOL_MODELS_DIR
    raise ValueError(f"Unsupported common_models task: {task!r}")


def list_common_model_files(task: str) -> list[str]:
    directory = common_models_task_dir(task)
    if not directory.is_dir():
        return []
    return sorted(
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".pt", ".engine", ".onnx"}
    )


def normalize_model_filename(raw: str | Path) -> str:
    name = Path(str(raw)).name.strip()
    if not name:
        raise ValueError("Model name cannot be empty")
    return name


def download_ultralytics_asset_to(target: Path) -> Path:
    """Download an Ultralytics asset and store it at ``target``."""
    target = target.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        from ultralytics.utils.downloads import attempt_download_asset
    except Exception as error:
        raise RuntimeError(
            "Ultralytics is required to auto-download pretrained weights. "
            "Install/update it with: pip install -U ultralytics"
        ) from error

    downloaded = Path(attempt_download_asset(target.name)).expanduser().resolve()
    if not downloaded.is_file():
        raise FileNotFoundError(
            f"Ultralytics download did not produce a file for: {target.name}"
        )
    if downloaded.resolve() != target:
        shutil.copy2(downloaded, target)
    return target


def resolve_common_model(
    name: str | Path,
    *,
    task: str,
    download_if_missing: bool = False,
) -> Path:
    """Resolve a checkpoint by filename under ``common_models/<task>/``.

    Pose models may be downloaded into the pose folder when missing. Hat and
    symbol models must already exist; otherwise available files are listed and
    the process terminates.
    """
    filename = normalize_model_filename(name)
    directory = common_models_task_dir(task)
    directory.mkdir(parents=True, exist_ok=True)
    target = (directory / filename).resolve()
    if target.is_file():
        return target

    if download_if_missing:
        print(
            f"[MODELS] {task} model '{filename}' not found in {directory}; "
            "downloading via Ultralytics..."
        )
        return download_ultralytics_asset_to(target)

    available = list_common_model_files(task)
    available_text = ", ".join(available) if available else "(none)"
    raise SystemExit(
        f"{task} model '{filename}' not found in {directory}.\n"
        f"Available {task} models: {available_text}"
    )



class StaticEngineBank:
    """Preloaded fixed-batch TensorRT engines with padded dynamic dispatch.

    Engine filenames must end in ``_bsN.engine``. Every engine is loaded once
    when its owning detector worker starts and remains resident for that worker.
    Calls are split into a minimum-capacity plan; only the final chunk may be
    padded, and outputs corresponding to padding are discarded.
    """

    def __init__(self, engine_paths: dict[int, Path], *, task_name: str) -> None:
        if not engine_paths:
            raise ValueError(f"No static {task_name} engines were provided")
        self.task_name = task_name
        self.paths = dict(sorted(engine_paths.items()))
        self.models: dict[int, YOLO] = {}
        self.names: object = {}
        for batch_size, path in self.paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"{task_name} engine not found: {path}")
            model = YOLO(str(path), task="detect")
            self.models[batch_size] = model
            if not self.names:
                self.names = getattr(model, "names", {})
        self.batch_sizes = tuple(sorted(self.models))
        self._plan_cache: dict[int, tuple[int, ...]] = {}

    @property
    def max_batch_size(self) -> int:
        return self.batch_sizes[-1]

    def _best_plan(self, count: int) -> tuple[int, ...]:
        if count <= 0:
            return ()
        cached = self._plan_cache.get(count)
        if cached is not None:
            return cached

        # Dynamic programming minimizes total executed slots first and number
        # of launches second. The last call is allowed to be partially padded.
        best: dict[int, tuple[int, int, tuple[int, ...]]] = {
            0: (0, 0, ())
        }
        for covered in range(count + self.max_batch_size + 1):
            state = best.get(covered)
            if state is None:
                continue
            total_slots, launches, plan = state
            for capacity in self.batch_sizes:
                new_covered = min(count, covered + capacity)
                candidate = (
                    total_slots + capacity,
                    launches + 1,
                    plan + (capacity,),
                )
                previous = best.get(new_covered)
                if previous is None or candidate[:2] < previous[:2]:
                    best[new_covered] = candidate

        plan = best[count][2]
        self._plan_cache[count] = plan
        return plan

    def predict(
        self,
        crops: list[np.ndarray],
        predict_arguments: dict[str, object],
    ) -> list[object]:
        if not crops:
            return []

        results: list[object] = []
        offset = 0
        plan = self._best_plan(len(crops))
        for capacity in plan:
            real_count = min(capacity, len(crops) - offset)
            chunk = list(crops[offset:offset + real_count])
            if not chunk:
                break

            # Duplicate a valid crop so preprocessing and input statistics stay
            # realistic. Padded outputs are sliced away immediately.
            filler = chunk[-1]
            while len(chunk) < capacity:
                chunk.append(filler)

            arguments = dict(predict_arguments)
            arguments["batch"] = capacity
            chunk_results = self.models[capacity].predict(
                source=chunk,
                **arguments,
            )
            results.extend(list(chunk_results)[:real_count])
            offset += real_count

        if offset != len(crops):
            raise RuntimeError(
                f"{self.task_name} static dispatch consumed {offset}/"
                f"{len(crops)} crops with plan={plan}"
            )
        return results


def discover_static_engine_bank(
    directory: Path,
    *,
    task_name: str,
) -> dict[int, Path]:
    """Discover ``*_bsN.engine`` files and map fixed batch size to path."""
    directory = directory.expanduser().resolve()
    if not directory.is_dir():
        raise SystemExit(
            f"Static {task_name} engine directory does not exist: {directory}"
        )

    discovered: dict[int, Path] = {}
    ignored: list[str] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".engine":
            continue
        match = STATIC_ENGINE_BATCH_PATTERN.search(path.name)
        if match is None:
            ignored.append(path.name)
            continue
        batch_size = int(match.group("batch"))
        previous = discovered.get(batch_size)
        if previous is not None:
            raise SystemExit(
                f"Duplicate static {task_name} batch size bs{batch_size}: "
                f"{previous.name}, {path.name}"
            )
        discovered[batch_size] = path.resolve()

    if not discovered:
        ignored_text = ", ".join(ignored) if ignored else "(none)"
        raise SystemExit(
            f"No static {task_name} engines matching '*_bsN.engine' found in "
            f"{directory}. Ignored engine files: {ignored_text}"
        )

    print(
        f"[STATIC {task_name.upper()} ENGINES] "
        + ", ".join(
            f"bs{batch}={path.name}"
            for batch, path in sorted(discovered.items())
        )
    )
    if ignored:
        print(
            f"[STATIC {task_name.upper()} ENGINES] ignored without _bsN suffix: "
            + ", ".join(ignored)
        )
    return discovered


def detector_names(detector: YOLO | StaticEngineBank) -> object:
    return getattr(detector, "names", {})


def detector_predict(
    detector: YOLO | StaticEngineBank,
    crops: list[np.ndarray],
    predict_arguments: dict[str, object],
) -> list[object]:
    if isinstance(detector, StaticEngineBank):
        return detector.predict(crops, predict_arguments)
    return list(detector.predict(source=crops, **predict_arguments))


def parse_pose_person_detections(
    result: object,
    new_track_confidence: float,
) -> list[Detection]:
    """Convert YOLO Pose person boxes into the existing ReID detections.

    Ultralytics pose results contain both ``boxes`` and ``keypoints``.  The box
    used here is the person box predicted by the pose model itself; it is not a
    box returned by a separate object-detection model and it is deliberately
    not reconstructed from the visible joints.  A keypoint envelope becomes
    too tight whenever ankles, wrists, or other joints are occluded, which
    would remove useful clothing/body pixels from the OSNet crop.
    """
    boxes = getattr(result, "boxes", None)
    keypoints = getattr(result, "keypoints", None)
    if boxes is None or keypoints is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.detach().cpu().numpy()
    confidences = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)

    # A valid pose result should have one keypoint row per person box. Refuse a
    # malformed/mismatched result rather than associating the wrong pose box
    # with a local trajectory and subsequently contaminating ReID memory.
    keypoint_xy = getattr(keypoints, "xy", None)
    if keypoint_xy is None or int(keypoint_xy.shape[0]) != int(xyxy.shape[0]):
        return []

    keypoint_xy = keypoints.xy.detach().cpu().numpy()
    keypoint_conf_tensor = getattr(keypoints, "conf", None)
    if keypoint_conf_tensor is None:
        keypoint_conf = np.ones(keypoint_xy.shape[:2], dtype=np.float32)
    else:
        keypoint_conf = keypoint_conf_tensor.detach().cpu().numpy()

    detections: list[Detection] = []
    for index, (raw_box, confidence, class_id) in enumerate(
        zip(xyxy, confidences, classes)
    ):
        if int(class_id) != PERSON_CLASS_ID:
            continue
        box: Box = tuple(float(value) for value in raw_box)  # type: ignore
        confidence_value = float(confidence)
        detections.append(
            Detection(
                box=box,
                confidence=confidence_value,
                can_start_new_track=confidence_value >= new_track_confidence,
                keypoints_xy=np.asarray(keypoint_xy[index], dtype=np.float32),
                keypoints_conf=np.asarray(keypoint_conf[index], dtype=np.float32),
            )
        )
    return suppress_duplicate_people(detections)


def model_class_name(names: object, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def validate_symbol_model_classes(names: object) -> dict[int, tuple[str, int]]:
    if isinstance(names, dict):
        available = {int(class_id): str(name) for class_id, name in names.items()}
    elif isinstance(names, (list, tuple)):
        available = {class_id: str(name) for class_id, name in enumerate(names)}
    else:
        raise ValueError(f"Unsupported symbol-model names object: {type(names)!r}")

    semantics: dict[int, tuple[str, int]] = {}
    for class_id, class_name in sorted(available.items()):
        parsed = parse_symbol_class(class_name)
        if parsed is not None:
            semantics[class_id] = parsed

    expected = {(group, bit) for group in SYMBOL_GROUPS for bit in (0, 1)}
    observed = set(semantics.values())
    missing = sorted(expected - observed)
    duplicated = sorted(
        semantic
        for semantic in observed
        if sum(value == semantic for value in semantics.values()) > 1
    )
    if missing or duplicated or len(semantics) != len(available):
        raise ValueError(
            "Symbol model must expose exactly one plain and one dotted class for "
            "square, triangle, and circle. "
            f"available={available} parsed={semantics} "
            f"missing={missing} duplicated={duplicated}"
        )
    return semantics


def point_to_box_distance(point: Point, box: Box) -> float:
    """Euclidean distance from a point to the nearest point of a bbox."""
    x, y = point
    x1, y1, x2, y2 = box
    nearest_x = float(np.clip(x, x1, x2))
    nearest_y = float(np.clip(y, y1, y2))
    return math.hypot(x - nearest_x, y - nearest_y)


def person_head_points_and_scale(detection: Detection) -> tuple[list[Point], float]:
    """Return visible head landmarks and a torso-relative distance scale.

    COCO head landmarks 0..4 are preferred. When none survive the pose
    confidence gate, a conservative upper-bbox head anchor is used. The scale
    is shoulder-centre to hip-centre distance when all four torso joints are
    reliable, otherwise the full person bbox height as requested.
    """
    x1, y1, x2, y2 = detection.box
    person_height = max(1.0, y2 - y1)
    fallback_head = (0.5 * (x1 + x2), y1 + 0.10 * person_height)

    xy = detection.keypoints_xy
    confidence = detection.keypoints_conf
    if xy is None or confidence is None:
        return [fallback_head], person_height

    xy_array = np.asarray(xy, dtype=np.float32)
    confidence_array = np.asarray(confidence, dtype=np.float32).reshape(-1)
    if xy_array.ndim != 2 or xy_array.shape[0] < 17 or xy_array.shape[1] < 2:
        return [fallback_head], person_height

    def valid(index: int) -> bool:
        if index >= len(confidence_array):
            return False
        if float(confidence_array[index]) < POSE_KEYPOINT_THRESHOLD:
            return False
        px = float(xy_array[index, 0])
        py = float(xy_array[index, 1])
        return math.isfinite(px) and math.isfinite(py)

    head_points: list[Point] = [
        (float(xy_array[index, 0]), float(xy_array[index, 1]))
        for index in range(5)
        if valid(index)
    ]
    if not head_points:
        head_points = [fallback_head]

    torso_scale = person_height
    if all(valid(index) for index in (5, 6, 11, 12)):
        shoulder_center = (
            0.5 * (float(xy_array[5, 0]) + float(xy_array[6, 0])),
            0.5 * (float(xy_array[5, 1]) + float(xy_array[6, 1])),
        )
        hip_center = (
            0.5 * (float(xy_array[11, 0]) + float(xy_array[12, 0])),
            0.5 * (float(xy_array[11, 1]) + float(xy_array[12, 1])),
        )
        measured_torso = euclidean_distance(shoulder_center, hip_center)
        if measured_torso >= 4.0:
            torso_scale = measured_torso

    return head_points, max(1.0, torso_scale)


def person_torso_anchor_for_hat_zone(
    detection: Detection,
    person_height: float,
) -> Point:
    """Return a torso reference used to nudge the heuristic hat zone above the head."""
    x1, y1, x2, y2 = detection.box
    box_center_x = 0.5 * (x1 + x2)
    fallback = (box_center_x, y1 + 0.28 * person_height)

    xy = detection.keypoints_xy
    confidence = detection.keypoints_conf
    if xy is None or confidence is None:
        return fallback

    xy_array = np.asarray(xy, dtype=np.float32)
    confidence_array = np.asarray(confidence, dtype=np.float32).reshape(-1)
    if xy_array.ndim != 2 or xy_array.shape[0] < 13 or xy_array.shape[1] < 2:
        return fallback

    def valid(index: int) -> bool:
        if index >= len(confidence_array):
            return False
        if float(confidence_array[index]) < POSE_KEYPOINT_THRESHOLD:
            return False
        px = float(xy_array[index, 0])
        py = float(xy_array[index, 1])
        return math.isfinite(px) and math.isfinite(py)

    if all(valid(index) for index in (5, 6, 11, 12)):
        shoulder_center = (
            0.5 * (float(xy_array[5, 0]) + float(xy_array[6, 0])),
            0.5 * (float(xy_array[5, 1]) + float(xy_array[6, 1])),
        )
        hip_center = (
            0.5 * (float(xy_array[11, 0]) + float(xy_array[12, 0])),
            0.5 * (float(xy_array[11, 1]) + float(xy_array[12, 1])),
        )
        return (
            0.5 * (shoulder_center[0] + hip_center[0]),
            0.5 * (shoulder_center[1] + hip_center[1]),
        )
    if valid(5) and valid(6):
        return (
            0.5 * (float(xy_array[5, 0]) + float(xy_array[6, 0])),
            0.5 * (float(xy_array[5, 1]) + float(xy_array[6, 1])),
        )
    return fallback


def estimate_heuristic_hat_zone(detection: Detection) -> Box:
    """Build a reasonably large square around the assumed head/hat location.

    Uses visible COCO head landmarks when available, otherwise the upper person
    bbox. The zone center is shifted slightly above the head-landmark centroid,
    continuing away from the torso anchor by a small torso-length fraction.
    """
    x1, y1, x2, y2 = detection.box
    person_width = max(1.0, x2 - x1)
    person_height = max(1.0, y2 - y1)
    head_points, torso_scale = person_head_points_and_scale(detection)
    head_center_x = float(sum(point[0] for point in head_points) / len(head_points))
    head_center_y = float(sum(point[1] for point in head_points) / len(head_points))
    torso_anchor = person_torso_anchor_for_hat_zone(detection, person_height)
    toward_head_x = head_center_x - torso_anchor[0]
    toward_head_y = head_center_y - torso_anchor[1]
    toward_head_length = math.hypot(toward_head_x, toward_head_y)
    offset = HEURISTIC_HAT_ZONE_HEAD_TORSO_OFFSET * torso_scale
    if toward_head_length >= 1e-3:
        center_x = head_center_x + offset * (toward_head_x / toward_head_length)
        center_y = head_center_y + offset * (toward_head_y / toward_head_length)
    else:
        center_x = head_center_x
        center_y = head_center_y - offset

    shoulder_width = 0.0
    xy = detection.keypoints_xy
    confidence = detection.keypoints_conf
    if xy is not None and confidence is not None:
        xy_array = np.asarray(xy, dtype=np.float32)
        confidence_array = np.asarray(confidence, dtype=np.float32).reshape(-1)
        if (
            xy_array.ndim == 2
            and xy_array.shape[0] >= 7
            and len(confidence_array) >= 7
            and float(confidence_array[5]) >= POSE_KEYPOINT_THRESHOLD
            and float(confidence_array[6]) >= POSE_KEYPOINT_THRESHOLD
        ):
            shoulder_width = abs(
                float(xy_array[5, 0]) - float(xy_array[6, 0])
            )

    size = max(
        HEURISTIC_HAT_ZONE_SIZE_FRACTION * torso_scale,
        0.90 * shoulder_width if shoulder_width > 0.0 else 0.0,
        HEURISTIC_HAT_ZONE_MIN_FRACTION * person_height,
        0.45 * person_width,
    )
    size = min(size, HEURISTIC_HAT_ZONE_MAX_FRACTION * person_height)
    size = max(16.0, size)
    half = 0.5 * size
    return (
        center_x - half,
        center_y - half,
        center_x + half,
        center_y + half,
    )


def apply_heuristic_hat_zones(
    detections_by_channel: dict[int, list[Detection]],
) -> int:
    """Attach one assumed-hat zone per person and skip the hat detector."""
    total = 0
    for detections in detections_by_channel.values():
        for detection in detections:
            zone = estimate_heuristic_hat_zone(detection)
            detection.helmet_detections = [
                HelmetDetection(
                    box=zone,
                    confidence=1.0,
                    class_id=-1,
                    class_name=HEURISTIC_HAT_ZONE_CLASS_NAME,
                )
            ]
            total += 1
    return total


def helmet_head_distance_ratio(
    detection: Detection,
    helmet: HelmetDetection,
) -> float:
    """Minimum head-landmark-to-helmet distance normalized by body scale."""
    head_points, scale = person_head_points_and_scale(detection)
    distance = min(point_to_box_distance(point, helmet.box) for point in head_points)
    return distance / scale


def deduplicate_helmet_candidates(
    candidates: list[HelmetDetection],
) -> list[HelmetDetection]:
    """Collapse the same full-frame helmet found in overlapping person crops."""
    retained: list[HelmetDetection] = []
    for candidate in sorted(candidates, key=lambda item: item.confidence, reverse=True):
        duplicate = any(
            box_iou(candidate.box, existing.box) >= HELMET_ASSOCIATION_DUPLICATE_IOU
            or smaller_box_containment(candidate.box, existing.box)
            >= HELMET_ASSOCIATION_DUPLICATE_CONTAINMENT
            for existing in retained
        )
        if not duplicate:
            retained.append(candidate)
    return retained


def associate_single_helmet_per_person(
    people: list[Detection],
    candidates: list[HelmetDetection],
    max_distance_ratio: Optional[float] = None,
) -> int:
    """Assign helmets one-to-one by nearest valid head-relative distance.

    Explicit bare-head/no-helmet detections are discarded. A candidate outside
    ``max_distance_ratio`` is not attached to any person, which also guarantees
    that no symbol-model crop is built for it later.
    """
    for person in people:
        person.helmet_detections = []

    if max_distance_ratio is None:
        max_distance_ratio = HELMET_HEAD_MAX_DISTANCE_RATIO

    helmets = deduplicate_helmet_candidates(
        [candidate for candidate in candidates if helmet_can_contain_symbols(candidate)]
    )
    if not people or not helmets:
        return 0

    distances = np.full((len(people), len(helmets)), np.inf, dtype=np.float32)
    valid = np.zeros_like(distances, dtype=bool)
    for person_index, person in enumerate(people):
        for helmet_index, helmet in enumerate(helmets):
            ratio = helmet_head_distance_ratio(person, helmet)
            if ratio <= max_distance_ratio:
                distances[person_index, helmet_index] = ratio
                valid[person_index, helmet_index] = True

    assignments: list[tuple[int, int]] = []
    if linear_sum_assignment is not None and np.any(valid):
        # Confidence only breaks nearly equal geometric matches; head proximity
        # remains the dominant criterion.
        confidence_bonus = np.asarray(
            [helmet.confidence for helmet in helmets], dtype=np.float32
        )[None, :] * 1e-4
        costs = np.where(valid, distances - confidence_bonus, 1e6)
        rows, columns = linear_sum_assignment(costs)
        assignments = [
            (int(row), int(column))
            for row, column in zip(rows, columns)
            if valid[row, column]
        ]
    else:
        greedy_pairs = [
            (
                float(distances[person_index, helmet_index]),
                -float(helmets[helmet_index].confidence),
                person_index,
                helmet_index,
            )
            for person_index in range(len(people))
            for helmet_index in range(len(helmets))
            if valid[person_index, helmet_index]
        ]
        used_people: set[int] = set()
        used_helmets: set[int] = set()
        for _distance, _negative_confidence, person_index, helmet_index in sorted(
            greedy_pairs
        ):
            if person_index in used_people or helmet_index in used_helmets:
                continue
            used_people.add(person_index)
            used_helmets.add(helmet_index)
            assignments.append((person_index, helmet_index))

    for person_index, helmet_index in assignments:
        people[person_index].helmet_detections = [helmets[helmet_index]]
    return len(assignments)


def apply_helmet_detector_to_pose_crops(
    helmet_detector: YOLO | StaticEngineBank,
    channels: tuple[int, ...],
    packets: tuple[FramePacket, ...],
    detections_by_channel: dict[int, list[Detection]],
    predict_arguments: dict[str, object],
) -> int:
    """Run helmet inference, then perform channel-wide one-to-one association."""
    crops: list[np.ndarray] = []
    references: list[tuple[int, int, int, int, int]] = []

    for channel in channels:
        for detection in detections_by_channel.get(channel, []):
            detection.helmet_detections = []

    for channel, packet in zip(channels, packets):
        frame = packet.image
        frame_height, frame_width = frame.shape[:2]
        for detection in detections_by_channel.get(channel, []):
            x1, y1, x2, y2 = clip_box(
                detection.box, frame_width, frame_height
            )
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crops.append(np.ascontiguousarray(crop))
            references.append((channel, x1, y1, x2, y2))

    if not crops:
        return 0

    raw_results = detector_predict(helmet_detector, crops, predict_arguments)
    candidates_by_channel: dict[int, list[HelmetDetection]] = {
        channel: [] for channel in channels
    }
    names = detector_names(helmet_detector)
    for result, (channel, offset_x, offset_y, crop_x2, crop_y2) in zip(
        raw_results, references
    ):
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        for raw_box, confidence, class_id in zip(xyxy, confidences, classes):
            hx1 = float(np.clip(raw_box[0] + offset_x, offset_x, crop_x2))
            hy1 = float(np.clip(raw_box[1] + offset_y, offset_y, crop_y2))
            hx2 = float(np.clip(raw_box[2] + offset_x, offset_x, crop_x2))
            hy2 = float(np.clip(raw_box[3] + offset_y, offset_y, crop_y2))
            if hx2 <= hx1 or hy2 <= hy1:
                continue
            candidates_by_channel[channel].append(
                HelmetDetection(
                    box=(hx1, hy1, hx2, hy2),
                    confidence=float(confidence),
                    class_id=int(class_id),
                    class_name=model_class_name(names, int(class_id)),
                )
            )

    total_assigned = 0
    for channel in channels:
        total_assigned += associate_single_helmet_per_person(
            detections_by_channel.get(channel, []),
            candidates_by_channel.get(channel, []),
        )
    return total_assigned


def helmet_can_contain_symbols(observation: HelmetDetection) -> bool:
    """Reject explicit bare-head/no-helmet classes but accept unknown hat labels."""
    name = observation.class_name.strip().lower().replace("-", "_").replace(" ", "_")
    if name in {HEURISTIC_HAT_ZONE_CLASS_NAME, "assumed_hat", "heuristic_hat"}:
        return True
    if any(token in name for token in ("no_hat", "nohelmet", "no_helmet", "without", "bare")):
        return False
    if name in {"head", "face", "person"}:
        return False
    return True


def is_heuristic_hat_zone(observation: HelmetDetection) -> bool:
    name = observation.class_name.strip().lower().replace("-", "_").replace(" ", "_")
    return name in {HEURISTIC_HAT_ZONE_CLASS_NAME, "assumed_hat", "heuristic_hat"}


def build_symbol_model_input(
    frame: np.ndarray,
    helmet_box: Box,
    preprocessing: str,
    clahe: Optional[cv2.CLAHE],
) -> Optional[tuple[np.ndarray, tuple[int, int, int, int, float, int, int]]]:
    """Create a padded 640x640 hat input and retain its inverse geometry.

    The returned transform contains:
      crop_origin_x, crop_origin_y, crop_width, crop_height,
      resize_scale, letterbox_x, letterbox_y
    """
    frame_height, frame_width = frame.shape[:2]
    hx1, hy1, hx2, hy2 = helmet_box
    helmet_width = max(1.0, hx2 - hx1)
    helmet_height = max(1.0, hy2 - hy1)
    pad_x = SYMBOL_HAT_PADDING_FRACTION * helmet_width
    pad_y = SYMBOL_HAT_PADDING_FRACTION * helmet_height

    crop_origin_x = int(math.floor(hx1 - pad_x))
    crop_origin_y = int(math.floor(hy1 - pad_y))
    crop_end_x = int(math.ceil(hx2 + pad_x))
    crop_end_y = int(math.ceil(hy2 + pad_y))
    crop_width = max(1, crop_end_x - crop_origin_x)
    crop_height = max(1, crop_end_y - crop_origin_y)

    # Preserve the intended crop even when it extends beyond the source frame.
    padded_crop = np.zeros((crop_height, crop_width, 3), dtype=np.uint8)
    source_x1 = max(0, crop_origin_x)
    source_y1 = max(0, crop_origin_y)
    source_x2 = min(frame_width, crop_end_x)
    source_y2 = min(frame_height, crop_end_y)
    if source_x2 <= source_x1 or source_y2 <= source_y1:
        return None
    destination_x1 = source_x1 - crop_origin_x
    destination_y1 = source_y1 - crop_origin_y
    destination_x2 = destination_x1 + (source_x2 - source_x1)
    destination_y2 = destination_y1 + (source_y2 - source_y1)
    padded_crop[destination_y1:destination_y2, destination_x1:destination_x2] = (
        frame[source_y1:source_y2, source_x1:source_x2]
    )

    target = SYMBOL_IMAGE_SIZE
    resize_scale = min(target / crop_width, target / crop_height)
    resized_width = max(1, int(round(crop_width * resize_scale)))
    resized_height = max(1, int(round(crop_height * resize_scale)))
    interpolation = (
        cv2.INTER_AREA
        if resize_scale < 1.0
        else cv2.INTER_LINEAR
    )
    resized = cv2.resize(
        padded_crop,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    letterbox_x = (target - resized_width) // 2
    letterbox_y = (target - resized_height) // 2
    model_input = np.zeros((target, target, 3), dtype=np.uint8)
    model_input[
        letterbox_y:letterbox_y + resized_height,
        letterbox_x:letterbox_x + resized_width,
    ] = resized

    if preprocessing == "clahe":
        if clahe is None:
            raise RuntimeError("CLAHE preprocessing requested but no CLAHE object exists")
        gray = cv2.cvtColor(model_input, cv2.COLOR_BGR2GRAY)
        gray = clahe.apply(gray)
        model_input = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif preprocessing != "none":
        raise ValueError(f"Unsupported symbol preprocessing: {preprocessing}")

    transform = (
        crop_origin_x,
        crop_origin_y,
        crop_width,
        crop_height,
        resize_scale,
        letterbox_x,
        letterbox_y,
    )
    return np.ascontiguousarray(model_input), transform


def apply_symbol_detector_to_helmet_crops(
    symbol_detector: YOLO | StaticEngineBank,
    channels: tuple[int, ...],
    packets: tuple[FramePacket, ...],
    detections_by_channel: dict[int, list[Detection]],
    predict_arguments: dict[str, object],
    preprocessing: str,
    clahe: Optional[cv2.CLAHE],
) -> int:
    """Run the symbol detector on helmet crops and store full-frame boxes."""
    crops: list[np.ndarray] = []
    references: list[
        tuple[HelmetDetection, tuple[int, int, int, int, float, int, int], int, int]
    ] = []

    for channel, packet in zip(channels, packets):
        frame = packet.image
        frame_height, frame_width = frame.shape[:2]
        for person_detection in detections_by_channel.get(channel, []):
            for helmet in person_detection.helmet_detections:
                helmet.symbol_detections = []
                if not helmet_can_contain_symbols(helmet):
                    continue
                prepared = build_symbol_model_input(
                    frame,
                    helmet.box,
                    preprocessing,
                    clahe,
                )
                if prepared is None:
                    continue
                model_input, transform = prepared
                crops.append(model_input)
                references.append((helmet, transform, frame_width, frame_height))

    if not crops:
        return 0

    raw_results = detector_predict(symbol_detector, crops, predict_arguments)
    names = detector_names(symbol_detector)
    total = 0
    for result, (helmet, transform, frame_width, frame_height) in zip(
        raw_results, references
    ):
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue

        (
            crop_origin_x,
            crop_origin_y,
            crop_width,
            crop_height,
            resize_scale,
            letterbox_x,
            letterbox_y,
        ) = transform
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        observations: list[SymbolDetection] = []
        for raw_box, confidence, class_id in zip(xyxy, confidences, classes):
            # Undo the explicit 640x640 letterbox before restoring full-frame coordinates.
            local_x1 = float(np.clip((raw_box[0] - letterbox_x) / resize_scale, 0, crop_width))
            local_y1 = float(np.clip((raw_box[1] - letterbox_y) / resize_scale, 0, crop_height))
            local_x2 = float(np.clip((raw_box[2] - letterbox_x) / resize_scale, 0, crop_width))
            local_y2 = float(np.clip((raw_box[3] - letterbox_y) / resize_scale, 0, crop_height))
            sx1 = float(np.clip(crop_origin_x + local_x1, 0, max(0, frame_width - 1)))
            sy1 = float(np.clip(crop_origin_y + local_y1, 0, max(0, frame_height - 1)))
            sx2 = float(np.clip(crop_origin_x + local_x2, 1, max(1, frame_width)))
            sy2 = float(np.clip(crop_origin_y + local_y2, 1, max(1, frame_height)))
            if sx2 <= sx1 or sy2 <= sy1:
                continue
            observations.append(
                SymbolDetection(
                    box=(sx1, sy1, sx2, sy2),
                    confidence=float(confidence),
                    class_id=int(class_id),
                    class_name=model_class_name(names, int(class_id)),
                )
            )
        helmet.symbol_detections = observations
        total += len(observations)
    return total


def detection_needs_reid_refresh(
    detection: Detection,
    tracker: LocalPersonTracker,
    frame_width: int,
    frame_height: int,
    now: float,
    refresh_seconds: float,
) -> bool:
    """Return False only for an easy, recently embedded geometry match.

    New, ambiguous, missed, or fast-moving detections still receive an OSNet
    embedding. This saves ReID work on stable trajectories without weakening
    recovery where appearance evidence is actually useful.
    """
    for track in tracker.tracks.values():
        if track.sample_count == 0:
            continue
        if now - track.last_sample_at >= refresh_seconds:
            continue
        predicted = tracker._predicted_box(track, now)
        iou = box_iou(predicted, detection.box)
        center_distance = normalized_center_distance(
            predicted, detection.box, frame_width, frame_height
        )
        if iou >= REID_REUSE_MIN_IOU:
            return False
        if track.misses == 0 and center_distance <= REID_REUSE_MAX_CENTER_DISTANCE:
            return False
    return True


def assign_batch_reid_embeddings(
    packets_by_channel: dict[int, FramePacket],
    detections_by_channel: dict[int, list[Detection]],
    trackers: dict[int, LocalPersonTracker],
    embedder: TorchreidEmbedder,
    now: float,
    refresh_seconds: float,
) -> tuple[int, int]:
    crops: list[np.ndarray] = []
    references: list[tuple[int, int]] = []
    reused_count = 0

    for channel, detections in detections_by_channel.items():
        frame = packets_by_channel[channel].image
        frame_height, frame_width = frame.shape[:2]
        all_boxes = [detection.box for detection in detections]
        tracker = trackers[channel]
        for index, detection in enumerate(detections):
            detection.quality = detection_quality(frame, detection, all_boxes)
            if detection.quality < REID_MIN_EXTRACTION_QUALITY:
                continue
            if not detection_needs_reid_refresh(
                detection,
                tracker,
                frame_width,
                frame_height,
                now,
                refresh_seconds,
            ):
                reused_count += 1
                continue
            crop = extract_reid_crop(frame, detection.box)
            if crop is None:
                continue
            crops.append(crop)
            references.append((channel, index))

    embeddings = embedder.extract(crops)
    for (channel, index), embedding in zip(references, embeddings):
        detections_by_channel[channel][index].embedding = embedding
    return len(embeddings), reused_count


def person_color(person_id: Optional[int]) -> tuple[int, int, int]:
    if PERSON_COLOR_CONFIG is None:
        return (128, 128, 128)
    return PERSON_COLOR_CONFIG.bgr(person_id)


def person_color_css(person_id: Optional[int]) -> str:
    if PERSON_COLOR_CONFIG is None:
        return "#808080"
    return PERSON_COLOR_CONFIG.css(person_id)


def draw_handover_zones(
    frame: np.ndarray,
    channel: int,
    zone_config: HandoverZoneConfig,
) -> None:
    frame_height, frame_width = frame.shape[:2]
    for zone in zone_config.zones_for_channel(channel):
        valid_links = set(zone_config.effective_links(zone))
        missing_links = set(zone.links) - valid_links
        if missing_links and valid_links:
            color = (0, 165, 255)
        elif missing_links:
            color = (0, 0, 255)
        else:
            color = (0, 220, 120)
        polygon = zone_polygon_pixels(zone, frame_width, frame_height).astype(np.int32)
        cv2.polylines(frame, [polygon], True, color, 2, cv2.LINE_AA)
        anchor = tuple(int(value) for value in polygon[0])
        links = ",".join(str(value) for value in zone.links) or "none"
        cv2.putText(
            frame,
            f"{zone.name}->[{links}]{' !' if missing_links else ''}",
            (anchor[0] + 4, max(18, anchor[1] + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )



def draw_source_zones(
    frame: np.ndarray,
    channel: int,
    source_zone_config: SourceZoneConfig,
) -> None:
    """Source zones are always rendered, independently of UI_DEBUG_MODE."""
    frame_height, frame_width = frame.shape[:2]
    for zone in source_zone_config.zones_for_channel(channel):
        polygon = zone_polygon_pixels(
            zone, frame_width, frame_height
        ).astype(np.int32)
        color = (255, 80, 255)
        cv2.polylines(frame, [polygon], True, color, 3, cv2.LINE_AA)
        anchor = tuple(int(value) for value in polygon[0])
        cv2.putText(
            frame,
            f"SOURCE:{zone.name}",
            (anchor[0] + 4, max(18, anchor[1] + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            2,
            cv2.LINE_AA,
        )




def draw_exit_zones(
    frame: np.ndarray,
    channel: int,
    *,
    highlighted_name: Optional[str] = None,
) -> None:
    """Draw configured exit zones; the triggering zone is emphasized in red."""
    if EXIT_ZONE_CONFIG is None:
        return
    frame_height, frame_width = frame.shape[:2]
    for zone in EXIT_ZONE_CONFIG.zones_for_channel(channel):
        polygon = zone_polygon_pixels(zone, frame_width, frame_height).astype(np.int32)
        highlighted = highlighted_name is not None and zone.name == highlighted_name
        color = (0, 0, 255) if highlighted else (220, 100, 220)
        thickness = 5 if highlighted else 2
        cv2.polylines(frame, [polygon], True, color, thickness, cv2.LINE_AA)
        anchor = tuple(int(value) for value in polygon[0])
        cv2.putText(
            frame,
            f"EXIT:{zone.name}",
            (anchor[0] + 4, max(18, anchor[1] + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            2 if highlighted else 1,
            cv2.LINE_AA,
        )


def draw_inferred_pose_points(frame: np.ndarray, track: LocalPersonTrack) -> None:
    if not runtime_show_hotspots() or track.derived_pose is None or HOTSPOT_CONFIG is None:
        return
    thresholds = HOTSPOT_CONFIG.threshold_map()
    for name, metadata in thresholds.items():
        point = track.derived_pose.get(name)
        if point is None:
            continue
        pixel = (int(round(point[0])), int(round(point[1])))
        threshold = float(metadata["threshold"])
        radius = max(3, int(round(threshold * track.derived_pose.torso_scale)))
        color = (0, 215, 255)
        cv2.circle(frame, pixel, 5, color, -1, cv2.LINE_AA)
        cv2.circle(frame, pixel, radius, color, 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"{name} t={threshold:.2f}",
            (pixel[0] + 6, pixel[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            color,
            1,
            cv2.LINE_AA,
        )


def _valid_keypoint(
    xy: np.ndarray,
    confidence: np.ndarray,
    index: int,
    threshold: float,
    frame_width: int,
    frame_height: int,
) -> bool:
    if index >= len(xy) or index >= len(confidence):
        return False
    if float(confidence[index]) < threshold:
        return False
    x, y = float(xy[index, 0]), float(xy[index, 1])
    return (
        math.isfinite(x)
        and math.isfinite(y)
        and 0.0 <= x < frame_width
        and 0.0 <= y < frame_height
    )


def draw_track_pose_skeleton(
    frame: np.ndarray,
    track: LocalPersonTrack,
    keypoint_threshold: float = POSE_KEYPOINT_THRESHOLD,
    color: tuple[int, int, int] = (0, 220, 255),
) -> None:
    if track.keypoints_xy is None or track.keypoints_conf is None:
        return
    xy = track.keypoints_xy
    confidence = track.keypoints_conf
    frame_height, frame_width = frame.shape[:2]

    for start_index, end_index in COCO_SKELETON:
        if not _valid_keypoint(
            xy, confidence, start_index, keypoint_threshold, frame_width, frame_height
        ):
            continue
        if not _valid_keypoint(
            xy, confidence, end_index, keypoint_threshold, frame_width, frame_height
        ):
            continue
        start = (
            int(round(float(xy[start_index, 0]))),
            int(round(float(xy[start_index, 1]))),
        )
        end = (
            int(round(float(xy[end_index, 0]))),
            int(round(float(xy[end_index, 1]))),
        )
        cv2.line(frame, start, end, color, 3 if color == (0, 0, 255) else 2, cv2.LINE_AA)

    for keypoint_index in range(min(len(xy), len(confidence))):
        if not _valid_keypoint(
            xy,
            confidence,
            keypoint_index,
            keypoint_threshold,
            frame_width,
            frame_height,
        ):
            continue
        point = (
            int(round(float(xy[keypoint_index, 0]))),
            int(round(float(xy[keypoint_index, 1]))),
        )
        cv2.circle(frame, point, 3, color if color == (0, 0, 255) else (0, 255, 0), -1, cv2.LINE_AA)
        if DRAW_POSE_KEYPOINT_INDEXES:
            label_pos = (point[0] + 4, point[1] - 4)
            cv2.putText(
                frame,
                str(keypoint_index),
                label_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )


def helmet_detection_color(observation: HelmetDetection) -> tuple[int, int, int]:
    name = observation.class_name.strip().lower().replace("-", "_")
    if any(token in name for token in ("no_hat", "nohelmet", "without", "bare")):
        return (0, 0, 255)
    if "hat" in name or "helmet" in name:
        return (0, 220, 0)
    if "head" in name:
        return (0, 165, 255)
    return (
        70 + (observation.class_id * 67) % 186,
        70 + (observation.class_id * 109) % 186,
        70 + (observation.class_id * 151) % 186,
    )


def symbol_detection_color(observation: SymbolDetection) -> tuple[int, int, int]:
    return (
        80 + (observation.class_id * 83) % 176,
        80 + (observation.class_id * 127) % 176,
        80 + (observation.class_id * 173) % 176,
    )


def draw_track_helmet_detections(
    frame: np.ndarray,
    track: LocalPersonTrack,
) -> None:
    if not HELMET_REID:
        return
    for observation in track.helmet_detections:
        x1, y1, x2, y2 = (int(round(value)) for value in observation.box)
        if is_heuristic_hat_zone(observation):
            color = HEURISTIC_HAT_ZONE_COLOR
            thickness = 2
            label = "hat-zone"
        else:
            color = helmet_detection_color(observation)
            thickness = 2
            label = (
                f"{observation.class_name} {observation.confidence:.2f}"
                if runtime_debug_ui() else observation.class_name
            )
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            frame,
            label,
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv2.LINE_AA,
        )
        for symbol in observation.symbol_detections:
            sx1, sy1, sx2, sy2 = (
                int(round(value)) for value in symbol.box
            )
            symbol_color = symbol_detection_color(symbol)
            cv2.rectangle(
                frame,
                (sx1, sy1),
                (sx2, sy2),
                symbol_color,
                2,
            )
            cv2.putText(
                frame,
                (
                    f"{symbol.class_name} {symbol.confidence:.2f}"
                    if runtime_debug_ui() else symbol.class_name
                ),
                (sx1, max(16, sy1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                symbol_color,
                2,
                cv2.LINE_AA,
            )


def draw_channel_result(
    frame: np.ndarray,
    channel: int,
    tracker: LocalPersonTracker,
    registry: PersonRegistry,
    zone_config: HandoverZoneConfig,
    inference_ms: float,
    source_zone_config: Optional[SourceZoneConfig] = None,
) -> np.ndarray:
    display = frame.copy()
    draw_handover_zones(display, channel, zone_config)
    if source_zone_config is not None:
        draw_source_zones(display, channel, source_zone_config)
    draw_exit_zones(display, channel)
    draw_overview_workstation_zones(display, channel)

    for track in tracker.visible_tracks():
        x1, y1, x2, y2 = (int(round(value)) for value in track.box)
        person_id = (
            None
            if track.global_id is None
            else registry.resolve(track.global_id)
        )
        security_status = (
            STATUS_NEUTRAL
            if SECURITY_COORDINATOR is None
            else SECURITY_COORDINATOR.status_for_track(track)
        )
        if track.overlap_ambiguous:
            bbox_color = (220, 80, 220)
        elif track.overlap_reconfirming:
            bbox_color = (255, 170, 70)
        elif HELMET_REID and track.helmet_code_conflict:
            bbox_color = (0, 165, 255)
        else:
            bbox_color = person_color(person_id)
        identity_key = (
            ("P", int(person_id), 0)
            if person_id is not None
            else ("L", int(channel), int(track.local_id))
        )
        associated = (
            SECURITY_COORDINATOR is not None
            and SECURITY_COORDINATOR.workstation_for_identity(identity_key) is not None
        )
        state_color = (
            (220, 80, 220)
            if track.overlap_ambiguous
            else (255, 170, 70)
            if track.overlap_reconfirming
            else STATUS_LABEL_COLORS[security_status]
            if security_status != STATUS_NEUTRAL
            else ((0, 255, 255) if associated else (128, 128, 128))
        )
        label_color = bbox_color

        if runtime_debug_ui():
            draw_track_pose_skeleton(display, track, color=bbox_color)
        draw_inferred_pose_points(display, track)
        draw_track_helmet_detections(display, track)

        cv2.rectangle(
            display,
            (x1 - 2, y1 - 2),
            (x2 + 2, y2 + 2),
            state_color,
            4 if security_status in {STATUS_SUSPECT, STATUS_THIEF} else 2,
        )
        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            bbox_color,
            2 if track.confirmed else 1,
        )

        if HELMET_REID:
            if track.overlap_ambiguous:
                person_text = f"OVERLAP/P?/L{track.local_id}"
            elif track.overlap_reconfirming:
                person_text = f"RECONFIRM/P?/L{track.local_id}"
            elif track.helmet_code is None:
                person_text = f"B?/P?/L{track.local_id}"
            elif person_id is None:
                conflict_suffix = "!" if track.helmet_code_conflict else "?"
                person_text = (
                    f"B{track.helmet_code}{conflict_suffix}/P?/L{track.local_id}"
                )
            else:
                person_text = (
                    f"B{track.helmet_code}/P{person_id}/L{track.local_id}"
                )
        elif person_id is None:
            person_text = f"P?/L{track.local_id}"
        else:
            person_text = f"P{person_id}"
        if security_status != STATUS_NEUTRAL:
            person_text += f" {security_status.upper()}"

        if runtime_debug_ui():
            if person_id is None:
                entity_state = track.assignment_state
            else:
                entity = registry.entities.get(person_id)
                entity_state = "?" if entity is None else entity.state
            quarantine_text = (
                " Q" if perf_counter() < track.identity_quarantine_until else ""
            )
            commit_text = " C" if track.assignment_committed else ""
            if HELMET_REID:
                label = (
                    f"{person_text} {entity_state} h={track.hits} det={track.confidence:.2f} "
                    f"code_conf={track.helmet_code_confidence:.2f}"
                    f"{commit_text}"
                )
                score_text = symbol_evidence_debug_text(track)
            else:
                label = (
                    f"{person_text} {entity_state} h={track.hits} det={track.confidence:.2f} "
                    f"n={track.sample_count} q={track.mean_quality:.2f}"
                    f"{commit_text}{quarantine_text}"
                )
                score_text = (
                    f"best={track.assignment_best:.2f} "
                    f"second={track.assignment_second:.2f} "
                    f"margin={track.assignment_margin:.2f}"
                )
            zones = ",".join(sorted(track.inside_zone_names))
            if zones:
                score_text += f" Z:{zones}"
            if track.derived_pose is not None:
                score_text += (
                    f" yaw={track.derived_pose.yaw_proxy}"
                    f" scan={now_or_never(track.last_head_scan_at):.1f}"
                )
            cv2.putText(
                display,
                label,
                (x1, max(26, y1 - 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                label_color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                score_text,
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                label_color,
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                display,
                person_text,
                (x1, max(18, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                label_color,
                2,
                cv2.LINE_AA,
            )

    visible_tracks = tracker.visible_tracks()
    if runtime_debug_ui():
        now = perf_counter()
        last_by_channel = getattr(draw_channel_result, "_last_object_debug_at", {})
        if now - float(last_by_channel.get(channel, -1e9)) >= 1.0:
            last_by_channel[channel] = now
            draw_channel_result._last_object_debug_at = last_by_channel
            helmet_count = sum(len(track.helmet_detections) for track in visible_tracks)
            symbol_count = sum(
                len(helmet.symbol_detections)
                for track in visible_tracks
                for helmet in track.helmet_detections
            )
            confidences = [track.confidence for track in visible_tracks]
            confidence_text = (
                "none"
                if not confidences
                else f"mean={float(np.mean(confidences)):.2f}, "
                     f"min={min(confidences):.2f}, max={max(confidences):.2f}"
            )
            emit_ui_event(
                "object_debug",
                f"Channel {channel}: person tracks={len(visible_tracks)} "
                f"({confidence_text}); helmets={helmet_count}; symbols={symbol_count}",
                channel=channel,
                event_type="OVERVIEW_OBJECT_INFERENCE",
                details={
                    "track_count": len(visible_tracks),
                    "helmet_count": helmet_count,
                    "symbol_count": symbol_count,
                    "confidence_summary": confidence_text,
                },
            )

    confirmed_visible = sum(
        track.confirmed for track in visible_tracks
    )
    code_assigned_visible = sum(
        track.global_id is not None and track.helmet_code is not None
        for track in visible_tracks
    )
    cv2.rectangle(display, (0, 0), (display.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(
        display,
        (
            f"CH {channel} | local {confirmed_visible} | code-ID {code_assigned_visible} | "
            f"pose+helmet{' +symbol' if SYMBOL_MODEL_ACTIVE else ''} "
            f"{inference_ms:.1f} ms"
            if HELMET_REID
            else f"CH {channel} | confirmed {confirmed_visible} | batch {inference_ms:.1f} ms"
        ),
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return display


def now_or_never(timestamp: float) -> float:
    if timestamp < 0.0:
        return -1.0
    return max(0.0, perf_counter() - timestamp)


def _legacy_serial_inference_worker(
    channel_states: dict[int, ChannelState],
    stop_event: threading.Event,
    detector: YOLO,
    embedder: TorchreidEmbedder,
    trackers: dict[int, LocalPersonTracker],
    registry: PersonRegistry,
    cross_matcher: CrossCameraMatcher,
    zone_config: HandoverZoneConfig,
    event_logger: EventLogger,
    image_size: int,
    new_track_confidence: float,
    detector_low_confidence: float,
    detector_batch_size: int,
    batch_gather_seconds: float,
    reid_refresh_seconds: float,
) -> None:
    round_robin_cursor = 0
    predict_arguments = {
        "conf": detector_low_confidence,
        "imgsz": image_size,
        "device": DEVICE,
        "half": USE_HALF,
        "max_det": MAX_DETECTIONS_PER_CAMERA,
        "classes": [PERSON_CLASS_ID],
        "verbose": False,
    }

    while not stop_event.is_set():
        batch_channels: list[int] = []
        batch_packets: list[FramePacket] = []
        gather_deadline = perf_counter() + batch_gather_seconds

        # Fair round-robin scheduling: take at most one queued frame from each
        # channel per detector call, then rotate the starting channel. This
        # avoids ten-camera mega-batches delaying every view and prevents a busy
        # channel from starving the others.
        while len(batch_packets) < detector_batch_size:
            added = False
            ordered_channels = (
                CHANNELS[round_robin_cursor:] + CHANNELS[:round_robin_cursor]
            )
            selected_last_index: Optional[int] = None
            for channel in ordered_channels:
                if channel in batch_channels:
                    continue
                packet = channel_states[channel].get_next_frame()
                if packet is None:
                    continue
                batch_channels.append(channel)
                batch_packets.append(packet)
                selected_last_index = CHANNELS.index(channel)
                added = True
                if len(batch_packets) >= detector_batch_size:
                    break

            if selected_last_index is not None:
                round_robin_cursor = (selected_last_index + 1) % len(CHANNELS)
            if len(batch_packets) >= detector_batch_size:
                break
            if perf_counter() >= gather_deadline:
                break
            if not added:
                stop_event.wait(0.0005)

        if not batch_packets:
            stop_event.wait(0.001)
            continue

        inference_start = perf_counter()
        images = [packet.image for packet in batch_packets]
        try:
            with torch.inference_mode():
                results = detector.predict(source=images, **predict_arguments)
        except Exception as error:
            print(f"[DETECTOR ERROR] {error}")
            stop_event.wait(0.05)
            continue

        packets_by_channel = {
            channel: packet
            for channel, packet in zip(batch_channels, batch_packets)
        }
        detections_by_channel = {
            channel: parse_pose_person_detections(result, new_track_confidence)
            for channel, result in zip(batch_channels, results)
        }
        reid_now = perf_counter()
        try:
            embedded_count, reused_reid_count = assign_batch_reid_embeddings(
                packets_by_channel,
                detections_by_channel,
                trackers,
                embedder,
                reid_now,
                reid_refresh_seconds,
            )
        except Exception as error:
            print(f"[REID ERROR] {error}")
            stop_event.wait(0.05)
            continue

        inference_ms = (perf_counter() - inference_start) * 1000.0
        now = perf_counter()
        frame_sizes: dict[int, tuple[int, int]] = {}

        tracks_for_memory_update: list[tuple[int, LocalPersonTrack]] = []

        # Stage 1: update every local tracker and make provisional assignment
        # decisions. Identity memory is intentionally not updated yet.
        for channel in batch_channels:
            packet = packets_by_channel[channel]
            frame_height, frame_width = packet.image.shape[:2]
            frame_sizes[channel] = (frame_width, frame_height)
            tracker = trackers[channel]
            _, ended_tracks, recovery_events = tracker.update(
                detections_by_channel[channel],
                frame_width,
                frame_height,
                now,
            )

            for recovery in recovery_events:
                recovered_id = (
                    None
                    if recovery.track.global_id is None
                    else registry.resolve(recovery.track.global_id)
                )
                if recovery.track.global_id is not None:
                    recovery.track.assignment_source = (
                        "retired_recovery"
                        if recovery.reason == "retired"
                        else "secondary_recovery"
                    )
                    recovery.track.assignment_similarity = recovery.score
                    recovery.track.assignment_last_confirmed_at = now
                event_logger.log(
                    "LOCAL_TRACK_RECOVERED",
                    recovered_id,
                    channel,
                    recovery.track.local_id,
                    best_similarity=recovery.score,
                    quality=recovery.track.mean_quality,
                    confidence=recovery.track.confidence,
                    details=recovery.reason,
                )

            for ended_track in ended_tracks:
                if ended_track.confirmed:
                    event_logger.log(
                        "TRACK_LOST",
                        None if ended_track.global_id is None else registry.resolve(ended_track.global_id),
                        channel,
                        ended_track.local_id,
                        quality=ended_track.mean_quality,
                        confidence=ended_track.confidence,
                    )
                    registry.mark_track_lost(channel, ended_track)

            for track in tracker.visible_tracks():
                if not track.confirmed:
                    continue
                previous_state = track.assignment_state
                previous_id = track.global_id
                assignment = registry.assign_or_defer(
                    track, channel, now, tracker
                )
                if assignment.decision in {
                    "recognized",
                    "stable_track_recognized",
                    "same_camera_reidentified",
                    "spatial_recovery",
                    "identity_replaced",
                } and (previous_id is None or assignment.decision == "identity_replaced"):
                    event_logger.log(
                        "PERSON_RECOGNIZED"
                        if assignment.decision != "identity_replaced"
                        else "IDENTITY_REPLACED",
                        assignment.person_id,
                        channel,
                        track.local_id,
                        best_similarity=assignment.best_similarity,
                        second_similarity=assignment.second_similarity,
                        margin=assignment.margin,
                        quality=track.mean_quality,
                        confidence=track.confidence,
                        details=assignment.decision,
                    )
                elif assignment.decision in {
                    "new_provisional",
                    "tracking_only_provisional",
                } and previous_id is None:
                    event_logger.log(
                        "PERSON_CREATED_PROVISIONAL",
                        assignment.person_id,
                        channel,
                        track.local_id,
                        best_similarity=assignment.best_similarity,
                        second_similarity=assignment.second_similarity,
                        margin=assignment.margin,
                        quality=track.mean_quality,
                        confidence=track.confidence,
                        details=assignment.decision,
                    )
                elif assignment.decision in {
                    "ambiguous",
                    "ambiguous_timeout",
                    "spatially_blocked",
                    "collecting",
                    "collecting_low_quality",
                    "detached_quarantine",
                    "duplicate_suppressed",
                } and previous_state != assignment.decision:
                    event_logger.log(
                        "ASSIGNMENT_DEFERRED",
                        None,
                        channel,
                        track.local_id,
                        best_similarity=assignment.best_similarity,
                        second_similarity=assignment.second_similarity,
                        margin=assignment.margin,
                        quality=track.mean_quality,
                        confidence=track.confidence,
                        details=assignment.decision,
                    )
                if track.global_id is not None:
                    tracks_for_memory_update.append((channel, track))

        registry.prune_active_references(now)

        for channel in CHANNELS:
            if channel in frame_sizes:
                continue
            snapshot = channel_states[channel].snapshot()
            image = snapshot.processed_frame if snapshot.processed_frame is not None else snapshot.frame
            if image is not None:
                frame_sizes[channel] = (image.shape[1], image.shape[0])

        # Stage 2: solve physical contradictions before any newly assigned edge
        # is allowed to update long-term ReID memory.
        registry.resolve_active_identity_conflicts(
            trackers, now, event_logger
        )
        registry.update_cannot_links(trackers, frame_sizes, now)
        cross_matcher.update_zone_occupancy(trackers, frame_sizes, zone_config)

        # Stage 3: only surviving assignment edges may contribute prototypes.
        for channel, track in tracks_for_memory_update:
            if track.global_id is None or track.misses != 0:
                continue
            bank_result = registry.observe_track(track, channel, now)
            if (
                bank_result.startswith("candidate")
                or bank_result.startswith("seeded_")
                or "promoted=" in bank_result
            ):
                event_logger.log(
                    "BANK_UPDATE",
                    registry.resolve(track.global_id),
                    channel,
                    track.local_id,
                    quality=track.mean_quality,
                    confidence=track.confidence,
                    details=bank_result,
                )

            (
                window_merged,
                canonical_id,
                absorbed_id,
                merge_similarity,
                merge_margin,
                merge_support,
                _merge_reason,
            ) = registry.try_window_bank_merge(
                track, channel, trackers, now
            )
            if window_merged and canonical_id is not None:
                event_logger.log(
                    "WINDOW_BANK_MERGE",
                    canonical_id,
                    channel,
                    track.local_id,
                    other_person_id=absorbed_id,
                    best_similarity=merge_similarity,
                    margin=merge_margin,
                    quality=track.mean_quality,
                    confidence=track.confidence,
                    details=f"support={merge_support}",
                )

        # Active cross-camera merging is permitted only for camera pairs listed
        # in SIMULTANEOUS_VISIBILITY. General non-overlap handover remains a
        # sequential gallery-recognition problem.
        cross_matcher.match(trackers, registry, zone_config, now, event_logger)
        registry.try_provisional_merges(trackers, now, event_logger)
        registry.resolve_active_identity_conflicts(
            trackers, now, event_logger
        )

        for channel in batch_channels:
            packet = packets_by_channel[channel]
            tracker = trackers[channel]
            annotated = draw_channel_result(
                packet.image,
                channel,
                tracker,
                registry,
                zone_config,
                inference_ms,
            )
            cv2.putText(
                annotated,
                f"ReID new: {embedded_count} reused: {reused_reid_count} | queued low-latency",
                (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            channel_states[channel].set_processed(
                annotated,
                packet.frame_id,
                len(tracker.visible_tracks()),
                len(tracker.confirmed_tracks()),
                inference_ms,
            )



def normalized_track_speed(
    track: LocalPersonTrack,
    frame_width: int,
    frame_height: int,
) -> float:
    diagonal = max(1.0, math.hypot(frame_width, frame_height))
    return math.hypot(track.velocity[0], track.velocity[1]) / diagonal


def reid_refresh_interval_for_track(
    track: LocalPersonTrack,
    frame_width: int,
    frame_height: int,
    assigned_refresh_seconds: float,
) -> float:
    if track.sample_count == 0 or track.global_id is None:
        return REID_UNASSIGNED_REFRESH_SECONDS
    if track.assignment_state in {
        "ambiguous",
        "ambiguous_timeout",
        "collecting",
        "collecting_low_quality",
        "detached_quarantine",
        "duplicate_suppressed",
        "same_camera_reacquired",
    }:
        return REID_AMBIGUOUS_REFRESH_SECONDS
    if (
        normalized_track_speed(track, frame_width, frame_height)
        >= REID_FAST_MOTION_NORMALIZED_SPEED
    ):
        return REID_FAST_MOTION_REFRESH_SECONDS
    return assigned_refresh_seconds


def submit_reid_tasks_for_channel(
    packet: FramePacket,
    channel: int,
    detections: list[Detection],
    tracker: LocalPersonTracker,
    reid_pipeline: ReIDPipeline,
    now: float,
    assigned_refresh_seconds: float,
) -> tuple[int, int, int]:
    """Submit only identity-useful crops; never wait for OSNet here."""
    frame = packet.image
    frame_height, frame_width = frame.shape[:2]
    all_boxes = [detection.box for detection in detections]
    submitted = 0
    reused = 0
    rejected = 0

    for detection in detections:
        detection.quality = detection_quality(frame, detection, all_boxes)
        local_id = detection.assigned_local_id
        if local_id is None or detection.quality < REID_MIN_EXTRACTION_QUALITY:
            rejected += 1
            continue
        track = tracker.find_track(local_id)
        if track is None:
            rejected += 1
            continue
        track_key = (channel, local_id)
        refresh_interval = reid_refresh_interval_for_track(
            track,
            frame_width,
            frame_height,
            assigned_refresh_seconds,
        )
        if now - track.last_sample_at < refresh_interval:
            reused += 1
            continue
        if reid_pipeline.is_pending(track_key):
            reused += 1
            continue
        crop = extract_reid_crop(frame, detection.box)
        if crop is None:
            rejected += 1
            continue
        if reid_pipeline.submit(
            ReIDTask(
                channel=channel,
                local_id=local_id,
                frame_id=packet.frame_id,
                captured_at=packet.captured_at,
                quality=detection.quality,
                crop=crop,
            )
        ):
            submitted += 1
        else:
            rejected += 1
    return submitted, reused, rejected


def select_motion_priority_batch(
    channel_states: dict[int, ChannelState],
    trackers: dict[int, LocalPersonTracker],
    detector_batch_size: int,
    now: float,
    idle_scan_interval_seconds: float,
    tracked_idle_scan_interval_seconds: float,
    active_min_interval_seconds: float,
    candidate_channels: Optional[list[int]] = None,
) -> list[tuple[int, FramePacket]]:
    candidates: list[tuple[float, int]] = []
    scheduling_channels = CHANNELS if candidate_channels is None else candidate_channels
    for channel in scheduling_channels:
        pending, motion_score, motion_active, last_scheduled, latest_at = (
            channel_states[channel].scheduling_info(now)
        )
        if pending <= 0:
            continue
        tracker = trackers[channel]
        has_live_track = bool(tracker.tracks)
        elapsed = now - last_scheduled
        if motion_active:
            minimum_interval = active_min_interval_seconds
        elif has_live_track:
            minimum_interval = tracked_idle_scan_interval_seconds
        else:
            minimum_interval = idle_scan_interval_seconds
        if elapsed < minimum_interval:
            continue

        # Tracked cameras rank first so a seated person remains continuously
        # observed. Motion wakes an otherwise idle camera. The elapsed and
        # frame-age terms preserve fairness and prevent starvation.
        priority = elapsed
        if has_live_track:
            priority += TRACK_PRIORITY_BONUS
        if motion_active:
            priority += MOTION_PRIORITY_BONUS
        priority += 1000.0 * motion_score
        priority += max(0.0, now - latest_at)
        candidates.append((priority, channel))

    candidates.sort(reverse=True)
    selected: list[tuple[int, FramePacket]] = []
    for _priority, channel in candidates[:detector_batch_size]:
        packet = channel_states[channel].get_latest_frame(now)
        if packet is not None:
            selected.append((channel, packet))
    return selected


def _single_detector_inference_worker(
    channel_states: dict[int, ChannelState],
    stop_event: threading.Event,
    detector: YOLO,
    reid_pipeline: ReIDPipeline,
    trackers: dict[int, LocalPersonTracker],
    registry: PersonRegistry,
    cross_matcher: CrossCameraMatcher,
    zone_config: HandoverZoneConfig,
    event_logger: EventLogger,
    image_size: int,
    new_track_confidence: float,
    detector_low_confidence: float,
    detector_batch_size: int,
    batch_gather_seconds: float,
    idle_scan_interval_seconds: float,
    tracked_idle_scan_interval_seconds: float,
    active_min_interval_seconds: float,
    assigned_reid_refresh_seconds: float,
) -> None:
    predict_arguments = {
        "conf": detector_low_confidence,
        "imgsz": image_size,
        "device": DEVICE,
        "half": USE_HALF,
        "max_det": MAX_DETECTIONS_PER_CAMERA,
        "classes": [PERSON_CLASS_ID],
        "verbose": False,
    }

    while not stop_event.is_set():
        loop_now = perf_counter()
        reid_pipeline.drain_results(trackers, loop_now)
        selected = select_motion_priority_batch(
            channel_states,
            trackers,
            detector_batch_size,
            loop_now,
            idle_scan_interval_seconds,
            tracked_idle_scan_interval_seconds,
            active_min_interval_seconds,
        )

        # Give newly arriving active frames a very short chance to join the GPU
        # batch. We never wait for idle cameras merely to fill the batch.
        gather_deadline = perf_counter() + batch_gather_seconds
        already_selected = {channel for channel, _packet in selected}
        while len(selected) < detector_batch_size and perf_counter() < gather_deadline:
            extra = select_motion_priority_batch(
                channel_states,
                trackers,
                detector_batch_size - len(selected),
                perf_counter(),
                idle_scan_interval_seconds,
                tracked_idle_scan_interval_seconds,
                active_min_interval_seconds,
            )
            for channel, packet in extra:
                if channel in already_selected:
                    continue
                already_selected.add(channel)
                selected.append((channel, packet))
                if len(selected) >= detector_batch_size:
                    break
            if len(selected) < detector_batch_size:
                stop_event.wait(0.0005)

        if not selected:
            stop_event.wait(0.001)
            continue

        batch_channels = [channel for channel, _packet in selected]
        batch_packets = [packet for _channel, packet in selected]
        inference_start = perf_counter()
        images = [packet.image for packet in batch_packets]
        try:
            with torch.inference_mode():
                results = detector.predict(source=images, **predict_arguments)
        except Exception as error:
            print(f"[DETECTOR ERROR] {error}")
            stop_event.wait(0.05)
            continue

        detector_ms = (perf_counter() - inference_start) * 1000.0
        packets_by_channel = {
            channel: packet
            for channel, packet in zip(batch_channels, batch_packets)
        }
        detections_by_channel = {
            channel: parse_pose_person_detections(result, new_track_confidence)
            for channel, result in zip(batch_channels, results)
        }
        now = perf_counter()
        frame_sizes: dict[int, tuple[int, int]] = {}
        tracks_for_memory_update: list[tuple[int, LocalPersonTrack]] = []
        total_reid_submitted = 0
        total_reid_reused = 0
        total_reid_rejected = 0

        # Stage 1: update every local tracker and make provisional assignment
        # decisions. Identity memory is intentionally not updated yet.
        for channel in batch_channels:
            packet = packets_by_channel[channel]
            frame_height, frame_width = packet.image.shape[:2]
            frame_sizes[channel] = (frame_width, frame_height)
            tracker = trackers[channel]
            _, ended_tracks, recovery_events = tracker.update(
                detections_by_channel[channel],
                frame_width,
                frame_height,
                now,
            )

            submitted, reused, rejected = submit_reid_tasks_for_channel(
                packet,
                channel,
                detections_by_channel[channel],
                tracker,
                reid_pipeline,
                now,
                assigned_reid_refresh_seconds,
            )
            total_reid_submitted += submitted
            total_reid_reused += reused
            total_reid_rejected += rejected

            for recovery in recovery_events:
                recovered_id = (
                    None
                    if recovery.track.global_id is None
                    else registry.resolve(recovery.track.global_id)
                )
                if recovery.track.global_id is not None:
                    recovery.track.assignment_source = (
                        "retired_recovery"
                        if recovery.reason == "retired"
                        else "secondary_recovery"
                    )
                    recovery.track.assignment_similarity = recovery.score
                    recovery.track.assignment_last_confirmed_at = now
                event_logger.log(
                    "LOCAL_TRACK_RECOVERED",
                    recovered_id,
                    channel,
                    recovery.track.local_id,
                    best_similarity=recovery.score,
                    quality=recovery.track.mean_quality,
                    confidence=recovery.track.confidence,
                    details=recovery.reason,
                )

            for ended_track in ended_tracks:
                if ended_track.confirmed:
                    event_logger.log(
                        "TRACK_LOST",
                        None if ended_track.global_id is None else registry.resolve(ended_track.global_id),
                        channel,
                        ended_track.local_id,
                        quality=ended_track.mean_quality,
                        confidence=ended_track.confidence,
                    )
                    registry.mark_track_lost(channel, ended_track)

            for track in tracker.visible_tracks():
                if not track.confirmed:
                    continue
                previous_state = track.assignment_state
                previous_id = track.global_id
                assignment = registry.assign_or_defer(
                    track, channel, now, tracker
                )
                if assignment.decision in {
                    "recognized",
                    "stable_track_recognized",
                    "same_camera_reidentified",
                    "spatial_recovery",
                    "identity_replaced",
                } and (previous_id is None or assignment.decision == "identity_replaced"):
                    event_logger.log(
                        "PERSON_RECOGNIZED"
                        if assignment.decision != "identity_replaced"
                        else "IDENTITY_REPLACED",
                        assignment.person_id,
                        channel,
                        track.local_id,
                        best_similarity=assignment.best_similarity,
                        second_similarity=assignment.second_similarity,
                        margin=assignment.margin,
                        quality=track.mean_quality,
                        confidence=track.confidence,
                        details=assignment.decision,
                    )
                elif assignment.decision in {
                    "new_provisional",
                    "tracking_only_provisional",
                } and previous_id is None:
                    event_logger.log(
                        "PERSON_CREATED_PROVISIONAL",
                        assignment.person_id,
                        channel,
                        track.local_id,
                        best_similarity=assignment.best_similarity,
                        second_similarity=assignment.second_similarity,
                        margin=assignment.margin,
                        quality=track.mean_quality,
                        confidence=track.confidence,
                        details=assignment.decision,
                    )
                elif assignment.decision in {
                    "ambiguous",
                    "ambiguous_timeout",
                    "spatially_blocked",
                    "collecting",
                    "collecting_low_quality",
                    "detached_quarantine",
                    "duplicate_suppressed",
                } and previous_state != assignment.decision:
                    event_logger.log(
                        "ASSIGNMENT_DEFERRED",
                        None,
                        channel,
                        track.local_id,
                        best_similarity=assignment.best_similarity,
                        second_similarity=assignment.second_similarity,
                        margin=assignment.margin,
                        quality=track.mean_quality,
                        confidence=track.confidence,
                        details=assignment.decision,
                    )
                if track.global_id is not None:
                    tracks_for_memory_update.append((channel, track))

        registry.prune_active_references(now)

        for channel in CHANNELS:
            if channel in frame_sizes:
                continue
            snapshot = channel_states[channel].snapshot()
            image = snapshot.processed_frame if snapshot.processed_frame is not None else snapshot.frame
            if image is not None:
                frame_sizes[channel] = (image.shape[1], image.shape[0])

        # Stage 2: solve physical contradictions before any newly assigned edge
        # is allowed to update long-term ReID memory.
        registry.resolve_active_identity_conflicts(
            trackers, now, event_logger
        )
        registry.update_cannot_links(trackers, frame_sizes, now)
        cross_matcher.update_zone_occupancy(trackers, frame_sizes, zone_config)

        # Stage 3: only surviving assignment edges may contribute prototypes.
        for channel, track in tracks_for_memory_update:
            if track.global_id is None or track.misses != 0:
                continue
            bank_result = registry.observe_track(track, channel, now)
            if (
                bank_result.startswith("candidate")
                or bank_result.startswith("seeded_")
                or "promoted=" in bank_result
            ):
                event_logger.log(
                    "BANK_UPDATE",
                    registry.resolve(track.global_id),
                    channel,
                    track.local_id,
                    quality=track.mean_quality,
                    confidence=track.confidence,
                    details=bank_result,
                )

            (
                window_merged,
                canonical_id,
                absorbed_id,
                merge_similarity,
                merge_margin,
                merge_support,
                _merge_reason,
            ) = registry.try_window_bank_merge(
                track, channel, trackers, now
            )
            if window_merged and canonical_id is not None:
                event_logger.log(
                    "WINDOW_BANK_MERGE",
                    canonical_id,
                    channel,
                    track.local_id,
                    other_person_id=absorbed_id,
                    best_similarity=merge_similarity,
                    margin=merge_margin,
                    quality=track.mean_quality,
                    confidence=track.confidence,
                    details=f"support={merge_support}",
                )

        # Active cross-camera merging is permitted only for camera pairs listed
        # in SIMULTANEOUS_VISIBILITY. General non-overlap handover remains a
        # sequential gallery-recognition problem.
        cross_matcher.match(trackers, registry, zone_config, now, event_logger)
        registry.try_provisional_merges(trackers, now, event_logger)
        registry.resolve_active_identity_conflicts(
            trackers, now, event_logger
        )

        reid_snapshot = reid_pipeline.snapshot()
        for channel in batch_channels:
            packet = packets_by_channel[channel]
            tracker = trackers[channel]
            annotated = draw_channel_result(
                packet.image,
                channel,
                tracker,
                registry,
                zone_config,
                detector_ms,
            )
            cv2.putText(
                annotated,
                (
                    f"ReID submit:{total_reid_submitted} reuse:{total_reid_reused} "
                    f"q:{reid_snapshot.queued} pending:{reid_snapshot.pending}"
                ),
                (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            channel_states[channel].set_processed(
                annotated,
                packet.frame_id,
                len(tracker.visible_tracks()),
                len(tracker.confirmed_tracks()),
                detector_ms,
            )



# =============================================================================
# Concurrent YOLO worker pool and single-writer coordinator
# =============================================================================


def partition_channels_for_workers(
    channels: list[int],
    worker_count: int,
) -> list[list[int]]:
    """Create balanced, stable camera groups for detector workers."""
    worker_count = max(1, min(int(worker_count), len(channels)))
    base_size, remainder = divmod(len(channels), worker_count)
    groups: list[list[int]] = []
    cursor = 0
    for worker_id in range(worker_count):
        group_size = base_size + (1 if worker_id < remainder else 0)
        groups.append(channels[cursor:cursor + group_size])
        cursor += group_size
    return groups


class DetectorWorkerPool:
    """Thread-safe pool of independent Ultralytics YOLO Pose model instances.

    A worker owns its model, task queue, and optional CUDA stream. Worker
    threads never touch trackers or registry state; they only convert pose-model
    person boxes into plain CPU-side Detection objects and publish a result message.
    """

    def __init__(
        self,
        model_path: str,
        worker_count: int,
        worker_batch_size: int,
        image_size: int,
        new_track_confidence: float,
        detector_low_confidence: float,
        helmet_model_path: Optional[Path] = None,
        hats_step: bool = True,
        symbol_model_path: Optional[Path] = None,
        secondary_inference_mode: str = "checkpoint",
        helmet_static_engines: Optional[dict[int, Path]] = None,
        symbol_static_engines: Optional[dict[int, Path]] = None,
        symbol_preprocessing: str = "clahe",
        symbol_confidence: float = SYMBOL_CONFIDENCE,
        result_queue_size: int = DETECTOR_RESULT_QUEUE_SIZE,
        use_explicit_cuda_streams: bool = DETECTOR_USE_EXPLICIT_CUDA_STREAMS,
    ) -> None:
        self.model_path = model_path
        self.worker_count = max(1, min(int(worker_count), len(CHANNELS)))
        self.worker_batch_size = max(1, int(worker_batch_size))
        self.image_size = int(image_size)
        self.new_track_confidence = float(new_track_confidence)
        self.helmet_model_path = (
            None if helmet_model_path is None else Path(helmet_model_path)
        )
        self.hats_step = bool(hats_step)
        self.symbol_model_path = (
            None if symbol_model_path is None else Path(symbol_model_path)
        )
        self.secondary_inference_mode = str(secondary_inference_mode)
        if self.secondary_inference_mode not in {"checkpoint", "static"}:
            raise ValueError(
                "secondary_inference_mode must be 'checkpoint' or 'static'"
            )
        self.helmet_static_engines = dict(helmet_static_engines or {})
        self.symbol_static_engines = dict(symbol_static_engines or {})
        self.symbol_preprocessing = str(symbol_preprocessing)
        self.symbol_confidence = float(symbol_confidence)
        self.use_explicit_cuda_streams = bool(
            use_explicit_cuda_streams and torch.cuda.is_available()
        )
        self.channel_groups = partition_channels_for_workers(
            list(CHANNELS), self.worker_count
        )
        self.predict_arguments = {
            "conf": float(detector_low_confidence),
            "imgsz": self.image_size,
            "device": DEVICE,
            "half": USE_HALF,
            "max_det": MAX_DETECTIONS_PER_CAMERA,
            "classes": [PERSON_CLASS_ID],
            "verbose": False,
        }
        self.helmet_predict_arguments = {
            "conf": HELMET_CONFIDENCE,
            "imgsz": HELMET_IMAGE_SIZE,
            "device": DEVICE,
            "half": USE_HALF,
            "max_det": HELMET_MAX_DETECTIONS_PER_PERSON,
            "verbose": False,
        }
        self.symbol_predict_arguments = {
            "conf": self.symbol_confidence,
            "imgsz": SYMBOL_IMAGE_SIZE,
            "device": DEVICE,
            "half": USE_HALF,
            "max_det": SYMBOL_MAX_DETECTIONS_PER_HELMET,
            "verbose": False,
        }
        self.task_queues: list[queue.Queue[DetectorBatchTask]] = [
            queue.Queue(maxsize=1) for _ in range(self.worker_count)
        ]
        self.result_queue: queue.Queue[DetectorBatchResult] = queue.Queue(
            maxsize=max(self.worker_count * 2, int(result_queue_size))
        )
        self.state_lock = threading.Lock()
        self.model_init_lock = threading.Lock()
        self.ready = [False] * self.worker_count
        self.busy = [False] * self.worker_count
        self.failed = [False] * self.worker_count
        self.completed_batches = [0] * self.worker_count
        self.completed_frames = [0] * self.worker_count
        self.total_batch_ms = [0.0] * self.worker_count
        self.last_batch_size = [0] * self.worker_count
        self.last_batch_ms = [0.0] * self.worker_count
        self.error_count = [0] * self.worker_count
        self.threads: list[threading.Thread] = []

    def start(self, stop_event: threading.Event) -> None:
        if self.threads:
            return
        for worker_id in range(self.worker_count):
            thread = threading.Thread(
                target=self._worker,
                args=(worker_id, stop_event),
                name=f"YOLOWorker-{worker_id}",
                daemon=True,
            )
            self.threads.append(thread)
            thread.start()

    def join(self, timeout_per_worker: float = 4.0) -> None:
        for thread in self.threads:
            thread.join(timeout=timeout_per_worker)

    def channels_for_worker(self, worker_id: int) -> list[int]:
        return list(self.channel_groups[worker_id])

    def is_available(self, worker_id: int) -> bool:
        with self.state_lock:
            return (
                self.ready[worker_id]
                and not self.failed[worker_id]
                and not self.busy[worker_id]
            )

    def submit(
        self,
        worker_id: int,
        selected: list[tuple[int, FramePacket]],
    ) -> bool:
        if not selected:
            return False
        with self.state_lock:
            if (
                not self.ready[worker_id]
                or self.failed[worker_id]
                or self.busy[worker_id]
            ):
                return False
            self.busy[worker_id] = True
        task = DetectorBatchTask(
            worker_id=worker_id,
            channels=tuple(channel for channel, _packet in selected),
            packets=tuple(packet for _channel, packet in selected),
            submitted_at=perf_counter(),
            reset_generation=FULL_RESET_CONTROLLER.current(),
        )
        try:
            self.task_queues[worker_id].put_nowait(task)
            return True
        except queue.Full:
            with self.state_lock:
                self.busy[worker_id] = False
            return False

    def drain_results(self, maximum: int = 64) -> list[DetectorBatchResult]:
        results: list[DetectorBatchResult] = []
        for _ in range(maximum):
            try:
                result = self.result_queue.get_nowait()
            except queue.Empty:
                break
            with self.state_lock:
                self.busy[result.worker_id] = False
            results.append(result)
            self.result_queue.task_done()
        return results

    def reset_runtime(self) -> None:
        """Reset diagnostics without stranding detector workers as busy.

        Completed results must remain in ``result_queue`` so ``drain_results``
        can release each worker's busy flag, even when the result belongs to an
        older reset generation.  Pending-but-not-started tasks are removed and
        their workers are released explicitly.  In-flight model calls are left
        alone and release themselves when their stale result is drained.
        """
        released_workers: set[int] = set()
        for task_queue in self.task_queues:
            while True:
                try:
                    task = task_queue.get_nowait()
                except queue.Empty:
                    break
                released_workers.add(int(task.worker_id))
                task_queue.task_done()
        with self.state_lock:
            for worker_id in released_workers:
                self.busy[worker_id] = False
            self.completed_batches = [0] * self.worker_count
            self.completed_frames = [0] * self.worker_count
            self.total_batch_ms = [0.0] * self.worker_count
            self.last_batch_size = [0] * self.worker_count
            self.last_batch_ms = [0.0] * self.worker_count
            self.error_count = [0] * self.worker_count

    def snapshots(self) -> list[DetectorWorkerSnapshot]:
        with self.state_lock:
            output: list[DetectorWorkerSnapshot] = []
            for worker_id in range(self.worker_count):
                completed = self.completed_batches[worker_id]
                output.append(
                    DetectorWorkerSnapshot(
                        worker_id=worker_id,
                        channels=tuple(self.channel_groups[worker_id]),
                        ready=self.ready[worker_id],
                        busy=self.busy[worker_id],
                        failed=self.failed[worker_id],
                        completed_batches=completed,
                        completed_frames=self.completed_frames[worker_id],
                        last_batch_size=self.last_batch_size[worker_id],
                        last_batch_ms=self.last_batch_ms[worker_id],
                        average_batch_ms=(
                            self.total_batch_ms[worker_id] / completed
                            if completed > 0 else 0.0
                        ),
                        error_count=self.error_count[worker_id],
                    )
                )
            return output

    def _publish_result(
        self,
        result: DetectorBatchResult,
        stop_event: threading.Event,
    ) -> None:
        while not stop_event.is_set():
            try:
                self.result_queue.put(result, timeout=0.05)
                return
            except queue.Full:
                continue
        # Let the coordinator release the worker even during shutdown.
        try:
            self.result_queue.put_nowait(result)
        except queue.Full:
            with self.state_lock:
                self.busy[result.worker_id] = False

    def _worker(self, worker_id: int, stop_event: threading.Event) -> None:
        detector: Optional[YOLO] = None
        helmet_detector: Optional[YOLO | StaticEngineBank] = None
        symbol_detector: Optional[YOLO | StaticEngineBank] = None
        symbol_clahe: Optional[cv2.CLAHE] = None
        cuda_stream: Optional[torch.cuda.Stream] = None
        try:
            # Model construction is serialized to reduce startup-time disk and
            # CUDA allocator contention while still keeping one model instance
            # permanently owned by each inference thread.
            with self.model_init_lock:
                if torch.cuda.is_available() and isinstance(DEVICE, int):
                    torch.cuda.set_device(DEVICE)
                detector = YOLO(self.model_path, task="pose")
                if HELMET_REID:
                    if self.secondary_inference_mode == "static":
                        if self.hats_step:
                            helmet_detector = StaticEngineBank(
                                self.helmet_static_engines,
                                task_name=f"helmet worker {worker_id}",
                            )
                        if self.symbol_static_engines:
                            symbol_detector = StaticEngineBank(
                                self.symbol_static_engines,
                                task_name=f"symbol worker {worker_id}",
                            )
                    else:
                        if self.hats_step:
                            if self.helmet_model_path is None:
                                raise FileNotFoundError(
                                    "Helmet model path is required when hats-step is enabled"
                                )
                            if not self.helmet_model_path.is_file():
                                raise FileNotFoundError(
                                    f"Helmet model not found: {self.helmet_model_path}"
                                )
                            helmet_detector = YOLO(
                                str(self.helmet_model_path),
                                task="detect",
                            )
                        if self.symbol_model_path is not None:
                            if not self.symbol_model_path.is_file():
                                raise FileNotFoundError(
                                    f"Symbol model not found: {self.symbol_model_path}"
                                )
                            symbol_detector = YOLO(
                                str(self.symbol_model_path),
                                task="detect",
                            )

                    if symbol_detector is not None:
                        symbol_semantics = validate_symbol_model_classes(
                            detector_names(symbol_detector)
                        )
                        print(
                            f"[SYMBOL MODEL {worker_id}] semantics={symbol_semantics}"
                        )
                        if self.symbol_preprocessing == "clahe":
                            symbol_clahe = cv2.createCLAHE(
                                clipLimit=SYMBOL_CLAHE_CLIP_LIMIT,
                                tileGridSize=SYMBOL_CLAHE_GRID_SIZE,
                            )
                if self.use_explicit_cuda_streams:
                    cuda_stream = torch.cuda.Stream(device=DEVICE)
            with self.state_lock:
                self.ready[worker_id] = True
            hat_mode = (
                "detector"
                if helmet_detector is not None
                else ("heuristic" if HELMET_REID and not self.hats_step else "off")
            )
            print(
                f"[YOLO POSE WORKER {worker_id}] ready channels="
                f"{self.channel_groups[worker_id]} stream="
                f"{'cuda' if cuda_stream is not None else 'default'} "
                f"helmet={hat_mode} "
                f"symbol={'on' if symbol_detector is not None else 'off'} "
                f"secondary_mode={self.secondary_inference_mode} "
                f"hat_batches={sorted(self.helmet_static_engines) if self.secondary_inference_mode == 'static' and self.hats_step else '-'} "
                f"symbol_batches={sorted(self.symbol_static_engines) if self.secondary_inference_mode == 'static' and symbol_detector is not None else '-'} "
                f"symbol_pre={self.symbol_preprocessing}"
            )
        except Exception as error:
            with self.state_lock:
                self.failed[worker_id] = True
                self.error_count[worker_id] += 1
            print(f"[YOLO POSE WORKER {worker_id} INIT ERROR] {error}")
            return

        while not stop_event.is_set() or not self.task_queues[worker_id].empty():
            try:
                task = self.task_queues[worker_id].get(timeout=0.05)
            except queue.Empty:
                continue

            started = perf_counter()
            detections_by_channel: dict[int, list[Detection]] = {}
            error_text: Optional[str] = None
            try:
                images = [packet.image for packet in task.packets]
                with torch.inference_mode():
                    if cuda_stream is not None:
                        with torch.cuda.stream(cuda_stream):
                            raw_results = detector.predict(
                                source=images,
                                **self.predict_arguments,
                            )
                            parsed = [
                                parse_pose_person_detections(
                                    result, self.new_track_confidence
                                )
                                for result in raw_results
                            ]
                            detections_by_channel = {
                                channel: detections
                                for channel, detections in zip(task.channels, parsed)
                            }
                            if HELMET_REID:
                                if helmet_detector is not None:
                                    apply_helmet_detector_to_pose_crops(
                                        helmet_detector,
                                        task.channels,
                                        task.packets,
                                        detections_by_channel,
                                        self.helmet_predict_arguments,
                                    )
                                else:
                                    apply_heuristic_hat_zones(detections_by_channel)
                                if symbol_detector is not None:
                                    apply_symbol_detector_to_helmet_crops(
                                        symbol_detector,
                                        task.channels,
                                        task.packets,
                                        detections_by_channel,
                                        self.symbol_predict_arguments,
                                        self.symbol_preprocessing,
                                        symbol_clahe,
                                    )
                        # Synchronize only this worker's stream. Other workers
                        # may continue submitting work on their own streams.
                        cuda_stream.synchronize()
                    else:
                        raw_results = detector.predict(
                            source=images,
                            **self.predict_arguments,
                        )
                        parsed = [
                            parse_pose_person_detections(
                                result, self.new_track_confidence
                            )
                            for result in raw_results
                        ]
                        detections_by_channel = {
                            channel: detections
                            for channel, detections in zip(task.channels, parsed)
                        }
                        if HELMET_REID:
                            if helmet_detector is not None:
                                apply_helmet_detector_to_pose_crops(
                                    helmet_detector,
                                    task.channels,
                                    task.packets,
                                    detections_by_channel,
                                    self.helmet_predict_arguments,
                                )
                            else:
                                apply_heuristic_hat_zones(detections_by_channel)
                            if symbol_detector is not None:
                                apply_symbol_detector_to_helmet_crops(
                                    symbol_detector,
                                    task.channels,
                                    task.packets,
                                    detections_by_channel,
                                    self.symbol_predict_arguments,
                                    self.symbol_preprocessing,
                                    symbol_clahe,
                                )
            except Exception as error:
                error_text = str(error)
                print(f"[YOLO POSE WORKER {worker_id} ERROR] {error}")

            detector_ms = (perf_counter() - started) * 1000.0
            with self.state_lock:
                self.completed_batches[worker_id] += 1
                self.completed_frames[worker_id] += len(task.channels)
                self.total_batch_ms[worker_id] += detector_ms
                self.last_batch_size[worker_id] = len(task.channels)
                self.last_batch_ms[worker_id] = detector_ms
                if error_text is not None:
                    self.error_count[worker_id] += 1

            self._publish_result(
                DetectorBatchResult(
                    worker_id=worker_id,
                    channels=task.channels,
                    packets=task.packets,
                    detections_by_channel=detections_by_channel,
                    detector_ms=detector_ms,
                    finished_at=perf_counter(),
                    error=error_text,
                    reset_generation=task.reset_generation,
                ),
                stop_event,
            )
            self.task_queues[worker_id].task_done()


def process_helmet_detector_batch_result(
    detector_result: DetectorBatchResult,
    channel_states: dict[int, ChannelState],
    trackers: dict[int, LocalPersonTracker],
    registry: PersonRegistry,
    zone_config: HandoverZoneConfig,
    source_zone_config: SourceZoneConfig,
    event_logger: EventLogger,
) -> None:
    """Apply pose+helmet+symbol output and reconcile code-based identities."""
    if detector_result.error is not None:
        return

    fresh_pairs: list[tuple[int, FramePacket]] = []
    for channel, packet in zip(detector_result.channels, detector_result.packets):
        if packet.frame_id <= channel_states[channel].snapshot().processed_frame_id:
            continue
        fresh_pairs.append((channel, packet))
    if not fresh_pairs:
        return

    now = detector_result.finished_at
    for channel, packet in fresh_pairs:
        frame_height, frame_width = packet.image.shape[:2]
        tracker = trackers[channel]
        detections = detector_result.detections_by_channel.get(channel, [])
        _, ended_tracks, recovery_events = tracker.update(
            detections,
            frame_width,
            frame_height,
            now,
        )

        for guard_event in tracker.drain_identity_guard_events():
            registry.register_overlap_identity_guard(guard_event, now)
            if SECURITY_COORDINATOR is not None:
                SECURITY_COORDINATOR.invalidate_uncertain_local_track(
                    guard_event.channel, guard_event.local_id, now
                )
            if guard_event.kind == "overlap_entered":
                message = (
                    f"Channel {channel} L{guard_event.local_id} entered overlap "
                    f"ambiguity with {list(guard_event.peer_local_ids)}; "
                    "global identity and helmet evidence cleared"
                )
                event_name = "TRACK_OVERLAP_AMBIGUOUS"
            elif guard_event.kind == "overlap_cleared":
                message = (
                    f"Channel {channel} L{guard_event.local_id} separated from overlap; "
                    "collecting fresh helmet evidence"
                )
                event_name = "TRACK_OVERLAP_CLEARED"
            elif guard_event.kind == "identity_reconfirmed":
                message = (
                    f"Channel {channel} L{guard_event.local_id} rebuilt a stable "
                    "helmet identity after overlap"
                )
                event_name = "TRACK_IDENTITY_RECONFIRMED"
            else:
                message = (
                    f"Channel {channel} L{guard_event.local_id} was resurrected; "
                    "old identity discarded and fresh helmet confirmation required"
                )
                event_name = "TRACK_RETIRED_RECONFIRM"
            event_logger.log(
                event_name,
                guard_event.previous_person_id,
                channel,
                guard_event.local_id,
                details=(
                    f"peers={list(guard_event.peer_local_ids)};"
                    f"previous_code={guard_event.previous_helmet_code}"
                ),
            )
            emit_ui_event(
                "identity",
                message,
                channel=channel,
                local_id=guard_event.local_id,
                person_id=guard_event.previous_person_id,
                event_type=event_name,
                severity=("warning" if guard_event.kind != "identity_reconfirmed" else "info"),
                details={
                    "channel": channel,
                    "local_id": guard_event.local_id,
                    "peer_local_ids": list(guard_event.peer_local_ids),
                    "previous_person_id": guard_event.previous_person_id,
                    "previous_helmet_code": guard_event.previous_helmet_code,
                },
            )

        update_workstation_associations_for_channel(
            channel, tracker, frame_width, frame_height, registry, now
        )
        for track in tracker.visible_tracks():
            update_track_behavior(
                track,
                channel,
                source_zone_config,
                frame_width,
                frame_height,
                now,
                registry,
                event_logger,
            )
            if (
                track.helmet_code is not None
                and track.helmet_code_logged_revision < track.helmet_code_revision
            ):
                event_logger.log(
                    "HELMET_CODE_INFERRED",
                    None,
                    channel,
                    track.local_id,
                    confidence=track.helmet_code_confidence,
                    details=(
                        f"code={track.helmet_code} bits={track.helmet_code_bits}; "
                        f"{symbol_evidence_debug_text(track)}"
                    ),
                )
                track.helmet_code_logged_revision = track.helmet_code_revision

        for recovery in recovery_events:
            recovered_id = (
                None
                if recovery.track.global_id is None
                else registry.resolve(recovery.track.global_id)
            )
            event_logger.log(
                "LOCAL_TRACK_RECOVERED",
                recovered_id,
                channel,
                recovery.track.local_id,
                best_similarity=recovery.score,
                confidence=recovery.track.confidence,
                details=(
                    f"{recovery.reason};helmet_mode=1;"
                    f"code={recovery.track.helmet_code}"
                ),
            )

        for ended_track in ended_tracks:
            if not ended_track.confirmed:
                continue
            ended_person_id = (
                None
                if ended_track.global_id is None
                else registry.resolve(ended_track.global_id)
            )
            event_logger.log(
                "LOCAL_TRACK_LOST",
                ended_person_id,
                channel,
                ended_track.local_id,
                confidence=ended_track.confidence,
                details=(
                    f"helmet_mode=1;code={ended_track.helmet_code};"
                    f"bits={ended_track.helmet_code_bits}"
                ),
            )
            registry.mark_track_lost(channel, ended_track)

    # Resolve all currently visible code candidates together. This is what
    # prevents the same code from occupying two local tracks on one camera, or
    # two cameras not explicitly paired in SIMULTANEOUS_VISIBILITY.
    registry.reconcile_helmet_code_assignments(
        trackers,
        now,
        event_logger,
    )

    for channel, packet in fresh_pairs:
        tracker = trackers[channel]
        annotated = draw_channel_result(
            packet.image,
            channel,
            tracker,
            registry,
            zone_config,
            detector_result.detector_ms,
            source_zone_config,
        )
        if THIEF_EXIT_MONITOR is not None:
            THIEF_EXIT_MONITOR.process_channel(
                channel,
                tracker,
                registry,
                annotated,
                now,
                event_logger,
            )
        if runtime_debug_ui():
            helmet_count = sum(
                len(track.helmet_detections)
                for track in tracker.visible_tracks()
            )
            symbol_count = sum(
                len(helmet.symbol_detections)
                for track in tracker.visible_tracks()
                for helmet in track.helmet_detections
            )
            assigned_codes = sum(
                track.global_id is not None and track.helmet_code is not None
                for track in tracker.visible_tracks()
            )
            cv2.putText(
                annotated,
                (
                    f"W{detector_result.worker_id} code-ReID "
                    f"helmet:{helmet_count} symbol:{symbol_count} "
                    f"assigned:{assigned_codes} OSNet:off"
                ),
                (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
        channel_states[channel].set_processed(
            annotated,
            packet.frame_id,
            len(tracker.visible_tracks()),
            len(tracker.confirmed_tracks()),
            detector_result.detector_ms,
        )

def process_detector_batch_result(
    detector_result: DetectorBatchResult,
    channel_states: dict[int, ChannelState],
    reid_pipeline: ReIDPipeline,
    trackers: dict[int, LocalPersonTracker],
    registry: PersonRegistry,
    cross_matcher: CrossCameraMatcher,
    zone_config: HandoverZoneConfig,
    source_zone_config: SourceZoneConfig,
    event_logger: EventLogger,
    assigned_reid_refresh_seconds: float,
) -> None:
    """Apply one completed detector batch in the single coordinator thread."""
    if HELMET_REID:
        process_helmet_detector_batch_result(
            detector_result,
            channel_states,
            trackers,
            registry,
            zone_config,
            source_zone_config,
            event_logger,
        )
        return
    if detector_result.error is not None:
        return

    fresh_pairs: list[tuple[int, FramePacket]] = []
    for channel, packet in zip(detector_result.channels, detector_result.packets):
        if packet.frame_id <= channel_states[channel].snapshot().processed_frame_id:
            continue
        fresh_pairs.append((channel, packet))
    if not fresh_pairs:
        return

    batch_channels = [channel for channel, _packet in fresh_pairs]
    packets_by_channel = {
        channel: packet for channel, packet in fresh_pairs
    }
    detections_by_channel = {
        channel: detector_result.detections_by_channel.get(channel, [])
        for channel in batch_channels
    }
    detector_ms = detector_result.detector_ms
    now = perf_counter()
    frame_sizes: dict[int, tuple[int, int]] = {}
    tracks_for_memory_update: list[tuple[int, LocalPersonTrack]] = []
    total_reid_submitted = 0
    total_reid_reused = 0
    total_reid_rejected = 0

    # Stage 1: update every local tracker and make provisional assignment
    # decisions. Identity memory is intentionally not updated yet.
    for channel in batch_channels:
        packet = packets_by_channel[channel]
        frame_height, frame_width = packet.image.shape[:2]
        frame_sizes[channel] = (frame_width, frame_height)
        tracker = trackers[channel]
        _, ended_tracks, recovery_events = tracker.update(
            detections_by_channel[channel],
            frame_width,
            frame_height,
            now,
        )

        update_workstation_associations_for_channel(
            channel, tracker, frame_width, frame_height, registry, now
        )
        for visible_track in tracker.visible_tracks():
            update_track_behavior(
                visible_track,
                channel,
                source_zone_config,
                frame_width,
                frame_height,
                now,
                registry,
                event_logger,
            )

        submitted, reused, rejected = submit_reid_tasks_for_channel(
            packet,
            channel,
            detections_by_channel[channel],
            tracker,
            reid_pipeline,
            now,
            assigned_reid_refresh_seconds,
        )
        total_reid_submitted += submitted
        total_reid_reused += reused
        total_reid_rejected += rejected

        for recovery in recovery_events:
            recovered_id = (
                None
                if recovery.track.global_id is None
                else registry.resolve(recovery.track.global_id)
            )
            if recovery.track.global_id is not None:
                recovery.track.assignment_source = (
                    "retired_recovery"
                    if recovery.reason == "retired"
                    else "secondary_recovery"
                )
                recovery.track.assignment_similarity = recovery.score
                recovery.track.assignment_last_confirmed_at = now
            event_logger.log(
                "LOCAL_TRACK_RECOVERED",
                recovered_id,
                channel,
                recovery.track.local_id,
                best_similarity=recovery.score,
                quality=recovery.track.mean_quality,
                confidence=recovery.track.confidence,
                details=recovery.reason,
            )

        for ended_track in ended_tracks:
            if ended_track.confirmed:
                event_logger.log(
                    "TRACK_LOST",
                    None if ended_track.global_id is None else registry.resolve(ended_track.global_id),
                    channel,
                    ended_track.local_id,
                    quality=ended_track.mean_quality,
                    confidence=ended_track.confidence,
                )
                registry.mark_track_lost(channel, ended_track)

        for track in tracker.visible_tracks():
            if not track.confirmed:
                continue
            previous_state = track.assignment_state
            previous_id = track.global_id
            assignment = registry.assign_or_defer(
                track, channel, now, tracker
            )
            if assignment.decision in {
                "recognized",
                "stable_track_recognized",
                "same_camera_reidentified",
                "spatial_recovery",
                "identity_replaced",
            } and (previous_id is None or assignment.decision == "identity_replaced"):
                event_logger.log(
                    "PERSON_RECOGNIZED"
                    if assignment.decision != "identity_replaced"
                    else "IDENTITY_REPLACED",
                    assignment.person_id,
                    channel,
                    track.local_id,
                    best_similarity=assignment.best_similarity,
                    second_similarity=assignment.second_similarity,
                    margin=assignment.margin,
                    quality=track.mean_quality,
                    confidence=track.confidence,
                    details=assignment.decision,
                )
            elif assignment.decision in {
                "new_provisional",
                "tracking_only_provisional",
            } and previous_id is None:
                event_logger.log(
                    "PERSON_CREATED_PROVISIONAL",
                    assignment.person_id,
                    channel,
                    track.local_id,
                    best_similarity=assignment.best_similarity,
                    second_similarity=assignment.second_similarity,
                    margin=assignment.margin,
                    quality=track.mean_quality,
                    confidence=track.confidence,
                    details=assignment.decision,
                )
            elif assignment.decision in {
                "ambiguous",
                "ambiguous_timeout",
                "spatially_blocked",
                "collecting",
                "collecting_low_quality",
                "detached_quarantine",
                "duplicate_suppressed",
            } and previous_state != assignment.decision:
                event_logger.log(
                    "ASSIGNMENT_DEFERRED",
                    None,
                    channel,
                    track.local_id,
                    best_similarity=assignment.best_similarity,
                    second_similarity=assignment.second_similarity,
                    margin=assignment.margin,
                    quality=track.mean_quality,
                    confidence=track.confidence,
                    details=assignment.decision,
                )
            if track.global_id is not None:
                tracks_for_memory_update.append((channel, track))

    registry.prune_active_references(now)

    for channel in CHANNELS:
        if channel in frame_sizes:
            continue
        snapshot = channel_states[channel].snapshot()
        image = snapshot.processed_frame if snapshot.processed_frame is not None else snapshot.frame
        if image is not None:
            frame_sizes[channel] = (image.shape[1], image.shape[0])

    # Stage 2: solve physical contradictions before any newly assigned edge
    # is allowed to update long-term ReID memory.
    registry.resolve_active_identity_conflicts(
        trackers, now, event_logger
    )
    registry.update_cannot_links(trackers, frame_sizes, now)
    cross_matcher.update_zone_occupancy(trackers, frame_sizes, zone_config)

    # Stage 3: only surviving assignment edges may contribute prototypes.
    for channel, track in tracks_for_memory_update:
        if track.global_id is None or track.misses != 0:
            continue
        bank_result = registry.observe_track(track, channel, now)
        if (
            bank_result.startswith("candidate")
            or bank_result.startswith("seeded_")
            or "promoted=" in bank_result
        ):
            event_logger.log(
                "BANK_UPDATE",
                registry.resolve(track.global_id),
                channel,
                track.local_id,
                quality=track.mean_quality,
                confidence=track.confidence,
                details=bank_result,
            )

        (
            window_merged,
            canonical_id,
            absorbed_id,
            merge_similarity,
            merge_margin,
            merge_support,
            _merge_reason,
        ) = registry.try_window_bank_merge(
            track, channel, trackers, now
        )
        if window_merged and canonical_id is not None:
            event_logger.log(
                "WINDOW_BANK_MERGE",
                canonical_id,
                channel,
                track.local_id,
                other_person_id=absorbed_id,
                best_similarity=merge_similarity,
                margin=merge_margin,
                quality=track.mean_quality,
                confidence=track.confidence,
                details=f"support={merge_support}",
            )

    # Active cross-camera merging is permitted only for camera pairs listed
    # in SIMULTANEOUS_VISIBILITY. General non-overlap handover remains a
    # sequential gallery-recognition problem.
    cross_matcher.match(trackers, registry, zone_config, now, event_logger)
    registry.try_provisional_merges(trackers, now, event_logger)
    registry.resolve_active_identity_conflicts(
        trackers, now, event_logger
    )

    reid_snapshot = reid_pipeline.snapshot()
    for channel in batch_channels:
        packet = packets_by_channel[channel]
        tracker = trackers[channel]
        annotated = draw_channel_result(
            packet.image,
            channel,
            tracker,
            registry,
            zone_config,
            detector_ms,
            source_zone_config,
        )
        if THIEF_EXIT_MONITOR is not None:
            THIEF_EXIT_MONITOR.process_channel(
                channel,
                tracker,
                registry,
                annotated,
                now,
                event_logger,
            )
        if runtime_debug_ui():
            cv2.putText(
                annotated,
                (
                    f"W{detector_result.worker_id} "
                    f"ReID submit:{total_reid_submitted} "
                    f"reuse:{total_reid_reused} q:{reid_snapshot.queued} "
                    f"pending:{reid_snapshot.pending}"
                ),
                (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
        channel_states[channel].set_processed(
            annotated,
            packet.frame_id,
            len(tracker.visible_tracks()),
            len(tracker.confirmed_tracks()),
            detector_ms,
        )


def select_worker_batch(
    worker_id: int,
    detector_pool: DetectorWorkerPool,
    channel_states: dict[int, ChannelState],
    trackers: dict[int, LocalPersonTracker],
    detector_batch_size: int,
    batch_gather_seconds: float,
    idle_scan_interval_seconds: float,
    tracked_idle_scan_interval_seconds: float,
    active_min_interval_seconds: float,
    scheduler_mode: str,
    stop_event: threading.Event,
) -> list[tuple[int, FramePacket]]:
    worker_channels = detector_pool.channels_for_worker(worker_id)
    maximum = min(detector_batch_size, len(worker_channels))

    if scheduler_mode == "max":
        # No motion/track cadence gate: as soon as a worker is free, consume the
        # newest pending frame from each camera it owns. Sorting by newest capture
        # time only matters when one worker owns multiple channels.
        ready_channels: list[tuple[float, int]] = []
        now = perf_counter()
        for channel in worker_channels:
            pending, _motion_score, _motion_active, _last_scheduled, latest_at = (
                channel_states[channel].scheduling_info(now)
            )
            if pending > 0:
                ready_channels.append((latest_at, channel))
        ready_channels.sort(reverse=True)
        selected: list[tuple[int, FramePacket]] = []
        for _latest_at, channel in ready_channels[:maximum]:
            packet = channel_states[channel].get_latest_frame(now)
            if packet is not None:
                selected.append((channel, packet))
        return selected

    selected = select_motion_priority_batch(
        channel_states,
        trackers,
        maximum,
        perf_counter(),
        idle_scan_interval_seconds,
        tracked_idle_scan_interval_seconds,
        active_min_interval_seconds,
        candidate_channels=worker_channels,
    )

    # Give another camera assigned to this worker a very short opportunity to
    # join the call, without waiting for cameras owned by other workers.
    gather_deadline = perf_counter() + batch_gather_seconds
    selected_channels = {channel for channel, _packet in selected}
    while len(selected) < maximum and perf_counter() < gather_deadline:
        extra_candidates = [
            channel for channel in worker_channels
            if channel not in selected_channels
        ]
        extra = select_motion_priority_batch(
            channel_states,
            trackers,
            maximum - len(selected),
            perf_counter(),
            idle_scan_interval_seconds,
            tracked_idle_scan_interval_seconds,
            active_min_interval_seconds,
            candidate_channels=extra_candidates,
        )
        for channel, packet in extra:
            selected_channels.add(channel)
            selected.append((channel, packet))
        if len(selected) < maximum:
            stop_event.wait(0.0005)
    return selected


def inference_worker(
    channel_states: dict[int, ChannelState],
    stop_event: threading.Event,
    detector_pool: DetectorWorkerPool,
    reid_pipeline: ReIDPipeline,
    trackers: dict[int, LocalPersonTracker],
    registry: PersonRegistry,
    cross_matcher: CrossCameraMatcher,
    zone_config: HandoverZoneConfig,
    source_zone_config: SourceZoneConfig,
    event_logger: EventLogger,
    detector_batch_size: int,
    batch_gather_seconds: float,
    idle_scan_interval_seconds: float,
    tracked_idle_scan_interval_seconds: float,
    active_min_interval_seconds: float,
    scheduler_mode: str,
    assigned_reid_refresh_seconds: float,
) -> None:
    """Schedule independent YOLO workers and serialize all state mutation."""
    reset_generation = FULL_RESET_CONTROLLER.current()
    while not stop_event.is_set():
        current_generation = FULL_RESET_CONTROLLER.current()
        if current_generation != reset_generation:
            for tracker in trackers.values():
                tracker.reset_runtime()
            registry.reset_runtime()
            cross_matcher.reset_runtime()
            reid_pipeline.reset_runtime()
            if SECURITY_COORDINATOR is not None:
                SECURITY_COORDINATOR.reset_runtime()
            reset_generation = current_generation
            FULL_RESET_CONTROLLER.acknowledge("overview", reset_generation)
        did_work = False
        loop_now = perf_counter()
        applied_reid, stale_reid = reid_pipeline.drain_results(trackers, loop_now)
        did_work = did_work or applied_reid > 0 or stale_reid > 0

        completed_results = detector_pool.drain_results()
        for detector_result in completed_results:
            if detector_result.reset_generation != reset_generation:
                continue
            process_detector_batch_result(
                detector_result,
                channel_states,
                reid_pipeline,
                trackers,
                registry,
                cross_matcher,
                zone_config,
                source_zone_config,
                event_logger,
                assigned_reid_refresh_seconds,
            )
            did_work = True

        for worker_id in range(detector_pool.worker_count):
            if not detector_pool.is_available(worker_id):
                continue
            selected = select_worker_batch(
                worker_id,
                detector_pool,
                channel_states,
                trackers,
                detector_batch_size,
                batch_gather_seconds,
                idle_scan_interval_seconds,
                tracked_idle_scan_interval_seconds,
                active_min_interval_seconds,
                scheduler_mode,
                stop_event,
            )
            if selected and detector_pool.submit(worker_id, selected):
                did_work = True

        if not did_work:
            stop_event.wait(0.0005)

    # Apply any results that completed before shutdown so busy flags and final
    # frames are not left in an inconsistent state.
    for detector_result in detector_pool.drain_results(maximum=1024):
        process_detector_batch_result(
            detector_result,
            channel_states,
            reid_pipeline,
            trackers,
            registry,
            cross_matcher,
            zone_config,
            source_zone_config,
            event_logger,
            assigned_reid_refresh_seconds,
        )

# =============================================================================
# Mosaic UI
# =============================================================================


def letterbox_tile(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image is None or image.size == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    source_height, source_width = image.shape[:2]
    scale = min(width / max(1, source_width), height / max(1, source_height))
    target_width = max(1, int(round(source_width * scale)))
    target_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(
        image,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x_offset = (width - target_width) // 2
    y_offset = (height - target_height) // 2
    canvas[y_offset:y_offset + target_height, x_offset:x_offset + target_width] = resized
    return canvas


def make_channel_tile(snapshot: ChannelSnapshot) -> np.ndarray:
    if snapshot.processed_frame is not None:
        base = snapshot.processed_frame
    elif snapshot.frame is not None:
        base = snapshot.frame.copy()
        cv2.putText(
            base,
            "Inference pending",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        base = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    tile = letterbox_tile(base, TILE_WIDTH, TILE_HEIGHT)
    cv2.rectangle(tile, (0, 0), (TILE_WIDTH - 1, TILE_HEIGHT - 1), (80, 80, 80), 1)
    footer = (
        f"{snapshot.status} | cap {snapshot.capture_fps:.1f} fps "
        f"proc {snapshot.processed_fps:.1f} fps | "
        f"q {snapshot.pending_frames} drop {snapshot.dropped_frames} "
        f"skip {snapshot.scheduler_skipped_frames} | "
        f"motion {snapshot.motion_score:.3f}{'*' if snapshot.motion_active else ''}"
    )
    cv2.putText(
        tile,
        footer,
        (8, TILE_HEIGHT - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )
    return tile


def put_lines(
    tile: np.ndarray,
    lines: list[str],
    start_y: int = 28,
    line_height: int = 28,
) -> None:
    for index, line in enumerate(lines):
        y = start_y + index * line_height
        if y > TILE_HEIGHT - 10:
            break
        cv2.putText(
            tile,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72 if index == 0 else 0.56,
            (0, 255, 255) if index == 0 else (220, 220, 220),
            2 if index == 0 else 1,
            cv2.LINE_AA,
        )


def make_status_tile(
    registry: PersonRegistry,
    matcher: CrossCameraMatcher,
    event_logger: EventLogger,
    stream_type: str,
    log_path: Path,
    reid_pipeline: ReIDPipeline,
    detector_pool: DetectorWorkerPool,
    recording_active: bool = False,
    recording_name: str = "",
) -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    stats = registry.stats()
    reid_stats = reid_pipeline.snapshot()
    detector_stats = detector_pool.snapshots()
    ready_workers = sum(item.ready and not item.failed for item in detector_stats)
    busy_workers = sum(item.busy for item in detector_stats)
    worker_summary = " ".join(
        f"W{item.worker_id}:{item.last_batch_size}/{item.last_batch_ms:.0f}ms"
        for item in detector_stats
    )
    recording_line = (
        f"RECORDING: ON  {recording_name}"
        if recording_active
        else "RECORDING: OFF  (press R to start/stop)"
    )
    if HELMET_REID:
        lines = [
            "HELMET SYMBOL-CODE REID",
            (
                f"YOLO workers: {ready_workers}/{len(detector_stats)} ready | "
                f"busy: {busy_workers}"
            ),
            worker_summary or "YOLO workers starting",
            f"stream: {stream_type} | active code identities: {stats['active']}",
            (
                f"global code entities: {stats['helmet_codes']} | "
                f"blocked conflicts: {stats['helmet_code_conflicts']}"
            ),
            "OSNet embeddings/prototype banks: OFF",
            "global identity registry from stable B0..B7 codes: ON",
            "local geometry tracking and resurrection: ON",
            (
                f"helmet model: {HELMET_MODEL_PATH.name}"
                if HATS_STEP and HELMET_MODEL_PATH is not None
                else "helmet model: heuristic hat-zone"
            ),
            (
                f"symbol voting: N={SYMBOL_MIN_DETECTIONS_PER_GROUP} | "
                f"frames={SYMBOL_MIN_DISTINCT_FRAMES_PER_GROUP} | "
                f"share={SYMBOL_MIN_WINNER_SHARE:.2f}"
            ),
            "square/triangle/circle bits = 4/2/1; dotted=1, plain=0",
            recording_line,
            f"log: {log_path.name}",
            "Recent events:",
        ]
        lines.extend(event_logger.recent(8))
        put_lines(tile, lines, start_y=28, line_height=25)
        if recording_active:
            cv2.circle(tile, (TILE_WIDTH - 36, 28), 10, (0, 0, 255), -1)
            cv2.putText(
                tile,
                "REC",
                (TILE_WIDTH - 90, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        return tile

    lines = [
        "STAGED PERSON REID",
        (
            f"YOLO workers: {ready_workers}/{len(detector_stats)} ready | "
            f"busy: {busy_workers}"
        ),
        worker_summary or "YOLO workers starting",
        f"stream: {stream_type} | active: {stats['active']}",
        (
            f"entities: {stats['entities']} | confirmed: {stats['confirmed']} | "
            f"provisional: {stats['provisional']}"
        ),
        f"trusted prototypes: {stats['trusted']} | candidates: {stats['candidates']}",
        f"recognized: {stats['recognized']} | merges: {stats['merges']}",
        f"deferred: {stats['deferred']} | promotions: {stats['promotions']}",
        (
            f"cannot-links: {stats['cannot_links']} person | "
            f"{stats['track_cannot_links']} track"
        ),
        (
            f"detaches: {stats['detaches']} | replacements: {stats['replacements']} | "
            f"conflict passes: {stats['conflict_passes']}"
        ),
        f"active matches: {matcher.total_matches} | rejected: {matcher.total_rejections}",
        (
            f"async ReID q:{reid_stats.queued} pending:{reid_stats.pending} "
            f"done:{reid_stats.completed} drop:{reid_stats.dropped} stale:{reid_stats.stale}"
        ),
        (
            f"ReID last batch:{reid_stats.last_batch_size} "
            f"{reid_stats.last_batch_ms:.1f}ms"
        ),
        "local recovery: secondary + retired cache enabled",
        (
            f"assign >= {registry.assign_threshold:.2f}, margin >= {registry.assign_margin:.2f}, "
            f"new if < {registry.new_person_max_similarity:.2f}"
        ),
        f"merge >= {registry.merge_threshold:.2f}, margin >= {registry.merge_margin:.2f}",
        recording_line,
        f"log: {log_path.name}",
        "Recent events:",
    ]
    lines.extend(event_logger.recent(6))
    put_lines(tile, lines, start_y=28, line_height=25)
    if recording_active:
        cv2.circle(tile, (TILE_WIDTH - 36, 28), 10, (0, 0, 255), -1)
        cv2.putText(
            tile,
            "REC",
            (TILE_WIDTH - 90, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return tile


def make_validation_tile(
    zone_config: HandoverZoneConfig,
    matcher: CrossCameraMatcher,
    recording_active: bool = False,
) -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    _version, zones, missing, errors = zone_config.snapshot()
    if HELMET_REID:
        simultaneous_pairs = (
            sum(len(value) for value in SIMULTANEOUS_VISIBILITY.values()) // 2
        )
        lines = [
            "CONTROLS / VALIDATION",
            "Q / Esc: quit",
            "S: save mosaic snapshot",
            "R: toggle mosaic video recording",
            f"recording: {'ON' if recording_active else 'OFF'}",
            "Z: reload handover zones | X: reload source zones",
            "",
            "Helmet symbol-code mode:",
            "- L# remains the channel-local geometry track",
            "- B# is inferred from confidence-weighted symbol history",
            "- P# is the global entity bound to that stable B#",
            "- square/triangle/circle are bits 4/2/1",
            "- dotted=1 and plain/regular=0 (110b = B6)",
            "- one B# cannot occupy two local tracks on one channel",
            "- two channels may share B# only through SIMULTANEOUS_VISIBILITY",
            f"- configured simultaneous camera pairs: {simultaneous_pairs}",
            "- OSNet/prototype appearance matching is disabled",
            "- source-to-concealment pose analysis remains active",
            "- behavior flags propagate through the B#/P# entity",
            "",
            (
                f"helmet model: {HELMET_MODEL_PATH}"
                if HATS_STEP and HELMET_MODEL_PATH is not None
                else "helmet model: skipped (heuristic pale-green hat-zone)"
            ),
            f"configured zones: {sum(len(value) for value in zones.values())}",
            f"zone errors: {len(errors)} | missing reverse links: {len(missing)}",
        ]
        problems = list(errors) + list(missing)
        if problems:
            lines.append("")
            lines.append("Problems:")
            lines.extend(problem[:100] for problem in problems[:6])
        put_lines(tile, lines, start_y=28, line_height=25)
        return tile

    lines = [
        "CONTROLS / VALIDATION",
        "Q / Esc: quit",
        "S: save mosaic snapshot",
        "R: toggle mosaic video recording",
        f"recording: {'ON' if recording_active else 'OFF'}",
        "Z: reload handover zones | X: reload source zones",
        f"zone-gated handover: {'ON' if matcher.require_zone else 'OFF'}",
        f"configured zones: {sum(len(value) for value in zones.values())}",
        f"zone errors: {len(errors)} | missing reverse links: {len(missing)}",
        (
            "simultaneous pairs: "
            + str(sum(len(v) for v in SIMULTANEOUS_VISIBILITY.values()) // 2)
        ),
        "",
        "Identity constraints:",
        "- one active assignment per person per camera",
        "- non-listed cameras cannot share an active person",
        "- weakest conflicting edge is detached to P?",
        "- detached tracks are quarantined before new-person creation",
        "",
        "Memory rules:",
        "- low-quality crops never enter identity memory",
        "- weak matches stay unresolved; timeout never creates P#",
        "- low-conf detections recover tracks but cannot start them",
        "- ended local tracks remain recoverable for 30 seconds",
        "- candidate prototypes require repeated support",
        "- merges require multi-sample evidence",
        "- simultaneous same-camera IDs become cannot-link",
    ]
    problems = list(errors) + list(missing)
    if problems:
        lines.append("")
        lines.append("Problems:")
        lines.extend(problem[:100] for problem in problems[:6])
    put_lines(tile, lines, start_y=28, line_height=25)
    return tile


class MosaicRecorder:
    """Record the on-screen mosaic to ./recordings/ as an mp4 file."""

    def __init__(
        self,
        directory: Path = RECORDINGS_DIR,
        fps: float = RECORDING_FPS,
    ) -> None:
        self.directory = Path(directory)
        self.fps = max(1.0, float(fps))
        self.writer: Optional[cv2.VideoWriter] = None
        self.path: Optional[Path] = None
        self.active = False
        self.frame_size: Optional[tuple[int, int]] = None
        self.last_write_at = 0.0
        self.frames_written = 0
        self.log_path: Optional[Path] = None

    @property
    def name(self) -> str:
        return self.path.name if self.path is not None else ""

    def start(self, frame: np.ndarray) -> Path:
        if self.active:
            self.stop()
        height, width = frame.shape[:2]
        self.directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = self.directory / f"mosaic_{timestamp}.mp4"
        self.log_path = self.directory / f"mosaic_{timestamp}.log"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(self.path), fourcc, self.fps, (width, height)
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Failed to open VideoWriter for {self.path}")
        self.writer = writer
        self.frame_size = (width, height)
        self.active = True
        self.last_write_at = 0.0
        self.frames_written = 0
        UI_EVENT_BUS.start_recording(self.log_path)
        emit_ui_event(
            "recording",
            f"Recording started: {self.path.name} with event log {self.log_path.name}",
            event_type="RECORDING_STARTED",
            details={
                "video_name": self.path.name,
                "log_name": self.log_path.name,
            },
        )
        print(f"[RECORDING] started: {self.path.resolve()} log={self.log_path.resolve()}")
        return self.path

    def stop(self) -> Optional[Path]:
        path = self.path
        if self.writer is not None:
            self.writer.release()
        was_active = self.active
        self.writer = None
        self.active = False
        self.frame_size = None
        self.last_write_at = 0.0
        if was_active and path is not None:
            print(
                f"[RECORDING] stopped: {path.resolve()} "
                f"frames={self.frames_written}"
            )
        UI_EVENT_BUS.stop_recording()
        if was_active and path is not None:
            emit_ui_event(
                "recording",
                f"Recording stopped: {path.name}",
                event_type="RECORDING_STOPPED",
                details={"file_name": path.name},
            )
        self.frames_written = 0
        self.path = None
        self.log_path = None
        return path

    def toggle(self, frame: np.ndarray) -> bool:
        if self.active:
            self.stop()
            return False
        self.start(frame)
        return True

    def write(self, frame: np.ndarray) -> None:
        if not self.active or self.writer is None:
            return
        height, width = frame.shape[:2]
        if self.frame_size != (width, height):
            print(
                "[RECORDING] mosaic size changed; stopping current recording"
            )
            self.stop()
            return
        now = perf_counter()
        min_interval = 1.0 / self.fps
        if self.last_write_at > 0.0 and (now - self.last_write_at) < min_interval:
            return
        self.writer.write(frame)
        self.last_write_at = now
        self.frames_written += 1


def draw_recording_overlay(mosaic: np.ndarray, recorder: MosaicRecorder) -> None:
    if not recorder.active:
        return
    cv2.circle(mosaic, (36, 36), 12, (0, 0, 255), -1)
    label = f"REC {recorder.name}"
    cv2.putText(
        mosaic,
        label,
        (58, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )


def build_mosaic(
    channel_states: dict[int, ChannelState],
    registry: PersonRegistry,
    matcher: CrossCameraMatcher,
    zone_config: HandoverZoneConfig,
    event_logger: EventLogger,
    stream_type: str,
    log_path: Path,
    reid_pipeline: ReIDPipeline,
    detector_pool: DetectorWorkerPool,
    recording_active: bool = False,
    recording_name: str = "",
) -> np.ndarray:
    tiles = [
        make_channel_tile(channel_states[channel].snapshot())
        for channel in CHANNELS
    ]
    for workstation_id in sorted(WORKSTATION_WORKERS):
        tiles.append(make_workstation_tile(WORKSTATION_WORKERS[workstation_id].snapshot()))
    tiles.append(
        make_status_tile(
            registry,
            matcher,
            event_logger,
            stream_type,
            log_path,
            reid_pipeline,
            detector_pool,
            recording_active=recording_active,
            recording_name=recording_name,
        )
    )
    tiles.append(make_security_tile())
    columns = 4 if len(tiles) > 4 else max(1, len(tiles))
    row_count = max(1, math.ceil(len(tiles) / columns))
    rows: list[np.ndarray] = []
    for row_index in range(row_count):
        start = row_index * columns
        row_tiles = tiles[start:start + columns]
        while len(row_tiles) < columns:
            row_tiles.append(np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8))
        rows.append(np.hstack(row_tiles))
    return np.vstack(rows)




def _resize_for_web(frame: np.ndarray, max_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if max_width <= 0 or width <= max_width:
        return frame
    scale = max_width / float(width)
    return cv2.resize(
        frame,
        (max_width, max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _encode_web_jpeg(frame: np.ndarray, quality: int, max_width: int) -> bytes:
    display = _resize_for_web(frame, max_width)
    ok, encoded = cv2.imencode(
        ".jpg", display,
        [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(quality, 30, 100))],
    )
    if not ok:
        raise RuntimeError("Web UI JPEG encoding failed")
    return encoded.tobytes()


def _safe_visible_tracks(tracker: LocalPersonTracker) -> list[LocalPersonTrack]:
    for _ in range(3):
        try:
            return tracker.visible_tracks()
        except RuntimeError:
            continue
    return []


def _serialize_track(
    track: LocalPersonTrack,
    channel: int,
    registry: PersonRegistry,
    now: float,
) -> dict:
    person_id = None if track.global_id is None else registry.resolve(track.global_id)
    key: IdentityKey = (
        ("P", int(person_id), 0)
        if person_id is not None else ("L", int(channel), int(track.local_id))
    )
    coordinator = SECURITY_COORDINATOR
    status = STATUS_NEUTRAL if coordinator is None else coordinator.status_for_identity(key, now)
    workstations = [] if coordinator is None else coordinator.recent_workstations_for_identity(key, now)
    associated = False if coordinator is None else coordinator.workstation_for_identity(key) is not None
    pose_active = False if coordinator is None else coordinator.pose_active_for_identity(key, now)
    return {
        "person_id": person_id,
        "local_id": track.local_id,
        "channel": channel,
        "status": status,
        "associated": associated,
        "workstations_5m": workstations,
        "pose_active": pose_active,
        "identity_ambiguous": track.overlap_ambiguous,
        "identity_reconfirming": track.overlap_reconfirming,
        "overlap_peers": sorted(track.overlap_peer_local_ids),
        "assignment_state": track.assignment_state,
        "person_color": person_color_css(person_id),
        "confidence": track.confidence,
        "last_seen_age": max(0.0, now - track.last_seen_at),
    }


def _serialize_workstation(snapshot: WorkstationWorkerSnapshot, now: float) -> dict:
    coordinator = SECURITY_COORDINATOR
    worker = WORKSTATION_WORKERS.get(snapshot.workstation_id)
    if worker is None:
        capture_frame_id, capture_frame, capture_at, capture_status = (0, None, 0.0, snapshot.status)
    else:
        capture_frame_id, capture_frame, capture_at, capture_status = worker.latest_capture()
    health = (
        {
            "analysis_thread_alive": False,
            "capture_thread_alive": False,
            "worker_stage": "missing",
            "last_error": "worker unavailable",
            "last_success_at": 0.0,
        }
        if worker is None
        else worker.health_snapshot()
    )
    association = None if coordinator is None else coordinator.association_for_workstation(snapshot.workstation_id)
    current_person = None
    if association is not None:
        current_person = {
            "person_id": association.person_id,
            "local_id": association.local_id,
            "channel": association.channel,
            "person_color": person_color_css(association.person_id),
        }
    people = []
    if coordinator is not None:
        for entry in coordinator.recent_people_for_workstation(snapshot.workstation_id, now):
            people.append({
                "person_id": entry.person_id,
                "local_id": entry.local_id,
                "channel": entry.channel,
                "last_seen_age": max(0.0, now - entry.last_seen_at),
                "person_color": person_color_css(entry.person_id),
            })
    available_deltas = []
    if snapshot.static_sem_area_px > 0.0:
        available_deltas.append(snapshot.static_sem_area_px - snapshot.current_sem_area_px)
    if snapshot.static_seg_area_px > 0.0:
        available_deltas.append(snapshot.static_seg_area_px - snapshot.current_seg_area_px)
    dynamic_delta = 0.0 if not available_deltas else float(np.mean(available_deltas))
    dynamic_severity = float(np.clip(dynamic_delta / max(1.0, WORKSTATION_AREA_DROP_PX), 0.0, 1.0))
    return {
        "workstation_id": snapshot.workstation_id,
        "channel": snapshot.channel,
        "status": snapshot.status,
        "phase": snapshot.phase,
        "visual_state": snapshot.visual_state,
        "refute_remaining": snapshot.refute_remaining,
        "capture_status": capture_status,
        "capture_frame_id": capture_frame_id,
        "capture_age_seconds": (
            max(0.0, now - capture_at) if capture_at > 0.0 else None
        ),
        "analysis_age_seconds": max(0.0, now - snapshot.updated_at),
        "analysis_thread_alive": health["analysis_thread_alive"],
        "capture_thread_alive": health["capture_thread_alive"],
        "worker_stage": health["worker_stage"],
        "last_error": health["last_error"],
        "last_success_age_seconds": (
            max(0.0, now - float(health["last_success_at"]))
            if float(health["last_success_at"]) > 0.0
            else None
        ),
        "motion_ratio": snapshot.motion_ratio,
        "motion_active": snapshot.motion_active,
        "incident_id": None if coordinator is None else coordinator.active_incident_id(snapshot.workstation_id),
        "last_steal_at": snapshot.last_steal_at,
        "current_person": current_person,
        "people_5m": people,
        "inference_ms": snapshot.inference_ms,
        "inference_mode": (
            "both" if snapshot.sem_enabled and snapshot.seg_enabled
            else "sem" if snapshot.sem_enabled
            else "seg" if snapshot.seg_enabled
            else "none"
        ),
        "metrics": {
            "sem_enabled": snapshot.sem_enabled,
            "seg_enabled": snapshot.seg_enabled,
            "sem_rejected": snapshot.sem_rejected,
            "sem_roi_fraction": snapshot.sem_roi_fraction,
            "sem_max_roi_fraction": WORKSTATION_SEM_MAX_ROI_FRACTION,
            "current_sem_area": snapshot.current_sem_area_px,
            "current_seg_area": snapshot.current_seg_area_px,
            "current_seg_count": snapshot.current_seg_count,
            "static_sem_area": snapshot.static_sem_area_px,
            "static_seg_area": snapshot.static_seg_area_px,
            "static_seg_count": snapshot.static_seg_count,
            "window5_sem_area": snapshot.window5_sem_area_px,
            "window5_seg_area": snapshot.window5_seg_area_px,
            "window5_seg_count": snapshot.window5_seg_count,
            "settling_sem_area": snapshot.settling_sem_area_px,
            "settling_seg_area": snapshot.settling_seg_area_px,
            "settling_seg_count": snapshot.settling_seg_count,
            "settling_remaining": snapshot.settling_remaining,
            "sem_delta": snapshot.sem_delta_px,
            "seg_delta": snapshot.seg_delta_px,
            "mean_area_delta": snapshot.mean_area_delta_px,
            "conclusion": snapshot.settling_conclusion,
            "static_samples": snapshot.sample_count,
            "static_ready": snapshot.static_ready,
            "static_required_samples": snapshot.static_required_samples,
            "static_required_seconds": snapshot.static_required_seconds,
            "dynamic_severity": dynamic_severity,
        },
    }


def _read_process_rss_mb() -> float:
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def build_web_state(
    channel_states: dict[int, ChannelState],
    trackers: dict[int, LocalPersonTracker],
    registry: PersonRegistry,
    detector_pool: DetectorWorkerPool,
    reid_pipeline: ReIDPipeline,
    recorder: MosaicRecorder,
    started_at: float,
) -> tuple[dict, list[dict]]:
    now = perf_counter()
    tracks_by_channel = {
        str(channel): [
            _serialize_track(track, channel, registry, now)
            for track in _safe_visible_tracks(trackers[channel])
        ]
        for channel in CHANNELS
    }
    overview = []
    sources = []
    for channel in CHANNELS:
        snap = channel_states[channel].snapshot()
        overview.append({
            "channel": channel,
            "status": snap.status,
            "capture_fps": snap.capture_fps,
            "processed_fps": snap.processed_fps,
            "pending_frames": snap.pending_frames,
            "dropped_frames": snap.dropped_frames,
            "scheduler_skipped_frames": snap.scheduler_skipped_frames,
            "motion_score": snap.motion_score,
            "motion_active": snap.motion_active,
            "visible_people": snap.visible_people,
            "confirmed_people": snap.confirmed_people,
            "inference_ms": snap.inference_ms,
            "age_seconds": max(0.0, now - snap.updated_at),
        })
        sources.append({"key": f"overview-{channel}", "kind": "overview", "id": channel, "label": f"Overview channel {channel}"})
    workstations = []
    for workstation_id in sorted(WORKSTATION_WORKERS):
        snapshot = WORKSTATION_WORKERS[workstation_id].snapshot()
        workstations.append(_serialize_workstation(snapshot, now))
        sources.append({
            "key": f"workstation-{workstation_id}",
            "kind": "workstation",
            "id": workstation_id,
            "label": f"WS{workstation_id} · channel {snapshot.channel}",
        })
    worker_snapshots = detector_pool.snapshots()
    technical = {
        "threads": len(threading.enumerate()),
        "rss_mb": _read_process_rss_mb(),
        "cuda_allocated_mb": (
            torch.cuda.memory_allocated() / (1024.0 * 1024.0)
            if torch.cuda.is_available() else 0.0
        ),
        "cuda_reserved_mb": (
            torch.cuda.memory_reserved() / (1024.0 * 1024.0)
            if torch.cuda.is_available() else 0.0
        ),
        "detector_workers": [snapshot.__dict__ for snapshot in worker_snapshots],
        "reid": reid_pipeline.snapshot().__dict__,
    }
    state = {
        "running": True,
        "uptime_seconds": max(0.0, now - started_at),
        "overview": overview,
        "tracks_by_channel": tracks_by_channel,
        "workstations": workstations,
        # Stable selector values for the UI. Person/local IDs remain dynamic.
        "filter_options": {
            "workstations": sorted(int(value) for value in WORKSTATION_CHANNEL_BY_ID),
            # WORKSTATION_CHANNEL_BY_ID intentionally contains None for
            # overview-only workstation IDs. Only camera-backed workstation
            # channels belong in the channel selector; converting None with
            # int(None) crashes status publication as soon as the UI starts.
            "channels": sorted({
                *(int(value) for value in CHANNELS),
                *(int(value) for value in LINKED_WORKSTATION_CHANNEL_BY_ID.values()),
            }),
        },
        "recording": {"active": recorder.active, "name": recorder.name},
        "technical": technical,
    }
    return state, sources


def publish_web_sources(
    bridge: WebUiBridge,
    channel_states: dict[int, ChannelState],
    *,
    jpeg_quality: int,
    max_width: int,
) -> None:
    last_ids = getattr(publish_web_sources, "_last_ids", {})
    for channel in CHANNELS:
        snapshot = channel_states[channel].snapshot()
        frame = snapshot.processed_frame if snapshot.processed_frame is not None else snapshot.frame
        frame_id = snapshot.processed_frame_id if snapshot.processed_frame is not None else snapshot.frame_id
        key = f"overview-{channel}"
        if frame is not None and last_ids.get(key) != frame_id:
            bridge.publish_source(key, _encode_web_jpeg(frame, jpeg_quality, max_width))
            last_ids[key] = frame_id
    for workstation_id, worker in WORKSTATION_WORKERS.items():
        key = f"workstation-{workstation_id}"
        snapshot = worker.snapshot()
        frame = snapshot.frame
        frame_id = int(round(snapshot.updated_at * 1_000_000))
        if frame is not None and last_ids.get(key) != frame_id:
            bridge.publish_source(key, _encode_web_jpeg(frame, jpeg_quality, max_width))
            last_ids[key] = frame_id
    publish_web_sources._last_ids = last_ids


def process_web_commands(
    bridge: WebUiBridge,
    recorder: MosaicRecorder,
    last_mosaic: Optional[np.ndarray],
    zone_config: HandoverZoneConfig,
    source_zone_config: SourceZoneConfig,
    *,
    channel_states: dict[int, ChannelState],
    event_logger: EventLogger,
    detector_pool: DetectorWorkerPool,
    reid_pipeline: ReIDPipeline,
    stop_event: threading.Event,
) -> None:
    for command in bridge.drain_commands():
        try:
            if command.name == "recording-toggle":
                if last_mosaic is None:
                    raise RuntimeError("No mosaic frame is available yet")
                recorder.toggle(last_mosaic)
            elif command.name == "snapshot":
                if last_mosaic is None:
                    raise RuntimeError("No mosaic frame is available yet")
                SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                prefix = "helmet_local" if HELMET_REID else "strong_reid"
                output = SNAPSHOT_DIR / f"{prefix}_{timestamp}.jpg"
                if not cv2.imwrite(str(output), last_mosaic):
                    raise RuntimeError(f"Failed to save {output}")
                emit_ui_event(
                    "recording",
                    f"Snapshot saved: {output.name}",
                    event_type="SNAPSHOT_SAVED",
                    details={"file_name": output.name},
                )
            elif command.name == "full-reset":
                recorder.stop()
                generation = FULL_RESET_CONTROLLER.request()
                expected = {"overview"} | {
                    f"workstation-{workstation_id}"
                    for workstation_id in WORKSTATION_WORKERS
                }
                pending = FULL_RESET_CONTROLLER.wait_for(
                    generation, expected, timeout=2.0
                )
                for channel_state in channel_states.values():
                    channel_state.reset_runtime()
                detector_pool.reset_runtime()
                reid_pipeline.reset_runtime()
                if THIEF_EXIT_MONITOR is not None:
                    THIEF_EXIT_MONITOR.reset_runtime()
                RUNTIME_UI_FLAGS.reset()
                event_logger.reset_runtime(truncate_file=True)
                UI_EVENT_BUS.clear()
                bridge.clear_runtime()
                print(
                    f"[APP RESET] full runtime state reset generation={generation} "
                    f"pending={sorted(pending)}"
                )
                emit_ui_event(
                    "configuration",
                    "Full application state reset completed",
                    severity="warning" if pending else "info",
                    event_type="FULL_STATE_RESET",
                    details={
                        "generation": generation,
                        "pending_workers": sorted(pending),
                    },
                )
            elif command.name == "shutdown":
                emit_ui_event(
                    "configuration",
                    "Graceful application shutdown requested from dashboard",
                    severity="warning",
                    event_type="APP_SHUTDOWN_REQUESTED",
                )
                print("[APP] graceful shutdown requested from dashboard")
                stop_event.set()
            elif command.name == "reload-handover-zones":
                zone_config.reload()
            elif command.name == "reload-source-zones":
                source_zone_config.reload()
            elif command.name == "reload-workstation-zones" and WORKSTATION_ZONE_CONFIG is not None:
                WORKSTATION_ZONE_CONFIG.reload()
            elif command.name == "reload-workstation-rois" and WORKSTATION_ROI_CONFIG is not None:
                WORKSTATION_ROI_CONFIG.reload()
            else:
                emit_ui_event("configuration", f"Unknown dashboard command: {command.name}", severity="warning")
        except Exception as error:
            emit_ui_event(
                "configuration",
                f"Dashboard command {command.name} failed: {error}",
                severity="danger",
                event_type="WEB_COMMAND_FAILED",
                details={
                    "command": command.name,
                    "error": str(error),
                },
            )


# =============================================================================
# Interactive handover-zone setup
# =============================================================================

SETUP_WINDOW_TITLE = "Handover Zone Setup"
SOURCE_SETUP_WINDOW_TITLE = "Production Source Zone Setup"
EXIT_SETUP_WINDOW_TITLE = "Confirmed Thief Exit Zone Setup"
SETUP_DISPLAY_MAX_WIDTH = 1280


def load_zone_draft(path: Path) -> dict[int, list[dict]]:
    draft = {channel: [] for channel in CHANNELS}
    if not path.exists():
        return draft
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        channel_payload = payload.get("channels", payload)
        if not isinstance(channel_payload, dict):
            return draft
        for channel in CHANNELS:
            raw_zones = channel_payload.get(str(channel), [])
            if not isinstance(raw_zones, list):
                continue
            for raw_zone in raw_zones:
                if not isinstance(raw_zone, dict):
                    continue
                points = raw_zone.get("points")
                if not isinstance(points, list) or len(points) != 4:
                    continue
                draft[channel].append(
                    {
                        "name": str(raw_zone.get("name", f"zone_{len(draft[channel]) + 1}")),
                        "points": points,
                        "links": list(raw_zone.get("links", [])),
                    }
                )
    except Exception as error:
        print(f"[ZONES] Could not load setup draft: {error}")
    return draft


def save_zone_draft(path: Path, draft: dict[int, list[dict]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"channels": {str(channel): draft.get(channel, []) for channel in CHANNELS}}
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)
    print(f"[ZONES] Saved {path.resolve()}")


def next_zone_name(zones: list[dict]) -> str:
    used = {str(zone.get("name", "")) for zone in zones}
    index = 1
    while f"zone_{index}" in used:
        index += 1
    return f"zone_{index}"


@dataclass
class ZoneSetupEditor:
    path: Path
    channel: int
    draft: dict[int, list[dict]]
    zone_kind: str = "handover"
    display_points: list[tuple[int, int]] = field(default_factory=list)
    preview: Optional[tuple[int, int]] = None
    frame_size: tuple[int, int] = (1, 1)
    display_size: tuple[int, int] = (1, 1)

    def reset(self) -> None:
        self.display_points.clear()
        self.preview = None

    def zones(self) -> list[dict]:
        return self.draft.setdefault(self.channel, [])

    def display_to_normalized(self, point: tuple[int, int]) -> Point:
        display_width, display_height = self.display_size
        return (
            float(np.clip(point[0] / max(1, display_width), 0.0, 1.0)),
            float(np.clip(point[1] / max(1, display_height), 0.0, 1.0)),
        )

    def add_current_zone(self) -> str:
        points = [self.display_to_normalized(point) for point in self.display_points]
        contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
        if not cv2.isContourConvex(contour) or abs(float(cv2.contourArea(contour))) < 1e-6:
            raise ValueError("four points must form a non-zero convex polygon")
        if self.zone_kind in {"source", "exit"}:
            used = {str(zone.get("name", "")) for zone in self.zones()}
            prefix = "source" if self.zone_kind == "source" else "exit"
            zone_index = 1
            while f"{prefix}_{zone_index}" in used:
                zone_index += 1
            name = f"{prefix}_{zone_index}"
        else:
            name = next_zone_name(self.zones())
        zone_payload = {
            "name": name,
            "points": [[round(x, 4), round(y, 4)] for x, y in points],
        }
        if self.zone_kind == "handover":
            zone_payload["links"] = []
        self.zones().append(zone_payload)
        save_zone_draft(self.path, self.draft)
        return name

    def delete_at(self, x: int, y: int) -> Optional[str]:
        display_width, display_height = self.display_size
        point = (float(x), float(y))
        for index in range(len(self.zones()) - 1, -1, -1):
            raw = self.zones()[index]
            raw_points = raw.get("points", [])
            if not isinstance(raw_points, list) or len(raw_points) != 4:
                continue
            polygon = np.asarray(
                [
                    [float(p[0]) * display_width, float(p[1]) * display_height]
                    for p in raw_points
                ],
                dtype=np.float32,
            )
            if cv2.pointPolygonTest(polygon, point, False) >= 0:
                name = str(raw.get("name", f"zone_{index + 1}"))
                self.zones().pop(index)
                save_zone_draft(self.path, self.draft)
                return name
        return None


def zone_setup_mouse_callback(
    event: int,
    x: int,
    y: int,
    flags: int,
    userdata: object,
) -> None:
    del flags
    editor = userdata
    if not isinstance(editor, ZoneSetupEditor):
        return
    if event == cv2.EVENT_MOUSEMOVE and editor.display_points:
        editor.preview = (x, y)
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        editor.display_points.append((x, y))
        editor.preview = (x, y)
        if len(editor.display_points) == 4:
            try:
                name = editor.add_current_zone()
                suffix = (
                    "; edit links in JSON"
                    if editor.zone_kind == "handover"
                    else ""
                )
                print(
                    f"[{editor.zone_kind.upper()} ZONES] "
                    f"Added ch{editor.channel}/{name}{suffix}"
                )
            except ValueError as error:
                print(f"[ZONES] Could not add zone: {error}")
            editor.reset()
        return
    if event == cv2.EVENT_RBUTTONDOWN:
        if editor.display_points:
            editor.reset()
            print("[ZONES] Cancelled drawing")
        else:
            removed = editor.delete_at(x, y)
            if removed:
                print(f"[ZONES] Deleted ch{editor.channel}/{removed}")


def draw_zone_setup_overlay(display: np.ndarray, editor: ZoneSetupEditor) -> None:
    width, height = editor.display_size
    for raw_zone in editor.zones():
        points = raw_zone.get("points", [])
        if not isinstance(points, list) or len(points) != 4:
            continue
        polygon = np.asarray(
            [[float(p[0]) * width, float(p[1]) * height] for p in points],
            dtype=np.int32,
        )
        links = list(raw_zone.get("links", []))
        if editor.zone_kind == "source":
            color = (255, 80, 255)
            label = f"SOURCE:{raw_zone.get('name', 'source')}"
        elif editor.zone_kind == "exit":
            color = (220, 100, 220)
            label = f"EXIT:{raw_zone.get('name', 'exit')}"
        else:
            color = (80, 220, 80) if links else (0, 200, 255)
            label = (
                f"{raw_zone.get('name', 'zone')} "
                f"links={links or 'edit JSON'}"
            )
        cv2.polylines(display, [polygon], True, color, 2, cv2.LINE_AA)
        anchor = tuple(int(value) for value in polygon[0])
        cv2.putText(
            display,
            label,
            (anchor[0] + 4, max(18, anchor[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    preview = list(editor.display_points)
    if editor.preview is not None and len(preview) < 4:
        preview.append(editor.preview)
    if len(preview) >= 2:
        for start, end in zip(preview, preview[1:]):
            cv2.line(display, start, end, (0, 255, 255), 2, cv2.LINE_AA)
        if len(editor.display_points) >= 3 and editor.preview is not None:
            cv2.line(display, preview[-1], preview[0], (0, 255, 255), 1, cv2.LINE_AA)
    for index, point in enumerate(preview, start=1):
        cv2.circle(display, point, 4, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(
            display,
            str(index),
            (point[0] + 5, point[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )


def setup_display_frame(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    if width <= SETUP_DISPLAY_MAX_WIDTH:
        return frame.copy()
    scale = SETUP_DISPLAY_MAX_WIDTH / width
    return cv2.resize(
        frame,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def run_zone_setup(
    path: Path,
    username: str,
    password: str,
    stream_type: str,
    start_channel: int,
    zone_kind: str = "handover",
) -> None:
    if start_channel not in CHANNELS:
        raise ValueError(f"--setup-channel must be one of {CHANNELS}")
    if zone_kind not in {"handover", "source", "exit"}:
        raise ValueError("zone_kind must be 'handover', 'source', or 'exit'")
    editor = ZoneSetupEditor(
        path=path,
        channel=start_channel,
        draft=load_zone_draft(path),
        zone_kind=zone_kind,
    )
    window_title = (
        SOURCE_SETUP_WINDOW_TITLE
        if zone_kind == "source"
        else EXIT_SETUP_WINDOW_TITLE
        if zone_kind == "exit"
        else SETUP_WINDOW_TITLE
    )
    states = {channel: ChannelState(channel, frame_queue_size=1) for channel in CHANNELS}
    stop_event = threading.Event()
    threads = [
        threading.Thread(
            target=capture_worker,
            args=(states[channel], username, password, stream_type, stop_event),
            daemon=True,
            name=f"ZoneSetup-ch{channel}",
        )
        for channel in CHANNELS
    ]
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_title, zone_setup_mouse_callback, editor)
    for thread in threads:
        thread.start()
    print(f"[{zone_kind.upper()} ZONES] LMB x4 draw | RMB cancel/delete | P/N camera | S save | Q quit")
    try:
        while not stop_event.is_set():
            snapshot = states[editor.channel].snapshot()
            if snapshot.frame is None:
                display = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(
                    display,
                    f"ch{editor.channel}: {snapshot.status}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                display = setup_display_frame(snapshot.frame)
                editor.frame_size = (snapshot.frame.shape[1], snapshot.frame.shape[0])
            editor.display_size = (display.shape[1], display.shape[0])
            draw_zone_setup_overlay(display, editor)
            cv2.putText(
                display,
                f"ch{editor.channel} | zones={len(editor.zones())} | {path.name}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "LMB x4 draw | RMB cancel/delete | P/N camera | S save | Q quit",
                (12, display.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(window_title, display)
            key = cv2.waitKeyEx(10)
            if key < 0:
                continue
            ascii_key = key & 0xFF
            if ascii_key in (ord("q"), 27):
                break
            if ascii_key in (ord("p"), ord("P")):
                index = CHANNELS.index(editor.channel)
                editor.channel = CHANNELS[(index - 1) % len(CHANNELS)]
                editor.reset()
            elif ascii_key in (ord("n"), ord("N")):
                index = CHANNELS.index(editor.channel)
                editor.channel = CHANNELS[(index + 1) % len(CHANNELS)]
                editor.reset()
            elif ascii_key == ord("s"):
                save_zone_draft(path, editor.draft)
    finally:
        stop_event.set()
        for thread in threads:
            thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 0.5)
        cv2.destroyAllWindows()


# =============================================================================
# CLI and main
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stable multi-camera pose-box person ReID with local-track resurrection, "
            "trusted/candidate prototype banks, open-set thresholds, conservative "
            "merging, and optional reciprocal-zone gating."
        )
    )
    parser.add_argument(
        "--input",
        choices=("tvt", "new", "stat"),
        default=INPUT_MODE,
        help=(
            "Camera input profile. tvt=NVR multicam, new=hybrid static+TVT ch13, "
            "stat=single static camera. Also selects the zone JSON pair used for "
            "runtime and --setup-zones / --setup-source-zones / --setup-exit-zones."
        ),
    )
    parser.add_argument(
        "--model",
        default=DETECTOR_MODEL_PATH,
        help=(
            "Pose checkpoint filename under common_models/pose/. "
            "Downloaded there via Ultralytics when missing."
        ),
    )
    parser.add_argument(
        "--secondary-inference-mode",
        choices=("checkpoint", "static"),
        default="static",
        help=(
            "How hat/symbol stages are loaded. 'checkpoint' uses --hat-model and "
            "--symbol-model. 'static' ignores both filenames, discovers all "
            "*_bsN.engine files under common_models/hard_hat/engines and "
            "common_models/symbols/engines, preloads them per worker, and pads "
            "each call to the selected fixed batch size."
        ),
    )
    parser.add_argument(
        "--hat-model",
        default=HELMET_MODEL_NAME,
        help=(
            "Hard-hat detector filename under common_models/hard_hat/. "
            "Ignored in --secondary-inference-mode static and when "
            "--no-hats-step is set. Missing files list available "
            "hat models and terminate."
        ),
    )
    parser.add_argument(
        "--hats-step",
        dest="hats_step",
        action="store_true",
        default=HATS_STEP,
        help=(
            "Run the hat detector on person crops, then feed the closest hat "
            "to the symbol model (default)."
        ),
    )
    parser.add_argument(
        "--no-hats-step",
        dest="hats_step",
        action="store_false",
        help=(
            "Skip hat detection. Crop a heuristic head/hat zone from the person "
            "bbox/pose and feed it directly to the symbol model."
        ),
    )
    parser.add_argument(
        "--symbol-model",
        default=None,
        help=(
            "Optional six-class YOLO symbol detector filename under "
            "common_models/symbols/. Ignored in static mode. When omitted in "
            "checkpoint mode, the pose -> helmet pipeline "
            "runs without the third stage. Missing files list available symbol "
            "models and terminate."
        ),
    )
    parser.add_argument(
        "--symbol-preprocessing",
        choices=("none", "clahe"),
        default="clahe",
        help=(
            "Preprocessing applied only to 640x640 symbol-model hat crops. "
            "Use 'clahe' for the grayscale+CLAHE-trained weights."
        ),
    )
    parser.add_argument(
        "--symbol-conf",
        type=float,
        default=SYMBOL_CONFIDENCE,
        help="Confidence threshold for the third-stage symbol detector.",
    )
    parser.add_argument(
        "--helmet-head-max-distance",
        type=float,
        default=HELMET_HEAD_MAX_DISTANCE_RATIO,
        help=(
            "Maximum distance from visible head landmarks to a helmet bbox, "
            "normalized by shoulder-to-hip torso length. Person bbox height "
            "is used when torso keypoints are unavailable. Unmatched helmets "
            "do not enter symbol inference."
        ),
    )
    parser.add_argument(
        "--symbol-min-detections",
        type=int,
        default=SYMBOL_MIN_DETECTIONS_PER_GROUP,
        help=(
            "Minimum accumulated detections required independently for square, "
            "triangle, and circle before a binary code can be inferred."
        ),
    )
    parser.add_argument(
        "--symbol-min-frames",
        type=int,
        default=SYMBOL_MIN_DISTINCT_FRAMES_PER_GROUP,
        help=(
            "Minimum distinct processed frames contributing to every symbol group."
        ),
    )
    parser.add_argument(
        "--symbol-min-winner-share",
        type=float,
        default=SYMBOL_MIN_WINNER_SHARE,
        help="Minimum confidence-weighted share of the winning dotted/plain variant.",
    )
    parser.add_argument(
        "--symbol-min-vote-margin",
        type=float,
        default=SYMBOL_MIN_NORMALIZED_MARGIN,
        help="Minimum normalized confidence-weighted margin between variants.",
    )
    parser.add_argument(
        "--overlap-ambiguity-iou",
        type=float,
        default=OVERLAP_AMBIGUITY_IOU,
        help="Direct person-box IoU that immediately freezes identity evidence.",
    )
    parser.add_argument(
        "--overlap-ambiguity-containment",
        type=float,
        default=OVERLAP_AMBIGUITY_CONTAINMENT,
        help="Smaller-box containment fraction that freezes identity evidence.",
    )
    parser.add_argument(
        "--overlap-ambiguity-center-ratio",
        type=float,
        default=OVERLAP_AMBIGUITY_CENTER_RATIO,
        help="Maximum centre distance divided by the smaller person height.",
    )
    parser.add_argument(
        "--overlap-assignment-score-margin",
        type=float,
        default=OVERLAP_ASSIGNMENT_SCORE_MARGIN,
        help="Maximum score gap for two tracks competing for one detection.",
    )
    parser.add_argument(
        "--overlap-clear-frames",
        type=int,
        default=OVERLAP_AMBIGUITY_CLEAR_FRAMES,
        help="Consecutive separated frames required before fresh evidence collection.",
    )
    parser.add_argument(
        "--overlap-reconfirm-clean-frames",
        type=int,
        default=OVERLAP_RECONFIRM_CLEAN_FRAMES,
        help="Additional clean frames before rebuilding the symbol vote bank.",
    )
    parser.add_argument(
        "--stream-type",
        choices=("main", "sub"),
        default=DEFAULT_STREAM_TYPE,
    )
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument(
        "--conf",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help="Minimum confidence allowed to start a new local person track.",
    )
    parser.add_argument(
        "--detector-low-conf",
        type=float,
        default=DETECTOR_LOW_CONFIDENCE,
        help="YOLO threshold for recovery-only detections.",
    )
    parser.add_argument("--reid-model", default=REID_MODEL_NAME)
    parser.add_argument(
        "--reid-batch-size",
        type=int,
        default=REID_BATCH_SIZE,
        help="Maximum person crops per Torchreid GPU batch.",
    )
    parser.add_argument(
        "--frame-queue-size",
        type=int,
        default=CAPTURE_FRAME_QUEUE_SIZE,
        help="Per-camera bounded capture queue. Oldest frames are dropped on overflow.",
    )
    parser.add_argument(
        "--detector-batch-size",
        type=int,
        default=DETECTOR_BATCH_SIZE,
        help="Maximum camera frames per YOLO call; smaller batches reduce latency.",
    )
    parser.add_argument(
        "--detector-workers",
        type=int,
        default=DETECTOR_WORKERS,
        help=(
            "Number of independent YOLO Pose model instances. Cameras are split "
            "into balanced fixed groups across workers."
        ),
    )
    parser.add_argument(
        "--detector-result-queue-size",
        type=int,
        default=DETECTOR_RESULT_QUEUE_SIZE,
        help="Maximum completed YOLO batches waiting for the coordinator.",
    )
    parser.add_argument(
        "--no-explicit-cuda-streams",
        action="store_true",
        help="Use PyTorch's default CUDA stream instead of one stream per worker.",
    )
    parser.add_argument(
        "--overview-scheduler",
        choices=("motion", "max"),
        default="motion",
        help=(
            "Overview scheduling policy. 'motion' preserves the original motion/"
            "track heartbeat scheduler. 'max' submits the newest frame from every "
            "available overview worker immediately, without motion-dependent intervals."
        ),
    )
    parser.add_argument(
        "--workstation-infer-during-motion",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Run workstation segmentation even while ROI motion is active. Moving "
            "frames are rendered but never admitted to static area snapshots."
        ),
    )
    parser.add_argument(
        "--workstation-explicit-cuda-streams",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Give every workstation model worker its own CUDA stream (default on).",
    )
    parser.add_argument(
        "--max-effort",
        action="store_true",
        help=(
            "Convenience preset: max overview scheduling, zero batch gather, explicit "
            "CUDA streams, and workstation inference during motion. This maximizes "
            "submission pressure but cannot exceed the physical GPU throughput."
        ),
    )
    parser.add_argument(
        "--batch-gather-ms",
        type=float,
        default=INFERENCE_BATCH_GATHER_SECONDS * 1000.0,
        help="Maximum wait used to gather a detector micro-batch.",
    )
    parser.add_argument(
        "--reid-refresh-seconds",
        type=float,
        default=REID_REFRESH_SECONDS,
        help="Minimum OSNet refresh interval for an easy geometry-matched track.",
    )
    parser.add_argument(
        "--idle-scan-seconds",
        type=float,
        default=IDLE_CAMERA_SCAN_INTERVAL_SECONDS,
        help="Heartbeat interval for cameras with no motion and no local tracks.",
    )
    parser.add_argument(
        "--tracked-idle-scan-seconds",
        type=float,
        default=TRACKED_IDLE_SCAN_INTERVAL_SECONDS,
        help="Scan interval for cameras with tracks but no current scene motion.",
    )
    parser.add_argument(
        "--active-min-interval",
        type=float,
        default=ACTIVE_CAMERA_MIN_INTERVAL_SECONDS,
        help="Minimum interval between detector updates for active cameras.",
    )
    parser.add_argument(
        "--reid-queue-size",
        type=int,
        default=REID_TASK_QUEUE_SIZE,
        help="Maximum pending asynchronous OSNet crop tasks.",
    )
    parser.add_argument(
        "--reid-gather-ms",
        type=float,
        default=REID_WORKER_GATHER_SECONDS * 1000.0,
        help="Maximum wait used to gather one asynchronous OSNet batch.",
    )
    parser.add_argument(
        "--reid-result-max-age",
        type=float,
        default=REID_RESULT_MAX_AGE_SECONDS,
        help="Discard embeddings returned after this many seconds.",
    )
    parser.add_argument(
        "--ui-wait-ms",
        type=int,
        default=UI_WAIT_MS,
        help="OpenCV UI wait time; 1 ms gives the highest display refresh.",
    )
    parser.add_argument("--reid-weights", type=Path, default=DEFAULT_REID_WEIGHTS)
    parser.add_argument("--assign-threshold", type=float, default=ASSIGN_SIMILARITY_THRESHOLD)
    parser.add_argument("--assign-margin", type=float, default=ASSIGN_SECOND_BEST_MARGIN)
    parser.add_argument("--new-person-max-sim", type=float, default=NEW_PERSON_MAX_SIMILARITY)
    parser.add_argument("--merge-threshold", type=float, default=MERGE_SIMILARITY_THRESHOLD)
    parser.add_argument("--merge-margin", type=float, default=MERGE_SECOND_BEST_MARGIN)
    parser.add_argument("--zone-overlap", type=float, default=ZONE_BBOX_OVERLAP_MIN_FRACTION)
    parser.add_argument("--zones", type=Path, default=HANDOVER_ZONES_PATH)
    parser.add_argument(
        "--source-zones",
        type=Path,
        default=SOURCE_ZONES_PATH,
        help="Channel-wise production/source polygons used by behavior analysis.",
    )
    parser.add_argument(
        "--exit-zones",
        type=Path,
        default=EXIT_ZONES_PATH,
        help="Four-point overview zones that trigger confirmed-thief exit alerts.",
    )
    parser.add_argument(
        "--thief-exit-snapshot-dir",
        type=Path,
        default=THIEF_EXIT_SNAPSHOT_DIR,
        help="Directory for annotated confirmed-thief exit snapshots.",
    )
    parser.add_argument("--require-zone-handover", action="store_true")
    parser.add_argument("--setup-zones", action="store_true")
    parser.add_argument(
        "--setup-source-zones",
        action="store_true",
        help="Open the four-click editor for production/source polygons.",
    )
    parser.add_argument(
        "--setup-exit-zones",
        action="store_true",
        help="Open the four-click editor for confirmed-thief exit polygons.",
    )
    parser.add_argument("--setup-channel", type=int, default=CHANNELS[0])
    parser.add_argument(
        "--mode",
        choices=("inference", "markup-overview", "markup-workstation"),
        default="inference",
        help=(
            "inference runs all overview workers plus linked workstation feeds; "
            "markup-overview draws an arbitrary overview polygon for --workstation-id "
            "(works for feed=None overview-only IDs); "
            "markup-workstation draws that workstation camera's nugget ROI "
            "(requires a linked non-None channel)."
        ),
    )
    parser.add_argument("--workstation-id", type=int, default=None)
    parser.add_argument(
        "--workstation-zones",
        type=Path,
        default=WORKSTATION_ZONES_PATH,
        help="Overview polygons carrying global workstation IDs.",
    )
    parser.add_argument(
        "--workstation-rois",
        type=Path,
        default=WORKSTATION_ROIS_PATH,
        help="One nugget-analysis ROI per global workstation ID.",
    )
    parser.add_argument("--workstation-zone-name", default="")
    parser.add_argument(
        "--replace-workstation-zone",
        action="store_true",
        help="In markup-overview mode replace existing same-ID zones on that channel.",
    )
    parser.add_argument(
        "--gold-seg",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable instance segmentation in workstation workers (default on).",
    )
    parser.add_argument(
        "--gold-sem",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable semantic segmentation in workstation workers (default off).",
    )
    parser.add_argument(
        "--gold-seg-model",
        default="auto",
        help=(
            "Gold instance-seg checkpoint. 'auto' prefers common_models/gold_seg/"
            "engines/*_bs1.engine, then the configured PT checkpoint."
        ),
    )
    parser.add_argument("--gold-sem-model", default="auto")
    parser.add_argument("--gold-device", default=str(DEVICE))
    parser.add_argument("--gold-half", action=argparse.BooleanOptionalAction, default=USE_HALF)
    parser.add_argument("--gold-imgsz", type=int, default=640)
    parser.add_argument("--gold-conf", type=float, default=0.25)
    parser.add_argument("--gold-iou", type=float, default=0.70)
    parser.add_argument(
        "--gold-max-instance-px", type=int, default=WORKSTATION_MAX_INSTANCE_AREA_PX
    )
    parser.add_argument(
        "--workstation-static-seconds",
        type=float,
        default=WORKSTATION_STATIC_MIN_SECONDS,
    )
    parser.add_argument(
        "--workstation-static-samples",
        type=int,
        default=WORKSTATION_STATIC_MIN_MASK_EVALS,
    )
    parser.add_argument(
        "--require-workstation-rois",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exit if any configured workstation lacks a marked ROI.",
    )
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--hotspots", type=Path, default=HOTSPOT_CONFIG_PATH)
    parser.add_argument("--person-colors", type=Path, default=PERSON_COLORS_PATH)
    parser.add_argument("--web-host", default="127.0.0.1")
    parser.add_argument("--web-port", type=int, default=8080)
    parser.add_argument("--web-fps", type=float, default=8.0)
    parser.add_argument("--web-jpeg-quality", type=int, default=82)
    parser.add_argument("--web-max-width", type=int, default=1920)
    parser.add_argument("--no-browser-open", action="store_true")
    return parser.parse_args()


def validate_similarity(name: str, value: float) -> None:
    if not -1.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [-1, 1]")


def resolve_runtime_credentials() -> tuple[str, str, str, str, str, str]:
    nvr_username = ""
    nvr_password = ""
    static_username = os.environ.get("STATIC_CAMERA_LOGIN", "")
    static_password = os.environ.get("STATIC_CAMERA_PASSWORD", "")
    if INPUT_MODE in {"tvt", "new"}:
        try:
            nvr_username = os.environ["CAMERA_LOGIN"]
            nvr_password = os.environ["CAMERA_PASSWORD"]
        except KeyError as error:
            raise RuntimeError(
                "Set CAMERA_LOGIN and CAMERA_PASSWORD before running --input tvt/new."
            ) from error
    populate_channel_auth(
        nvr_username=nvr_username,
        nvr_password=nvr_password,
        static_username=static_username,
        static_password=static_password,
    )
    if INPUT_MODE == "stat":
        username, password = static_username, static_password
    else:
        username, password = nvr_username, nvr_password
    return (
        nvr_username, nvr_password, static_username, static_password,
        username, password,
    )


def main() -> None:
    global SYMBOL_MODEL_ACTIVE
    global HELMET_HEAD_MAX_DISTANCE_RATIO
    global SYMBOL_MIN_DETECTIONS_PER_GROUP
    global SYMBOL_MIN_DISTINCT_FRAMES_PER_GROUP
    global SYMBOL_MIN_WINNER_SHARE
    global SYMBOL_MIN_NORMALIZED_MARGIN
    global OVERLAP_AMBIGUITY_IOU
    global OVERLAP_AMBIGUITY_CONTAINMENT
    global OVERLAP_AMBIGUITY_CENTER_RATIO
    global OVERLAP_ASSIGNMENT_SCORE_MARGIN
    global OVERLAP_AMBIGUITY_CLEAR_FRAMES
    global OVERLAP_RECONFIRM_CLEAN_FRAMES
    global HELMET_MODEL_PATH
    global HATS_STEP
    global WORKSTATION_ZONE_CONFIG
    global WORKSTATION_ROI_CONFIG
    global SECURITY_COORDINATOR
    global WORKSTATION_WORKERS
    global EXIT_ZONE_CONFIG
    global THIEF_EXIT_MONITOR
    global HOTSPOT_CONFIG
    global PERSON_COLOR_CONFIG
    global WEB_UI_BRIDGE

    args = parse_args()
    HOTSPOT_CONFIG = HotspotConfig(args.hotspots)
    PERSON_COLOR_CONFIG = PersonColorConfig(args.person_colors)
    if args.web_fps <= 0.0:
        raise ValueError("--web-fps must be positive")
    if not 30 <= args.web_jpeg_quality <= 100:
        raise ValueError("--web-jpeg-quality must be in [30,100]")
    if args.web_max_width < 320:
        raise ValueError("--web-max-width must be at least 320")

    if args.max_effort:
        args.overview_scheduler = "max"
        args.batch_gather_ms = 0.0
        args.active_min_interval = 0.0
        args.no_explicit_cuda_streams = False
        args.workstation_explicit_cuda_streams = True
        args.workstation_infer_during_motion = True
    HATS_STEP = bool(args.hats_step)
    static_secondary = args.secondary_inference_mode == "static"
    SYMBOL_MODEL_ACTIVE = static_secondary or args.symbol_model is not None
    HELMET_HEAD_MAX_DISTANCE_RATIO = args.helmet_head_max_distance
    SYMBOL_MIN_DETECTIONS_PER_GROUP = args.symbol_min_detections
    SYMBOL_MIN_DISTINCT_FRAMES_PER_GROUP = args.symbol_min_frames
    SYMBOL_MIN_WINNER_SHARE = args.symbol_min_winner_share
    SYMBOL_MIN_NORMALIZED_MARGIN = args.symbol_min_vote_margin
    OVERLAP_AMBIGUITY_IOU = args.overlap_ambiguity_iou
    OVERLAP_AMBIGUITY_CONTAINMENT = args.overlap_ambiguity_containment
    OVERLAP_AMBIGUITY_CENTER_RATIO = args.overlap_ambiguity_center_ratio
    OVERLAP_ASSIGNMENT_SCORE_MARGIN = args.overlap_assignment_score_margin
    OVERLAP_AMBIGUITY_CLEAR_FRAMES = args.overlap_clear_frames
    OVERLAP_RECONFIRM_CLEAN_FRAMES = args.overlap_reconfirm_clean_frames

    if not 0.0 <= OVERLAP_AMBIGUITY_IOU <= 1.0:
        raise ValueError("--overlap-ambiguity-iou must be in [0,1]")
    if not 0.0 <= OVERLAP_AMBIGUITY_CONTAINMENT <= 1.0:
        raise ValueError("--overlap-ambiguity-containment must be in [0,1]")
    if OVERLAP_AMBIGUITY_CENTER_RATIO <= 0.0:
        raise ValueError("--overlap-ambiguity-center-ratio must be positive")
    if not 0.0 <= OVERLAP_ASSIGNMENT_SCORE_MARGIN <= 1.0:
        raise ValueError("--overlap-assignment-score-margin must be in [0,1]")
    if OVERLAP_AMBIGUITY_CLEAR_FRAMES < 1:
        raise ValueError("--overlap-clear-frames must be at least 1")
    if OVERLAP_RECONFIRM_CLEAN_FRAMES < 0:
        raise ValueError("--overlap-reconfirm-clean-frames must be non-negative")

    if args.input != INPUT_MODE:
        raise SystemExit(
            f"--input {args.input!r} does not match the import-time profile "
            f"{INPUT_MODE!r}. Relaunch with the desired --input."
        )
    (
        nvr_username, nvr_password, static_username, static_password,
        username, password,
    ) = resolve_runtime_credentials()

    if args.mode == "markup-overview":
        run_overview_workstation_markup(args, username, password)
        return
    if args.mode == "markup-workstation":
        run_workstation_roi_markup(args, username, password)
        return

    pose_model_path = resolve_common_model(
        args.model,
        task="pose",
        download_if_missing=True,
    )
    args.model = str(pose_model_path)

    helmet_model_path: Optional[Path] = None
    symbol_model_path: Optional[Path] = None
    helmet_static_engines: dict[int, Path] = {}
    symbol_static_engines: dict[int, Path] = {}

    if static_secondary:
        if HELMET_REID and HATS_STEP:
            helmet_static_engines = discover_static_engine_bank(
                HAT_ENGINES_DIR,
                task_name="helmet",
            )
        symbol_static_engines = discover_static_engine_bank(
            SYMBOL_ENGINES_DIR,
            task_name="symbol",
        )
        args.hat_model = None
        args.symbol_model = None
    else:
        if HELMET_REID and HATS_STEP:
            helmet_model_path = resolve_common_model(
                args.hat_model,
                task="hat",
                download_if_missing=False,
            )
        if args.symbol_model is not None:
            symbol_model_path = resolve_common_model(
                args.symbol_model,
                task="symbol",
                download_if_missing=False,
            )
        args.symbol_model = symbol_model_path

    HELMET_MODEL_PATH = helmet_model_path
    # Credentials and CHANNEL_AUTH were initialized before markup/inference branching.

    topology_errors = validate_simultaneous_visibility()
    if topology_errors:
        raise ValueError(
            "Invalid SIMULTANEOUS_VISIBILITY: " + "; ".join(topology_errors)
        )

    validate_similarity("--assign-threshold", args.assign_threshold)
    validate_similarity("--new-person-max-sim", args.new_person_max_sim)
    validate_similarity("--merge-threshold", args.merge_threshold)
    if args.new_person_max_sim >= args.assign_threshold:
        raise ValueError("--new-person-max-sim must be lower than --assign-threshold")
    if args.assign_margin < 0 or args.merge_margin < 0:
        raise ValueError("margins must be non-negative")
    if not 0.0 <= args.zone_overlap <= 1.0:
        raise ValueError("--zone-overlap must be in [0,1]")
    if not 0.0 <= args.detector_low_conf <= args.conf <= 1.0:
        raise ValueError(
            "Require 0 <= --detector-low-conf <= --conf <= 1"
        )
    if not 0.0 <= args.symbol_conf <= 1.0:
        raise ValueError("--symbol-conf must be in [0,1]")
    if args.helmet_head_max_distance <= 0.0:
        raise ValueError("--helmet-head-max-distance must be positive")
    if args.symbol_min_detections < 1:
        raise ValueError("--symbol-min-detections must be positive")
    if args.symbol_min_frames < 1:
        raise ValueError("--symbol-min-frames must be positive")
    if not 0.5 < args.symbol_min_winner_share <= 1.0:
        raise ValueError("--symbol-min-winner-share must be in (0.5,1]")
    if not 0.0 <= args.symbol_min_vote_margin <= 1.0:
        raise ValueError("--symbol-min-vote-margin must be in [0,1]")
    if args.reid_batch_size < 1:
        raise ValueError("--reid-batch-size must be positive")
    if args.frame_queue_size < 1:
        raise ValueError("--frame-queue-size must be positive")
    if not 1 <= args.detector_batch_size <= len(CHANNELS):
        raise ValueError(f"--detector-batch-size must be in [1,{len(CHANNELS)}]")
    if not 1 <= args.detector_workers <= len(CHANNELS):
        raise ValueError(f"--detector-workers must be in [1,{len(CHANNELS)}]")
    if args.detector_result_queue_size < 1:
        raise ValueError("--detector-result-queue-size must be positive")
    if args.batch_gather_ms < 0:
        raise ValueError("--batch-gather-ms must be non-negative")
    if args.reid_refresh_seconds < 0:
        raise ValueError("--reid-refresh-seconds must be non-negative")
    if args.idle_scan_seconds <= 0:
        raise ValueError("--idle-scan-seconds must be positive")
    if args.tracked_idle_scan_seconds <= 0:
        raise ValueError("--tracked-idle-scan-seconds must be positive")
    if args.active_min_interval < 0:
        raise ValueError("--active-min-interval must be non-negative")
    if args.reid_queue_size < 1:
        raise ValueError("--reid-queue-size must be positive")
    if args.reid_gather_ms < 0:
        raise ValueError("--reid-gather-ms must be non-negative")
    if args.reid_result_max_age <= 0:
        raise ValueError("--reid-result-max-age must be positive")
    if args.ui_wait_ms < 1:
        raise ValueError("--ui-wait-ms must be positive")
    if not 0.0 <= args.gold_conf <= 1.0:
        raise ValueError("--gold-conf must be in [0,1]")
    if not 0.0 <= args.gold_iou <= 1.0:
        raise ValueError("--gold-iou must be in [0,1]")
    if args.gold_max_instance_px <= 0:
        raise ValueError("--gold-max-instance-px must be positive")
    if args.workstation_static_seconds <= 0.0:
        raise ValueError("--workstation-static-seconds must be positive")
    if args.workstation_static_samples < 1:
        raise ValueError("--workstation-static-samples must be positive")
    if LINKED_WORKSTATION_CHANNEL_BY_ID and not args.gold_seg and not args.gold_sem:
        raise ValueError(
            "Enable at least one of --gold-seg or --gold-sem when linked workstation "
            "camera feeds are configured"
        )
    setup_modes = [args.setup_zones, args.setup_source_zones, args.setup_exit_zones]
    if sum(bool(value) for value in setup_modes) > 1:
        raise ValueError(
            "Use only one of --setup-zones, --setup-source-zones, or "
            "--setup-exit-zones at a time"
        )

    print(f"[CONFIG] input={INPUT_MODE}")
    print(f"[CONFIG] channels={CHANNELS}")
    print(
        "[CONFIG] channel_endpoints="
        + ", ".join(
            f"ch{channel}:{CHANNEL_URL_STYLES.get(channel)}@{CHANNEL_HOSTS.get(channel)}"
            for channel in CHANNELS
        )
    )
    print(
        f"[CONFIG] pose_detector={args.model} device={DEVICE} imgsz={args.imgsz} "
        f"low_conf={args.detector_low_conf:.3f} new_track_conf={args.conf:.3f}"
    )
    if HELMET_REID:
        if HATS_STEP:
            if static_secondary:
                helmet_source = (
                    f"helmet_static_batches={sorted(helmet_static_engines)} "
                    f"dir={HAT_ENGINES_DIR.resolve()}"
                )
            else:
                helmet_source = f"helmet_model={HELMET_MODEL_PATH}"
            helmet_config = (
                f"{helmet_source} "
                f"helmet_conf={HELMET_CONFIDENCE:.2f} helmet_imgsz={HELMET_IMAGE_SIZE} "
                f"head_max_distance={HELMET_HEAD_MAX_DISTANCE_RATIO:.3f} torso_lengths"
            )
        else:
            helmet_config = (
                "helmet_model=skipped(heuristic_hat_zone) "
                f"zone_size={HEURISTIC_HAT_ZONE_SIZE_FRACTION:.2f}*torso"
            )
        print(
            f"[CONFIG] mode=helmet_symbol_code_reid OSNet=disabled "
            f"hats_step={HATS_STEP} {helmet_config}"
        )
        symbol_source = (
            f"static_batches={sorted(symbol_static_engines)} dir={SYMBOL_ENGINES_DIR.resolve()}"
            if static_secondary
            else str(args.symbol_model or "disabled")
        )
        print(
            f"[CONFIG] secondary_inference_mode={args.secondary_inference_mode} "
            f"symbol_model={symbol_source} "
            f"symbol_preprocessing={args.symbol_preprocessing} "
            f"symbol_conf={args.symbol_conf:.3f} symbol_imgsz={SYMBOL_IMAGE_SIZE} "
            f"hat_padding={SYMBOL_HAT_PADDING_FRACTION:.2f}"
        )
        print(
            f"[CONFIG] symbol_vote_bank min_detections={SYMBOL_MIN_DETECTIONS_PER_GROUP} "
            f"min_frames={SYMBOL_MIN_DISTINCT_FRAMES_PER_GROUP} "
            f"winner_share={SYMBOL_MIN_WINNER_SHARE:.2f} "
            f"vote_margin={SYMBOL_MIN_NORMALIZED_MARGIN:.2f} "
            f"confirm_updates={SYMBOL_CODE_CONFIRMATION_UPDATES} "
            f"replace_updates={SYMBOL_CODE_REPLACEMENT_UPDATES}"
        )
        print(
            "[CONFIG] overlap_identity_guard "
            f"iou={OVERLAP_AMBIGUITY_IOU:.2f} "
            f"containment={OVERLAP_AMBIGUITY_CONTAINMENT:.2f} "
            f"center_ratio={OVERLAP_AMBIGUITY_CENTER_RATIO:.2f} "
            f"assignment_margin={OVERLAP_ASSIGNMENT_SCORE_MARGIN:.2f} "
            f"clear_frames={OVERLAP_AMBIGUITY_CLEAR_FRAMES} "
            f"reconfirm_clean_frames={OVERLAP_RECONFIRM_CLEAN_FRAMES}"
        )
    else:
        print(
            f"[CONFIG] reid={args.reid_model} weights={args.reid_weights.resolve()} "
            f"batch={args.reid_batch_size} refresh={args.reid_refresh_seconds:.2f}s"
        )
    print(
        f"[CONFIG] frame_queue={args.frame_queue_size} "
        f"detector_workers={args.detector_workers} "
        f"worker_batch={args.detector_batch_size} "
        f"streams={'default' if args.no_explicit_cuda_streams else 'explicit'} "
        f"gather={args.batch_gather_ms:.1f}ms ui_wait={args.ui_wait_ms}ms"
    )
    print(
        f"[CONFIG] overview_scheduler={args.overview_scheduler} "
        f"idle_scan={args.idle_scan_seconds:.3f}s "
        f"tracked_idle={args.tracked_idle_scan_seconds:.3f}s "
        f"active_min={args.active_min_interval:.3f}s"
    )
    print(
        f"[CONFIG] workstation_gpu streams="
        f"{'explicit' if args.workstation_explicit_cuda_streams else 'default'} "
        f"infer_during_motion={args.workstation_infer_during_motion} "
        f"max_effort={args.max_effort}"
    )
    if not HELMET_REID:
        print(
            f"[CONFIG] async_reid queue={args.reid_queue_size} "
            f"gather={args.reid_gather_ms:.1f}ms max_age={args.reid_result_max_age:.1f}s "
            f"assigned_refresh={args.reid_refresh_seconds:.2f}s"
        )
        print(
            f"[CONFIG] assign={args.assign_threshold:.3f} margin={args.assign_margin:.3f} "
            f"new_max={args.new_person_max_sim:.3f}"
        )
        print(
            f"[CONFIG] merge={args.merge_threshold:.3f} margin={args.merge_margin:.3f} "
            f"support={MERGE_MIN_SUPPORTING_SAMPLES}"
        )
    simultaneous_pairs = sorted({
        tuple(sorted((channel, other)))
        for channel, others in SIMULTANEOUS_VISIBILITY.items()
        for other in others
    })
    print(f"[CONFIG] simultaneous_visibility={simultaneous_pairs}")
    print(f"[CONFIG] require_zone_handover={args.require_zone_handover}")
    print(
        f"[CONFIG] source_zones={args.source_zones.resolve()} "
        f"exit_zones={args.exit_zones.resolve()} "
        f"ui_debug_runtime={RUNTIME_UI_FLAGS.snapshot()}"
    )

    if args.setup_zones:
        run_zone_setup(
            path=args.zones,
            username=username,
            password=password,
            stream_type=args.stream_type,
            start_channel=args.setup_channel,
            zone_kind="handover",
        )
        return
    if args.setup_source_zones:
        run_zone_setup(
            path=args.source_zones,
            username=username,
            password=password,
            stream_type=args.stream_type,
            start_channel=args.setup_channel,
            zone_kind="source",
        )
        return
    if args.setup_exit_zones:
        run_zone_setup(
            path=args.exit_zones,
            username=username,
            password=password,
            stream_type=args.stream_type,
            start_channel=args.setup_channel,
            zone_kind="exit",
        )
        return

    if HELMET_REID:
        reid_pipeline: ReIDPipeline = DisabledReIDPipeline()
    else:
        embedder = TorchreidEmbedder(
            args.reid_model,
            args.reid_weights,
            REID_DEVICE,
            batch_size=args.reid_batch_size,
        )
        reid_pipeline = AsyncReIDPipeline(
            embedder,
            task_queue_size=args.reid_queue_size,
            gather_seconds=args.reid_gather_ms / 1000.0,
            result_max_age_seconds=args.reid_result_max_age,
        )
    zone_config = HandoverZoneConfig(args.zones)
    source_zone_config = SourceZoneConfig(args.source_zones)
    EXIT_ZONE_CONFIG = ExitZoneConfig(args.exit_zones)
    THIEF_EXIT_MONITOR = ThiefExitMonitor(args.thief_exit_snapshot_dir)
    channel_states = {
        channel: ChannelState(channel, frame_queue_size=args.frame_queue_size)
        for channel in CHANNELS
    }
    trackers = {channel: LocalPersonTracker(channel) for channel in CHANNELS}
    registry = PersonRegistry(
        assign_threshold=args.assign_threshold,
        assign_margin=args.assign_margin,
        new_person_max_similarity=args.new_person_max_sim,
        merge_threshold=args.merge_threshold,
        merge_margin=args.merge_margin,
    )
    matcher = CrossCameraMatcher(
        minimum_bbox_overlap=args.zone_overlap,
        require_zone=args.require_zone_handover,
    )
    event_logger = EventLogger(args.log)
    event_logger.add_listener(UI_EVENT_BUS.from_pipeline_event)
    WORKSTATION_ZONE_CONFIG = WorkstationZoneConfig(args.workstation_zones)
    WORKSTATION_ROI_CONFIG = WorkstationRoiConfig(args.workstation_rois)
    SECURITY_COORDINATOR = SecurityCoordinator(registry, event_logger)
    WEB_UI_BRIDGE = WebUiBridge(
        RUNTIME_UI_FLAGS,
        UI_EVENT_BUS,
        hotspot_getter=HOTSPOT_CONFIG.snapshot,
        hotspot_saver=HOTSPOT_CONFIG.save_payload,
        thief_exit_snapshot_dir=args.thief_exit_snapshot_dir,
    )

    missing_rois = [
        workstation_id
        for workstation_id in LINKED_WORKSTATION_CHANNEL_BY_ID
        if WORKSTATION_ROI_CONFIG.roi_for(workstation_id) is None
    ]
    if args.require_workstation_rois and missing_rois:
        raise SystemExit(
            f"Missing workstation ROIs for {missing_rois}. Run --mode markup-workstation "
            "for each linked workstation or pass --no-require-workstation-rois."
        )

    gold_seg_model_path: Optional[Path] = None
    gold_sem_model_path: Optional[Path] = None
    if LINKED_WORKSTATION_CHANNEL_BY_ID and args.gold_seg:
        gold_seg_model_path = resolve_gold_model(
            args.gold_seg_model, GOLD_SEG_MODELS_DIR,
            DEFAULT_GOLD_SEG_MODEL_NAME, "gold instance-seg",
        )
    if LINKED_WORKSTATION_CHANNEL_BY_ID and args.gold_sem:
        gold_sem_model_path = resolve_gold_model(
            args.gold_sem_model, GOLD_SEM_MODELS_DIR,
            DEFAULT_GOLD_SEM_MODEL_NAME, "gold semantic",
        )
    print(
        f"[CONFIG] overview_channels={CHANNELS} "
        f"workstation_channel_by_id={WORKSTATION_CHANNEL_BY_ID} "
        f"linked_workstation_feeds={LINKED_WORKSTATION_CHANNEL_BY_ID}"
    )
    print(
        f"[CONFIG] workstation_zones={args.workstation_zones.resolve()} "
        f"workstation_rois={args.workstation_rois.resolve()} "
        f"gold_seg={gold_seg_model_path} gold_sem={gold_sem_model_path} "
        "static_reference=any_non_empty_mean "
        "settling_inherits_to_static=1"
    )

    stop_event = threading.Event()
    WORKSTATION_WORKERS = {
        workstation_id: WorkstationAnalysisWorker(
            workstation_id=workstation_id,
            channel=channel,
            username=username,
            password=password,
            stream_type=args.stream_type,
            roi_config=WORKSTATION_ROI_CONFIG,
            coordinator=SECURITY_COORDINATOR,
            event_logger=event_logger,
            args=args,
            seg_model_path=gold_seg_model_path,
            sem_model_path=gold_sem_model_path,
        )
        for workstation_id, channel in LINKED_WORKSTATION_CHANNEL_BY_ID.items()
    }

    detector_pool = DetectorWorkerPool(
        model_path=args.model,
        worker_count=args.detector_workers,
        worker_batch_size=args.detector_batch_size,
        image_size=args.imgsz,
        new_track_confidence=args.conf,
        detector_low_confidence=args.detector_low_conf,
        helmet_model_path=HELMET_MODEL_PATH if HATS_STEP else None,
        hats_step=HATS_STEP,
        symbol_model_path=args.symbol_model,
        secondary_inference_mode=args.secondary_inference_mode,
        helmet_static_engines=helmet_static_engines,
        symbol_static_engines=symbol_static_engines,
        symbol_preprocessing=args.symbol_preprocessing,
        symbol_confidence=args.symbol_conf,
        result_queue_size=args.detector_result_queue_size,
        use_explicit_cuda_streams=not args.no_explicit_cuda_streams,
    )
    print(f"[CONFIG] worker_groups={detector_pool.channel_groups}")

    capture_threads = [
        threading.Thread(
            target=capture_worker,
            args=(
                channel_states[channel],
                username,
                password,
                args.stream_type,
                stop_event,
            ),
            name=f"Capture-ch{channel}",
            daemon=True,
        )
        for channel in CHANNELS
    ]
    inference_thread = threading.Thread(
        target=inference_worker,
        args=(
            channel_states,
            stop_event,
            detector_pool,
            reid_pipeline,
            trackers,
            registry,
            matcher,
            zone_config,
            source_zone_config,
            event_logger,
            args.detector_batch_size,
            args.batch_gather_ms / 1000.0,
            args.idle_scan_seconds,
            args.tracked_idle_scan_seconds,
            args.active_min_interval,
            args.overview_scheduler,
            args.reid_refresh_seconds,
        ),
        name="ConcurrentYOLOPoseCoordinator",
        daemon=True,
    )

    for thread in capture_threads:
        thread.start()
    for worker in WORKSTATION_WORKERS.values():
        worker.start(stop_event)
    reid_pipeline.start(stop_event)
    detector_pool.start(stop_event)
    inference_thread.start()

    if WEB_UI_BRIDGE is None:
        raise RuntimeError("Web UI bridge was not initialized")
    web_server = LocalFlaskServer(
        WEB_UI_BRIDGE,
        args.web_host,
        args.web_port,
        open_browser=not args.no_browser_open,
    )
    web_server.start()
    emit_ui_event(
        "configuration",
        "Inference dashboard started; live status and event publication enabled",
        event_type="WEB_DASHBOARD_STARTED",
    )
    app_started_at = perf_counter()
    last_mosaic: Optional[np.ndarray] = None
    mosaic_recorder = MosaicRecorder()
    next_web_publish_at = 0.0
    next_tech_log_at = 0.0
    next_mosaic_build_at = 0.0
    loop_interval = 1.0 / max(1.0, args.web_fps)
    try:
        while not stop_event.is_set():
            loop_started = perf_counter()
            process_web_commands(
                WEB_UI_BRIDGE,
                mosaic_recorder,
                last_mosaic,
                zone_config,
                source_zone_config,
                channel_states=channel_states,
                event_logger=event_logger,
                detector_pool=detector_pool,
                reid_pipeline=reid_pipeline,
                stop_event=stop_event,
            )
            now = perf_counter()
            if mosaic_recorder.active or now >= next_mosaic_build_at or last_mosaic is None:
                mosaic = build_mosaic(
                    channel_states,
                    registry,
                    matcher,
                    zone_config,
                    event_logger,
                    args.stream_type,
                    args.log,
                    reid_pipeline,
                    detector_pool,
                    recording_active=mosaic_recorder.active,
                    recording_name=mosaic_recorder.name,
                )
                draw_recording_overlay(mosaic, mosaic_recorder)
                if mosaic_recorder.active:
                    mosaic_recorder.write(mosaic)
                last_mosaic = mosaic
                next_mosaic_build_at = now + (1.0 / RECORDING_FPS if mosaic_recorder.active else 1.0)
            if now >= next_web_publish_at:
                publish_web_sources(
                    WEB_UI_BRIDGE,
                    channel_states,
                    jpeg_quality=args.web_jpeg_quality,
                    max_width=args.web_max_width,
                )
                state, sources = build_web_state(
                    channel_states,
                    trackers,
                    registry,
                    detector_pool,
                    reid_pipeline,
                    mosaic_recorder,
                    app_started_at,
                )
                WEB_UI_BRIDGE.publish_state(state, sources)
                next_web_publish_at = now + 1.0 / args.web_fps
            if RUNTIME_UI_FLAGS.get("technical_log") and now >= next_tech_log_at:
                state, _sources = build_web_state(
                    channel_states,
                    trackers,
                    registry,
                    detector_pool,
                    reid_pipeline,
                    mosaic_recorder,
                    app_started_at,
                )
                tech = state["technical"]
                busy = sum(bool(item.get("busy")) for item in tech["detector_workers"])
                emit_ui_event(
                    "technical",
                    f"threads={tech['threads']} RSS={tech['rss_mb']:.0f}MB "
                    f"CUDA={tech['cuda_allocated_mb']:.0f}/{tech['cuda_reserved_mb']:.0f}MB "
                    f"detector_busy={busy}/{len(tech['detector_workers'])}",
                    event_type="TECH_STATUS",
                    details={
                        "threads": int(tech["threads"]),
                        "rss_mb": round(float(tech["rss_mb"])),
                        "cuda_allocated_mb": round(float(tech["cuda_allocated_mb"])),
                        "cuda_reserved_mb": round(float(tech["cuda_reserved_mb"])),
                        "busy": int(busy),
                        "workers": len(tech["detector_workers"]),
                    },
                )
                next_tech_log_at = now + WEB_TECH_LOG_INTERVAL_SECONDS
            elapsed = perf_counter() - loop_started
            stop_event.wait(max(0.0, loop_interval - elapsed))
    except KeyboardInterrupt:
        print("[APP] interrupted")
    finally:
        print("[APP] stopping")
        mosaic_recorder.stop()
        web_server.stop()
        stop_event.set()
        for thread in capture_threads:
            thread.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 0.5)
        for worker in WORKSTATION_WORKERS.values():
            worker.join(timeout=(OPEN_TIMEOUT_MS / 1000.0) + 1.0)
        inference_thread.join(timeout=3.0)
        detector_pool.join(timeout_per_worker=4.0)
        reid_pipeline.join(timeout=3.0)


if __name__ == "__main__":
    main()
