"""Headless bridge around general_view_static_dispatch_pipeline.py for Flask."""

from __future__ import annotations

import importlib.util
import json
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_DIR = REPO_ROOT / "helmet_pipeline_experiments"
PIPELINE_SCRIPT = PIPELINE_DIR / "general_view_static_dispatch_pipeline.py"

NOTIFY_EVENTS = {
    "CONCEALMENT_REVIEW_FLAG",
    "HELMET_CODE_CONFLICT",
    "HELMET_CODE_ASSIGNED",
    "HELMET_CODE_INFERRED",
    "HELMET_PERSON_CREATED",
}


def _load_pipeline_module():
    if str(PIPELINE_DIR) not in sys.path:
        sys.path.insert(0, str(PIPELINE_DIR))
    module_name = "general_view_static_dispatch_pipeline"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, PIPELINE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load pipeline module from {PIPELINE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    # Zone JSON defaults are relative to CWD; prefer the pipeline directory.
    previous_cwd = Path.cwd()
    try:
        os.chdir(PIPELINE_DIR)
        spec.loader.exec_module(module)
    finally:
        os.chdir(previous_cwd)
    return module


@dataclass
class PipelineService:
    """Owns capture + inference threads without OpenCV GUI windows."""

    running: bool = False
    paused: bool = False
    connected: bool = False
    active_channel: Optional[int] = None
    error: Optional[str] = None
    started_at: float = 0.0

    _module: Any = field(default=None, repr=False)
    _args: Any = field(default=None, repr=False)
    _stop_event: Optional[threading.Event] = field(default=None, repr=False)
    _channel_states: dict = field(default_factory=dict, repr=False)
    _trackers: dict = field(default_factory=dict, repr=False)
    _registry: Any = field(default=None, repr=False)
    _event_logger: Any = field(default=None, repr=False)
    _zone_config: Any = field(default=None, repr=False)
    _source_zone_config: Any = field(default=None, repr=False)
    _detector_pool: Any = field(default=None, repr=False)
    _reid_pipeline: Any = field(default=None, repr=False)
    _capture_threads: list = field(default_factory=list, repr=False)
    _inference_thread: Optional[threading.Thread] = field(default=None, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _notify_queue: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=200), repr=False)
    _username: str = ""
    _password: str = ""
    _frame_cache: dict = field(default_factory=dict, repr=False)

    def start(self, argv: Optional[list[str]] = None) -> None:
        with self._lock:
            if self.running:
                return
            self.error = None
            try:
                self._module = _load_pipeline_module()
                self._boot(argv or self.default_argv())
                self.running = True
                self.paused = False
                self.connected = True
                self.started_at = time.time()
                if self.active_channel is None and self.channels:
                    self.active_channel = self.channels[0]
            except Exception as error:
                self.error = str(error)
                self.running = False
                self.connected = False
                self.stop()
                raise

    def stop(self) -> None:
        with self._lock:
            if self._stop_event is not None:
                self._stop_event.set()
            stop_event = self._stop_event
            capture_threads = list(self._capture_threads)
            inference_thread = self._inference_thread
            detector_pool = self._detector_pool
            reid_pipeline = self._reid_pipeline

        if stop_event is not None:
            for thread in capture_threads:
                thread.join(timeout=2.0)
            if inference_thread is not None:
                inference_thread.join(timeout=3.0)
            if detector_pool is not None:
                detector_pool.join(timeout_per_worker=4.0)
            if reid_pipeline is not None:
                reid_pipeline.join(timeout=3.0)

        with self._lock:
            self.running = False
            self.connected = False
            self._capture_threads = []
            self._inference_thread = None

    @property
    def channels(self) -> list[int]:
        module = self._module
        if module is None:
            return []
        return list(module.CHANNELS)

    @staticmethod
    def default_argv() -> list[str]:
        return [
            "--model",
            os.environ.get("POSE_MODEL", "yolo11n-pose.engine"),
            "--hat-model",
            os.environ.get("HAT_MODEL", "yolo26n_head_hat.pt"),
            "--symbol-model",
            os.environ.get("SYMBOL_MODEL", "yolo26n_sym_clahe_0p6293.pt"),
            "--symbol-preprocessing",
            "clahe",
            "--symbol-conf",
            "0.25",
            "--stream-type",
            "sub",
            "--imgsz",
            "896",
            "--hats-step",
            "--detector-workers",
            "1",
            "--detector-batch-size",
            "1",
            "--frame-queue-size",
            "1",
            "--idle-scan-seconds",
            "0.001",
            "--tracked-idle-scan-seconds",
            "0.001",
            "--active-min-interval",
            "0",
            "--batch-gather-ms",
            "0",
            "--no-explicit-cuda-streams",
            "--helmet-head-max-distance",
            "0.10",
            "--symbol-min-detections",
            "6",
            "--symbol-min-frames",
            "3",
            "--symbol-min-winner-share",
            "0.64",
            "--symbol-min-vote-margin",
            "0.20",
            "--secondary-inference-mode",
            os.environ.get("SECONDARY_INFERENCE_MODE", "checkpoint"),
        ]

    def _boot(self, argv: list[str]) -> None:
        module = self._module
        previous_argv = sys.argv[:]
        previous_cwd = Path.cwd()
        os.chdir(PIPELINE_DIR)
        try:
            sys.argv = [str(PIPELINE_SCRIPT), *argv]
            args = module.parse_args()

            module.HATS_STEP = bool(args.hats_step)
            static_secondary = args.secondary_inference_mode == "static"
            module.SYMBOL_MODEL_ACTIVE = static_secondary or args.symbol_model is not None
            module.HELMET_HEAD_MAX_DISTANCE_RATIO = args.helmet_head_max_distance
            module.SYMBOL_MIN_DETECTIONS_PER_GROUP = args.symbol_min_detections
            module.SYMBOL_MIN_DISTINCT_FRAMES_PER_GROUP = args.symbol_min_frames
            module.SYMBOL_MIN_WINNER_SHARE = args.symbol_min_winner_share
            module.SYMBOL_MIN_NORMALIZED_MARGIN = args.symbol_min_vote_margin

            pose_model_path = module.resolve_common_model(
                args.model, task="pose", download_if_missing=True
            )
            args.model = str(pose_model_path)

            helmet_model_path = None
            helmet_static_engines: dict[int, Path] = {}
            symbol_static_engines: dict[int, Path] = {}
            if module.HELMET_REID and module.HATS_STEP:
                if static_secondary:
                    helmet_static_engines = module.discover_static_engine_bank(
                        module.HAT_ENGINES_DIR, task_name="hat"
                    )
                else:
                    helmet_model_path = module.resolve_common_model(
                        args.hat_model, task="hat", download_if_missing=False
                    )
            module.HELMET_MODEL_PATH = helmet_model_path

            symbol_model_path = None
            if static_secondary:
                symbol_static_engines = module.discover_static_engine_bank(
                    module.SYMBOL_ENGINES_DIR, task_name="symbol"
                )
            elif args.symbol_model is not None:
                symbol_model_path = module.resolve_common_model(
                    args.symbol_model, task="symbol", download_if_missing=False
                )
            args.symbol_model = symbol_model_path

            if module.STATIC_CAM:
                username = os.environ.get("STATIC_CAMERA_LOGIN", "")
                password = os.environ.get("STATIC_CAMERA_PASSWORD", "")
            else:
                username = os.environ["CAMERA_LOGIN"]
                password = os.environ["CAMERA_PASSWORD"]
            self._username = username
            self._password = password

            if module.HELMET_REID:
                reid_pipeline = module.DisabledReIDPipeline()
            else:
                embedder = module.TorchreidEmbedder(
                    args.reid_model,
                    args.reid_weights,
                    module.REID_DEVICE,
                    batch_size=args.reid_batch_size,
                )
                reid_pipeline = module.AsyncReIDPipeline(
                    embedder,
                    task_queue_size=args.reid_queue_size,
                    gather_seconds=args.reid_gather_ms / 1000.0,
                    result_max_age_seconds=args.reid_result_max_age,
                )

            zones_path = args.zones if args.zones.is_absolute() else PIPELINE_DIR / args.zones
            source_zones_path = (
                args.source_zones
                if args.source_zones.is_absolute()
                else PIPELINE_DIR / args.source_zones
            )
            log_path = args.log if args.log.is_absolute() else PIPELINE_DIR / args.log

            zone_config = module.HandoverZoneConfig(zones_path)
            source_zone_config = module.SourceZoneConfig(source_zones_path)
            channel_states = {
                channel: module.ChannelState(channel, frame_queue_size=args.frame_queue_size)
                for channel in module.CHANNELS
            }
            trackers = {
                channel: module.LocalPersonTracker(channel) for channel in module.CHANNELS
            }
            registry = module.PersonRegistry(
                assign_threshold=args.assign_threshold,
                assign_margin=args.assign_margin,
                new_person_max_similarity=args.new_person_max_sim,
                merge_threshold=args.merge_threshold,
                merge_margin=args.merge_margin,
            )
            matcher = module.CrossCameraMatcher(
                minimum_bbox_overlap=args.zone_overlap,
                require_zone=args.require_zone_handover,
            )
            event_logger = module.EventLogger(log_path)
            event_logger.add_listener(self._on_event)

            stop_event = threading.Event()
            detector_pool = module.DetectorWorkerPool(
                model_path=args.model,
                worker_count=args.detector_workers,
                worker_batch_size=args.detector_batch_size,
                image_size=args.imgsz,
                new_track_confidence=args.conf,
                detector_low_confidence=args.detector_low_conf,
                helmet_model_path=module.HELMET_MODEL_PATH if module.HATS_STEP else None,
                hats_step=module.HATS_STEP,
                symbol_model_path=args.symbol_model,
                secondary_inference_mode=args.secondary_inference_mode,
                helmet_static_engines=helmet_static_engines,
                symbol_static_engines=symbol_static_engines,
                symbol_preprocessing=args.symbol_preprocessing,
                symbol_confidence=args.symbol_conf,
                result_queue_size=args.detector_result_queue_size,
                use_explicit_cuda_streams=not args.no_explicit_cuda_streams,
            )

            capture_threads = [
                threading.Thread(
                    target=module.capture_worker,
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
                for channel in module.CHANNELS
            ]
            inference_thread = threading.Thread(
                target=self._inference_loop,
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
                    args,
                ),
                name="FlaskPipelineCoordinator",
                daemon=True,
            )

            for thread in capture_threads:
                thread.start()
            reid_pipeline.start(stop_event)
            detector_pool.start(stop_event)
            inference_thread.start()

            self._args = args
            self._stop_event = stop_event
            self._channel_states = channel_states
            self._trackers = trackers
            self._registry = registry
            self._event_logger = event_logger
            self._zone_config = zone_config
            self._source_zone_config = source_zone_config
            self._detector_pool = detector_pool
            self._reid_pipeline = reid_pipeline
            self._capture_threads = capture_threads
            self._inference_thread = inference_thread
        finally:
            sys.argv = previous_argv
            os.chdir(previous_cwd)

    def _inference_loop(
        self,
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
        args,
    ) -> None:
        module = self._module
        module.inference_worker(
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
            args.reid_refresh_seconds,
        )

    def _on_event(self, row: dict, message: str) -> None:
        payload = {
            "timestamp": row.get("timestamp"),
            "event": row.get("event"),
            "person_id": row.get("person_id"),
            "channel": row.get("channel"),
            "local_id": row.get("local_id"),
            "confidence": row.get("confidence"),
            "details": row.get("details"),
            "message": message,
            "notify": row.get("event") in NOTIFY_EVENTS,
        }
        try:
            self._notify_queue.put_nowait(payload)
        except queue.Full:
            try:
                self._notify_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._notify_queue.put_nowait(payload)
            except queue.Full:
                pass

    def set_active_channel(self, channel: int) -> None:
        if channel not in self.channels:
            raise ValueError(f"Channel {channel} is not configured")
        self.active_channel = channel

    def get_frame_jpeg(self, channel: int, *, raw: bool = False, quality: int = 80) -> Optional[bytes]:
        cache_key = (channel, bool(raw))
        if self.paused and cache_key in self._frame_cache:
            return self._frame_cache[cache_key]

        state = self._channel_states.get(channel)
        if state is None:
            return self._frame_cache.get(cache_key)
        snapshot = state.snapshot()
        frame = snapshot.frame if raw else snapshot.processed_frame
        if frame is None:
            frame = snapshot.frame
        if frame is None:
            return self._frame_cache.get(cache_key)
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(quality, 40, 95))],
        )
        if not ok:
            return self._frame_cache.get(cache_key)
        payload = encoded.tobytes()
        self._frame_cache[cache_key] = payload
        return payload

    def status_payload(self) -> dict:
        channels_payload = []
        total_visible = 0
        total_confirmed = 0
        inference_samples: list[float] = []
        fps_samples: list[float] = []

        for channel in self.channels:
            state = self._channel_states.get(channel)
            tracker = self._trackers.get(channel)
            if state is None:
                continue
            snapshot = state.snapshot()
            tracks = []
            if tracker is not None:
                for track in tracker.visible_tracks():
                    tracks.append(
                        {
                            "local_id": track.local_id,
                            "global_id": track.global_id,
                            "helmet_code": track.helmet_code,
                            "helmet_code_bits": track.helmet_code_bits,
                            "helmet_code_confidence": round(
                                float(track.helmet_code_confidence), 3
                            ),
                            "confidence": round(float(track.confidence), 3),
                            "behavior_flagged": bool(track.behavior_flagged),
                            "behavior_reason": track.behavior_reason,
                            "confirmed": bool(track.confirmed),
                        }
                    )
            total_visible += int(snapshot.visible_people)
            total_confirmed += int(snapshot.confirmed_people)
            if snapshot.inference_ms > 0:
                inference_samples.append(float(snapshot.inference_ms))
            if snapshot.processed_fps > 0:
                fps_samples.append(float(snapshot.processed_fps))
            channels_payload.append(
                {
                    "channel": channel,
                    "status": snapshot.status,
                    "visible_people": snapshot.visible_people,
                    "confirmed_people": snapshot.confirmed_people,
                    "capture_fps": round(float(snapshot.capture_fps), 2),
                    "processed_fps": round(float(snapshot.processed_fps), 2),
                    "inference_ms": round(float(snapshot.inference_ms), 1),
                    "motion_active": bool(snapshot.motion_active),
                    "has_frame": snapshot.frame is not None,
                    "has_processed": snapshot.processed_frame is not None,
                    "tracks": tracks,
                }
            )

        registry_stats = self._registry.stats() if self._registry is not None else {}
        events = []
        if self._event_logger is not None:
            events = self._event_logger.recent_event_rows(40)

        return {
            "running": self.running,
            "paused": self.paused,
            "connected": self.connected and self.running and self.error is None,
            "error": self.error,
            "active_channel": self.active_channel,
            "channels": channels_payload,
            "camera_name": (
                f"Camera {self.active_channel}"
                if self.active_channel is not None
                else "No camera"
            ),
            "inference_ms": round(
                float(np.mean(inference_samples)) if inference_samples else 0.0, 1
            ),
            "fps": round(float(np.mean(fps_samples)) if fps_samples else 0.0, 1),
            "persons": total_visible,
            "confirmed_persons": total_confirmed,
            "registry": registry_stats,
            "events": events,
            "recent_messages": (
                self._event_logger.recent(12) if self._event_logger is not None else []
            ),
            "host": getattr(self._module, "HOST", None) if self._module else None,
            "static_cam": bool(getattr(self._module, "STATIC_CAM", False))
            if self._module
            else False,
        }

    def get_source_zones(self, channel: Optional[int] = None) -> dict:
        if self._source_zone_config is None:
            return {"channels": {}}
        version, zones_by_channel, errors = self._source_zone_config.snapshot()
        payload = {"version": version, "errors": list(errors), "channels": {}}
        selected = [channel] if channel is not None else list(zones_by_channel)
        for ch in selected:
            zones = zones_by_channel.get(ch, tuple())
            payload["channels"][str(ch)] = [
                {
                    "name": zone.name,
                    "points": [list(point) for point in zone.points],
                }
                for zone in zones
            ]
        return payload

    def save_source_zones(self, channel: int, zones: list[dict]) -> dict:
        if self._module is None or self._source_zone_config is None:
            raise RuntimeError("Pipeline is not running")
        if channel not in self.channels:
            raise ValueError(f"Channel {channel} is not configured")

        # Validate each zone with the pipeline parser.
        validated: list[dict] = []
        for index, raw in enumerate(zones):
            zone = self._module.SourceZoneConfig._parse_zone(channel, raw, index)
            validated.append(
                {
                    "name": zone.name,
                    "points": [list(point) for point in zone.points],
                }
            )

        draft = self._module.load_zone_draft(self._source_zone_config.path)
        draft[channel] = validated
        # Preserve only configured channels.
        cleaned = {ch: draft.get(ch, []) for ch in self.channels}
        self._module.save_zone_draft(self._source_zone_config.path, cleaned)
        self._source_zone_config.reload()
        return self.get_source_zones(channel)

    def pop_notifications(self, timeout: float = 15.0) -> list[dict]:
        items: list[dict] = []
        try:
            first = self._notify_queue.get(timeout=timeout)
            items.append(first)
        except queue.Empty:
            return items
        while True:
            try:
                items.append(self._notify_queue.get_nowait())
            except queue.Empty:
                break
        return items


SERVICE = PipelineService()
