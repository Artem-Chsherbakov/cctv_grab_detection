#!/usr/bin/env python3
"""Localhost-only Flask dashboard support for the workstation pipeline.

The module deliberately knows nothing about YOLO, trackers, or cameras. The
inference script publishes JPEGs and plain dictionaries into ``WebUiBridge``;
Flask only serves those cached values and submits small commands back.
"""
from __future__ import annotations

import json
import math
import queue
import threading
import time
import webbrowser
from collections import deque
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.serving import make_server


def _json_safe(value: Any) -> Any:
    """Convert live pipeline values to strict JSON-compatible primitives.

    Pipeline snapshots may contain NumPy scalar values, tuples, paths, or
    non-finite floats. Flask's JSON provider does not guarantee support for
    those types, and a single unsupported value would otherwise make the whole
    dashboard status request fail.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat(timespec="milliseconds")
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset, deque)):
        return [_json_safe(item) for item in value]

    # NumPy scalar types expose item(), but importing NumPy into the web module
    # would unnecessarily couple Flask to the inference stack.
    item_method = getattr(value, "item", None)
    if callable(item_method):
        try:
            scalar = item_method()
        except Exception:
            scalar = value
        if scalar is not value:
            return _json_safe(scalar)

    # The status endpoint must remain available even if a future diagnostic
    # field introduces a new lightweight value type.
    return str(value)


@dataclass(frozen=True)
class WebCommand:
    name: str
    submitted_at: float
    payload: dict[str, Any]


class RuntimeUiFlags:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._values = {
            "technical_log": False,
            "debug_ui": False,
            "show_hotspots": False,
        }

    def snapshot(self) -> dict[str, bool]:
        with self._lock:
            return dict(self._values)

    def get(self, name: str) -> bool:
        with self._lock:
            return bool(self._values.get(name, False))

    def set(self, name: str, value: bool) -> bool:
        if name not in self._values:
            raise KeyError(name)
        with self._lock:
            self._values[name] = bool(value)
            return self._values[name]

    def toggle(self, name: str) -> bool:
        if name not in self._values:
            raise KeyError(name)
        with self._lock:
            self._values[name] = not self._values[name]
            return self._values[name]

    def reset(self) -> None:
        with self._lock:
            for name in self._values:
                self._values[name] = False


class UiEventBus:
    """Human-oriented live event stream with optional recording sidecar."""

    def __init__(self, flags: RuntimeUiFlags, max_events: int = 1200) -> None:
        self.flags = flags
        self._lock = threading.RLock()
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self._next_id = 1
        self._record_handle = None
        self._record_path: Optional[Path] = None

    def _category_visible(self, category: str) -> bool:
        if category == "technical":
            return self.flags.get("technical_log")
        if category == "object_debug":
            return self.flags.get("debug_ui")
        if category == "hotspot":
            return self.flags.get("show_hotspots")
        return True

    def emit(
        self,
        category: str,
        message: str,
        *,
        severity: str = "info",
        channel: Optional[int] = None,
        local_id: Optional[int] = None,
        person_id: Optional[int] = None,
        workstation_id: Optional[int] = None,
        event_type: str = "",
        details: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        if not self._category_visible(category):
            return None
        now = datetime.now().astimezone()
        with self._lock:
            event = {
                "id": self._next_id,
                "timestamp": now.isoformat(timespec="milliseconds"),
                "clock": now.strftime("%H:%M:%S"),
                "category": category,
                "severity": severity,
                "event_type": event_type or category,
                "message": str(message),
                "channel": channel,
                "local_id": local_id,
                "person_id": person_id,
                "workstation_id": workstation_id,
                "details": details or {},
            }
            self._next_id += 1
            self._events.appendleft(event)
            if self._record_handle is not None and category not in {"configuration", "recording"}:
                self._record_handle.write(
                    f"{event['timestamp']} [{category.upper()}] {message}\n"
                )
                self._record_handle.flush()
            return dict(event)

    @staticmethod
    def _as_int(value: Any) -> Optional[int]:
        try:
            if value in (None, ""):
                return None
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _details_map(text: str) -> dict[str, str]:
        output: dict[str, str] = {}
        for item in str(text or "").split(";"):
            if "=" not in item:
                continue
            key, value = item.split("=", 1)
            output[key.strip()] = value.strip()
        return output

    def from_pipeline_event(self, row: dict[str, Any], _raw_message: str) -> None:
        event = str(row.get("event", ""))
        channel = self._as_int(row.get("channel"))
        local_id = self._as_int(row.get("local_id"))
        person_id = self._as_int(row.get("person_id"))
        details = self._details_map(str(row.get("details", "")))
        workstation_id = self._as_int(details.get("workstation"))
        pid = f"P{person_id}" if person_id is not None else "P?"
        lid = f"L{local_id}" if local_id is not None else "L?"
        ch = f"channel {channel}" if channel is not None else "an unknown channel"

        if event in {"HELMET_CODE_ASSIGNED", "PERSON_RECOGNIZED", "PERSON_CREATED_PROVISIONAL", "HELMET_PERSON_CREATED"}:
            self.emit(
                "identity",
                f"{ch.capitalize()} associates local track {lid} with person {pid}",
                channel=channel,
                local_id=local_id,
                person_id=person_id,
                event_type=event,
            )
        elif event in {"LOCAL_TRACK_RECOVERED"}:
            self.emit(
                "track",
                f"{ch.capitalize()} recovered local track {lid}",
                channel=channel,
                local_id=local_id,
                person_id=person_id,
                event_type=event,
            )
        elif event in {"TRACK_LOST", "LOCAL_TRACK_LOST"}:
            self.emit(
                "track",
                f"{ch.capitalize()} lost local track {lid}",
                channel=channel,
                local_id=local_id,
                person_id=person_id,
                event_type=event,
            )
        elif event == "WORKSTATION_SETTLING_COMPLETE":
            conclusion = str(details.get("conclusion", ""))
            mean_loss = details.get("mean_area_loss", "?")
            self.emit(
                "security",
                f"WS{workstation_id or '?'} settling conclusion: {conclusion}; "
                f"mean area loss {mean_loss}px",
                severity="danger" if conclusion == "STEAL" else "info",
                channel=channel,
                workstation_id=workstation_id,
                event_type=event,
                details=details,
            )
        elif event == "WORKSTATION_STEAL":
            incident = details.get("incident", "?")
            self.emit(
                "security",
                f"WS{workstation_id or '?'} reports a steal event (incident {incident})",
                severity="danger",
                channel=channel,
                workstation_id=workstation_id,
                event_type=event,
                details=details,
            )
        elif event == "THIEF_CONFIRMED":
            self.emit(
                "security",
                f"{pid} is confirmed as thief for WS{workstation_id or '?'}",
                severity="danger",
                channel=channel,
                local_id=local_id,
                person_id=person_id,
                workstation_id=workstation_id,
                event_type=event,
            )
        elif event in {"PRE_STEAL_POSE_SUSPECT", "POST_STEAL_SUSPECT"}:
            self.emit(
                "security",
                f"{pid if person_id is not None else lid} is marked suspect near WS{workstation_id or '?'}",
                severity="warning",
                channel=channel,
                local_id=local_id,
                person_id=person_id,
                workstation_id=workstation_id,
                event_type=event,
            )
        elif event in {"SECURITY_STATUS_REFUTED", "SUSPECT_TIMEOUT_CLEARED"}:
            self.emit(
                "security",
                f"Suspect status cleared for {pid if person_id is not None else lid}",
                channel=channel,
                local_id=local_id,
                person_id=person_id,
                workstation_id=workstation_id,
                event_type=event,
            )
        elif event == "THIEF_EXIT":
            zone = details.get("zone", "exit")
            self.emit(
                "security",
                f"THIEF EXIT: {pid} / {lid} reached {zone} on channel {channel}",
                severity="danger",
                channel=channel,
                local_id=local_id,
                person_id=person_id,
                event_type=event,
                details=details,
            )
        elif event in {"HANDOVER_MATCH", "IDENTITY_REPLACED", "IDENTITY_DETACHED"}:
            self.emit(
                "identity",
                f"Identity update for {pid} / {lid} on {ch}",
                channel=channel,
                local_id=local_id,
                person_id=person_id,
                event_type=event,
                details=details,
            )
        elif self.flags.get("technical_log"):
            self.emit(
                "technical",
                f"{event}: {_raw_message}",
                channel=channel,
                local_id=local_id,
                person_id=person_id,
                workstation_id=workstation_id,
                event_type=event,
                details=details,
            )

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self._next_id = 1

    def recent(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in list(self._events)[: max(1, limit)]]

    def start_recording(self, path: Path) -> Path:
        with self._lock:
            self.stop_recording()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._record_handle = path.open("w", encoding="utf-8", buffering=1)
            self._record_path = path
            self._record_handle.write(
                f"{datetime.now().astimezone().isoformat(timespec='milliseconds')} "
                "[RECORDING] event log started\n"
            )
            return path

    def stop_recording(self) -> Optional[Path]:
        with self._lock:
            path = self._record_path
            if self._record_handle is not None:
                self._record_handle.write(
                    f"{datetime.now().astimezone().isoformat(timespec='milliseconds')} "
                    "[RECORDING] event log stopped\n"
                )
                self._record_handle.close()
            self._record_handle = None
            self._record_path = None
            return path


class WebUiBridge:
    def __init__(
        self,
        flags: RuntimeUiFlags,
        events: UiEventBus,
        *,
        hotspot_getter: Callable[[], dict[str, Any]],
        hotspot_saver: Callable[[dict[str, Any]], dict[str, Any]],
        thief_exit_snapshot_dir: Optional[Path] = None,
    ) -> None:
        self.flags = flags
        self.events = events
        self._hotspot_getter = hotspot_getter
        self._hotspot_saver = hotspot_saver
        self.thief_exit_snapshot_dir = (
            None if thief_exit_snapshot_dir is None else Path(thief_exit_snapshot_dir)
        )
        self._condition = threading.Condition(threading.RLock())
        self._frames: dict[str, tuple[int, bytes]] = {}
        self._sources: list[dict[str, Any]] = []
        self._state: dict[str, Any] = {"running": False}
        self._commands: queue.Queue[WebCommand] = queue.Queue(maxsize=64)
        self._closed = False

    def publish_source(self, key: str, jpeg_bytes: bytes) -> None:
        with self._condition:
            revision = self._frames.get(key, (0, b""))[0] + 1
            self._frames[key] = (revision, jpeg_bytes)
            self._condition.notify_all()

    def publish_state(
        self,
        state: dict[str, Any],
        sources: list[dict[str, Any]],
    ) -> None:
        safe_state = _json_safe(state)
        safe_sources = _json_safe(sources)
        with self._condition:
            self._state = safe_state
            self._sources = safe_sources

    def frame_snapshot(self, key: str) -> Optional[tuple[int, bytes]]:
        """Return the newest encoded frame without opening a streaming request."""
        with self._condition:
            current = self._frames.get(key)
            if current is None:
                return None
            revision, jpeg = current
            return int(revision), jpeg

    def status(self) -> dict[str, Any]:
        with self._condition:
            payload = dict(self._state)
            sources: list[dict[str, Any]] = []
            for item in self._sources:
                source = dict(item)
                current = self._frames.get(str(source.get("key", "")))
                source["frame_revision"] = 0 if current is None else int(current[0])
                sources.append(source)
            payload["sources"] = sources
        payload["flags"] = self.flags.snapshot()
        payload["events"] = self.events.recent(160)
        return _json_safe(payload)

    def submit_command(self, name: str, payload: Optional[dict[str, Any]] = None) -> bool:
        try:
            self._commands.put_nowait(
                WebCommand(name=name, submitted_at=time.monotonic(), payload=payload or {})
            )
            return True
        except queue.Full:
            return False

    def drain_commands(self, limit: int = 32) -> list[WebCommand]:
        output: list[WebCommand] = []
        for _ in range(limit):
            try:
                output.append(self._commands.get_nowait())
            except queue.Empty:
                break
        return output

    def mjpeg(self, key: str) -> Iterator[bytes]:
        last_revision = -1
        while True:
            with self._condition:
                while not self._closed:
                    current = self._frames.get(key)
                    if current is not None and current[0] != last_revision:
                        revision, jpeg = current
                        break
                    self._condition.wait(timeout=1.0)
                else:
                    return
            last_revision = revision
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                + jpeg
                + b"\r\n"
            )

    def clear_runtime(self) -> None:
        with self._condition:
            self._frames.clear()
            self._sources = []
            self._state = {"running": True}
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def hotspots(self) -> dict[str, Any]:
        return self._hotspot_getter()

    def save_hotspots(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._hotspot_saver(payload)


UI_TRANSLATIONS_PATH = Path(__file__).resolve().with_name("ui_translations.json")

def load_ui_translations() -> dict[str, Any]:
    """Load editable browser translations without altering English server logs."""
    try:
        payload = json.loads(UI_TRANSLATIONS_PATH.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("strings"), dict):
            raise ValueError("translation file must contain a strings object")
        return payload
    except Exception as exc:
        print(f"[WEB UI TRANSLATIONS] Could not load {UI_TRANSLATIONS_PATH}: {exc}")
        return {
            "default_language": "en",
            "languages": [{"code": "en", "label": "EN", "name": "English"}],
            "strings": {"en": {}},
        }


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Workstation Security</title>
<style>
:root{--bg:#0b0f14;--panel:#131a22;--panel2:#18212b;--line:#2b3948;--text:#e7edf4;--muted:#8f9dad;--green:#35c76f;--orange:#ff9f43;--red:#ff4d5a;--yellow:#f5d547;--gray:#7d8792;--blue:#4aa3ff}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);font:14px/1.35 system-ui,-apple-system,Segoe UI,sans-serif;overflow:hidden}
button,input,select{font:inherit} button{background:#202b37;color:var(--text);border:1px solid #344454;border-radius:6px;padding:7px 11px;cursor:pointer}button:hover{background:#2a3846}.active-toggle{border-color:var(--green);box-shadow:0 0 0 1px var(--green) inset}.danger{color:var(--red)}.reset-control{border-color:#a66a15;color:#ffd28a}.exit-control{border-color:#a92f3a;color:#ff9ca5;background:#35151a}.exit-control:hover{background:#511c24}
header{height:54px;display:flex;align-items:center;gap:8px;padding:8px 12px;background:#10161d;border-bottom:1px solid var(--line)}header .brand{font-weight:700;margin-right:18px}.tab{background:transparent}.tab.active{border-color:var(--blue);color:#fff}.spacer{flex:1}.status-dot{width:10px;height:10px;border-radius:50%;background:var(--gray)}.status-dot.running{background:var(--green);box-shadow:0 0 8px var(--green)}.lang-switch{position:relative;display:grid;grid-template-columns:repeat(3,34px);height:32px;padding:2px;border:1px solid #344454;border-radius:17px;background:#0c1218;overflow:hidden}.lang-switch button{position:relative;z-index:2;border:0;background:transparent;padding:0;font-size:11px;font-weight:800}.lang-thumb{position:absolute;z-index:1;top:2px;left:2px;width:34px;height:26px;border-radius:14px;background:#325f91;transition:transform .18s ease}.lang-switch[data-lang="ru"] .lang-thumb{transform:translateX(34px)}.lang-switch[data-lang="kk"] .lang-thumb{transform:translateX(68px)}
main{height:calc(100vh - 54px)}.page{display:none;height:100%}.page.active{display:block}
#dashboard{padding:10px;overflow:auto}.dash-grid{display:grid;grid-template-columns:minmax(620px,1fr) 390px;gap:10px;min-height:530px}.viewer{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px}.main-row{display:grid;grid-template-columns:26px 1fr 26px;gap:6px;align-items:stretch}.cycle{writing-mode:vertical-rl;padding:5px 2px;border-radius:4px}.main-img-wrap{min-height:420px;background:#05080b;display:flex;align-items:center;justify-content:center;overflow:hidden;border-radius:5px}.main-img{display:block;max-width:100%;max-height:68vh;object-fit:contain}.source-title{padding:5px 2px;color:var(--muted)}
.thumbs{display:flex;gap:7px;overflow-x:auto;padding-top:8px}.thumb{flex:0 0 168px;background:#0e141b;border:2px solid transparent;border-radius:6px;padding:4px;cursor:pointer}.thumb.selected{border-color:var(--blue)}.thumb img{width:100%;height:88px;object-fit:cover;background:#000}.thumb-label{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding:3px 2px;color:var(--muted)}
.context{background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:auto;max-height:76vh}.context h2,.context h3{margin:0;padding:10px 12px;border-bottom:1px solid var(--line)}.section{padding:8px 10px}.track-group{margin-bottom:9px}.track-group-title{color:var(--muted);font-size:12px;text-transform:uppercase;margin:4px}.track-row,.person-chip,.ws-row,.metric-card{border:1px solid #2a3744;background:var(--panel2);border-radius:6px;margin:5px 0;padding:7px}.track-row{cursor:pointer;border-left:4px solid var(--gray)}.track-row.associated{border-left-color:var(--yellow)}.track-row.suspect{border-left-color:var(--orange);color:#ffd6ad}.track-row.thief{border-left-color:var(--red);color:#ffb0b6}.track-row.identity-ambiguous{border-left-color:#b06cff;background:#241c32}.track-row.identity-reconfirming{border-left-color:#6da7ff;background:#182536}.track-row.pose-active .track-link{text-decoration:underline;text-decoration-thickness:2px}.track-top{display:flex;align-items:center;gap:6px}.identity-dot{display:inline-block;width:10px;height:10px;border-radius:50%}.identity-guard-badge{font-size:10px;font-weight:800;border:1px solid currentColor;border-radius:4px;padding:1px 5px;white-space:nowrap}.track-ws{margin-top:4px}.ws-link,.track-link,.event-link{color:inherit;text-decoration:none}.ws-link{display:inline-block;background:#303a20;color:#ffe96b;border-radius:4px;padding:1px 5px;margin-right:4px}.muted{color:var(--muted)}
.ws-state{font-weight:700}.ws-state.static{color:var(--green)}.ws-state.dynamic{color:var(--orange)}.ws-state.settling{color:var(--yellow)}.ws-state.steal{color:var(--red)}.ws-state.refute{color:#d47cff}.metrics{display:grid;grid-template-columns:1fr 1fr;gap:7px}.metric-title{font-weight:700;margin-bottom:4px}.metric-line{display:flex;justify-content:space-between;gap:10px}.metric-card{border-width:1px}.metric-card.path-static{border-color:var(--green)}.metric-card.path-dynamic{border-color:var(--orange)}.metric-card.path-settling{border-color:var(--yellow)}.metric-card.path-steal{border-color:var(--red);box-shadow:0 0 0 1px #ff4d5a33 inset}.metric-card.path-refute{border-color:#c06cff;box-shadow:0 0 0 1px #c06cff33 inset}.metric-card.disabled-mode{opacity:.34;filter:grayscale(1);background:#0e141a;border-color:#2a3744!important;box-shadow:none!important}.mode-badge{display:inline-block;margin-left:6px;padding:1px 6px;border:1px solid #40546a;border-radius:10px;font-size:10px;font-weight:800}.sem-rejected{color:var(--orange);font-weight:700}.delta-red{color:rgb(255,var(--red-g,160),var(--red-b,160));font-weight:700}
.log-panel{margin-top:10px;background:var(--panel);border:1px solid var(--line);border-radius:8px;min-height:175px}.log-title{padding:8px 11px;border-bottom:1px solid var(--line);font-weight:700;display:flex;align-items:center;gap:10px;flex-wrap:wrap}.log-title-text{white-space:nowrap}.log-filters{display:flex;align-items:end;gap:6px;flex:1;flex-wrap:wrap}.log-filter{display:flex;flex-direction:column;gap:2px;color:var(--muted);font-size:10px;font-weight:600}.log-filter select{width:105px;background:#0d131a;color:var(--text);border:1px solid #344454;border-radius:4px;padding:4px 5px}.log-filter.event-type select{width:210px}.log-filter-clear{padding:5px 9px}.log-count{margin-left:auto;color:var(--muted);font-size:11px;white-space:nowrap}.log{height:190px;overflow:auto;font-family:ui-monospace,SFMono-Regular,Consolas,monospace}.event{display:grid;grid-template-columns:74px 90px 1fr;gap:8px;padding:4px 9px;border-bottom:1px solid #202a34;cursor:pointer}.event:hover{background:#1d2731}.event.warning{color:#ffc47e}.event.danger{color:#ff8e97}.event.thief-exit{background:#45141a;border-left:5px solid var(--red);font-weight:700}.event .cat{color:var(--muted);text-transform:uppercase;font-size:11px}
.exit-popup{position:fixed;right:22px;top:72px;width:min(520px,calc(100vw - 44px));z-index:1000;background:#2b0d12;border:2px solid var(--red);border-radius:10px;box-shadow:0 16px 45px #000b;display:none;overflow:hidden}.exit-popup.show{display:block;animation:exitPulse .75s ease-out}.exit-popup-head{display:flex;align-items:center;gap:8px;padding:11px 14px;background:#6c111b;font-size:18px;font-weight:800}.exit-popup-head button{margin-left:auto;background:#381016}.exit-popup-body{padding:12px 14px}.exit-popup-message{font-size:16px;margin-bottom:10px}.exit-popup img{display:none;width:100%;max-height:360px;object-fit:contain;background:#000;border-radius:6px}.exit-popup img.visible{display:block}@keyframes exitPulse{0%{transform:scale(.94);opacity:.25}65%{transform:scale(1.02)}100%{transform:scale(1);opacity:1}}
#hotspots{padding:12px;overflow:auto}.hot-grid{display:grid;grid-template-columns:minmax(520px,1fr) 460px;gap:12px}.skeleton-card,.editor-card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px}.skeleton{width:100%;height:650px;background:#0a0f15;border-radius:6px}.bone{stroke:#5d7186;stroke-width:4}.joint{fill:#9db1c5}.hot{fill:#ffce55;stroke:#fff;stroke-width:2;cursor:pointer}.hot.selected{fill:#ff5d68}.hot-label{fill:#fff;font-size:12px;pointer-events:none}.form-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}.field{display:flex;flex-direction:column;gap:3px}.field input,.field select{background:#0f151c;color:var(--text);border:1px solid #354352;border-radius:5px;padding:7px}.wide{grid-column:1/-1}.hot-list{margin-top:12px;max-height:320px;overflow:auto}.hot-row{display:flex;align-items:center;gap:6px;padding:6px;border-bottom:1px solid var(--line)}.hot-row span{flex:1}.notice{color:var(--muted);font-size:12px;margin-top:8px}
@media(max-width:1050px){body{overflow:auto}.dash-grid,.hot-grid{grid-template-columns:1fr}.context{max-height:none}.main-img{max-height:none}main{height:auto}}
</style>
</head>
<body>
<header>
  <span class="status-dot" id="runDot"></span><span class="brand" data-i18n="app.brand">Workstation Security</span>
  <button class="tab active" data-page="dashboard" data-i18n="nav.dashboard">Dashboard</button>
  <button class="tab" data-page="hotspots" data-i18n="nav.hotspots">Skeleton hotspots</button>
  <span class="spacer"></span>
  <div id="langSwitch" class="lang-switch" data-lang="en" aria-label="Language" data-i18n-aria="language.label">
    <span class="lang-thumb"></span>
    <button type="button" onclick="setLanguage('en')">EN</button>
    <button type="button" onclick="setLanguage('ru')">RU</button>
    <button type="button" onclick="setLanguage('kk')">KZ</button>
  </div>
  <button id="techBtn" onclick="toggleFlag('technical_log')" data-i18n="control.technical_log">Technical log</button>
  <button id="recordBtn" onclick="action('recording-toggle')" data-i18n="control.recording">Recording</button>
  <button id="debugBtn" onclick="toggleFlag('debug_ui')" data-i18n="control.debug_ui">Debug UI</button>
  <button id="hotBtn" onclick="toggleFlag('show_hotspots')" data-i18n="control.show_hotspots">Show hotspots</button>
  <button onclick="action('snapshot')" data-i18n="control.snapshot">Snapshot</button>
  <button class="reset-control" onclick="fullReset()" data-i18n="control.full_reset">Full reset</button>
  <button class="exit-control" onclick="shutdownApp()" data-i18n="control.exit_app">Exit app</button>
</header>
<main>
<section id="dashboard" class="page active">
  <div class="dash-grid">
    <div class="viewer">
      <div class="source-title" id="sourceTitle" data-i18n="context.waiting_sources">Waiting for sources…</div>
      <div class="main-row">
        <button class="cycle" onclick="cycleSource(-1)" data-i18n="control.previous">PREVIOUS</button>
        <div class="main-img-wrap"><img id="mainImg" class="main-img"></div>
        <button class="cycle" onclick="cycleSource(1)" data-i18n="control.next">NEXT</button>
      </div>
      <div id="thumbs" class="thumbs"></div>
    </div>
    <aside id="context" class="context"><h2 data-i18n="context.title">Context</h2><div class="section muted" data-i18n="context.waiting_pipeline">Waiting for pipeline state…</div></aside>
  </div>
  <div class="log-panel">
    <div class="log-title">
      <span class="log-title-text" data-i18n="log.live">Live event log</span>
      <div class="log-filters">
        <label class="log-filter"><span data-i18n="filter.person_id">Person ID</span><select id="filterPerson" onchange="renderEvents()"><option value="" data-i18n="filter.all_people">All people</option></select></label>
        <label class="log-filter"><span data-i18n="filter.workstation_id">WS ID</span><select id="filterWorkstation" onchange="renderEvents()"><option value="" data-i18n="filter.all_workstations">All workstations</option></select></label>
        <label class="log-filter"><span data-i18n="filter.local_id">Local track</span><select id="filterLocal" onchange="renderEvents()"><option value="" data-i18n="filter.all_tracks">All tracks</option></select></label>
        <label class="log-filter"><span data-i18n="filter.channel">Channel</span><select id="filterChannel" onchange="renderEvents()"><option value="" data-i18n="filter.all_channels">All channels</option></select></label>
        <label class="log-filter event-type"><span data-i18n="filter.event_type">Event type</span><select id="filterEventType" onchange="renderEvents()"><option value="" data-i18n="filter.all_events">All events</option></select></label>
        <button class="log-filter-clear" onclick="clearLogFilters()" data-i18n="filter.clear">Clear</button>
        <span id="logCount" class="log-count"></span>
      </div>
    </div>
    <div id="eventLog" class="log"></div>
  </div>
</section>
<section id="hotspots" class="page">
  <div class="hot-grid">
    <div class="skeleton-card"><h2 data-i18n="hotspot.title">Skeleton hotspot placement</h2><svg id="skeleton" class="skeleton" viewBox="0 0 500 700"></svg><div class="notice" data-i18n="hotspot.notice">Select two anchors, then click the skeleton to set a segment-relative position. Bilateral definitions mirror left/right anchors and normal offset.</div></div>
    <div class="editor-card">
      <h2 data-i18n="hotspot.definition">Hotspot definition</h2>
      <div class="form-grid">
        <label class="field wide"><span data-i18n="hotspot.name">Name</span><input id="hName" placeholder="left_inner_pocket"></label>
        <label class="field"><span data-i18n="hotspot.anchor_a">Anchor A</span><select id="hA"></select></label>
        <label class="field"><span data-i18n="hotspot.anchor_b">Anchor B</span><select id="hB"></select></label>
        <label class="field"><span data-i18n="hotspot.along">Along segment</span><input id="hAlong" type="number" step="0.01" value="0.5"></label>
        <label class="field"><span data-i18n="hotspot.normal">Normal offset</span><input id="hNormal" type="number" step="0.01" value="0"></label>
        <label class="field"><span data-i18n="hotspot.threshold">Threshold / torso</span><input id="hThreshold" type="number" min="0.01" step="0.01" value="0.30"></label>
        <label class="field"><span data-i18n="hotspot.hands">Hands</span><select id="hHands"><option value="both" data-i18n="hotspot.hands_both">Both</option><option value="left" data-i18n="hotspot.hands_left">Left</option><option value="right" data-i18n="hotspot.hands_right">Right</option></select></label>
        <label class="field"><span data-i18n="hotspot.bilateral">Bilateral</span><input id="hBilateral" type="checkbox"></label>
        <label class="field"><span data-i18n="hotspot.mirror_name">Mirror name</span><input id="hMirror" placeholder="right_inner_pocket"></label>
        <label class="field"><span data-i18n="hotspot.enabled">Enabled</span><input id="hEnabled" type="checkbox" checked></label>
        <div class="wide"><button onclick="upsertHotspot()" data-i18n="hotspot.add_update">Add / update</button> <button onclick="newHotspot()" data-i18n="hotspot.new">New</button> <button onclick="deleteHotspot()" data-i18n="hotspot.delete">Delete</button> <button onclick="saveHotspots()" data-i18n="hotspot.save_json">Save JSON</button></div>
      </div>
      <div id="hotList" class="hot-list"></div>
    </div>
  </div>
</section>
</main>
<div id="exitPopup" class="exit-popup" onclick="popupNavigate(event)">
  <div class="exit-popup-head">🚨 <span data-i18n="popup.exit_title">Confirmed thief at exit</span><button onclick="closeExitPopup(event)" data-i18n="popup.close">Close</button></div>
  <div class="exit-popup-body"><div id="exitPopupMessage" class="exit-popup-message"></div><img id="exitPopupImage" alt="Thief exit snapshot" data-i18n-alt="popup.image_alt"></div>
</div>
<script>
let statusData={sources:[],events:[],flags:{}};let selectedSource=null;let lastThumbSignature='';let hotspotPayload={version:1,hotspots:[]};let selectedHot=-1;let thumbCursor=0;let refreshBusy=false;let activeExitEvent=null;let exitPopupTimer=null;let lastExitEventId=Number(sessionStorage.getItem('lastThiefExitEventId')||0);
let i18nPayload={default_language:'en',languages:[],strings:{en:{}}};let currentLang=localStorage.getItem('plsrUiLanguage')||'en';
function dictFor(lang){return i18nPayload.strings?.[lang]||i18nPayload.strings?.en||{}}
function hasTranslation(key){return Object.prototype.hasOwnProperty.call(dictFor(currentLang),key)||Object.prototype.hasOwnProperty.call(dictFor('en'),key)}
function t(key,params={}){let text=dictFor(currentLang)[key]??dictFor('en')[key]??key;return String(text).replace(/\{([A-Za-z0-9_]+)\}/g,(_,name)=>params[name]??'')}
function statusLabel(value){return t('status.'+String(value||'neutral').toLowerCase())}
function phaseLabel(value){return t('phase.'+String(value||'static').toLowerCase())}
function conclusionLabel(value){const key=String(value||'MEASURING').toLowerCase().replace(/\s+/g,'_');return t('conclusion.'+key)}
function sourceLabel(s){if(s.kind==='overview')return t('overview.title',{channel:s.id});const w=(statusData.workstations||[]).find(x=>Number(x.workstation_id)===Number(s.id));return t('source.workstation',{id:s.id,channel:w?.channel??s.channel??s.id})}
function localizedFeedStatus(value){const raw=String(value||'');const low=raw.toLowerCase();if(low.includes('error'))return t('feed.error');if(low.includes('connect'))return low.includes('failed')?t('feed.connection_failed'):t('feed.connected');if(low.includes('start'))return t('feed.starting');if(low.includes('wait'))return t('feed.waiting');if(low.includes('no roi'))return t('feed.no_roi');return raw||t('common.waiting')}
function eventParams(e){const d=e.details||{};const person=e.person_id??d.person_id??'?';const local=e.local_id??d.local_id??'?';const channel=e.channel??d.channel??'?';const ws=e.workstation_id??d.workstation_id??'?';const identity=d.identity||(person!=='?'?'P'+person:(local!=='?'?'L'+local:'P?'));const subject=person!=='?'?'P'+person:(local!=='?'?'L'+local:'P?');const phase=d.phase||'';const conclusion=d.conclusion||'';const flag=d.flag||'';return{...d,event_type:e.event_type||e.category,category:e.category||'',channel,local_id:local,person_id:person,workstation_id:ws,identity_label:identity,subject_label:subject,incident:d.incident??'?',zone:d.zone??'exit',phase_label:phaseLabel(phase),conclusion_label:conclusionLabel(conclusion),side_label:t('side.'+(d.side||'')),flag_label:t('flag.'+flag),enabled_label:t(d.value?'state.enabled':'state.disabled'),mean_area_loss:d.mean_area_loss??d.lost??'',video_name:d.video_name??'',log_name:d.log_name??'',file_name:d.file_name??'',command:d.command??'',count:d.count??'',target:d.target??'',distance:d.distance??'',threshold:d.threshold??'',track_count:d.track_count??'',helmet_count:d.helmet_count??'',symbol_count:d.symbol_count??'',sem_area:d.sem_area??'',seg_area:d.seg_area??'',seg_count:d.seg_count??'',discarded_large:d.discarded_large??'',threads:d.threads??'',rss_mb:d.rss_mb??'',cuda_allocated_mb:d.cuda_allocated_mb??'',cuda_reserved_mb:d.cuda_reserved_mb??'',busy:d.busy??'',workers:d.workers??''}}
function eventText(e){const key='event.'+(e.event_type||e.category);if(hasTranslation(key))return t(key,eventParams(e));return t(e.category==='technical'?'event.TECHNICAL_GENERIC':'event.GENERIC',eventParams(e))}
function categoryLabel(e){return e.event_type==='THIEF_EXIT'?t('category.exit'):t('category.'+(e.category||'technical'))}
function eventTypeLabel(value){const raw=String(value||'');const key='event_type.'+raw;if(hasTranslation(key))return t(key);return raw.replaceAll('_',' ').toLowerCase().replace(/(^|\s)\S/g,c=>c.toUpperCase())}
function applyStaticTranslations(){document.documentElement.lang=currentLang;document.title=t('app.title');document.getElementById('langSwitch').dataset.lang=currentLang;document.querySelectorAll('[data-i18n]').forEach(el=>{el.textContent=t(el.dataset.i18n)});document.querySelectorAll('[data-i18n-alt]').forEach(el=>el.alt=t(el.dataset.i18nAlt));document.querySelectorAll('[data-i18n-aria]').forEach(el=>el.setAttribute('aria-label',t(el.dataset.i18nAria)))}
function setLanguage(lang){if(!i18nPayload.strings?.[lang])return;currentLang=lang;localStorage.setItem('plsrUiLanguage',lang);applyStaticTranslations();lastThumbSignature='';renderAll();renderHotList();if(activeExitEvent)document.getElementById('exitPopupMessage').textContent=eventText(activeExitEvent)}
async function loadTranslations(){try{const r=await fetch('/api/translations?t='+Date.now(),{cache:'no-store'});if(!r.ok)throw new Error('translations HTTP '+r.status);i18nPayload=await r.json();if(!i18nPayload.strings?.[currentLang])currentLang=i18nPayload.default_language||'en'}catch(e){console.error(e);currentLang='en'}applyStaticTranslations()}
const kp={nose:[250,60],left_eye:[230,50],right_eye:[270,50],left_ear:[210,70],right_ear:[290,70],left_shoulder:[185,150],right_shoulder:[315,150],left_elbow:[145,260],right_elbow:[355,260],left_wrist:[120,365],right_wrist:[380,365],left_hip:[210,350],right_hip:[290,350],left_knee:[205,500],right_knee:[295,500],left_ankle:[200,650],right_ankle:[300,650],shoulder_center:[250,150],hip_center:[250,350],torso_center:[250,250],knee_center:[250,500]};
const bones=[['nose','left_eye'],['nose','right_eye'],['left_eye','left_ear'],['right_eye','right_ear'],['left_shoulder','right_shoulder'],['left_shoulder','left_elbow'],['left_elbow','left_wrist'],['right_shoulder','right_elbow'],['right_elbow','right_wrist'],['left_shoulder','left_hip'],['right_shoulder','right_hip'],['left_hip','right_hip'],['left_hip','left_knee'],['left_knee','left_ankle'],['right_hip','right_knee'],['right_knee','right_ankle']];
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function streamUrl(k){return '/stream/'+encodeURIComponent(k)+'.mjpg'}
function snapshotUrl(k,revision){return '/snapshot/'+encodeURIComponent(k)+'.jpg?r='+encodeURIComponent(revision||0)}
function selectSource(k){if(!statusData.sources.some(s=>s.key===k))return;selectedSource=k;document.getElementById('mainImg').src=streamUrl(k);renderAll()}
function cycleSource(d){const s=statusData.sources;if(!s.length)return;let i=Math.max(0,s.findIndex(x=>x.key===selectedSource));selectSource(s[(i+d+s.length)%s.length].key)}
function clickEntity(e,kind,id,ch){e.stopPropagation();if(kind==='workstation')selectSource('workstation-'+id);else if(ch!=null)selectSource('overview-'+ch)}
function badgeColor(t){return t.person_color||'#7d8792'}
function renderThumbs(){const sig=currentLang+'|'+statusData.sources.map(s=>s.key+':'+sourceLabel(s)).join('|');const box=document.getElementById('thumbs');if(sig!==lastThumbSignature){lastThumbSignature=sig;thumbCursor=0;box.innerHTML=statusData.sources.map(s=>{const label=sourceLabel(s);return `<div class="thumb" data-key="${esc(s.key)}" onclick="selectSource('${s.key}')"><img data-key="${esc(s.key)}" alt="${esc(label)}"><div class="thumb-label">${esc(label)}</div></div>`}).join('')}box.querySelectorAll('.thumb').forEach(el=>el.classList.toggle('selected',el.dataset.key===selectedSource))}
function refreshOneThumbnail(){const images=[...document.querySelectorAll('#thumbs img[data-key]')];if(!images.length)return;const img=images[thumbCursor%images.length];thumbCursor=(thumbCursor+1)%images.length;const source=statusData.sources.find(s=>s.key===img.dataset.key);if(!source)return;const revision=String(source.frame_revision||0);if(revision==='0'||img.dataset.revision===revision)return;img.dataset.revision=revision;img.src=snapshotUrl(source.key,revision)}
function trackRow(x){const ws=(x.workstations_5m||[]).map(w=>`<a class="ws-link" onclick="clickEntity(event,'workstation',${w},null)">WS${w}</a>`).join('')||`<span class="muted">${esc(t('overview.no_workstation'))}</span>`;const p=x.person_id==null?'P?':'P'+x.person_id;const guard=x.identity_ambiguous?t('identity.ambiguous'):x.identity_reconfirming?t('identity.reconfirming'):'';const guardClass=x.identity_ambiguous?'identity-ambiguous':(x.identity_reconfirming?'identity-reconfirming':'');const peers=x.identity_ambiguous&&x.overlap_peers?.length?`<div class="muted">${esc(t('identity.overlap_peers',{peers:x.overlap_peers.map(v=>'L'+v).join(', ')}))}</div>`:'';return `<div class="track-row ${x.status} ${x.associated?'associated':''} ${x.pose_active?'pose-active':''} ${guardClass}" onclick="selectSource('overview-${x.channel}')"><div class="track-top"><span class="identity-dot" style="background:${badgeColor(x)}"></span><a class="track-link" style="color:${badgeColor(x)}" onclick="clickEntity(event,'person',${x.person_id??-1},${x.channel})">${p} · L${x.local_id}</a><span class="spacer"></span>${guard?`<span class="identity-guard-badge">${esc(guard)}</span>`:`<b>${esc(statusLabel(x.status))}</b>`}</div>${peers}<div class="track-ws">${ws}</div></div>`}
function contextSecurityEvents(src){const rows=(statusData.events||[]).filter(e=>e.category==='security'&&(src.kind==='overview'?Number(e.channel)===Number(src.id):Number(e.workstation_id)===Number(src.id))).slice(0,12);return `<h3>${esc(t('security.recent'))}</h3><div class="section">${rows.map(e=>`<div class="event ${e.severity}" onclick="eventNavigate(${e.channel??'null'},${e.workstation_id??'null'})"><span>${esc(e.clock)}</span><span>${esc(eventText(e))}</span></div>`).join('')||`<div class="muted">${esc(t('security.none_recent'))}</div>`}</div>`}
function overviewPanel(src){const by=statusData.tracks_by_channel||{};const ch=String(src.id);let html=`<h2>${esc(t('overview.title',{channel:src.id}))}</h2><div class="section"><div class="track-group-title">${esc(t('overview.tracks_here'))}</div>${(by[ch]||[]).map(trackRow).join('')||`<div class="muted">${esc(t('overview.no_visible_tracks'))}</div>`}</div>`;html+=`<h3>${esc(t('overview.other_channels'))}</h3><div class="section">`;for(const [other,tracks] of Object.entries(by)){if(other===ch)continue;html+=`<div class="track-group"><div class="track-group-title">${esc(t('overview.channel',{channel:other}))}</div>${tracks.map(trackRow).join('')||`<div class="muted">${esc(t('overview.no_tracks'))}</div>`}</div>`}return html+'</div>'+contextSecurityEvents(src)}
function metricLine(k,v,cls=''){return `<div class="metric-line"><span>${esc(k)}</span><span class="${cls}">${esc(v)}</span></div>`}
function fmt(v,d=0){return Number(v||0).toFixed(d)}
function ageText(v){return v==null?t('common.waiting'):Math.max(0,Math.round(Number(v)*1000))+' ms'}
function workstationPanel(src){const w=(statusData.workstations||[]).find(x=>Number(x.workstation_id)===Number(src.id));if(!w)return `<h2>WS${src.id}</h2><div class="section muted">${esc(t('workstation.no_snapshot'))}</div>`;const assoc=w.current_person?`<a style="color:${w.current_person.person_color}" onclick="clickEntity(event,'person',${w.current_person.person_id??-1},${w.current_person.channel})">${w.current_person.person_id==null?'P?':'P'+w.current_person.person_id} / L${w.current_person.local_id} @ ${esc(t('common.channel_short',{channel:w.current_person.channel}))}</a>`:`<span class="muted">${esc(t('workstation.unassigned'))}</span>`;const recent=(w.people_5m||[]).map(p=>`<div class="person-chip"><span class="identity-dot" style="background:${p.person_color}"></span> <a style="color:${p.person_color}" onclick="clickEntity(event,'person',${p.person_id??-1},${p.channel})">${p.person_id==null?'P?':'P'+p.person_id} / L${p.local_id} @ ${esc(t('common.channel_short',{channel:p.channel}))}</a></div>`).join('')||`<div class="muted">${esc(t('common.none'))}</div>`;let phase=String(w.visual_state||(w.incident_id?'STEAL':w.phase||'STATIC')).toLowerCase();let m=w.metrics||{};const semOn=!!m.sem_enabled,segOn=!!m.seg_enabled;const semClass=semOn?'':' disabled-mode',segClass=segOn?'':' disabled-mode';const pathClass=' path-'+phase;const modeLabel=t('mode.'+(w.inference_mode||'none'));const rejected=m.sem_rejected?`<div class="sem-rejected">${esc(t('metric.sem_rejected',{fraction:fmt(Number(m.sem_roi_fraction||0)*100,1),limit:fmt(Number(m.sem_max_roi_fraction||.5)*100,0)}))}</div>`:'';const semCurrent=m.sem_rejected?t('metric.ignored'):fmt(m.current_sem_area);let body='';if(w.phase==='STATIC'){body=`<div class="metrics"><div class="metric-card${semClass}${semOn?pathClass:''}"><div class="metric-title">${esc(t('metric.sem_area'))}${!semOn?` <span class="mode-badge">${esc(t('mode.disabled'))}</span>`:''}</div>${rejected}${metricLine(t('metric.current_static_avg'),fmt(m.static_sem_area))}${metricLine(t('metric.last_5s_avg'),fmt(m.window5_sem_area))}${metricLine(t('metric.samples'),m.static_samples)}${metricLine(t('metric.reference_policy'),t('metric.any_mean_accepted'))}</div><div class="metric-card${segClass}${segOn?pathClass:''}"><div class="metric-title">${esc(t('metric.seg_area_count'))}${!segOn?` <span class="mode-badge">${esc(t('mode.disabled'))}</span>`:''}</div>${metricLine(t('metric.current_static_area'),fmt(m.static_seg_area))}${metricLine(t('metric.last_5s_area'),fmt(m.window5_seg_area))}${metricLine(t('metric.current_static_count'),fmt(m.static_seg_count,1))}${metricLine(t('metric.last_5s_count'),fmt(m.window5_seg_count,1))}</div></div>`}else if(w.phase==='DYNAMIC'){let sev=Math.min(1,Math.max(0,Number(m.dynamic_severity||0))),g=Math.round(190*(1-sev)),b=Math.round(190*(1-sev));body=`<div class="metrics" style="--red-g:${g};--red-b:${b}"><div class="metric-card${semClass}${semOn?pathClass:''}"><div class="metric-title">${esc(t('metric.sem_immediate'))}${!semOn?` <span class="mode-badge">${esc(t('mode.disabled'))}</span>`:''}</div>${rejected}${metricLine(t('metric.area'),semCurrent,'delta-red')}${metricLine(t('metric.delta_static'),fmt(m.sem_delta),'delta-red')}</div><div class="metric-card${segClass}${segOn?pathClass:''}"><div class="metric-title">${esc(t('metric.seg_immediate'))}${!segOn?` <span class="mode-badge">${esc(t('mode.disabled'))}</span>`:''}</div>${metricLine(t('metric.area'),fmt(m.current_seg_area),'delta-red')}${metricLine(t('metric.count'),fmt(m.current_seg_count,1),'delta-red')}${metricLine(t('metric.area_delta'),fmt(m.seg_delta),'delta-red')}</div></div>`}else{body=`<div class="metrics"><div class="metric-card${semClass}${semOn?pathClass:''}"><div class="metric-title">${esc(t('metric.sem_settling'))}${!semOn?` <span class="mode-badge">${esc(t('mode.disabled'))}</span>`:''}</div>${rejected}${metricLine(t('metric.last_static_avg'),fmt(m.static_sem_area))}${metricLine(t('metric.current_settling_avg'),fmt(m.settling_sem_area))}${metricLine(t('metric.area_delta'),fmt(m.sem_delta))}</div><div class="metric-card${segClass}${segOn?pathClass:''}"><div class="metric-title">${esc(t('metric.seg_settling'))}${!segOn?` <span class="mode-badge">${esc(t('mode.disabled'))}</span>`:''}</div>${metricLine(t('metric.last_static_area'),fmt(m.static_seg_area))}${metricLine(t('metric.settling_area'),fmt(m.settling_seg_area))}${metricLine(t('metric.last_static_count'),fmt(m.static_seg_count,1))}${metricLine(t('metric.settling_count'),fmt(m.settling_seg_count,1))}</div></div><div class="metric-card${pathClass}">${metricLine(t('metric.countdown'),fmt(m.settling_remaining,1)+' '+t('common.seconds_short'))}${metricLine(t('metric.mean_area_loss'),fmt(m.mean_area_delta))}${metricLine(t('metric.conclusion'),conclusionLabel(m.conclusion||'MEASURING'))}</div>`}const displayPhase=phase==='refute'?t('phase.refute'):(phase==='steal'?t('phase.steal'):phaseLabel(w.phase));return `<h2>WS${w.workstation_id} · ${esc(t('overview.channel',{channel:w.channel}))}</h2><div class="section"><div>${esc(t('workstation.state'))}: <span class="ws-state ${phase}">${esc(displayPhase)}</span></div><div>${esc(t('workstation.inference_mode'))}: <b>${esc(modeLabel)}</b></div><div>${esc(t('workstation.current_person'))}: ${assoc}</div><div>${esc(t('workstation.motion_ratio'))}: ${fmt(w.motion_ratio,4)}</div><div class="muted">${esc(t('workstation.feed_status',{status:localizedFeedStatus(w.capture_status||w.status),frame_age:ageText(w.capture_age_seconds),metrics_age:ageText(w.analysis_age_seconds)}))}</div></div><h3>${esc(t('workstation.people_5m'))}</h3><div class="section">${recent}</div><h3>${esc(t('workstation.gold_inference'))}</h3><div class="section">${body}</div>${contextSecurityEvents(src)}`}
function renderContext(){const src=statusData.sources.find(s=>s.key===selectedSource);const c=document.getElementById('context');if(!src){c.innerHTML=`<h2>${esc(t('context.title'))}</h2><div class="section muted">${esc(t('context.no_source'))}</div>`;return}c.innerHTML=src.kind==='overview'?overviewPanel(src):workstationPanel(src)}
function filterValue(id){return String(document.getElementById(id)?.value??'').trim()}
function valueIsUnknown(value){return value==null||value===''||value==='?'||Number.isNaN(Number(value))}
function eventMatchesFilters(e){const p=eventParams(e);const checks=[['filterPerson',p.person_id],['filterWorkstation',p.workstation_id],['filterLocal',p.local_id],['filterChannel',p.channel]];for(const [id,value] of checks){const wanted=filterValue(id);if(wanted==='')continue;if(wanted==='__unknown__'){if(!valueIsUnknown(value))return false}else if(String(value)!==wanted)return false}const type=filterValue('filterEventType');return type===''||String(e.event_type||e.category)===type}
function numericSort(a,b){return Number(a)-Number(b)}
function setSelectOptions(id,values,allKey,labelFn,{includeUnknown=false}={}){const select=document.getElementById(id);if(!select)return;const current=select.value;const normalized=[...new Set(values.filter(v=>v!=null&&v!==''&&v!=='?').map(v=>String(v)))].sort(numericSort);const signature=currentLang+'|'+includeUnknown+'|'+normalized.join('|');if(select.dataset.signature===signature)return;select.dataset.signature=signature;let html=`<option value="">${esc(t(allKey))}</option>`;if(includeUnknown)html+=`<option value="__unknown__">${esc(t('filter.unidentified_person'))}</option>`;html+=normalized.map(value=>`<option value="${esc(value)}">${esc(labelFn(value))}</option>`).join('');select.innerHTML=html;select.value=(current==='__unknown__'&&includeUnknown)||normalized.includes(current)?current:''}
function observedEventValues(field){return(statusData.events||[]).map(e=>{const p=eventParams(e);return p[field]}).filter(v=>!valueIsUnknown(v))}
function populateEntityFilters(){const tracks=Object.values(statusData.tracks_by_channel||{}).flat();const workstations=statusData.workstations||[];const wsPeople=workstations.flatMap(w=>[w.current_person,...(w.people_5m||[])]).filter(Boolean);const events=statusData.events||[];const people=[...tracks.map(x=>x.person_id),...wsPeople.map(x=>x.person_id),...observedEventValues('person_id')];const unknownPresent=tracks.some(x=>x.person_id==null)||wsPeople.some(x=>x.person_id==null)||events.some(e=>valueIsUnknown(eventParams(e).person_id)&&!valueIsUnknown(eventParams(e).local_id));const locals=[...tracks.map(x=>x.local_id),...wsPeople.map(x=>x.local_id),...observedEventValues('local_id')];setSelectOptions('filterPerson',people,'filter.all_people',v=>'P'+v,{includeUnknown:unknownPresent});setSelectOptions('filterLocal',locals,'filter.all_tracks',v=>'L'+v)}
function populateStaticFilters(){const configured=statusData.filter_options||{};const workstations=configured.workstations||[];const channels=configured.channels||[];setSelectOptions('filterWorkstation',workstations,'filter.all_workstations',v=>'WS'+v);setSelectOptions('filterChannel',channels,'filter.all_channels',v=>t('common.channel_short',{channel:v}))}
function populateEventTypeFilter(){const select=document.getElementById('filterEventType');if(!select)return;const current=select.value;const translated=Object.keys(dictFor('en')).filter(key=>key.startsWith('event_type.')).map(key=>key.slice('event_type.'.length));const observed=(statusData.events||[]).map(e=>String(e.event_type||e.category||'')).filter(Boolean);const types=[...new Set([...translated,...observed])].sort((a,b)=>eventTypeLabel(a).localeCompare(eventTypeLabel(b),currentLang));const signature=currentLang+'|'+types.join('|');if(select.dataset.signature===signature)return;select.dataset.signature=signature;select.innerHTML=`<option value="">${esc(t('filter.all_events'))}</option>`+types.map(value=>`<option value="${esc(value)}">${esc(eventTypeLabel(value))}</option>`).join('');select.value=types.includes(current)?current:''}
function populateLogFilters(){populateEntityFilters();populateStaticFilters();populateEventTypeFilter()}
function clearLogFilters(){for(const id of ['filterPerson','filterWorkstation','filterLocal','filterChannel','filterEventType'])document.getElementById(id).value='';renderEvents()}
function renderEvents(){populateLogFilters();const all=statusData.events||[];const filtered=all.filter(eventMatchesFilters);document.getElementById('logCount').textContent=t('filter.count',{shown:filtered.length,total:all.length});document.getElementById('eventLog').innerHTML=filtered.length?filtered.map(e=>`<div class="event ${e.severity} ${e.event_type==='THIEF_EXIT'?'thief-exit':''}" onclick="eventNavigate(${e.channel??'null'},${e.workstation_id??'null'})"><span>${esc(e.clock)}</span><span class="cat">${esc(categoryLabel(e))}</span><span>${esc(eventText(e))}</span></div>`).join(''):`<div class="event muted"><span>--:--:--</span><span class="cat">${esc(t('filter.filtered'))}</span><span>${esc(t('filter.no_matches'))}</span></div>`}
function eventNavigate(ch,ws){if(ch!=null&&statusData.sources.some(s=>s.key==='overview-'+ch))selectSource('overview-'+ch);else if(ws!=null&&statusData.sources.some(s=>s.key==='workstation-'+ws))selectSource('workstation-'+ws)}
function renderFlags(){const f=statusData.flags||{};document.getElementById('techBtn').classList.toggle('active-toggle',!!f.technical_log);document.getElementById('debugBtn').classList.toggle('active-toggle',!!f.debug_ui);document.getElementById('hotBtn').classList.toggle('active-toggle',!!f.show_hotspots);document.getElementById('recordBtn').classList.toggle('active-toggle',!!statusData.recording?.active);document.getElementById('recordBtn').textContent=statusData.recording?.active?t('control.recording_on'):t('control.recording')}
function closeExitPopup(ev){if(ev)ev.stopPropagation();document.getElementById('exitPopup').classList.remove('show');activeExitEvent=null;if(exitPopupTimer){clearTimeout(exitPopupTimer);exitPopupTimer=null}}
function popupNavigate(ev){if(ev&&ev.target&&ev.target.tagName==='BUTTON')return;if(activeExitEvent&&activeExitEvent.channel!=null)selectSource('overview-'+activeExitEvent.channel)}
function showExitPopup(e){activeExitEvent=e;const popup=document.getElementById('exitPopup');document.getElementById('exitPopupMessage').textContent=eventText(e)||t('popup.exit_default');const img=document.getElementById('exitPopupImage');const url=e.details&&e.details.snapshot_url;if(url){img.src=url+'?event='+encodeURIComponent(e.id);img.classList.add('visible')}else{img.removeAttribute('src');img.classList.remove('visible')}popup.classList.add('show');if(exitPopupTimer)clearTimeout(exitPopupTimer);exitPopupTimer=setTimeout(()=>closeExitPopup(null),15000)}
function processExitNotifications(){const exits=(statusData.events||[]).filter(e=>e.event_type==='THIEF_EXIT').sort((a,b)=>Number(a.id)-Number(b.id));const fresh=exits.filter(e=>Number(e.id)>lastExitEventId);if(!fresh.length)return;const e=fresh[fresh.length-1];lastExitEventId=Number(e.id);sessionStorage.setItem('lastThiefExitEventId',String(lastExitEventId));showExitPopup(e)}
function renderAll(){document.getElementById('runDot').classList.toggle('running',!!statusData.running);if(!selectedSource&&statusData.sources.length)selectedSource=statusData.sources[0].key;if(selectedSource&&!statusData.sources.some(s=>s.key===selectedSource))selectedSource=statusData.sources[0]?.key||null;const src=statusData.sources.find(s=>s.key===selectedSource);document.getElementById('sourceTitle').textContent=src?sourceLabel(src):t('context.no_source');if(src&&!document.getElementById('mainImg').src)document.getElementById('mainImg').src=streamUrl(src.key);renderThumbs();renderContext();renderEvents();renderFlags();processExitNotifications()}
async function refresh(){if(refreshBusy)return;refreshBusy=true;const controller=new AbortController();const timeout=setTimeout(()=>controller.abort(),2000);try{const r=await fetch('/api/status?t='+Date.now(),{cache:'no-store',signal:controller.signal});if(!r.ok)throw new Error('status HTTP '+r.status);const body=await r.json();statusData={sources:Array.isArray(body.sources)?body.sources:[],events:Array.isArray(body.events)?body.events:[],flags:body.flags||{},...body};renderAll()}catch(e){document.getElementById('runDot').classList.remove('running');document.getElementById('context').innerHTML=`<h2>${esc(t('error.dashboard_unavailable'))}</h2><div class="section danger">${esc(e.name==='AbortError'?t('error.status_timeout'):t('error.status_http'))}</div>`;document.getElementById('eventLog').innerHTML=`<div class="event danger"><span>--:--:--</span><span class="cat">WEB</span><span>${esc(e.name==='AbortError'?t('error.status_timeout'):t('error.status_http'))}</span></div>`;console.error(e)}finally{clearTimeout(timeout);refreshBusy=false;setTimeout(refresh,500)}}
async function action(name){await fetch('/api/actions/'+name,{method:'POST'});setTimeout(refresh,120)}
async function toggleFlag(name){await fetch('/api/actions/toggle-'+name,{method:'POST'});setTimeout(refresh,120)}
async function fullReset(){if(!window.confirm(t('confirm.full_reset')))return;await action('full-reset')}
async function shutdownApp(){if(!window.confirm(t('confirm.exit_app')))return;await action('shutdown')}
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));document.querySelectorAll('.page').forEach(x=>x.classList.remove('active'));b.classList.add('active');document.getElementById(b.dataset.page).classList.add('active');if(b.dataset.page==='hotspots')loadHotspots()});
function anchors(){return Object.keys(kp)}
function fillAnchorSelects(){for(const id of ['hA','hB'])document.getElementById(id).innerHTML=anchors().map(a=>`<option>${a}</option>`).join('');document.getElementById('hA').value='left_hip';document.getElementById('hB').value='left_knee'}
function swapSide(n){if(n==='left')return'right';if(n==='right')return'left';if(n.startsWith('left_'))return'right_'+n.slice(5);if(n.startsWith('right_'))return'left_'+n.slice(6);return n}
function resolvedHot(h,mirrored=false){const an=mirrored?swapSide(h.anchor_a):h.anchor_a,bn=mirrored?swapSide(h.anchor_b):h.anchor_b;const a=kp[an],b=kp[bn];if(!a||!b)return null;let dx=b[0]-a[0],dy=b[1]-a[1],len=Math.hypot(dx,dy)||1,off=mirrored?-h.normal_offset:h.normal_offset;return[a[0]+h.along*dx+off*(-dy/len)*200,a[1]+h.along*dy+off*(dx/len)*200]}
function renderSkeleton(){const s=document.getElementById('skeleton');let z=bones.map(([a,b])=>`<line class="bone" x1="${kp[a][0]}" y1="${kp[a][1]}" x2="${kp[b][0]}" y2="${kp[b][1]}"></line>`).join('');z+=Object.entries(kp).map(([n,p])=>`<circle class="joint" cx="${p[0]}" cy="${p[1]}" r="5"><title>${n}</title></circle>`).join('');(hotspotPayload.hotspots||[]).forEach((h,i)=>{const points=[[resolvedHot(h,false),h.name]];if(h.bilateral)points.push([resolvedHot(h,true),h.mirror_name]);points.forEach(([p,name])=>{if(!p)return;z+=`<circle class="hot ${i===selectedHot?'selected':''}" cx="${p[0]}" cy="${p[1]}" r="8" onclick="selectHot(${i})"></circle><text class="hot-label" x="${p[0]+10}" y="${p[1]-8}">${esc(name)}</text>`})});s.innerHTML=z;s.onclick=e=>{if(e.target.tagName!=='svg')return;const pt=s.createSVGPoint();pt.x=e.clientX;pt.y=e.clientY;const p=pt.matrixTransform(s.getScreenCTM().inverse());placeFromClick(p.x,p.y)}}
function placeFromClick(x,y){const a=kp[document.getElementById('hA').value],b=kp[document.getElementById('hB').value];let dx=b[0]-a[0],dy=b[1]-a[1],l2=dx*dx+dy*dy||1,len=Math.sqrt(l2);let along=((x-a[0])*dx+(y-a[1])*dy)/l2;let px=a[0]+along*dx,py=a[1]+along*dy;let normal=((x-px)*(-dy/len)+(y-py)*(dx/len))/200;document.getElementById('hAlong').value=along.toFixed(3);document.getElementById('hNormal').value=normal.toFixed(3)}
function formHot(){let hv=document.getElementById('hHands').value;return{name:document.getElementById('hName').value.trim(),anchor_a:document.getElementById('hA').value,anchor_b:document.getElementById('hB').value,along:Number(document.getElementById('hAlong').value),normal_offset:Number(document.getElementById('hNormal').value),threshold:Number(document.getElementById('hThreshold').value),trigger_hands:hv==='both'?['left','right']:[hv],bilateral:document.getElementById('hBilateral').checked,mirror_name:document.getElementById('hMirror').value.trim(),enabled:document.getElementById('hEnabled').checked}}
function setForm(h){document.getElementById('hName').value=h.name||'';document.getElementById('hA').value=h.anchor_a||'left_hip';document.getElementById('hB').value=h.anchor_b||'left_knee';document.getElementById('hAlong').value=h.along??0.5;document.getElementById('hNormal').value=h.normal_offset??0;document.getElementById('hThreshold').value=h.threshold??0.3;let hands=h.trigger_hands||['left','right'];document.getElementById('hHands').value=hands.length===2?'both':hands[0];document.getElementById('hBilateral').checked=!!h.bilateral;document.getElementById('hMirror').value=h.mirror_name||'';document.getElementById('hEnabled').checked=h.enabled!==false}
function renderHotList(){document.getElementById('hotList').innerHTML=(hotspotPayload.hotspots||[]).map((h,i)=>`<div class="hot-row"><span>${esc(h.name)}${h.bilateral?' ↔ '+esc(h.mirror_name):''} · ${esc(t('hotspot.threshold_short'))} ${h.threshold}</span><button onclick="selectHot(${i})">${esc(t('hotspot.edit'))}</button></div>`).join('')}
function selectHot(i){selectedHot=i;setForm(hotspotPayload.hotspots[i]);renderSkeleton();renderHotList()}
function newHotspot(){selectedHot=-1;setForm({anchor_a:'left_hip',anchor_b:'left_knee',along:.5,normal_offset:0,threshold:.3,trigger_hands:['left','right'],enabled:true});renderSkeleton()}
function upsertHotspot(){const h=formHot();if(!h.name){alert(t('alert.name_required'));return false}if(h.bilateral&&!h.mirror_name){alert(t('alert.mirror_required'));return false}if(selectedHot>=0)hotspotPayload.hotspots[selectedHot]=h;else{hotspotPayload.hotspots.push(h);selectedHot=hotspotPayload.hotspots.length-1}renderSkeleton();renderHotList();return true}
function deleteHotspot(){if(selectedHot<0)return;hotspotPayload.hotspots.splice(selectedHot,1);newHotspot();renderHotList()}
async function loadHotspots(){const r=await fetch('/api/hotspots',{cache:'no-store'});hotspotPayload=await r.json();selectedHot=-1;renderSkeleton();renderHotList()}
async function saveHotspots(){if(document.getElementById('hName').value.trim()&&!upsertHotspot())return;const r=await fetch('/api/hotspots',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(hotspotPayload)});const body=await r.json();if(!r.ok){console.error(body.error||body);alert(t('alert.save_failed'));return}hotspotPayload=body;renderSkeleton();renderHotList();alert(t('alert.saved'))}
async function init(){await loadTranslations();fillAnchorSelects();renderSkeleton();refresh();setInterval(refreshOneThumbnail,180)}init();
</script>
</body></html>"""


def create_app(bridge: WebUiBridge) -> Flask:
    app = Flask(__name__)
    app.config.update(JSON_SORT_KEYS=False)

    @app.get("/")
    def index() -> Response:
        return Response(
            DASHBOARD_HTML,
            mimetype="text/html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/stream/<source_key>.mjpg")
    def stream(source_key: str) -> Response:
        return Response(
            bridge.mjpeg(source_key),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/snapshot/<source_key>.jpg")
    def snapshot(source_key: str) -> Response:
        current = bridge.frame_snapshot(source_key)
        if current is None:
            return Response(status=404)
        revision, jpeg = current
        return Response(
            jpeg,
            mimetype="image/jpeg",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
                "X-Frame-Revision": str(revision),
            },
        )

    @app.get("/thief-exit-snapshots/<path:filename>")
    def thief_exit_snapshot(filename: str):
        directory = bridge.thief_exit_snapshot_dir
        if directory is None:
            return Response(status=404)
        response = send_from_directory(str(directory.resolve()), filename)
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response

    @app.get("/api/translations")
    def translations():
        response = jsonify(load_ui_translations())
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response

    @app.get("/api/status")
    def status():
        response = jsonify(bridge.status())
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response

    @app.post("/api/actions/<action_name>")
    def action(action_name: str):
        flag_prefix = "toggle-"
        if action_name.startswith(flag_prefix):
            flag = action_name[len(flag_prefix):]
            try:
                value = bridge.flags.toggle(flag)
            except KeyError:
                return jsonify({"accepted": False, "error": "unknown flag"}), 404
            bridge.events.emit(
                "configuration",
                f"{flag.replace('_', ' ')} {'enabled' if value else 'disabled'}",
                event_type="UI_FLAG_CHANGED",
                details={"flag": flag, "value": value},
            )
            return jsonify({"accepted": True, "flag": flag, "value": value})
        accepted = bridge.submit_command(action_name)
        return jsonify({"accepted": accepted, "command": action_name}), (202 if accepted else 429)

    @app.get("/api/hotspots")
    def get_hotspots():
        return jsonify(bridge.hotspots())

    @app.put("/api/hotspots")
    def put_hotspots():
        payload = request.get_json(force=True, silent=False)
        if not isinstance(payload, dict):
            return jsonify({"error": "payload must be an object"}), 400
        try:
            saved = bridge.save_hotspots(payload)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        bridge.events.emit(
            "configuration",
            f"Saved {len(saved.get('hotspots', []))} skeleton hotspot definitions",
            event_type="HOTSPOTS_SAVED",
            details={"count": len(saved.get("hotspots", []))},
        )
        return jsonify(saved)

    return app


class LocalFlaskServer:
    def __init__(
        self,
        bridge: WebUiBridge,
        host: str,
        port: int,
        *,
        open_browser: bool = True,
    ) -> None:
        self.bridge = bridge
        self.host = host
        self.port = int(port)
        self.open_browser = open_browser
        self.app = create_app(bridge)
        self._server = make_server(host, self.port, self.app, threaded=True)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="LocalFlaskDashboard",
            daemon=True,
        )

    @property
    def url(self) -> str:
        visible_host = "127.0.0.1" if self.host in {"0.0.0.0", "::"} else self.host
        return f"http://{visible_host}:{self.port}"

    def start(self) -> None:
        self._thread.start()
        print(f"[WEB UI] {self.url}")
        if self.open_browser:
            threading.Timer(0.4, lambda: webbrowser.open(self.url)).start()

    def stop(self) -> None:
        self.bridge.close()
        self._server.shutdown()
        self._thread.join(timeout=3.0)
