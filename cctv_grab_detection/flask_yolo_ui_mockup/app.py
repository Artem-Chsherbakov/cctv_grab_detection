from __future__ import annotations

import json
import os
import time
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from pipeline_bridge import SERVICE

app = Flask(__name__)


def _mjpeg_stream(channel: int, *, raw: bool = False):
    boundary = b"--frame"
    while True:
        if not SERVICE.running:
            time.sleep(0.25)
            continue
        payload = SERVICE.get_frame_jpeg(channel, raw=raw, quality=75)
        if payload is None:
            time.sleep(0.05)
            continue
        yield (
            boundary
            + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
            + str(len(payload)).encode("ascii")
            + b"\r\n\r\n"
            + payload
            + b"\r\n"
        )
        time.sleep(0.04)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    return jsonify(SERVICE.status_payload())


@app.post("/api/command")
def api_command():
    payload = request.get_json(silent=True) or {}
    command = payload.get("command")

    try:
        if command == "start":
            if not SERVICE.running:
                SERVICE.start()
            SERVICE.paused = False
        elif command == "stop":
            SERVICE.stop()
        elif command == "toggle_pause":
            if not SERVICE.running:
                return jsonify({"ok": False, "error": "Pipeline is not running"}), 400
            SERVICE.paused = not SERVICE.paused
        elif command == "set_active_channel":
            channel = int(payload["channel"])
            SERVICE.set_active_channel(channel)
        elif command == "reload_source_zones":
            if SERVICE._source_zone_config is not None:
                SERVICE._source_zone_config.reload()
        else:
            return jsonify({"ok": False, "error": f"Unknown command: {command}"}), 400
    except Exception as error:
        return jsonify({"ok": False, "error": str(error)}), 400

    return jsonify({"ok": True, "state": SERVICE.status_payload()})


@app.get("/api/events")
def api_events():
    count = int(request.args.get("count", 40))
    payload = SERVICE.status_payload()
    return jsonify(
        {
            "events": payload.get("events", [])[:count],
            "messages": payload.get("recent_messages", []),
        }
    )


@app.get("/api/events/stream")
def api_events_stream():
    @stream_with_context
    def generate():
        yield "retry: 2000\n\n"
        while True:
            notifications = SERVICE.pop_notifications(timeout=20.0)
            if not notifications:
                yield "event: ping\ndata: {}\n\n"
                continue
            for item in notifications:
                yield f"event: pipeline\ndata: {json.dumps(item)}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/source-zones")
def api_source_zones_get():
    channel = request.args.get("channel")
    channel_id = int(channel) if channel is not None else None
    return jsonify(SERVICE.get_source_zones(channel_id))


@app.put("/api/source-zones/<int:channel>")
def api_source_zones_put(channel: int):
    payload = request.get_json(silent=True) or {}
    zones = payload.get("zones", [])
    if not isinstance(zones, list):
        return jsonify({"ok": False, "error": "zones must be a list"}), 400
    try:
        result = SERVICE.save_source_zones(channel, zones)
    except Exception as error:
        return jsonify({"ok": False, "error": str(error)}), 400
    return jsonify({"ok": True, "zones": result})


@app.get("/video/<int:channel>.mjpg")
def video_mjpg(channel: int):
    raw = request.args.get("raw", "0") in {"1", "true", "yes"}
    return Response(
        _mjpeg_stream(channel, raw=raw),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/video/<int:channel>.jpg")
def video_jpg(channel: int):
    raw = request.args.get("raw", "0") in {"1", "true", "yes"}
    payload = SERVICE.get_frame_jpeg(channel, raw=raw, quality=85)
    if payload is None:
        return Response(status=404)
    return Response(payload, mimetype="image/jpeg")


if __name__ == "__main__":
    auto_start = os.environ.get("PIPELINE_AUTO_START", "1") not in {"0", "false", "no"}
    if auto_start:
        print("[FLASK] starting pipeline service…")
        try:
            SERVICE.start()
            print("[FLASK] pipeline service running")
        except Exception as error:
            print(f"[FLASK] pipeline failed to start: {error}")
            print("[FLASK] UI will still load; use Start once credentials/models are ready")

    app.run(
        host=os.environ.get("FLASK_HOST", "127.0.0.1"),
        port=int(os.environ.get("FLASK_PORT", "5000")),
        debug=False,
        use_reloader=False,
        threaded=True,
    )
