"""Flask web dashboard and JSON API.

Endpoints:
  GET  /              HTML dashboard (click frame to lock target).
  GET  /video_feed    MJPEG stream with detection overlays.
  POST /lock          Body: {"x": .., "y": ..} in stream coordinates -> lock target.
  POST /unlock        Release target, stop motors.
  GET  /state         JSON: locked, fresh, detections, driver state, error.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

from flask import Flask, Response, jsonify, render_template, request

from .camera import CameraService
from .control import TargetController, box_action, distance_band
from .hardware import MockDriver


def create_app(config, camera: CameraService, controller: TargetController, driver,
               mock: bool = False, guard=None) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
    )
    # Catatan: Flask 3 mengabaikan JSON_SORT_KEYS dan selalu mengurutkan key
    # JSON secara alfabet. Karena itu urutan fisik sensor dikirim eksplisit
    # lewat field "order" di /state, bukan mengandalkan urutan key.

    camera_cfg = config.camera
    frame_w = camera_cfg.process_width

    def public(det) -> dict:
        """Detection untuk JSON; tanda tangan warna tetap internal."""
        return {"x": det.x, "y": det.y, "w": det.w, "h": det.h, "weight": det.weight}

    @app.get("/")
    def index():
        return render_template("index.html", mock=mock)

    @app.get("/video_feed")
    def video_feed():
        def generate():
            boundary = b"--frame\r\n"
            # Jangan mengirim frame yang sama tanpa batas. Tanpa throttle,
            # browser menerima ratusan/ribuan frame per detik walaupun kamera
            # hanya menghasilkan frame sesuai konfigurasi FPS.
            interval = 1.0 / max(camera_cfg.fps, 1)
            next_emit = time.monotonic()
            while True:
                wait = next_emit - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                jpeg, _ = camera.snapshot()
                if jpeg:
                    yield boundary
                    yield b"Content-Type: image/jpeg\r\n\r\n"
                    yield jpeg
                    yield b"\r\n"
                    next_emit = max(next_emit + interval, time.monotonic())
                else:
                    time.sleep(0.05)
        return Response(
            generate(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache"},
        )

    @app.post("/lock")
    def lock():
        data = request.get_json(silent=True) or {}
        try:
            x = float(data["x"])
            y = float(data["y"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"ok": False, "error": "x and y required"}), 400
        # Frame basi = kotak yang diklik bukan orang yang benar-benar ada di
        # depan kamera sekarang. Lock dari frame basi membuat robot berbelok
        # ke posisi lama dan target langsung hilang. run_control_loop sudah
        # membuang deteksi basi; endpoint lock harus melakukan hal yang sama.
        age = camera.frame_age(time.monotonic())
        if age is not None and age > config.control.target_timeout_s:
            return jsonify({
                "ok": False,
                "error": "frame basi %.1f s - tunggu gambar bergerak" % age,
            }), 409
        detections = camera.snapshot()[1]
        # Kotak bertumpuk: ambil yang PALING KECIL yang mengandung titik klik.
        # Kotak besar biasanya orang yang lebih dekat kamera atau kotak gabungan;
        # memilih yang pertama membuat klik pada orang kanan bisa mengunci
        # orang kiri, lalu target langsung hilang.
        target = None
        for det in detections:
            if det.x <= x <= det.x + det.w and det.y <= y <= det.y + det.h:
                if target is None or det.w * det.h < target.w * target.h:
                    target = det
        if target is None:
            return jsonify({"ok": False, "error": "no detection under click"}), 404
        controller.lock(target.x, target.y, target.w, target.h, hist=target.hist)
        _mark_target(camera, controller)
        return jsonify({"ok": True, "target": public(target)})

    @app.post("/unlock")
    def unlock():
        controller.unlock()
        _clear_mark(camera)
        driver.stop()
        return jsonify({"ok": True})

    @app.get("/state")
    def state():
        _, detections = camera.snapshot()
        now = time.monotonic()
        fresh = controller.fresh(now)
        locked = controller.is_locked()
        state = {
            "locked": locked,
            "fresh": fresh,
            "searching": controller.is_searching(),
            "target": _target_state(controller, now, frame_w),
            "detections": [public(d) for d in detections],
            "frame": {"width": frame_w, "height": camera_cfg.process_height},
            "metrics": _metrics(camera),
            "safety": guard.status() if guard is not None else {"enabled": False},
            "mock": mock,
            "camera_error": camera.last_error(),
        }
        if isinstance(driver, MockDriver):
            st = driver.state  # (lf_d, lf_b, lr_d, lr_b, rf_d, rf_b, rr_d, rr_b)
            state["driver"] = {
                "type": "mock",
                "left_front_duty": st[0],
                "left_front_backward": st[1],
                "left_rear_duty": st[2],
                "left_rear_backward": st[3],
                "right_front_duty": st[4],
                "right_front_backward": st[5],
                "right_rear_duty": st[6],
                "right_rear_backward": st[7],
                "stops": driver.stops,
            }
        else:
            state["driver"] = {"type": "gpio"}
        return jsonify(state)

    @app.post("/emergency_stop")
    def emergency_stop():
        controller.unlock()
        _clear_mark(camera)
        driver.stop()
        return jsonify({"ok": True, "stopped": True})

    return app


def _metrics(camera) -> dict:
    """Statistik kamera/deteksi untuk diagnosa (kosong untuk kamera dummy)."""
    metrics = getattr(camera, "metrics", None)
    if metrics is None:
        return {}
    try:
        return metrics()
    except Exception:  # pragma: no cover - kamera mock minimal di tes
        return {}


def _target_state(controller, now: float, frame_width: Optional[float] = None) -> Optional[dict]:
    """Ringkasan target terkunci untuk dashboard (None bila belum lock).

    ``stop_band_px`` = rentang tinggi bounding box tempat robot berhenti
    maju/mundur; ``action`` = keputusan dari kotak yang sama dengan kontroler.
    """
    box = controller.locked_box
    if box is None:
        return None
    state = {
        "x": box[0],
        "y": box[1],
        "w": box[2],
        "h": box[3],
        # Berapa lama target belum terlihat; 0 berarti baru tampak.
        "age_s": max(0.0, now - controller.last_seen_at),
    }
    control = getattr(controller, "control", None)
    if control is not None:
        low, high = distance_band(control)
        state["stop_band_px"] = [low, high]
        if frame_width:
            state["action"] = box_action(box[3], box[0] + box[2] / 2.0, frame_width, control)
    return state


def _mark_target(camera, controller) -> None:
    """Sinkronkan kotak target ke overlay kamera (aman untuk kamera mock)."""
    mark = getattr(camera, "mark", None)
    if mark is not None and controller.locked_box is not None:
        mark(controller.locked_box)


def _clear_mark(camera) -> None:
    clear = getattr(camera, "clear_mark", None)
    if clear is not None:
        clear()


def run_control_loop(camera: CameraService, controller: TargetController, driver,
                     config, stop_event: threading.Event, guard=None) -> None:
    """Background thread: reads detections, applies motor commands."""
    control = config.control
    frame_w = config.camera.process_width
    period = max(control.control_period_s, 0.02)
    while not stop_event.is_set():
        start = time.monotonic()
        _, detections = camera.snapshot()
        # Kamera mati/hang bukan berarti target masih terlihat: tanpa frame
        # baru, kotak terakhir akan terus cocok dan motor jalan terus. Perlakukan
        # frame basi sebagai "tidak ada deteksi" supaya timeout benar-benar
        # menghentikan motor.
        age = camera.frame_age(start)
        if age is not None and age > control.target_timeout_s:
            detections = []
        cmd, _ = controller.command(detections, frame_w, now=start)
        # Pengaman halangan: sensor jarak bisa memaksa stop walau target
        # terlihat, karena visi tidak mengenali tembok/kursi/kabel.
        if guard is not None:
            cmd = guard.apply(cmd, now=start)
        # Overlay: tandai target hanya selama masih dianggap terlihat, supaya
        # kotak oranye tidak tertinggal setelah target hilang/timeout.
        if controller.fresh(start):
            _mark_target(camera, controller)
        else:
            _clear_mark(camera)
        try:
            driver.apply(cmd)
        except Exception:  # pragma: no cover - hardware path
            driver.stop()
            stop_event.set()
            break
        elapsed = time.monotonic() - start
        if elapsed < period:
            stop_event.wait(period - elapsed)
    driver.stop()

