"""Entry point for the human tracking robot.

Usage:
    python3 -m src.human_tracking_robot                 # real GPIO + camera
    python3 -m src.human_tracking_robot --mock          # simulated GPIO + camera
    python3 -m src.human_tracking_robot --mock-motors   # real camera + simulated GPIO
    python3 -m src.human_tracking_robot --camera 1      # pick a different webcam
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading

from .camera import CameraService
from .config import default_config_path, load_config
from .control import TargetController
from .detector import apply_thread_limit
from .hardware import build_driver
from .safety import build_guard
from .web import create_app, run_control_loop


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Human tracking robot (Raspberry Pi + webcam + 2x MX1508, tanpa servo)")
    parser.add_argument("--config", default=default_config_path(), help="Path to YAML config")
    parser.add_argument("--mock", action="store_true", help="Run without GPIO or camera hardware")
    parser.add_argument(
        "--mock-motors",
        action="store_true",
        help="Real camera + simulated GPIO (laptop testing without motor hardware)",
    )
    parser.add_argument("--camera", type=int, default=None, help="Override camera device index")
    parser.add_argument("--host", default=None, help="Override bind host")
    parser.add_argument("--port", type=int, default=None, help="Override bind port")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("htr")

    args = parse_args(argv)
    config = load_config(args.config)

    if args.camera is not None:
        config.camera.device = args.camera
    if args.host is not None:
        config.host = args.host
    if args.port is not None:
        config.port = args.port

    if args.mock:
        log.info("Running in MOCK mode: GPIO and camera are simulated.")
    elif args.mock_motors:
        log.info("Running with MOCK MOTORS: real camera, simulated GPIO.")
    else:
        log.info("Running in FULL mode: real GPIO and camera.")

    threads = apply_thread_limit(config.detection)
    log.info("OpenCV threads: %s", threads)

    mock_driver = args.mock or args.mock_motors
    mock_camera = args.mock
    camera = CameraService(config, mock=mock_camera)
    controller = TargetController(config.control)
    driver = build_driver(config.control, config.hardware, mock=mock_driver)
    guard = build_guard(config)
    if guard is not None:
        guard.start()
        log.info(
            "Pengaman jarak aktif: %d sensor, ambang %s cm",
            guard.sensor_count,
            ", ".join(f"{guard.label(i)}={t:.0f}" for i, t in enumerate(guard.thresholds)),
        )
    else:
        log.info("Pengaman jarak nonaktif (sensors.enabled=false)")

    stop_event = threading.Event()

    def _shutdown(signum, frame):  # noqa: ARG001
        log.info("Received signal %s, shutting down.", signum)
        stop_event.set()

    # Hanya SIGTERM yang ditangani manual. SIGINT (Ctrl+C) dibiarkan default
    # supaya KeyboardInterrupt muncul di thread utama — jika SIGINT ditimpa
    # seperti sebelumnya, Flask tidak pernah berhenti karena app.run() tidak
    # mengecek stop_event (Ctrl+C sekali hanya mencetak log, server tetap jalan).
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        camera.start()
    except Exception as exc:
        log.error("Camera start failed: %s", exc)
        driver.close()
        return 1

    control_thread = threading.Thread(
        target=run_control_loop,
        args=(camera, controller, driver, config, stop_event, guard),
        name="control",
        daemon=True,
    )
    control_thread.start()

    app = create_app(config, camera, controller, driver, mock=mock_driver, guard=guard)
    log.info("Serving on http://%s:%d", config.host, config.port)

    # Jalankan Flask di thread daemon; thread utama menunggu stop_event.
    # Dengan begitu Ctrl+C / SIGTERM benar-benar menghentikan proses dan
    # melanjutkan pembersihan (camera.stop, driver.close), bukan hanya logging.
    http_thread = threading.Thread(
        target=app.run,
        kwargs={
            "host": config.host,
            "port": config.port,
            "threaded": True,
            "use_reloader": False,
        },
        name="http",
        daemon=True,
    )
    http_thread.start()

    try:
        while not stop_event.is_set():
            stop_event.wait(0.25)
    except KeyboardInterrupt:
        stop_event.set()

    control_thread.join(timeout=2.0)
    camera.stop()
    if guard is not None:
        guard.close()
    driver.close()
    log.info("Shutdown complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
