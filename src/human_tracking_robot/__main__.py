"""Entry point for the human tracking robot.

Usage:
    python3 -m src.human_tracking_robot            # real GPIO + camera
    python3 -m src.human_tracking_robot --mock     # no GPIO/camera needed
    python3 -m src.human_tracking_robot --camera 1 # pick a different webcam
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
from .hardware import build_driver
from .web import create_app, run_control_loop


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Human tracking robot (Raspberry Pi + webcam + L298N mini + SG90)")
    parser.add_argument("--config", default=default_config_path(), help="Path to YAML config")
    parser.add_argument("--mock", action="store_true", help="Run without GPIO or camera hardware")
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

    camera = CameraService(config, mock=args.mock)
    controller = TargetController(config.control)
    driver = build_driver(config.control, config.hardware, config.servo, args.mock)

    stop_event = threading.Event()

    def _shutdown(signum, frame):  # noqa: ARG001
        log.info("Received signal %s, shutting down.", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        camera.start()
    except Exception as exc:
        log.error("Camera start failed: %s", exc)
        driver.close()
        return 1

    control_thread = threading.Thread(
        target=run_control_loop,
        args=(camera, controller, driver, config, stop_event),
        name="control",
        daemon=True,
    )
    control_thread.start()

    app = create_app(config, camera, controller, driver, mock=args.mock)
    log.info("Serving on http://%s:%d", config.host, config.port)

    try:
        # threaded=True so MJPEG stream doesn't block the JSON API.
        app.run(host=config.host, port=config.port, threaded=True, use_reloader=False)
    finally:
        stop_event.set()
        control_thread.join(timeout=2.0)
        camera.stop()
        driver.close()
        log.info("Shutdown complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
