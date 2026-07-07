"""Command-line interface: run headless, list cameras, or launch the GUI."""

from __future__ import annotations

import argparse
import sys
import time


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="asl-subtitles",
        description="ASL fingerspelling to live subtitles through a virtual camera.",
    )
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="Run headless (no GUI). Ctrl+C to stop.")
    run.add_argument("--camera", type=int, default=None, help="camera index")
    run.add_argument("--no-vcam", action="store_true", help="disable virtual camera output")
    run.add_argument("--no-mirror", action="store_true", help="disable mirroring")

    sub.add_parser("cameras", help="List available camera indices.")
    sub.add_parser("gui", help="Launch the graphical app (default).")

    args = parser.parse_args(argv)

    if args.command == "cameras":
        from asl_subtitles.tracking import list_cameras

        cams = list_cameras()
        if not cams:
            print("No cameras found.")
        for i in cams:
            print(f"  camera index {i}")
        return 0

    if args.command == "run":
        from asl_subtitles.config import AppConfig
        from asl_subtitles.pipeline import Pipeline

        cfg = AppConfig.load()
        if args.camera is not None:
            cfg.camera_index = args.camera
        if args.no_vcam:
            cfg.virtual_camera = False
        if args.no_mirror:
            cfg.mirror = False

        pipe = Pipeline(
            cfg,
            on_caption=lambda t: print(f"\r{t[-70:]:<70}", end="", flush=True),
            on_status=lambda s: print(f"\n[status] {s}"),
        )
        print("Starting… Ctrl+C to stop.")
        pipe.start()
        try:
            while pipe.running:
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        finally:
            pipe.stop()
        if pipe.last_error:
            print(f"\n{pipe.last_error}", file=sys.stderr)
            return 1
        print()
        return 0

    # default: GUI
    from asl_subtitles.app import main as gui_main

    gui_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
