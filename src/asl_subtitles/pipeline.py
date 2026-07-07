"""The processing loop: camera -> tracking -> recognition -> overlay -> output.

Runs on a background thread. The GUI (or CLI) subscribes to preview frames
and caption updates through thread-safe callbacks.
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from typing import Callable, Optional

import cv2
import numpy as np

from asl_subtitles.classifier import HybridClassifier
from asl_subtitles.config import CALIBRATION_PATH, SIGNS_PATH, AppConfig
from asl_subtitles.motion import MotionSignMatcher
from asl_subtitles.overlay import OverlayStyle, draw_status, draw_subtitles
from asl_subtitles.subtitles import SubtitleConfig, SubtitleEngine
from asl_subtitles.tracking import HandTracker
from asl_subtitles.virtual_camera import VirtualCamera


def open_camera(index: int, width: int, height: int):
    """Open a camera, trying multiple backends.

    Windows' default MSMF backend frequently opens the device but never
    delivers frames; DirectShow is far more reliable, so try it first.
    """
    if sys.platform.startswith("win"):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap
        cap.release()
    return None


class Pipeline:
    def __init__(self, config: AppConfig,
                 on_frame: Optional[Callable[[np.ndarray], None]] = None,
                 on_caption: Optional[Callable[[str], None]] = None,
                 on_status: Optional[Callable[[str], None]] = None):
        self.config = config
        self.on_frame = on_frame
        self.on_caption = on_caption
        self.on_status = on_status

        self.engine = SubtitleEngine(SubtitleConfig(
            hold_frames=config.hold_frames,
            space_frames=config.space_frames,
        ))
        self.classifier = HybridClassifier(CALIBRATION_PATH)
        self.motion = MotionSignMatcher()
        self.motion.load(SIGNS_PATH)

        self.style = OverlayStyle(font_scale=config.subtitle_font_scale,
                                  position=config.subtitle_position)
        self.vcam: Optional[VirtualCamera] = None
        self.vcam_error: Optional[str] = None

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._latest_landmarks: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self.running = False
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.running = True

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.running = False

    # ------------------------------------------------------------- utilities

    def latest_landmarks(self) -> Optional[np.ndarray]:
        """Most recent (21, 3) landmarks — used by the calibration UI."""
        with self._lock:
            return None if self._latest_landmarks is None else self._latest_landmarks.copy()

    def reload_calibration(self) -> None:
        self.classifier.knn.load(CALIBRATION_PATH)
        self.motion.templates.clear()
        self.motion.load(SIGNS_PATH)

    def _status(self, msg: str) -> None:
        if self.on_status:
            try:
                self.on_status(msg)
            except Exception:
                pass

    # ------------------------------------------------------------- main loop

    def _run(self) -> None:
        cfg = self.config
        cap = None
        tracker = None
        try:
            self._status("Opening camera…")
            cap = open_camera(cfg.camera_index, cfg.width, cfg.height)
            if cap is None:
                raise RuntimeError(
                    f"Camera {cfg.camera_index} opened no video. Try another "
                    "camera index in Settings, close apps that may be using "
                    "the camera, and check Windows Settings > Privacy & "
                    "security > Camera (allow desktop apps)."
                )

            tracker = HandTracker(max_hands=cfg.max_hands)
            self._status("Camera running.")

            if cfg.virtual_camera:
                self.vcam = VirtualCamera(cfg.width, cfg.height, cfg.fps)
                if not self.vcam.start():
                    self.vcam_error = self.vcam.error
                    self._status("Virtual camera unavailable — preview only")
                else:
                    self._status(f"Virtual camera: {self.vcam.device_name}")

            frame_interval = 1.0 / max(cfg.fps, 1)
            failed_reads = 0
            while not self._stop.is_set():
                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    failed_reads += 1
                    if failed_reads == 40:
                        self._status("Camera stopped sending frames — is "
                                     "another app using it?")
                    time.sleep(0.05)
                    continue
                failed_reads = 0
                if cfg.mirror:
                    frame = cv2.flip(frame, 1)

                hands = tracker.process(frame)
                if hands:
                    hand = hands[0]
                    lm = hand.landmarks
                    with self._lock:
                        self._latest_landmarks = lm
                    self.motion.push(lm)

                    committed_sign = False
                    if self.motion.is_moving():
                        m = self.motion.match()
                        if m is not None and self.engine.push_sign(m.label):
                            self.motion.clear()
                            committed_sign = True
                    if not committed_sign and not self.motion.is_moving():
                        mirror_left = (hand.handedness == "Left")
                        pred = self.classifier.predict(lm, mirror_left)
                        self.engine.push_letter(pred.label if pred else None)
                else:
                    with self._lock:
                        self._latest_landmarks = None
                    self.motion.clear()
                    self.engine.push_letter(None)

                if cfg.show_skeleton:
                    tracker.draw(frame)
                draw_subtitles(frame, self.engine.text, self.style,
                               pending=self.engine.pending,
                               pending_progress=self.engine.pending_progress)
                if self.vcam is not None and not self.vcam.active:
                    draw_status(frame, "virtual camera off (preview only)")

                if self.vcam is not None and self.vcam.active:
                    self.vcam.send(frame)
                if self.on_frame:
                    try:
                        self.on_frame(frame)
                    except Exception:
                        pass
                if self.on_caption and self.engine.consume_dirty():
                    try:
                        self.on_caption(self.engine.text)
                    except Exception:
                        pass

                dt = time.monotonic() - t0
                if dt < frame_interval:
                    time.sleep(frame_interval - dt)
        except Exception as exc:
            self.last_error = f"{exc}\n{traceback.format_exc()}"
            self._status(f"Error: {exc}")
        finally:
            if self.vcam is not None:
                self.vcam.stop()
            if tracker is not None:
                tracker.close()
            if cap is not None:
                cap.release()
            self.running = False
