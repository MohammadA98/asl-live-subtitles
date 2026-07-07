"""Virtual camera output via pyvirtualcam.

Zoom / Discord / Meet / OBS pick this up as a regular webcam named
"ASL Live Subtitles" (backend permitting). Degrades gracefully to
preview-only when no virtual camera driver is installed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class VirtualCamera:
    def __init__(self, width: int, height: int, fps: int = 24):
        self.width = width
        self.height = height
        self.fps = fps
        self._cam = None
        self.error: Optional[str] = None

    def start(self) -> bool:
        try:
            import pyvirtualcam

            self._cam = pyvirtualcam.Camera(
                width=self.width, height=self.height, fps=self.fps,
                fmt=pyvirtualcam.PixelFormat.BGR,
                device=None,  # let the backend pick (OBS on Win/mac, v4l2loopback on Linux)
            )
            self.error = None
            return True
        except Exception as exc:  # driver missing, device busy, etc.
            self.error = str(exc)
            self._cam = None
            return False

    @property
    def active(self) -> bool:
        return self._cam is not None

    @property
    def device_name(self) -> str:
        return self._cam.device if self._cam else "(inactive)"

    def send(self, frame_bgr: np.ndarray) -> None:
        if self._cam is None:
            return
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            import cv2

            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))
        self._cam.send(frame_bgr)

    def stop(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            finally:
                self._cam = None


HELP_TEXT = {
    "win32": ("No virtual camera driver found. Install OBS Studio "
              "(https://obsproject.com), open it once, click 'Start Virtual "
              "Camera', then stop it. That installs the driver this app uses."),
    "darwin": ("No virtual camera driver found. Install OBS Studio "
               "(https://obsproject.com) and start/stop its virtual camera "
               "once to install the system extension."),
    "linux": ("No virtual camera device. Install v4l2loopback:\n"
              "  sudo apt install v4l2loopback-dkms\n"
              "  sudo modprobe v4l2loopback devices=1 card_label='ASL Live Subtitles'"),
}


def driver_help() -> str:
    import sys

    if sys.platform.startswith("win"):
        return HELP_TEXT["win32"]
    if sys.platform == "darwin":
        return HELP_TEXT["darwin"]
    return HELP_TEXT["linux"]
