"""Thin wrapper around MediaPipe hand tracking.

Supports both MediaPipe APIs:

* the modern **Tasks** API (mediapipe >= 0.10, current releases) — needs the
  ``hand_landmarker.task`` model file, which is downloaded automatically on
  first run (~8 MB, one time) and cached in the user data dir. After that,
  everything runs fully offline.
* the legacy **Solutions** API (older mediapipe builds), used as a fallback.

Kept separate so the rest of the codebase never imports mediapipe directly —
tests and the pure-math modules stay runnable without it.
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from typing import List

import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

# MediaPipe hand skeleton edges (for drawing).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),
]


@dataclass
class TrackedHand:
    landmarks: np.ndarray  # (21, 3) normalized image coordinates
    handedness: str        # "Left" | "Right"
    score: float


def _model_path():
    from asl_subtitles.config import user_data_dir

    return user_data_dir() / "hand_landmarker.task"


def ensure_model() -> str:
    """Locate the hand landmark model; fully offline when bundled."""
    try:  # bundled with the package (default)
        from importlib import resources

        bundled = resources.files("asl_subtitles") / "data" / "hand_landmarker.task"
        if bundled.is_file():
            return str(bundled)
    except Exception:
        pass
    path = _model_path()
    if not path.exists() or path.stat().st_size < 1_000_000:
        print("Downloading hand tracking model (one time, ~8 MB)...")
        tmp = path.with_suffix(".download")
        try:
            urllib.request.urlretrieve(MODEL_URL, tmp)
        except Exception as exc:
            raise RuntimeError(
                "Could not download the hand tracking model (are you offline?).\n"
                f"Manual fix: download {MODEL_URL}\n"
                f"and save it as: {path}"
            ) from exc
        tmp.replace(path)
        print(f"Model saved to {path}")
    return str(path)


class HandTracker:
    """Detects hands and returns landmark arrays. Inference is on-device."""

    def __init__(self, max_hands: int = 1, detection_confidence: float = 0.6,
                 tracking_confidence: float = 0.5):
        self._last_hands: List[TrackedHand] = []
        self._t0 = time.monotonic()
        self._legacy = None
        self._landmarker = None

        import mediapipe as mp

        if hasattr(mp, "solutions"):  # legacy API available
            self._legacy = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                min_detection_confidence=detection_confidence,
                min_tracking_confidence=tracking_confidence,
                model_complexity=0,
            )
        else:  # modern Tasks API
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            self._mp = mp
            self._vision = vision
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=detection_confidence,
                min_tracking_confidence=tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)

    def process(self, frame_bgr: np.ndarray) -> List[TrackedHand]:
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        hands: List[TrackedHand] = []

        if self._landmarker is not None:
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int((time.monotonic() - self._t0) * 1000)
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
            for lms, handed in zip(result.hand_landmarks or [],
                                   result.handedness or []):
                arr = np.array([[p.x, p.y, p.z] for p in lms])
                label = handed[0].category_name if handed else "Right"
                score = handed[0].score if handed else 1.0
                hands.append(TrackedHand(arr, label, float(score)))
        else:
            rgb.flags.writeable = False
            results = self._legacy.process(rgb)
            if results.multi_hand_landmarks:
                for lms, handed in zip(results.multi_hand_landmarks,
                                       results.multi_handedness or []):
                    arr = np.array([[p.x, p.y, p.z] for p in lms.landmark])
                    cls = handed.classification[0] if handed.classification else None
                    hands.append(TrackedHand(arr, cls.label if cls else "Right",
                                             float(cls.score) if cls else 1.0))

        self._last_hands = hands
        return hands

    def draw(self, frame_bgr: np.ndarray) -> None:
        """Overlay the hand skeleton on the frame (in place)."""
        import cv2

        h, w = frame_bgr.shape[:2]
        for hand in self._last_hands:
            pts = [(int(p[0] * w), int(p[1] * h)) for p in hand.landmarks]
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame_bgr, pts[a], pts[b], (0, 200, 90), 2)
            for x, y in pts:
                cv2.circle(frame_bgr, (x, y), 3, (255, 255, 255), -1)

    def close(self) -> None:
        if self._legacy is not None:
            self._legacy.close()
        if self._landmarker is not None:
            self._landmarker.close()


def list_cameras(max_index: int = 8) -> List[int]:
    """Probe camera indices that actually open."""
    import sys

    import cv2

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, backend)
        if cap is not None and cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(i)
            cap.release()
    return found
