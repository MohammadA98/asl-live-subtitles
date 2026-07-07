"""Motion-sign recognition via trajectory template matching (DTW).

Static handshapes cover fingerspelling, but many common ASL signs are
*movements* (hello, thank you, yes, no, please...). Those are matched here:
the user records a couple of examples of each sign (Calibration tab), and at
runtime a Dynamic Time Warping distance compares the live hand trajectory
against the stored templates.

A trajectory sample is a sequence of frames; each frame is the normalized
positions of [wrist, thumb tip, index tip, middle tip, ring tip, pinky tip]
relative to the trajectory's starting wrist position — capturing both hand
path and handshape change over time.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional

import numpy as np

from asl_subtitles import features as F

_TRACKED = [F.WRIST, F.THUMB_TIP, F.INDEX_TIP, F.MIDDLE_TIP, F.RING_TIP, F.PINKY_TIP]


def frame_descriptor(lm: np.ndarray) -> np.ndarray:
    """(6, 3) tracked points, scaled by hand size (position kept absolute
    until the trajectory is anchored)."""
    return lm[_TRACKED] / F.hand_size(lm)


def _anchor(traj: np.ndarray) -> np.ndarray:
    """Anchor a (T, 6, 3) trajectory to its starting wrist position."""
    return (traj - traj[0, 0]).reshape(len(traj), -1)


def resample(traj: np.ndarray, n: int = 24) -> np.ndarray:
    """Linear-resample a (T, D) sequence to exactly n frames."""
    if len(traj) == n:
        return traj
    old = np.linspace(0.0, 1.0, len(traj))
    new = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(new, old, traj[:, d]) for d in range(traj.shape[1])], axis=1)


def dtw_distance(a: np.ndarray, b: np.ndarray, band: int = 6) -> float:
    """DTW with a Sakoe-Chiba band. a, b: (T, D) sequences."""
    n, m = len(a), len(b)
    inf = float("inf")
    cost = np.full((n + 1, m + 1), inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - band), min(m, i + band)
        for j in range(lo, hi + 1):
            d = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[n, m] / (n + m))


@dataclass
class SignMatch:
    label: str
    distance: float


class MotionSignMatcher:
    """Buffers recent frames and matches against recorded sign templates."""

    def __init__(self, window_frames: int = 40, threshold: float = 0.45,
                 motion_trigger: float = 0.035):
        self.window: Deque[np.ndarray] = deque(maxlen=window_frames)
        self.threshold = threshold
        self.motion_trigger = motion_trigger
        self.templates: Dict[str, List[np.ndarray]] = {}

    # -- template management --------------------------------------------------

    def load(self, path: Path) -> int:
        if not Path(path).exists():
            return 0
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        count = 0
        for label, samples in data.get("signs", {}).items():
            for s in samples:
                traj = np.asarray(s, dtype=np.float64)  # (T, 18)
                self.templates.setdefault(label, []).append(resample(traj))
                count += 1
        return count

    @staticmethod
    def save_template(path: Path, label: str, frames: List[np.ndarray]) -> int:
        """Persist a recorded trajectory (list of (21,3) landmark arrays)."""
        traj = np.stack([frame_descriptor(f) for f in frames])
        flat = _anchor(traj)
        flat = resample(flat)
        path = Path(path)
        data = {"signs": {}}
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("signs", {}).setdefault(label, []).append(
            [[round(float(v), 5) for v in row] for row in flat]
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return len(data["signs"][label])

    @property
    def sign_count(self) -> int:
        return len(self.templates)

    # -- runtime ---------------------------------------------------------------

    def push(self, lm: np.ndarray) -> None:
        self.window.append(frame_descriptor(lm))

    def clear(self) -> None:
        self.window.clear()

    def is_moving(self) -> bool:
        """True when the wrist has moved meaningfully over the last frames."""
        if len(self.window) < 6:
            return False
        recent = np.stack(list(self.window)[-6:])  # (6, 6, 3)
        wrist = recent[:, 0]
        step = np.linalg.norm(np.diff(wrist, axis=0), axis=1).mean()
        return bool(step > self.motion_trigger)

    def match(self) -> Optional[SignMatch]:
        if not self.templates or len(self.window) < 12:
            return None
        live = resample(_anchor(np.stack(self.window)))
        best: Optional[SignMatch] = None
        for label, temps in self.templates.items():
            for t in temps:
                d = dtw_distance(live, t)
                if best is None or d < best.distance:
                    best = SignMatch(label, d)
        if best is not None and best.distance <= self.threshold:
            return best
        return None
