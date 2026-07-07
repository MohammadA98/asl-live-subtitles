"""Landmark geometry: normalization and per-finger features.

All functions are pure NumPy and take a (21, 3) array of MediaPipe hand
landmarks (x, y, z in image-normalized coordinates, y pointing DOWN).

MediaPipe landmark indices:
    0 wrist
    1-4   thumb  (CMC, MCP, IP, TIP)
    5-8   index  (MCP, PIP, DIP, TIP)
    9-12  middle
    13-16 ring
    17-20 pinky
"""

from __future__ import annotations

import numpy as np

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_JOINTS = {
    "thumb": (THUMB_MCP, THUMB_IP, THUMB_TIP),
    "index": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
TIPS = {"thumb": THUMB_TIP, "index": INDEX_TIP, "middle": MIDDLE_TIP,
        "ring": RING_TIP, "pinky": PINKY_TIP}
MCPS = {"thumb": THUMB_MCP, "index": INDEX_MCP, "middle": MIDDLE_MCP,
        "ring": RING_MCP, "pinky": PINKY_MCP}


def hand_size(lm: np.ndarray) -> float:
    """Characteristic hand scale: wrist to middle-finger MCP distance."""
    return float(np.linalg.norm(lm[MIDDLE_MCP] - lm[WRIST])) or 1e-6


def normalize(lm: np.ndarray, mirror_left: bool = False) -> np.ndarray:
    """Translate wrist to origin and scale by hand size.

    If ``mirror_left`` is True the x axis is flipped, so left-hand samples
    can share templates with right-hand samples.
    """
    out = (lm - lm[WRIST]) / hand_size(lm)
    if mirror_left:
        out = out * np.array([-1.0, 1.0, 1.0])
    return out


def feature_vector(lm: np.ndarray, mirror_left: bool = False) -> np.ndarray:
    """Flat 63-dim vector of normalized landmarks (used by KNN calibration)."""
    return normalize(lm, mirror_left).reshape(-1)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    """Angle in radians between two vectors."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    cos = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(np.arccos(cos))


def finger_extension(lm: np.ndarray, finger: str) -> float:
    """Extension score in [0, 1]: 1 = straight, 0 = fully curled.

    Uses the bend at the middle joint plus tip-vs-knuckle distance from the
    wrist, which together are robust to camera angle.
    """
    mcp, pip, tip = FINGER_JOINTS[finger]
    bend = _angle(lm[pip] - lm[mcp], lm[tip] - lm[pip])  # 0 = straight
    straightness = 1.0 - min(bend / np.pi, 1.0)

    scale = hand_size(lm)
    d_tip = np.linalg.norm(lm[tip] - lm[WRIST]) / scale
    d_mcp = np.linalg.norm(lm[mcp] - lm[WRIST]) / scale
    reach = np.clip((d_tip - d_mcp) / 0.9 + 0.5, 0.0, 1.0)

    if finger == "thumb":
        # Thumb has no useful "reach past knuckle"; rely mostly on bend and
        # distance of tip from the index MCP (tucked thumbs sit close to palm).
        d_palm = np.linalg.norm(lm[THUMB_TIP] - lm[INDEX_MCP]) / scale
        away = np.clip((d_palm - 0.25) / 0.55, 0.0, 1.0)
        return float(0.5 * straightness + 0.5 * away)

    return float(0.45 * straightness + 0.55 * reach)


def all_extensions(lm: np.ndarray) -> np.ndarray:
    """Extension scores for [thumb, index, middle, ring, pinky]."""
    return np.array([finger_extension(lm, f) for f in FINGER_NAMES])


def spread(lm: np.ndarray, finger_a: str, finger_b: str) -> float:
    """Normalized distance between two fingertips."""
    return float(np.linalg.norm(lm[TIPS[finger_a]] - lm[TIPS[finger_b]]) / hand_size(lm))


def tip_distance(lm: np.ndarray, i: int, j: int) -> float:
    """Normalized distance between any two landmarks."""
    return float(np.linalg.norm(lm[i] - lm[j]) / hand_size(lm))


def hand_direction(lm: np.ndarray) -> np.ndarray:
    """Unit vector from wrist to middle MCP (palm axis). Image coords: y down."""
    v = lm[MIDDLE_MCP] - lm[WRIST]
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([0.0, -1.0, 0.0])


def orientation(lm: np.ndarray) -> str:
    """Coarse hand orientation: 'up', 'down', or 'side'."""
    d = hand_direction(lm)
    if d[1] < -0.6:
        return "up"
    if d[1] > 0.6:
        return "down"
    return "side"


def index_direction(lm: np.ndarray) -> np.ndarray:
    """Unit vector along the index finger (MCP to tip)."""
    v = lm[INDEX_TIP] - lm[INDEX_MCP]
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([0.0, -1.0, 0.0])


def thumb_crossed_palm(lm: np.ndarray) -> bool:
    """True when the thumb tip lies across the palm (past the index MCP,
    toward the pinky side)."""
    palm_axis = lm[PINKY_MCP] - lm[INDEX_MCP]
    n = np.linalg.norm(palm_axis)
    if n < 1e-9:
        return False
    t = float(np.dot(lm[THUMB_TIP] - lm[INDEX_MCP], palm_axis / n) / hand_size(lm))
    return t > 0.15


def nearest_knuckle_to_thumb(lm: np.ndarray) -> str:
    """Which finger's PIP knuckle the thumb tip is closest to.

    Disambiguates the fist letters: A/S/T/N/M/E.
    """
    dists = {f: tip_distance(lm, THUMB_TIP, FINGER_JOINTS[f][1]) for f in FINGER_NAMES[1:]}
    return min(dists, key=dists.get)
