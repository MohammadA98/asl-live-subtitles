"""Synthetic hand landmark generator for tests (no camera or mediapipe needed).

Builds plausible 21-point hands in image coordinates (y down), fingers up.
"""

from __future__ import annotations

import numpy as np

_MCP_X = {"index": 0.44, "middle": 0.48, "ring": 0.52, "pinky": 0.56}
_MCP_Y = 0.70
_WRIST = np.array([0.50, 0.90, 0.0])


def make_hand(extended=(), thumb="curled", spread_pairs=(), z=0.0) -> np.ndarray:
    """Create a (21, 3) landmark array.

    extended: iterable of finger names ("index", "middle", "ring", "pinky")
    thumb: "curled" | "extended" | "across" (across the palm)
    spread_pairs: fingers whose tips are pushed outward (for V, W shapes)
    """
    lm = np.zeros((21, 3))
    lm[0] = _WRIST

    # thumb: CMC(1) MCP(2) IP(3) TIP(4)
    lm[1] = [0.44, 0.85, z]
    lm[2] = [0.40, 0.79, z]
    if thumb == "extended":
        lm[3] = [0.35, 0.73, z]
        lm[4] = [0.30, 0.68, z]
    elif thumb == "across":  # tip crosses the palm toward pinky side
        lm[3] = [0.46, 0.74, z]
        lm[4] = [0.53, 0.72, z]
    else:  # curled: tip rests next to index knuckle
        lm[3] = [0.43, 0.75, z]
        lm[4] = [0.46, 0.72, z]

    base = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
    for name, b in base.items():
        x = _MCP_X[name]
        mcp = np.array([x, _MCP_Y, z])
        lm[b] = mcp
        dx = 0.0
        if name in spread_pairs:
            dx = -0.05 if name == "index" else (0.05 if name in ("ring", "pinky") else 0.03)
        if name in extended:
            lm[b + 1] = mcp + [dx * 0.4, -0.07, 0]
            lm[b + 2] = mcp + [dx * 0.7, -0.13, 0]
            lm[b + 3] = mcp + [dx, -0.18, 0]
        else:  # curled: folds back toward the palm
            lm[b + 1] = mcp + [0, -0.045, 0]
            lm[b + 2] = mcp + [0, -0.005, 0]
            lm[b + 3] = mcp + [0, 0.035, 0]
    return lm
