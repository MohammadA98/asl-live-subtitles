"""Handshape classification.

Two engines that cooperate:

1. ``GeometricClassifier`` — hand-written rules for the static ASL alphabet
   (A–Y, excluding motion letters J and Z) plus the "I love you" sign.
   Works out of the box with zero training data.

2. ``KnnClassifier`` — nearest-neighbor matching against samples the user
   records via the Calibration tab (or ``training/collect_data.py``).
   When calibrated it takes priority, because samples of *your* hand beat
   generic rules.

``HybridClassifier`` combines them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from asl_subtitles import features as F


@dataclass
class Prediction:
    label: str
    confidence: float  # 0..1
    source: str  # "geometric" | "knn"


# ---------------------------------------------------------------------------
# Geometric rules
# ---------------------------------------------------------------------------

# Expected finger extension per letter: [thumb, index, middle, ring, pinky]
# 1 = extended, 0 = curled, 0.5 = half bent, None = don't care.
_EXT: Dict[str, list] = {
    "A": [0.7, 0, 0, 0, 0],
    "B": [0.2, 1, 1, 1, 1],
    "C": [0.8, 0.6, 0.6, 0.6, 0.6],
    "D": [0.5, 1, 0.3, 0.3, 0.3],
    "E": [0.2, 0.2, 0.2, 0.2, 0.2],
    "F": [0.6, 0.5, 1, 1, 1],
    "G": [0.8, 1, 0, 0, 0],
    "H": [0.4, 1, 1, 0, 0],
    "I": [0.2, 0, 0, 0, 1],
    "K": [0.8, 1, 1, 0, 0],
    "L": [1, 1, 0, 0, 0],
    "M": [0.2, 0.3, 0.3, 0.3, 0],
    "N": [0.2, 0.3, 0.3, 0, 0],
    "O": [0.6, 0.5, 0.5, 0.5, 0.5],
    "P": [0.8, 1, 0.7, 0, 0],
    "Q": [0.8, 1, 0, 0, 0],
    "R": [0.2, 1, 1, 0, 0],
    "S": [0.3, 0, 0, 0, 0],
    "T": [0.4, 0.3, 0, 0, 0],
    "U": [0.2, 1, 1, 0, 0],
    "V": [0.2, 1, 1, 0, 0],
    "W": [0.3, 1, 1, 1, 0],
    "X": [0.3, 0.5, 0, 0, 0],
    "Y": [1, 0, 0, 0, 1],
    "I love you": [1, 1, 0, 0, 1],
}

_EXT_WEIGHT = np.array([0.6, 1.0, 1.0, 1.0, 1.0])  # thumb estimate is noisier


def _bonus_checks(lm: np.ndarray, ext: np.ndarray) -> Dict[str, float]:
    """Per-letter bonus/penalty from letter-specific geometry.

    Positive = evidence for the letter, negative = evidence against.
    Values are added to the base extension-pattern score.
    ``ext`` is the [thumb, index, middle, ring, pinky] extension vector.
    """
    orient = F.orientation(lm)
    idx_dir = F.index_direction(lm)
    thumb_index_gap = F.tip_distance(lm, F.THUMB_TIP, F.INDEX_TIP)
    uv_spread = F.spread(lm, "index", "middle")
    knuckle = F.nearest_knuckle_to_thumb(lm)
    crossed = F.thumb_crossed_palm(lm)
    fist_like = bool(np.all(ext[1:] < 0.45))  # all four fingers curled

    b: Dict[str, float] = {k: 0.0 for k in _EXT}

    # --- fist family: thumb position decides (only when hand IS a fist) ----
    if fist_like:
        if knuckle == "index":
            b["A"] += 0.15
            b["T"] += 0.25
        elif knuckle == "middle":
            b["S"] += 0.2
            b["N"] += 0.2
        elif knuckle in ("ring", "pinky"):
            b["M"] += 0.3
        if crossed:
            b["S"] += 0.15
            b["A"] -= 0.25
        else:
            b["A"] += 0.15

        # E: thumb tucked LOW, under the curled fingers
        if lm[F.THUMB_TIP][1] > lm[F.INDEX_PIP][1] and not crossed:
            b["E"] += 0.25

    # --- circle family (index must be half-curled toward the thumb) --------
    if thumb_index_gap < 0.35 and 0.25 < ext[1] < 0.85:
        if 0.25 < ext[2] < 0.85:  # O: all fingers curve onto the thumb
            b["O"] += 0.25
            b["C"] -= 0.2
        if ext[2] > 0.6 and ext[3] > 0.6 and ext[4] > 0.6:  # F: other three up
            b["F"] += 0.25
    elif thumb_index_gap >= 0.35:
        b["C"] += 0.2
        b["O"] -= 0.25
        b["F"] -= 0.2
    # D: middle/ring tips rest on the thumb
    if F.tip_distance(lm, F.THUMB_TIP, F.MIDDLE_TIP) < 0.4:
        b["D"] += 0.2

    # --- U vs V vs R vs H (need index AND middle extended) -------------------
    if ext[1] > 0.6 and ext[2] > 0.6:
        if uv_spread > 0.45:
            b["V"] += 0.25
            b["U"] -= 0.2
            b["R"] -= 0.25
        else:
            b["U"] += 0.15
            b["V"] -= 0.25
        # R: index and middle crossed — tips closer than the PIPs are
        if uv_spread < F.tip_distance(lm, F.INDEX_PIP, F.MIDDLE_PIP):
            b["R"] += 0.3
        if orient == "side":
            b["H"] += 0.3
            b["U"] -= 0.2
            b["V"] -= 0.2
            b["R"] -= 0.2
        else:
            b["H"] -= 0.3

    # W: index+middle+ring up and spread, pinky down
    if ext[1] > 0.6 and ext[2] > 0.6 and ext[3] > 0.6 and ext[4] < 0.5:
        b["W"] += 0.25
        b["V"] -= 0.2

    # --- orientation letters (index must actually be extended) ---------------
    if ext[1] > 0.6:
        if orient == "side" or abs(idx_dir[1]) < 0.5:
            b["G"] += 0.3
            b["Q"] -= 0.1
        if idx_dir[1] > 0.5:  # pointing down (image y is down)
            b["Q"] += 0.35
            b["P"] += 0.35
            b["G"] -= 0.2
            b["K"] -= 0.3
        else:
            b["Q"] -= 0.3
            b["P"] -= 0.35
    if orient == "up" and ext[1] > 0.6 and ext[2] > 0.6:
        b["K"] += 0.15

    # K: thumb tip sits between index and middle PIPs (ring must be curled,
    # otherwise this fires on W-like shapes)
    if (ext[3] < 0.5
            and F.tip_distance(lm, F.THUMB_TIP, F.MIDDLE_PIP) < 0.45
            and F.tip_distance(lm, F.THUMB_TIP, F.INDEX_PIP) < 0.55):
        b["K"] += 0.2

    # L: thumb roughly perpendicular to index
    thumb_dir = lm[F.THUMB_TIP] - lm[F.THUMB_MCP]
    tn = np.linalg.norm(thumb_dir)
    if tn > 1e-9:
        cos = abs(float(np.dot(thumb_dir / tn, idx_dir)))
        if cos < 0.75 and ext[1] > 0.6 and ext[2] < 0.5:
            b["L"] += 0.2

    # X: index hooked (bent but knuckle forward)
    idx_bend = F.finger_extension(lm, "index")
    if 0.25 < idx_bend < 0.7:
        b["X"] += 0.2
        b["D"] -= 0.15

    # B: thumb folded across palm
    if crossed:
        b["B"] += 0.15

    return b


class GeometricClassifier:
    """Rule-based static handshape classifier. No training data required."""

    def __init__(self, min_confidence: float = 0.55):
        self.min_confidence = min_confidence

    def predict(self, lm: np.ndarray) -> Optional[Prediction]:
        ext = F.all_extensions(lm)
        bonuses = _bonus_checks(lm, ext)

        scores: Dict[str, float] = {}
        for label, pattern in _EXT.items():
            err = 0.0
            wsum = 0.0
            for i, expected in enumerate(pattern):
                if expected is None:
                    continue
                err += _EXT_WEIGHT[i] * abs(ext[i] - expected)
                wsum += _EXT_WEIGHT[i]
            base = 1.0 - err / wsum  # 1 = perfect pattern match
            scores[label] = base + bonuses.get(label, 0.0)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_label, best = ranked[0]
        runner_up = ranked[1][1]
        # Confidence blends absolute fit and margin over the runner-up.
        margin = max(0.0, best - runner_up)
        confidence = float(np.clip(0.75 * best + 2.5 * margin, 0.0, 1.0))
        if confidence < self.min_confidence:
            return None
        return Prediction(best_label, confidence, "geometric")


# ---------------------------------------------------------------------------
# KNN calibration
# ---------------------------------------------------------------------------

class KnnClassifier:
    """Cosine-similarity nearest neighbor over user-recorded 63-dim samples."""

    def __init__(self, k: int = 3, min_confidence: float = 0.6):
        self.k = k
        self.min_confidence = min_confidence
        self._vectors: Optional[np.ndarray] = None  # (N, 63), L2-normalized
        self._labels: List[str] = []

    # -- data management ----------------------------------------------------

    def load(self, path: Path) -> int:
        """Load samples from a calibration JSON file. Returns sample count."""
        if not Path(path).exists():
            return 0
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        vectors, labels = [], []
        for label, samples in data.get("samples", {}).items():
            for vec in samples:
                vectors.append(np.asarray(vec, dtype=np.float64))
                labels.append(label)
        if vectors:
            m = np.stack(vectors)
            norms = np.linalg.norm(m, axis=1, keepdims=True)
            self._vectors = m / np.maximum(norms, 1e-9)
            self._labels = labels
        return len(labels)

    @staticmethod
    def add_sample(path: Path, label: str, vec: np.ndarray) -> int:
        """Append a sample to the calibration file. Returns total for label."""
        path = Path(path)
        data = {"samples": {}}
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("samples", {}).setdefault(label, []).append(
            [round(float(v), 5) for v in vec]
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return len(data["samples"][label])

    @property
    def sample_count(self) -> int:
        return len(self._labels)

    # -- inference ----------------------------------------------------------

    def predict(self, lm: np.ndarray, mirror_left: bool = False) -> Optional[Prediction]:
        if self._vectors is None or not self._labels:
            return None
        vec = F.feature_vector(lm, mirror_left)
        n = np.linalg.norm(vec)
        if n < 1e-9:
            return None
        sims = self._vectors @ (vec / n)
        k = min(self.k, len(sims))
        top = np.argsort(sims)[-k:]
        votes: Dict[str, float] = {}
        for i in top:
            votes[self._labels[i]] = votes.get(self._labels[i], 0.0) + float(sims[i])
        label = max(votes, key=votes.get)
        confidence = float(np.clip(votes[label] / k, 0.0, 1.0))
        if confidence < self.min_confidence:
            return None
        return Prediction(label, confidence, "knn")


# ---------------------------------------------------------------------------
# Hybrid
# ---------------------------------------------------------------------------

class HybridClassifier:
    """KNN (personal calibration) first, geometric rules as fallback."""

    def __init__(self, calibration_path: Optional[Path] = None):
        self.geometric = GeometricClassifier()
        self.knn = KnnClassifier()
        if calibration_path is not None:
            self.knn.load(calibration_path)

    def predict(self, lm: np.ndarray, mirror_left: bool = False) -> Optional[Prediction]:
        knn_pred = self.knn.predict(lm, mirror_left)
        if knn_pred is not None and knn_pred.confidence >= 0.8:
            return knn_pred
        geo_pred = self.geometric.predict(lm)
        if knn_pred is not None and geo_pred is not None:
            return knn_pred if knn_pred.confidence >= geo_pred.confidence else geo_pred
        return knn_pred or geo_pred
