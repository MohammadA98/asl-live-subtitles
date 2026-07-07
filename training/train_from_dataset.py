"""Train the built-in fingerspelling model from a hand-landmarks CSV.

Expected CSV format: 63 feature columns (21 MediaPipe landmarks as x,y,z in
image coordinates, row-major) followed by a ``label`` column.

The default dataset (59k samples, A-Z + space + del) comes from
https://github.com/JaspreetSingh-exe/Sign-Language-Recognition-System (MIT).

Training uses scikit-learn (``pip install scikit-learn``), but the exported
model is plain JSON executed with NumPy at runtime — end users never need
sklearn.

Usage:
    python training/train_from_dataset.py --csv path/to/keypoints.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asl_subtitles import features as F  # noqa: E402

DEFAULT_OUT = (Path(__file__).resolve().parents[1]
               / "src" / "asl_subtitles" / "data" / "fingerspelling_model.json")


def load_csv(path: Path):
    import csv

    X, y = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            vals = np.array(row[:63], dtype=np.float64).reshape(21, 3)
            X.append(vals)
            y.append(row[63])
    return np.stack(X), np.array(y)


def to_features(landmarks: np.ndarray, mirror: bool = False) -> np.ndarray:
    return np.stack([F.feature_vector(lm, mirror) for lm in landmarks])


def jitter(landmarks: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random in-plane rotation, per-axis scale, and landmark noise.

    Simulates camera roll, body proportions, and tracking jitter so the
    model generalizes across signers instead of memorizing one dataset.
    """
    out = landmarks.copy()
    n = len(out)
    ang = rng.uniform(-0.30, 0.30, n)  # ~±17 degrees roll
    cos, sin = np.cos(ang), np.sin(ang)
    center = out[:, :1, :]  # rotate around the wrist
    rel = out - center
    x = rel[..., 0] * cos[:, None] - rel[..., 1] * sin[:, None]
    y = rel[..., 0] * sin[:, None] + rel[..., 1] * cos[:, None]
    rel[..., 0], rel[..., 1] = x, y
    rel *= rng.uniform(0.92, 1.08, (n, 1, 3))          # anisotropic scale
    rel += rng.normal(0, 0.008, rel.shape)             # landmark noise
    return center + rel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="landmarks CSV path")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    print("Loading dataset...")
    raw, labels = load_csv(Path(args.csv))
    print(f"  {len(raw)} samples, {len(set(labels))} classes")

    idx_train, idx_test = train_test_split(
        np.arange(len(raw)), test_size=args.test_size,
        random_state=args.seed, stratify=labels)

    # Runtime mirrors left hands into right-hand space, and the dataset's
    # handedness is unknown — augment the TRAIN split with mirrored copies
    # so the model is robust either way. (Test split stays un-augmented.)
    rng = np.random.default_rng(args.seed)
    tr = raw[idx_train]
    variants = [tr, jitter(tr, rng), jitter(tr, rng)]
    X_parts, y_parts = [], []
    for v in variants:
        X_parts += [to_features(v), to_features(v, mirror=True)]
        y_parts += [labels[idx_train], labels[idx_train]]
    X_train = np.concatenate(X_parts)
    y_train = np.concatenate(y_parts)
    X_test = to_features(raw[idx_test])
    y_test = labels[idx_test]

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    print(f"Training MLP {args.hidden} on {len(X_train)} samples "
          "(incl. mirror augmentation)...")
    enc = LabelEncoder().fit(y_train)
    clf = MLPClassifier(hidden_layer_sizes=tuple(args.hidden),
                        activation="relu", early_stopping=True,
                        n_iter_no_change=8, max_iter=200,
                        random_state=args.seed, verbose=False)
    clf.fit(X_train_s, enc.transform(y_train))

    pred = enc.inverse_transform(clf.predict(X_test_s))
    acc = accuracy_score(y_test, pred)
    print(f"\nHeld-out accuracy: {acc:.4f}\n")
    print(classification_report(y_test, pred, digits=3))

    model = {
        "format": 1,
        "labels": [str(c) for c in enc.classes_],
        "mean": [round(float(v), 6) for v in scaler.mean_],
        "scale": [round(float(v), 6) for v in scaler.scale_],
        "activation": "relu",
        "layers": [
            {"W": [[round(float(v), 5) for v in row] for row in W],
             "b": [round(float(v), 5) for v in b]}
            for W, b in zip(clf.coefs_, clf.intercepts_)
        ],
        "test_accuracy": round(float(acc), 4),
        "n_train": int(len(X_train)),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model), encoding="utf-8")
    print(f"Model written to {out} ({out.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
