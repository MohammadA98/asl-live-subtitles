"""Print a summary of your calibration data and per-letter sample counts.

Usage:
    python training/inspect_calibration.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asl_subtitles.config import CALIBRATION_PATH, SIGNS_PATH  # noqa: E402


def main() -> None:
    print(f"Calibration file: {CALIBRATION_PATH}")
    if CALIBRATION_PATH.exists():
        data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        samples = data.get("samples", {})
        total = sum(len(v) for v in samples.values())
        print(f"  {total} handshape samples across {len(samples)} labels")
        for label in sorted(samples):
            print(f"    {label:>12}: {len(samples[label])}")
    else:
        print("  (none yet — use the GUI Calibrate tab or collect_data.py)")

    print(f"\nSigns file: {SIGNS_PATH}")
    if SIGNS_PATH.exists():
        data = json.loads(SIGNS_PATH.read_text(encoding="utf-8"))
        signs = data.get("signs", {})
        for label in sorted(signs):
            print(f"    {label:>12}: {len(signs[label])} takes")
    else:
        print("  (none yet)")


if __name__ == "__main__":
    main()
