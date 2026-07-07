"""Keyboard-driven calibration tool (alternative to the GUI's Calibrate tab).

Usage:
    python training/collect_data.py

A webcam window opens. Hold an ASL handshape and press the matching letter
key to save a sample (press it several times with slight variations).
Press 1 to save an "I love you" sample. ESC quits.

Samples are stored in your user config dir and picked up automatically the
next time the app starts.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from asl_subtitles import features as F  # noqa: E402
from asl_subtitles.classifier import KnnClassifier  # noqa: E402
from asl_subtitles.config import CALIBRATION_PATH  # noqa: E402
from asl_subtitles.tracking import HandTracker  # noqa: E402


def main() -> None:
    print(f"Saving samples to: {CALIBRATION_PATH}")
    print("Hold a handshape, press its letter key to capture. 1 = 'I love you'. ESC quits.")

    cap = cv2.VideoCapture(0)
    tracker = HandTracker(max_hands=1)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            hands = tracker.process(frame)
            tracker.draw(frame)
            hint = "hand detected — press a letter key" if hands else "show one hand"
            cv2.putText(frame, hint, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0) if hands else (0, 0, 255), 2)
            cv2.imshow("Calibration — ASL Live Subtitles", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            label = None
            if ord("a") <= key <= ord("z"):
                label = chr(key).upper()
            elif key == ord("1"):
                label = "I love you"
            if label and hands:
                mirror = hands[0].handedness == "Left"
                vec = F.feature_vector(hands[0].landmarks, mirror)
                n = KnnClassifier.add_sample(CALIBRATION_PATH, label, vec)
                print(f"  saved sample #{n} for {label}")
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
