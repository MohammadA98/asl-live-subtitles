# Architecture

## Data flow

```
┌─────────┐   ┌────────────┐   ┌──────────────────────┐   ┌───────────────┐
│ webcam   │──►│ MediaPipe  │──►│ recognition          │──►│ SubtitleEngine│
│ (OpenCV) │   │ Hands      │   │  static: Hybrid      │   │ (debounce,    │
└─────────┘   │ 21 land-   │   │   (rules + KNN)      │   │  words,       │
              │ marks/hand │   │  motion: DTW matcher │   │  spaces)      │
              └────────────┘   └──────────────────────┘   └──────┬────────┘
                                                                 │ text
              ┌────────────────┐   ┌───────────────┐            ▼
              │ Zoom / Discord │◄──│ pyvirtualcam  │◄── OpenCV overlay on frame
              └────────────────┘   └───────────────┘
```

Everything happens in `pipeline.py` on one background thread, targeting the
configured FPS (default 24). The GUI only consumes frames/captions through
callbacks, so recognition never blocks on rendering.

## Static letter recognition (`classifier.py`)

1. **Normalization** (`features.py`): landmarks are translated so the wrist is
   the origin and scaled by wrist→middle-MCP distance. Left hands are mirrored
   so both hands share one template space.
2. **Finger extension scores**: each finger gets a 0–1 "how straight is it"
   score from joint bend angles + fingertip reach. Robust to moderate camera
   angle changes.
3. **Pattern match**: every letter has an expected extension pattern
   (e.g. V = index+middle extended). The base score is 1 − weighted error.
4. **Disambiguation bonuses** (`_bonus_checks`): fist letters (A/S/T/N/M/E)
   are separated by where the thumb tip sits; U/V by fingertip spread; R by
   crossed fingers; G/H/P/Q by hand orientation; C/O by thumb–index gap; etc.
5. **Confidence** blends absolute fit with the margin over the runner-up, so
   ambiguous frames yield no prediction instead of a wrong one.

The KNN layer stores user-recorded 63-dim normalized landmark vectors and
predicts by cosine-similarity vote of the top-k neighbors. When it is
confident (≥0.8) it overrides the rules — personal data beats generic
geometry.

## Motion signs (`motion.py`)

A rolling window of frames stores 6 tracked points (wrist + 5 fingertips),
hand-size-normalized. When wrist velocity exceeds a threshold the window is
anchored to its start, resampled to 24 frames, and compared to every recorded
template with Dynamic Time Warping (Sakoe-Chiba band). Below-threshold
distance → the sign's word is committed.

## Subtitle stability (`subtitles.py`)

Raw per-frame predictions flicker. The engine commits a letter only after it
has been the top prediction for `hold_frames` consecutive frames; committed
letters become refractory (double letters need a longer deliberate hold);
`space_frames` frames without a hand ends the word. Motion signs commit
immediately but respect a cooldown.

## Built-in neural model

`NeuralClassifier` is a 63→128→64→28 MLP trained with
`training/train_from_dataset.py` on ~360k augmented samples from two open
datasets (mirror, rotation, scale and noise augmentation for cross-signer
robustness). Inference is a couple of NumPy matmuls (~microseconds); weights
ship as 168 KB of JSON — no runtime ML framework needed. Engine priority:
confident user KNN > neural (with a geometric C/O backstop) > geometric rules.

## Why these choices

- **No ML framework at runtime**: JSON weights + NumPy matmuls keep installs
  small and the model fully inspectable; sklearn is only needed to retrain.
- **mediapipe isolated in `tracking.py`**: all math modules are pure NumPy and
  unit-testable in CI without camera or GPU.
- **pyvirtualcam**: rides the OBS driver (Windows/macOS) or v4l2loopback
  (Linux) — the most widely compatible way to appear as a webcam.
