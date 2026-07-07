# Contributing to ASL Live Subtitles

Thanks for your interest! This project aims to make video calls more accessible, and it gets better with every contributor — coders and non-coders alike.

## Ways to help (no code required)

- **You sign ASL?** Try the app and open an issue about anything it gets wrong. Real signer feedback is the most valuable input this project can get.
- Improve the docs, write a tutorial, or translate the README.
- Test on your OS/webcam combo and report what happens.

## Development setup

```bash
git clone https://github.com/MohammadA98/asl-live-subtitles.git
cd asl-live-subtitles
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest          # all tests should pass — no webcam needed
ruff check .    # lint
```

## Project map

```
src/asl_subtitles/
├── features.py    # pure geometry on hand landmarks (no heavy deps — start here)
├── classifier.py  # static letter recognition: geometric rules + KNN calibration
├── motion.py      # motion-sign matching (DTW over trajectories)
├── subtitles.py   # prediction stream -> stable caption text
├── tracking.py    # MediaPipe wrapper (only file that imports mediapipe)
├── overlay.py     # draws captions onto frames
├── virtual_camera.py  # pyvirtualcam wrapper
├── pipeline.py    # the processing loop that ties it all together
├── app.py         # CustomTkinter GUI
└── cli.py         # command line interface
tests/             # pure-Python tests with synthetic hands (no camera needed)
```

Design rule: **the math modules (`features`, `classifier`, `motion`, `subtitles`) must stay importable without mediapipe, OpenCV-windows, or a camera** so they remain testable in CI.

## Good first issues

- Improve a single letter's geometric rule in `classifier.py` (see `_bonus_checks`) and add a synthetic test for it.
- Add J/Z support: track the index fingertip trail while the hand is otherwise in D/I shape, match against a drawn J/Z path (the DTW machinery in `motion.py` already exists).
- Add a text-to-speech toggle (pyttsx3 is offline-friendly).
- Package builds with PyInstaller so users don't need Python.

## Pull request checklist

1. Fork, create a feature branch (`git checkout -b feat/my-thing`).
2. Keep PRs focused — one topic per PR.
3. Add or update tests for what you changed (`pytest` must pass).
4. Run `ruff check .` before pushing.
5. Describe *why* in the PR body, and include screenshots/GIFs for UI changes.

## Recognition data & privacy

Never commit personal calibration data (`calibration.json` / `signs.json` live in the user config dir, not the repo). If we later ship community sign templates, they must be recorded with explicit consent and contain only landmark coordinates — never video.

## Code of conduct

Be kind and constructive. This is an accessibility project; disrespect toward Deaf/HoH users or dismissiveness about accessibility needs is not tolerated. Concerns → open an issue or email the maintainer.
