<div align="center">

# 🤟 ASL Live Subtitles

**Sign in ASL on your webcam → live subtitles appear on your video → Zoom, Discord, and Meet see it as a regular camera.**

100% local. No cloud, no API keys, no cost, no video ever leaves your computer.

[Install](#-install) · [How to use](#-how-to-use) · [How it works](#-how-it-works) · [Contributing](CONTRIBUTING.md)

</div>

---

## What is this?

Video calls are hard when one side signs and the other side doesn't. **ASL Live Subtitles** watches your webcam, recognizes American Sign Language fingerspelling (A–Z) and recorded motion signs (like *hello* or *thank you*), and burns the words into your video feed as subtitles — then republishes that feed as a **virtual camera** that any video app can use.

```
 your webcam ──► hand tracking ──► sign recognition ──► subtitles on video ──► virtual camera
   (local)        (MediaPipe)      (geometry + KNN)         (OpenCV)          (Zoom/Discord/Meet)
```

**Everything runs on your machine.** The only downloads are open-source Python packages at install time, The hand-tracking model ships with the repo, so after install it works fully offline — no accounts, no keys, no per-use costs.

## ✨ Features

- 🔤 **ASL fingerspelling out of the box** — A–Z plus **space** and **delete** control signs, recognized by a small neural network trained on **360k+ hand-landmark samples** from two open datasets (99.6% held-out accuracy, 100% on a second, independently-recorded signer). Geometric rules and the "I love you" 🤟 sign back it up.
- 🎯 **Calibrate to *your* hands** — capture a few samples per letter in the app and accuracy jumps. Your samples never leave your computer.
- 👋 **Record whole-word motion signs** — teach it *hello*, *thank you*, *yes*, *no*… by performing each sign 2–3 times. They appear in subtitles as full words.
- 📺 **Virtual camera output** — shows up as a normal webcam in Zoom, Discord, Google Meet, Teams, OBS.
- 🖥️ **Simple GUI** for non-technical users, plus a CLI for terminal fans.
- 🔒 **Private by design** — no external APIs, no telemetry, works offline.

## 📦 Install

### The easy way (no coding needed)

1. **Install Python** (3.9–3.12) from [python.org/downloads](https://www.python.org/downloads/).
   On Windows, tick **"Add python.exe to PATH"** during setup.
2. **Download this project**: click the green **Code** button above → **Download ZIP** → unzip it anywhere.
3. **Run the installer** for your system:
   - **Windows:** double-click `install/install_windows.bat`
   - **macOS:** double-click `install/install_mac.sh` (or run `bash install/install_mac.sh` in Terminal)
   - **Linux:** run `bash install/install_linux.sh`
4. **Launch**: double-click **`ASL Live Subtitles.bat`** (Windows) / **`ASL Live Subtitles.command`** (macOS) / `./run.sh` (Linux) — the installer creates it for you.
5. **One-time, for Zoom/Discord**: install [OBS Studio](https://obsproject.com) (free), open it once, click **Start Virtual Camera**, then stop it and close OBS. That installs the virtual camera driver this app broadcasts through. *(Linux uses `v4l2loopback` instead — the installer prints the command.)*

### The developer way

```bash
git clone https://github.com/MohammadA98/asl-live-subtitles.git
cd asl-live-subtitles
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

asl-subtitles-gui                # launch the GUI
asl-subtitles run                # or run headless
asl-subtitles cameras            # list webcams
pytest                           # run the test suite
```

## 🚀 How to use

1. Open the app and press **▶ Start**. You should see yourself with a hand skeleton overlay.
2. Fingerspell slowly. Hold each letter steady for about half a second — a small chip in the corner shows the letter being registered and a progress bar. Drop your hand briefly to insert a space.
3. In Zoom/Discord/Meet, open camera settings and select the camera named **OBS Virtual Camera** (or *ASL Live Subtitles* on Linux). The other side now sees your video **with subtitles**.
4. **Boost accuracy (recommended):** go to the **Calibrate** tab and capture 5–10 samples of each letter you use often. Recognition then matches against *your* hands.
5. **Add word signs:** in Calibrate, type a word (e.g. `hello`), press **Record sign**, perform the sign once, press **Stop**. Do 2–3 takes. Performing it live now inserts the whole word.

### Tips for best results

- Good, even lighting on your hand; plain background helps.
- Keep your signing hand roughly chest-height, palm to the camera.
- Letter feels wrong? Calibrate that letter — it usually fixes it immediately.
- Double letters (LL, EE): keep holding the same shape through the progress bar a second time.

## 🧠 How it works

| Stage | Tech | Notes |
|---|---|---|
| Hand tracking | [MediaPipe Hands](https://developers.google.com/mediapipe) | 21 3-D landmarks per hand, on-device |
| Static letters | Geometric rules over landmark angles/distances | `src/asl_subtitles/classifier.py` — no training data needed |
| Personalization | K-nearest-neighbors on your recorded samples | overrides the rules when confident |
| Motion signs | Dynamic Time Warping on hand trajectories | `src/asl_subtitles/motion.py` |
| Debouncing | Hold-to-commit state machine | `src/asl_subtitles/subtitles.py` — kills flicker |
| Output | OpenCV overlay → [pyvirtualcam](https://github.com/letmaik/pyvirtualcam) | any app that accepts a webcam |

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## ⚠️ Honest limitations

This is an accessibility **aid**, not a replacement for human interpreters:

- Fingerspelling is letter-by-letter; full grammatical ASL (classifiers, facial grammar, two-handed signs) is far beyond current scope.
- **J** and **Z** are matched by their canonical hand pose, not their drawing motion — motion matching is on the roadmap.
- Similar handshapes (M/N/S/T/E) can still confuse across unusual camera angles — calibrating those letters fixes it.
- Recognition quality depends on lighting and camera quality.

## 🗺 Roadmap

Contributions welcome on all of these — see [CONTRIBUTING.md](CONTRIBUTING.md):

- [ ] J and Z via fingertip-trail matching (pose matching works today)
- [ ] Ship a community-trained starter model for motion signs
- [ ] Word suggestions / autocomplete while fingerspelling
- [ ] Two-handed sign support
- [ ] Text-to-speech option for the recognized text
- [ ] Standalone packaged builds (no Python install needed)

## 🤝 Contributing

This project is open source (MIT) and new contributors are actively welcome — especially Deaf and hard-of-hearing users, ASL signers, and CV folks. Start with [CONTRIBUTING.md](CONTRIBUTING.md). If you use ASL and the recognition gets something wrong, opening an i