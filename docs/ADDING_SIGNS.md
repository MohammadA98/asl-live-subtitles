# Adding signs

## Motion signs (users)

Any whole-word sign that involves movement (*hello*, *thank you*, *yes*,
*no*, *please*, …) can be taught in the app:

1. Camera tab → **Start**.
2. Calibrate tab → type the word → **Record sign** → perform the sign once
   (1–2 s) → **Stop recording**.
3. Repeat 2–3 takes with natural variation.

Templates are stored as JSON in your user config directory
(`asl-live-subtitles/signs.json`) — landmark trajectories only, never video.

Recognition detail: a take is stored as a 24-frame trajectory of 6 tracked
points. At runtime, live motion windows are compared with DTW; tune
`MotionSignMatcher(threshold=...)` if your signs over/under-trigger.

## Static handshapes (contributors)

To improve or add a static handshape in code:

1. Add/adjust its expected finger-extension pattern in `_EXT`
   (`src/asl_subtitles/classifier.py`).
2. If it collides with a similar shape, add a disambiguation rule in
   `_bonus_checks` using helpers from `features.py`
   (spread, tip distances, orientation, thumb position).
3. Add a synthetic test in `tests/test_classifier.py` using
   `tests/synthetic.py::make_hand`.
4. `pytest` must pass.

## Sharing sign packs

`signs.json` files are portable — you can share them with other users
(copy into their config dir). A future goal is a `community-signs/` folder
in-repo with consented, curated template packs; see the roadmap.
