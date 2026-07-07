import numpy as np

from asl_subtitles.motion import (MotionSignMatcher, dtw_distance, resample)
from synthetic import make_hand


def moving_hand_sequence(dx=0.01, frames=20, start=0.0):
    """Hand translating horizontally — a simple 'wave' trajectory."""
    seq = []
    base = make_hand(extended=("index", "middle", "ring", "pinky"), thumb="extended")
    for i in range(frames):
        seq.append(base + np.array([start + dx * i, 0.0, 0.0]))
    return seq


def test_resample_length():
    traj = np.random.default_rng(0).normal(size=(37, 18))
    assert resample(traj, 24).shape == (24, 18)


def test_dtw_identical_is_zero():
    a = np.random.default_rng(1).normal(size=(24, 6))
    assert dtw_distance(a, a) < 1e-9


def test_dtw_orders_similarity():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(24, 6))
    near = a + rng.normal(0, 0.01, a.shape)
    far = rng.normal(size=(24, 6))
    assert dtw_distance(a, near) < dtw_distance(a, far)


def test_record_and_match(tmp_path):
    path = tmp_path / "signs.json"
    MotionSignMatcher.save_template(path, "hello", moving_hand_sequence())

    m = MotionSignMatcher(threshold=0.6)
    assert m.load(path) == 1

    for f in moving_hand_sequence(dx=0.011, frames=22):
        m.push(f)
    assert m.is_moving()
    match = m.match()
    assert match is not None and match.label == "hello"


def test_no_match_for_different_motion(tmp_path):
    path = tmp_path / "signs.json"
    MotionSignMatcher.save_template(path, "hello", moving_hand_sequence())

    m = MotionSignMatcher(threshold=0.2)
    m.load(path)
    # vertical motion instead of horizontal
    base = make_hand(extended=("index",))
    for i in range(20):
        m.push(base + np.array([0.0, 0.02 * i, 0.0]))
    match = m.match()
    assert match is None or match.label != "hello" or match.distance > 0.1
