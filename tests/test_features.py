import numpy as np

from asl_subtitles import features as F
from synthetic import make_hand


def test_normalize_puts_wrist_at_origin():
    lm = make_hand(extended=("index",))
    out = F.normalize(lm)
    assert np.allclose(out[F.WRIST], 0.0)


def test_normalize_scale_invariant():
    lm = make_hand(extended=("index", "middle"))
    scaled = (lm - lm[0]) * 3.0 + lm[0]
    assert np.allclose(F.normalize(lm), F.normalize(scaled), atol=1e-6)


def test_extension_scores_separate_extended_from_curled():
    lm = make_hand(extended=("index", "middle"))
    ext = F.all_extensions(lm)
    # order: thumb, index, middle, ring, pinky
    assert ext[1] > 0.7 and ext[2] > 0.7
    assert ext[3] < 0.4 and ext[4] < 0.4


def test_thumb_extension():
    open_thumb = make_hand(thumb="extended")
    closed_thumb = make_hand(thumb="curled")
    assert F.finger_extension(open_thumb, "thumb") > F.finger_extension(closed_thumb, "thumb") + 0.2


def test_orientation_up():
    assert F.orientation(make_hand(extended=("index",))) == "up"


def test_thumb_across_palm_detected():
    assert F.thumb_crossed_palm(make_hand(thumb="across"))
    assert not F.thumb_crossed_palm(make_hand(thumb="extended"))


def test_feature_vector_shape_and_mirror():
    lm = make_hand(extended=("index",))
    v = F.feature_vector(lm)
    assert v.shape == (63,)
    vm = F.feature_vector(lm, mirror_left=True)
    assert not np.allclose(v, vm)
