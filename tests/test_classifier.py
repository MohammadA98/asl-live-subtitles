import numpy as np

from asl_subtitles.classifier import GeometricClassifier, KnnClassifier
from asl_subtitles import features as F
from synthetic import make_hand

geo = GeometricClassifier(min_confidence=0.0)


def top(lm):
    pred = geo.predict(lm)
    assert pred is not None
    return pred.label


def test_b_four_fingers_thumb_across():
    lm = make_hand(extended=("index", "middle", "ring", "pinky"), thumb="across")
    assert top(lm) == "B"


def test_v_spread_vs_u_together():
    v = make_hand(extended=("index", "middle"), spread_pairs=("index", "middle"))
    u = make_hand(extended=("index", "middle"))
    assert top(v) == "V"
    assert top(u) in ("U", "R")  # U/R differ only by finger crossing


def test_w_three_spread():
    lm = make_hand(extended=("index", "middle", "ring"),
                   spread_pairs=("index", "middle", "ring"))
    assert top(lm) == "W"


def test_y_thumb_and_pinky():
    lm = make_hand(extended=("pinky",), thumb="extended")
    assert top(lm) == "Y"


def test_l_thumb_and_index():
    lm = make_hand(extended=("index",), thumb="extended")
    assert top(lm) == "L"


def test_i_pinky_only():
    lm = make_hand(extended=("pinky",))
    assert top(lm) == "I"


def test_ily_thumb_index_pinky():
    lm = make_hand(extended=("index", "pinky"), thumb="extended",
                   spread_pairs=("index", "pinky"))
    assert top(lm) == "I love you"


def test_fist_family_resolves_to_fist_letter():
    lm = make_hand(thumb="across")
    assert top(lm) in ("A", "S", "E", "T", "N", "M")


def test_knn_roundtrip(tmp_path):
    path = tmp_path / "cal.json"
    lm_b = make_hand(extended=("index", "middle", "ring", "pinky"), thumb="across")
    lm_y = make_hand(extended=("pinky",), thumb="extended")
    for _ in range(3):
        KnnClassifier.add_sample(path, "B", F.feature_vector(lm_b))
        KnnClassifier.add_sample(path, "Y", F.feature_vector(lm_y))

    knn = KnnClassifier(min_confidence=0.5)
    assert knn.load(path) == 6

    noisy = lm_y + np.random.default_rng(0).normal(0, 0.004, lm_y.shape)
    pred = knn.predict(noisy)
    assert pred is not None and pred.label == "Y"
    assert pred.source == "knn"
