
from asl_subtitles.classifier import HybridClassifier, NeuralClassifier, Prediction
from synthetic import make_hand


def test_packaged_model_loads():
    n = NeuralClassifier()
    assert n.available
    assert len(n.labels) == 28  # A-Z + space + del
    assert "A" in n.labels and "space" in n.labels and "del" in n.labels


def test_neural_predicts_valid_labels():
    n = NeuralClassifier(min_confidence=0.0)
    for hand in [make_hand(extended=("index", "middle")),
                 make_hand(thumb="across"),
                 make_hand(extended=("pinky",))]:
        pred = n.predict(hand)
        assert pred is not None
        assert pred.label in n.labels
        assert 0.0 <= pred.confidence <= 1.0
        assert pred.source == "neural"


def test_c_o_backstop_uses_real_gap():
    # open C-shape: all fingers half-curled, wide thumb-index gap
    c_hand = make_hand(extended=("index", "middle", "ring", "pinky"),
                       thumb="extended")
    fixed = HybridClassifier._c_o_backstop(c_hand, Prediction("O", 0.9, "neural"))
    assert fixed.label == "C"
    # fist-like: thumb tip right next to index knuckle -> tiny gap -> O stays O
    o_hand = make_hand(thumb="curled")
    kept = HybridClassifier._c_o_backstop(o_hand, Prediction("O", 0.9, "neural"))
    assert kept.label == "O"


def test_hybrid_prefers_user_calibration(tmp_path):
    from asl_subtitles.classifier import KnnClassifier
    from asl_subtitles import features as F

    h = HybridClassifier()
    hand = make_hand(extended=("index", "middle"))
    path = tmp_path / "cal.json"
    for _ in range(3):
        KnnClassifier.add_sample(path, "V", F.feature_vector(hand))
    h.knn.load(path)
    pred = h.predict(hand)
    assert pred is not None and pred.label == "V" and pred.source == "knn"
