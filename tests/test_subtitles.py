from asl_subtitles.subtitles import SubtitleConfig, SubtitleEngine


def make_engine(**kw):
    return SubtitleEngine(SubtitleConfig(**kw))


def test_letter_commits_after_hold():
    e = make_engine(hold_frames=5)
    for _ in range(4):
        e.push_letter("H")
    assert e.text == ""
    e.push_letter("H")
    assert e.text == "H"


def test_flicker_never_commits():
    e = make_engine(hold_frames=5)
    for _ in range(20):
        e.push_letter("A")
        e.push_letter("B")
    assert e.text == ""


def test_space_after_hand_leaves():
    e = make_engine(hold_frames=3, space_frames=4)
    for _ in range(3):
        e.push_letter("H")
    for _ in range(3):
        e.push_letter("I")
    for _ in range(5):
        e.push_letter(None)
    for _ in range(3):
        e.push_letter("U")
    assert e.text == "HI U"


def test_double_letter_requires_long_hold():
    e = make_engine(hold_frames=3, repeat_frames=8)
    for _ in range(3):
        e.push_letter("L")
    assert e.text == "L"
    for _ in range(7):
        e.push_letter("L")
    assert e.text == "L"  # not yet
    e.push_letter("L")
    assert e.text == "LL"


def test_sign_commits_as_word_with_cooldown():
    e = make_engine(sign_cooldown_s=60)
    assert e.push_sign("hello")
    assert not e.push_sign("hello")  # cooldown blocks repeat
    assert e.text == "hello"


def test_multichar_static_label_committed_as_word():
    e = make_engine(hold_frames=2)
    for _ in range(2):
        e.push_letter("I love you")
    assert e.text == "I love you"


def test_backspace_and_clear():
    e = make_engine(hold_frames=1)
    e.push_letter("A")
    e.push_letter("B")
    e.backspace()
    assert e.text == "A"
    e.clear()
    assert e.text == ""


def test_transcript_capped():
    e = make_engine(hold_frames=1, max_chars=10)
    for ch in "ABCDEFGHIKLMNOPQRSTUVWXY":
        e.push_letter(ch)
    assert len(e.text) <= 10


def test_space_and_del_control_signs():
    e = make_engine(hold_frames=2)
    for label in ("H", "H"):
        e.push_letter(label)
    for label in ("I", "I"):
        e.push_letter(label)
    for _ in range(2):
        e.push_letter("space")
    for _ in range(2):
        e.push_letter("U")
    assert e.text == "HI U"
    for _ in range(2):
        e.push_letter("del")
    assert e.text == "HI"  # deleted 'U' and the space
