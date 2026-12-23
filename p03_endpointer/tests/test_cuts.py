"""The customer add-on: label track format, planning, rendering and scoring."""
from pathlib import Path

import numpy as np
import pytest

from p03_endpointer import BACKGROUND, CROWD, LABEL_HOP, SPEECH
from p03_endpointer.cut import labels as audacity
from p03_endpointer.cut.cutter import CROWD_ONLY, DEAD_AIR, Cut, CutConfig, cut_mask, louder_than_room, plan_cuts, render
from p03_endpointer.cut.liveshow import Show
from p03_endpointer.cut.score import score_cuts

CONFIG = CutConfig(min_dead_air_s=0.7, keep_pause_s=0.3, pad_ms=100, min_crowd_s=0.8, crowd_margin=2.0)


def test_label_track_format(tmp_path):
    cuts = [Cut(1.0, 2.5, DEAD_AIR), Cut(2.5, 4.123456, CROWD_ONLY)]
    path = audacity.write_labels(tmp_path / "cuts.txt", cuts)
    assert path.read_text() == "1.000000\t2.500000\tdead air\n2.500000\t4.123456\tcrowd\n"
    assert audacity.read_labels(path) == cuts


def test_reader_skips_frequency_lines(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("1.0\t2.0\tspeech\n\\\t100.0\t200.0\n")
    assert audacity.read_labels(path) == [Cut(1.0, 2.0, "speech")]


def speech_with_gap(gap_frames: int) -> np.ndarray:
    return np.array([True] * 100 + [False] * gap_frames + [True] * 100)


def test_short_gaps_are_kept_and_long_ones_keep_a_pause():
    assert plan_cuts(speech_with_gap(80), None, CONFIG) == []            # 0.8 s minus two 0.1 s pads
    (cut,) = plan_cuts(speech_with_gap(300), None, CONFIG)
    # The gap runs from 1.0 to 4.0 s. Pads take 0.1 s and the kept pause 0.15 s at each end.
    assert (cut.start_s, cut.end_s, cut.label) == (1.25, 3.75, DEAD_AIR)


def test_crowd_becomes_its_own_label():
    speech, score = np.ones(500, dtype=bool), np.full(500, -5.0)
    score[200:400] = 5.0
    (cut,) = plan_cuts(speech, score, CONFIG)
    assert cut.label == CROWD_ONLY and 2.0 < cut.start_s < cut.end_s < 4.0
    score[:] = -5.0
    score[200:240] = 5.0                                                  # 0.4 s is too short to trust
    assert plan_cuts(speech, score, CONFIG) == []


def test_quiet_hiss_is_named_dead_air_and_loud_hiss_crowd():
    """The crowd model alone calls both of these crowd, because neither has pitch."""
    x = np.random.default_rng(0).standard_normal(1000 * LABEL_HOP) * 0.002
    x[500 * LABEL_HOP:] *= 30
    speech, score = np.zeros(1000, dtype=bool), np.full(1000, 5.0)
    first, second = plan_cuts(speech, score, CONFIG, louder_than_room(x, CONFIG.room_margin_db))
    assert (first.label, second.label) == (DEAD_AIR, CROWD_ONLY)
    assert abs(first.end_s - 5.0) < 0.3
    whole = plan_cuts(speech, score, CONFIG)
    assert np.array_equal(cut_mask(whole, 1000), cut_mask([first, second], 1000))   # names change, cuts do not


def test_cuts_are_ordered_and_do_not_overlap():
    rng = np.random.default_rng(0)
    speech = np.repeat(rng.random(60) < 0.4, 50)
    cuts = plan_cuts(speech, np.repeat(rng.normal(0, 4, 30), 100), CONFIG)
    assert len(cuts) > 3
    assert all(a.end_s <= b.start_s for a, b in zip(cuts, cuts[1:])) and all(c.end_s > c.start_s for c in cuts)


def test_render_length():
    x = np.random.default_rng(0).standard_normal(400 * LABEL_HOP)
    out = render(x, [Cut(1.0, 2.0, DEAD_AIR)])
    assert len(out) == 300 * LABEL_HOP - 160                              # one second gone, one 10 ms crossfade
    assert np.array_equal(out[:15000], x[:15000]) and np.array_equal(out[-15000:], x[-15000:])


def test_scoring_by_hand():
    """10 s: 4 s speech, 3 s quiet, 1 s clapping, 1 s laughing, 1 s speech. Cut the quiet, the claps and 100 ms of speech."""
    truth = np.array([SPEECH] * 400 + [BACKGROUND] * 300 + [CROWD] * 200 + [SPEECH] * 100, dtype=np.int8)
    kind = np.array([0] * 700 + [1] * 100 + [2] * 100 + [0] * 100, dtype=np.int8)
    show = Show(np.zeros(160_000), truth, kind, Path("x"), [])
    facts = score_cuts([Cut(3.9, 6.7, DEAD_AIR), Cut(7.0, 8.0, CROWD_ONLY)], show, CONFIG)
    assert facts["lost_speech_ms_per_min"] == pytest.approx(600)          # 100 ms in a sixth of a minute
    assert facts["damaged_stretches"] == 1 and facts["speech_stretches"] == 2
    assert facts["dead_air_found_pct"] == pytest.approx(100)              # 2.7 s of 3.0 s, and 0.3 s should stay
    assert (facts["claps_found_pct"], facts["laughs_found_pct"], facts["crowd_found_pct"]) == (100, 0, 50)
    assert cut_mask([Cut(0, 1, "")], 1000).sum() == 100
