"""Metrics against hand-worked examples and scikit-learn."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score, roc_curve as sk_roc

from p03_endpointer.vad import eval as ev
from p03_endpointer.vad.state_machine import Event
from p03_endpointer.vad.stats import Gaussian, bayes_threshold, error_rate, fit_gaussian


def test_frame_metrics_by_hand():
    m = ev.frame_metrics([1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 0])
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3) and m["f1"] == pytest.approx(2 / 3)
    assert m["far"] == pytest.approx(1 / 5) and m["miss"] == pytest.approx(1 / 3)


def test_roc_matches_scikit_learn():
    rng = np.random.default_rng(0)
    truth = rng.random(3000) < 0.3
    score = np.round(rng.normal(truth * 1.0, 1.0), 1)           # rounding makes ties
    far, hit, _ = ev.roc_curve(truth, score)
    sk_far, sk_hit, _ = sk_roc(truth, score, drop_intermediate=False)
    assert np.allclose(far, sk_far) and np.allclose(hit, sk_hit)
    assert ev.area_under(far, hit) == pytest.approx(roc_auc_score(truth, score))


def test_bayes_threshold_symmetric_case_is_the_midpoint():
    assert bayes_threshold(Gaussian(10, 2), Gaussian(0, 2), 0.5) == pytest.approx(5.0)
    # Rare speech needs stronger evidence, so the threshold moves up.
    assert bayes_threshold(Gaussian(10, 2), Gaussian(0, 2), 0.1) > 5.0


def test_bayes_threshold_is_where_the_weighted_curves_cross():
    speech, other = Gaussian(12, 6), Gaussian(1, 2)
    t = bayes_threshold(speech, other, 0.25)
    assert 0.25 * speech.pdf(t) == pytest.approx(0.75 * other.pdf(t))


def test_no_crossing_means_always_guess_the_common_class():
    threshold = bayes_threshold(Gaussian(1.0, 1.0), Gaussian(0.0, 2.0), 0.1)     # noise wins everywhere
    assert np.isnan(threshold)
    assert error_rate(np.array([0.2, 0.3]), np.array([0.3, 0.4]), threshold, 0.1) == 0.1


def test_gaussian_fit():
    g = fit_gaussian(np.array([1.0, 3.0, 5.0]))
    assert g.mean == 3.0 and g.std == pytest.approx(np.sqrt(8 / 3))


def test_endpoint_outcomes():
    speech = lambda a, b, known: [Event("speech_start", a, a + 0.05), Event("speech_end", b, known)]
    turns = [(1.0, 3.0), (5.0, 6.0)]
    events = speech(1.0, 1.8, 2.1) + speech(2.2, 3.0, 3.3) + speech(5.0, 6.0, 6.3)
    early, heard, waits = ev.endpoint_outcomes(turns, events)
    assert (early, heard) == (1, 2) and waits == pytest.approx([0.3])


def test_group_turns():
    assert ev.group_turns([(0, 1), (1.5, 2), (4, 5)], 1.0) == [(0, 2), (4, 5)]
