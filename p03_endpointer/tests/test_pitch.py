"""Pitch targets from the spec: known tones, real speech and the tuner."""
import numpy as np
import pytest

from p03_endpointer import SAMPLE_RATE_HZ
from p03_endpointer.pitch import autocorr, eval_pitch, yin
from p03_endpointer.pitch.tuner import Tuner, note_and_cents
from p03_endpointer.sources import LIBRI_DIR


def test_fft_autocorrelation_matches_numpy():
    x = np.random.default_rng(0).standard_normal(1024)
    expected = np.correlate(x, x, "full")[1023:1023 + 301]
    assert np.allclose(autocorr.autocorr_fft(x, 300), expected)
    assert np.allclose(autocorr.autocorr_direct(x, 300), expected)


def test_yin_difference_matches_its_definition():
    frames = np.random.default_rng(0).standard_normal((2, 600))
    window = 600 - 200
    direct = [[np.sum((f[:window] - f[lag:lag + window]) ** 2) for lag in range(201)] for f in frames]
    assert np.allclose(yin.difference(frames, 200), direct)


@pytest.mark.parametrize("snr_db", [None, 10.0])
def test_synthetic_pitch(snr_db):
    r = eval_pitch.synthetic("yin", snr_db)
    assert r["median_err_pct"] < 1.0 and r["gross_err_pct"] < 2.0


def test_naive_autocorrelation_makes_octave_errors_and_yin_does_not():
    naive, ours = (eval_pitch.synthetic(m, 10.0) for m in ("autocorr-flat", "yin"))
    assert naive["octave_down_pct"] > 5 and ours["octave_down_pct"] < 0.5


@pytest.mark.skipif(not LIBRI_DIR.exists(), reason="LibriSpeech dev-clean is not in ./data")
def test_real_speech_against_pyin():
    assert eval_pitch.librispeech("yin")[-1]["gross_err_pct"] < 10.0


def test_median_filter_removes_a_single_octave_jump():
    assert yin.median_smooth(np.array([100.0, 101, 200, 102, 103]), 3).tolist() == [100, 101, 102, 103, 103]


def test_tuner_reads_a4_within_one_cent():
    x = 0.3 * np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ)
    tuner = Tuner()
    readings = [r for r in (tuner.process(x[i:i + 320]) for i in range(0, len(x), 320)) if r]
    assert len(readings) > 40
    assert all(r["note"] == "A4" and abs(r["cents"]) < 1.0 for r in readings)


@pytest.mark.parametrize("freq,note", [(261.63, "C4"), (82.41, "E2"), (466.16, "A#4")])
def test_note_names(freq, note):
    name, cents = note_and_cents(freq)
    assert name == note and abs(cents) < 1
