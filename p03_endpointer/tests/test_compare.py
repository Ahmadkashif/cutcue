"""The spec's comparison targets, read from the saved results of the real runs, and the trends behind them."""
import numpy as np
import pytest

from p03_endpointer import commands
from p03_endpointer.vad import experiments

F1_GAP_ALLOWED = 0.05


@pytest.fixture(scope="module")
def noise():
    try:
        return commands.load_result("compare_noise")
    except FileNotFoundError:
        pytest.skip("run ./vl -m p03_endpointer compare first")


def f1(result, system, snr_db):
    return next(r["f1"] for r in result["rows"] if r["system"] == system and r["snr_db"] == snr_db)


def test_table_is_complete(noise):
    cells = {(r["system"], r["snr_db"]) for r in noise["rows"]}
    assert cells == {(s, snr) for s in experiments.SYSTEMS for snr in (20.0, 10.0, 5.0, 0.0)}


def test_saved_table_can_be_reproduced(noise, manifest):
    """Recompute one row from the audio; it must equal the published one."""
    from p01_phoneline.io import read_wav
    from p03_endpointer.vad import eval as ev
    from p03_endpointer.vad.energy_vad import VadConfig
    from p03_endpointer.vad.state_machine import labels_from_events

    rows = [r for r in manifest if r["subset"] == "noise" and r["split"] == "test" and r["snr_target_db"] == 20]
    truth, guess = [], []
    for r in rows:
        _, events = experiments.raw_and_events("ours", read_wav(r["wav"])[0], None, VadConfig(), ev.SHARED_HANGOVER_MS)
        truth.append(ev.truth_labels(r))
        guess.append(labels_from_events(events, len(truth[-1])))
    assert ev.frame_metrics(np.concatenate(truth), np.concatenate(guess))["f1"] == pytest.approx(f1(noise, "ours", 20.0))


def test_competitive_with_webrtc_at_20_db(noise):
    assert f1(noise, "ours", 20.0) >= f1(noise, "webrtc", 20.0) - F1_GAP_ALLOWED


def test_degrades_faster_than_silero(noise):
    drop = lambda system: f1(noise, system, 20.0) - f1(noise, system, 0.0)
    assert drop("ours") > drop("silero")


def test_overlap_grows_as_snr_falls():
    try:
        rows = commands.load_result("stats_energy")
    except FileNotFoundError:
        pytest.skip("run ./vl -m p03_endpointer stats first")
    overlaps = [r["overlap"] for r in sorted(rows, key=lambda r: -r["snr_db"])]
    assert overlaps == sorted(overlaps)


def test_longer_hangover_never_cuts_off_more():
    try:
        rows = commands.load_result("endpoint")["rows"]
    except FileNotFoundError:
        pytest.skip("run ./vl -m p03_endpointer endpoint first")
    for key in {(r["source"], r["system"]) for r in rows}:
        early = [r["early_pct"] for r in rows if (r["source"], r["system"]) == key]
        assert all(b <= a + 1e-9 for a, b in zip(early, early[1:])), key
