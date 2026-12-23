"""The rules on signals simple enough to check by hand."""
import numpy as np

from p03_endpointer import SAMPLE_RATE_HZ
from p03_endpointer.vad.energy_vad import EnergyVAD
from p03_endpointer.vad.state_machine import SpeechStateMachine, events_offline, hysteresis, labels_from_events, runs


def test_hysteresis_holds_between_the_two_bars():
    level = np.array([0, 5, 9, 5, 5, 2, 5, 9])
    assert hysteresis(level > 8, level > 4).tolist() == [False, False, True, True, True, False, False, True]


def test_hangover_bridges_short_gaps_only():
    active = np.array([1] * 5 + [0] * 3 + [1] * 5 + [0] * 6, dtype=bool)
    ok = np.ones(len(active), dtype=bool)
    assert len(events_offline(active, ok, 4, 2)) == 2       # the 3-frame gap is bridged
    assert len(events_offline(active, ok, 3, 2)) == 4       # now it splits the speech


def test_short_blips_are_ignored():
    active = np.array([0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0], dtype=bool)
    events = events_offline(active, np.ones(11, dtype=bool), 2, 3)
    assert [(e.kind, e.time_s) for e in events] == [("speech_start", 0.06), ("speech_end", 0.09)]


def test_hiss_cannot_start_speech():
    machine = SpeechStateMachine(3, 2)
    assert all(machine.update(True, True, False) is None for _ in range(20))
    assert machine.update(True, True, True).kind == "speech_start"


def test_step_signal_end_to_end():
    """0.5 s of tone inside quiet noise: the edges must land within 20 ms, and the end is known one hangover later."""
    rng = np.random.default_rng(0)
    x = 0.001 * rng.standard_normal(3 * SAMPLE_RATE_HZ)
    x[SAMPLE_RATE_HZ:SAMPLE_RATE_HZ * 3 // 2] += 0.1 * np.sin(2 * np.pi * 200 * np.arange(SAMPLE_RATE_HZ // 2) / SAMPLE_RATE_HZ)
    start, end = EnergyVAD(onset_db=8.0, offset_db=6.0, hangover_ms=300).events(x)
    assert abs(start.time_s - 1.0) <= 0.02 and abs(end.time_s - 1.5) <= 0.02
    assert abs(end.emitted_s - end.time_s - 0.3) < 1e-9


def test_labels_round_trip():
    active = np.array([0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0], dtype=bool)
    events = events_offline(active, np.ones(14, dtype=bool), 2, 2)
    assert labels_from_events(events, 14).tolist() == active.tolist()
    assert runs(active).tolist() == [[1, 4], [7, 11]]
