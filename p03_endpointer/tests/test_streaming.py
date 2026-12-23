"""[V] Live chunks and the offline path must agree exactly."""
import numpy as np
import pytest

from p01_phoneline.io import read_wav
from p03_endpointer.vad.energy_vad import AGENT_PROFILE, EnergyVAD, VadConfig


def stream(vad: EnergyVAD, x: np.ndarray, rng) -> list:
    events, position = [], 0
    while position < len(x):
        size = int(rng.integers(1, 1200))
        events += vad.process(x[position:position + size])
        position += size
    return events + vad.flush()


CONFIGS = {"frame": VadConfig(), "agent": AGENT_PROFILE, "ema": VadConfig(floor_method="ema"),
           "30 ms frames": VadConfig(frame_ms=30, floor_window_s=1.0), "no hangover": VadConfig(hangover_ms=10, min_speech_ms=10)}


@pytest.mark.parametrize("name", CONFIGS)
def test_streaming_equals_offline(manifest, name):
    rng = np.random.default_rng(1)
    rows = [r for r in manifest if r["split"] == "test" and r["index"] % 10 == 0]       # 5 talks x 4 SNRs x 2 subsets
    n_events = 0
    for r in rows:
        x, _ = read_wav(r["wav"])
        events = EnergyVAD(config=CONFIGS[name]).events(x)
        assert stream(EnergyVAD(config=CONFIGS[name]), x, rng) == events
        n_events += len(events)
    assert n_events > 100


def test_int16_and_float_input_agree():
    x = np.random.default_rng(0).integers(-3000, 3000, 16000).astype(np.int16)
    assert EnergyVAD().events(x) == EnergyVAD().events(x / 32768)
