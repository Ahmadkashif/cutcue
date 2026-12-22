"""The microphone loop, fed by a stand-in for arecord. Nobody is recorded."""
import subprocess

import numpy as np

from p03_endpointer import SAMPLE_RATE_HZ, live
from p03_endpointer.vad.energy_vad import EnergyVAD, VadConfig


def test_microphone_loop_matches_offline(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(0)
    x = 0.001 * rng.standard_normal(3 * SAMPLE_RATE_HZ)
    x[SAMPLE_RATE_HZ:2 * SAMPLE_RATE_HZ] += 0.1 * np.sin(2 * np.pi * 200 * np.arange(SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ)
    codes = np.round(x * 32768).astype("<i2")
    (tmp_path / "mic.raw").write_bytes(codes.tobytes())
    real = subprocess.Popen
    monkeypatch.setattr(live.subprocess, "Popen", lambda command, **kw: real(["cat", str(tmp_path / "mic.raw")], **kw))
    monkeypatch.setattr(live.player, "can_record", lambda: True)

    config = VadConfig(onset_db=8.0, offset_db=6.0)
    chunks = list(live.microphone_chunks(3.0, 20))
    assert np.array_equal(np.concatenate(chunks), codes)
    assert live.run_vad(3.0, 20, config) == 0
    printed = capsys.readouterr().out
    for event in EnergyVAD(config=config).events(codes):
        assert f"{event.kind:<12}  happened at {event.time_s:.2f} s" in printed
