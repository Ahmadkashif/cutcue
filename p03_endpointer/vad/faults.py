"""Break the detector on purpose, one real mistake at a time.

What it is: each fault either damages the audio, or switches off one part of
the detector. The `faults` command scores them all next to the healthy setup.

Why it exists in a voice agent: these are bugs people ship. Knowing the
symptom is what lets you name the cause during an incident.
"""
from __future__ import annotations

import numpy as np

from p03_endpointer import SAMPLE_RATE_HZ, sources
from p03_endpointer.mixing import mean_power, noise_gain, scale_to_rms_dbfs, shared_peak_scale

GAIN_JUMP_DB = 12.0
DC_OFFSET = 0.05                  # 5% of full scale, common on cheap sound cards
BABBLE_TALKERS = 3
BABBLE_SNR_DB = 5.0
FIXED_THRESHOLD_DBFS = -42.0      # sits between speech and noise at 20 dB SNR

FAULTS = {
    "none": "healthy detector",
    "fixed-threshold": f"no noise floor: always compare with {FIXED_THRESHOLD_DBFS:.0f} dBFS",
    "no-hysteresis": "one threshold for starting and continuing",
    "no-hangover": "declare the end after one quiet frame",
    "gain-jump": f"automatic gain adds {GAIN_JUMP_DB:.0f} dB halfway through",
    "dc-offset": f"microphone offset of {DC_OFFSET:.0%} of full scale, offset removal off",
    "babble": f"{BABBLE_TALKERS} other talkers at {BABBLE_SNR_DB:.0f} dB SNR as extra noise",
    "wrong-rate": "8 kHz audio handed over as if it were 16 kHz",
    "snr-power-bug": "mixing with 10^(SNR/20) on power: half the requested dB",
}
AUDIO_FAULTS = [name for name in FAULTS if name != "snr-power-bug"]


def fault_knobs(name: str, onset_db: float) -> dict:
    """Detector settings a fault changes."""
    return {"fixed-threshold": {"fixed_threshold_dbfs": FIXED_THRESHOLD_DBFS},
            "no-hysteresis": {"offset_db": onset_db}, "no-hangover": {"hangover_ms": 10},
            "dc-offset": {"remove_dc": False}}.get(name, {})


def _babble(n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed, 991])
    total = np.zeros(n_samples)
    for speaker in rng.choice(sources.libri_speakers("dev"), BABBLE_TALKERS, replace=False):
        voice = np.concatenate([sources.load_sentence(p) for p in sources.libri_files(speaker)[:4]])
        total += scale_to_rms_dbfs(np.resize(voice, n_samples), -26.0)
    return total


# [S20] faults that damage the audio
def damage_audio(x: np.ndarray, name: str, seed: int = 0, speech_rms_dbfs: float = -26.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if name == "gain-jump":
        gain = np.where(np.arange(len(x)) < len(x) // 2, 1.0, 10 ** (GAIN_JUMP_DB / 20))
        return np.clip(x * gain, -1, 1)
    if name == "dc-offset":
        return np.clip(x + DC_OFFSET, -1, 1)
    if name == "babble":
        talkers = _babble(len(x), seed)
        mix = x + talkers * noise_gain(10 ** (speech_rms_dbfs / 10), mean_power(talkers), BABBLE_SNR_DB)
        return mix * shared_peak_scale(mix)
    if name == "wrong-rate":
        from p01_phoneline.resample import resample_to
        return resample_to(x, SAMPLE_RATE_HZ, SAMPLE_RATE_HZ // 2)
    return x
