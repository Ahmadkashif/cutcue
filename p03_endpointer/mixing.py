"""Signal-to-noise ratio: the definition, the mixing gain, and the check.

What it is: SNR = 10 log10(speech power / noise power). To mix at a target,
scale the noise by g = sqrt(Ps / (Pn * 10^(SNR/10))).

Why it exists in a voice agent: "works at 5 dB" means nothing unless you can
build 5 dB exactly and measure it afterwards.
"""
from __future__ import annotations

import numpy as np

PEAK_CEILING = 0.99      # leave a little room below full scale


def mean_power(x: np.ndarray) -> float:
    return float(np.mean(np.asarray(x, dtype=np.float64) ** 2))


def scale_to_rms_dbfs(x: np.ndarray, rms_dbfs: float) -> np.ndarray:
    return np.asarray(x, dtype=np.float64) * (10 ** (rms_dbfs / 20) / np.sqrt(mean_power(x)))


# [S7] the mixing formula
def noise_gain(speech_power: float, noise_power: float, snr_db: float, power_bug: bool = False) -> float:
    """Gain that puts the noise snr_db below the speech.

    power_bug=True is a real mistake: dividing the power ratio by 10^(SNR/20)
    (the amplitude rule) lands at half the requested number of decibels.
    """
    ratio = 10 ** (snr_db / (20 if power_bug else 10))
    return float(np.sqrt(speech_power / (noise_power * ratio)))


# [S7] speech power counts speech samples only, never the gaps
def measured_snr_db(speech: np.ndarray, noise: np.ndarray, speech_mask: np.ndarray) -> float:
    return 10 * np.log10(mean_power(speech[speech_mask]) / mean_power(noise))


def shared_peak_scale(mix: np.ndarray) -> float:
    """One gain for the whole mix, so avoiding clipping cannot change the SNR."""
    return min(1.0, PEAK_CEILING / float(np.max(np.abs(mix))))
