"""Pitch from autocorrelation: slide a copy of the sound over itself and look for a match.

What it is: r(lag) = sum of x[j] * x[j + lag], computed directly and through
the FFT (the Wiener-Khinchin theorem says the power spectrum and the
autocorrelation are a Fourier pair). The naive tracker picks the tallest peak.

Why it exists in a voice agent: pitch falls at the end of many statements, so
later builds use it as a turn-taking cue. The naive tracker shows the classic
failure, the octave error, that YIN was designed to reduce.
"""
from __future__ import annotations

import numpy as np

F0_MIN_HZ, F0_MAX_HZ = 60.0, 500.0


def autocorr_direct(x: np.ndarray, max_lag: int) -> np.ndarray:
    return np.array([np.dot(x[:len(x) - lag], x[lag:]) for lag in range(max_lag + 1)])


# [S19] zero-pad to twice the length so the end of the frame does not wrap onto its start
def autocorr_fft(x: np.ndarray, max_lag: int) -> np.ndarray:
    n = 2 ** int(np.ceil(np.log2(2 * x.shape[-1])))
    spectrum = np.fft.rfft(x, n)
    return np.fft.irfft(np.abs(spectrum) ** 2, n)[..., :max_lag + 1]


def autocorr_pitch(frames: np.ndarray, sample_rate_hz: int, f0_min: float = F0_MIN_HZ,
                   f0_max: float = F0_MAX_HZ) -> tuple[np.ndarray, np.ndarray]:
    """Naive pitch per frame: the lag with the largest autocorrelation. Also returns its height, 0 to 1."""
    lo, hi = int(sample_rate_hz / f0_max), int(np.ceil(sample_rate_hz / f0_min))
    r = autocorr_fft(frames - frames.mean(axis=1, keepdims=True), hi)
    lag = lo + np.argmax(r[:, lo:hi + 1], axis=1)
    height = r[np.arange(len(r)), lag] / np.maximum(r[:, 0], 1e-20)
    return sample_rate_hz / lag, height


# [S19] the same number of products at every lag: a perfect match two periods away scores as high as one
def autocorr_flat_pitch(frames: np.ndarray, sample_rate_hz: int, f0_min: float = F0_MIN_HZ,
                        f0_max: float = F0_MAX_HZ) -> np.ndarray:
    """Tallest peak of the constant-window autocorrelation.

    autocorr_fft has fewer products at long lags, so it leans towards short
    lags and hides octave errors. This version has no such tilt.
    """
    lo, hi = int(sample_rate_hz / f0_max), int(np.ceil(sample_rate_hz / f0_min))
    centred = frames - frames.mean(axis=1, keepdims=True)
    window = frames.shape[1] - hi
    n = 2 ** int(np.ceil(np.log2(frames.shape[1] + window)))
    r = np.fft.irfft(np.conj(np.fft.rfft(centred[:, :window], n)) * np.fft.rfft(centred, n), n)
    return sample_rate_hz / (lo + np.argmax(r[:, lo:hi + 1], axis=1))
