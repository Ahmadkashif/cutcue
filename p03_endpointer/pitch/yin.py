"""YIN: pitch from the lag where a sound differs least from its own shifted copy.

What it is: the steps of de Cheveigne and Kawahara (2002). (1) the squared
difference d(lag), (2) divide by its running average so lag 0 stops winning,
(3) take the first dip under a threshold, not the deepest, (4) fit a parabola
for a fraction-of-a-sample answer.

Why it exists in a voice agent: the depth of the dip says how periodic a frame
is. That is a voicing test, and one of the features that separates a talker
from applause.
"""
from __future__ import annotations

import numpy as np

from p01_phoneline.stft import frame
from p03_endpointer.pitch.autocorr import F0_MAX_HZ, F0_MIN_HZ

YIN_THRESHOLD = 0.15
VOICED_BELOW = 0.35          # a dip deeper than this counts as voiced
FRAME_LEN = 1024             # 64 ms at 16 kHz
MEDIAN_FRAMES = 5


# [S19] step 1: d(lag) = energy here + energy there - 2 * correlation
def difference(frames: np.ndarray, max_lag: int) -> np.ndarray:
    """Squared difference for lags 0..max_lag. The FFT gives the correlation term for all lags at once."""
    window = frames.shape[1] - max_lag
    n = 2 ** int(np.ceil(np.log2(frames.shape[1] + window)))
    head = np.fft.rfft(frames[:, :window], n)
    correlation = np.fft.irfft(np.conj(head) * np.fft.rfft(frames, n), n)[:, :max_lag + 1]
    energy = np.concatenate([np.zeros((len(frames), 1)), np.cumsum(frames ** 2, axis=1)], axis=1)
    lags = np.arange(max_lag + 1)
    shifted_energy = energy[:, lags + window] - energy[:, lags]
    return np.maximum(energy[:, window:window + 1] + shifted_energy - 2 * correlation, 0.0)


# [S19] step 2: divide by the average of all shorter lags; lag 0 is defined as 1
def cumulative_mean_normalised(d: np.ndarray) -> np.ndarray:
    lags = np.arange(1, d.shape[1])
    running = np.cumsum(d[:, 1:], axis=1)
    out = np.ones_like(d)
    out[:, 1:] = d[:, 1:] * lags / np.maximum(running, 1e-20)
    return out


# [S19] step 3: the first dip under the threshold, followed down to its bottom
def pick_lag(cmnd: np.ndarray, lo: int, hi: int, threshold: float) -> int:
    below = np.flatnonzero(cmnd[lo:hi] < threshold)
    if len(below) == 0:
        return lo + int(np.argmin(cmnd[lo:hi]))
    lag = lo + int(below[0])
    while lag + 1 < hi and cmnd[lag + 1] < cmnd[lag]:
        lag += 1
    return lag


# [S19] step 4: the bottom of a parabola through three points
def parabolic_offset(left: float, middle: float, right: float) -> float:
    curvature = left - 2 * middle + right
    return 0.0 if curvature <= 0 else 0.5 * (left - right) / curvature


def yin_frames(frames: np.ndarray, sample_rate_hz: int, threshold: float = YIN_THRESHOLD, f0_min: float = F0_MIN_HZ,
               f0_max: float = F0_MAX_HZ) -> tuple[np.ndarray, np.ndarray]:
    """(f0 in Hz, aperiodicity) per frame. Aperiodicity near 0 = perfectly periodic, near 1 = noise."""
    lo, hi = int(sample_rate_hz / f0_max), int(np.ceil(sample_rate_hz / f0_min))
    d = difference(np.asarray(frames, dtype=np.float64), hi + 1)
    cmnd = cumulative_mean_normalised(d)
    f0, aperiodicity = np.zeros(len(frames)), np.ones(len(frames))
    for i, row in enumerate(cmnd):
        lag = pick_lag(row, lo, hi + 1, threshold)
        f0[i] = sample_rate_hz / (lag + parabolic_offset(*d[i, lag - 1:lag + 2]))
        aperiodicity[i] = row[lag]
    return f0, aperiodicity


def centred_frames(x: np.ndarray, hop: int, frame_len: int = FRAME_LEN) -> np.ndarray:
    """Frame i is centred on sample i * hop, like librosa."""
    return frame(np.pad(np.asarray(x, dtype=np.float64), frame_len // 2), frame_len, hop)


def median_smooth(values: np.ndarray, width: int = MEDIAN_FRAMES) -> np.ndarray:
    """Replace each value by the middle one of its neighbourhood: single-frame octave jumps vanish."""
    if width <= 1:
        return values
    views = np.lib.stride_tricks.sliding_window_view(np.pad(values, width // 2, mode="edge"), width)
    return np.median(views, axis=1)


def track(x: np.ndarray, sample_rate_hz: int, hop: int, threshold: float = YIN_THRESHOLD,
          median_frames: int = MEDIAN_FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """(f0 in Hz, voiced?) every hop samples."""
    f0, aperiodicity = yin_frames(centred_frames(x, hop), sample_rate_hz, threshold)
    return median_smooth(f0, median_frames), aperiodicity < VOICED_BELOW
