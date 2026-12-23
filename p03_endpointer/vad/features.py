"""Two numbers per frame: how loud it is, and how often it crosses zero.

What it is: log-energy in dBFS and the zero-crossing rate (ZCR), over 20 ms
frames that advance 10 ms. There are two code paths: a vectorised one for whole
files and a one-frame one for live audio.

Why it exists in a voice agent: energy is the cheapest sign of speech. ZCR
separates a hum or a vowel (low) from hiss and claps (high).

Sums are done on 16-bit integers, so both paths give exactly the same number.
"""
from __future__ import annotations

import numpy as np

from p01_phoneline.io import float_to_int16
from p01_phoneline.stft import frame

INT16_FULL_SCALE = 32_768
SILENCE_DB = -100.0          # digital silence would be minus infinity
DB_DECIMALS = 3


def to_codes(x: np.ndarray) -> np.ndarray:
    """Accept float audio in [-1, 1] or int16 samples; return int64 codes."""
    x = np.asarray(x)
    return (x if x.dtype == np.int16 else float_to_int16(x)).astype(np.int64)


def _level_db(square_sum: np.ndarray, total: np.ndarray, n: int, remove_dc: bool) -> np.ndarray:
    """Mean power in dBFS. Taking off the squared mean removes a microphone's DC offset."""
    spread = n * square_sum - total ** 2 if remove_dc else n * square_sum
    power = spread / (float(n) ** 2 * INT16_FULL_SCALE ** 2)
    return np.round(np.maximum(10 * np.log10(np.maximum(power, 1e-30)), SILENCE_DB), DB_DECIMALS)


# [S5] [S6] whole file at once
def features_offline(x: np.ndarray, frame_len: int, hop: int, remove_dc: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Energy (dBFS) and ZCR for every hop. Frame i ends where 10 ms block i ends, so nothing looks ahead."""
    codes = to_codes(x)
    if len(codes) < hop:
        return np.zeros(0), np.zeros(0)
    padded = np.concatenate([np.zeros(frame_len - hop, dtype=np.int64), codes])
    frames = frame(padded, frame_len, hop)
    total = frames.sum(axis=1)
    energy_db = _level_db((frames * frames).sum(axis=1), total, frame_len, remove_dc)
    above = frames * frame_len > (total[:, None] if remove_dc else 0)
    zcr = np.count_nonzero(above[:, 1:] != above[:, :-1], axis=1) / (frame_len - 1)
    return energy_db, zcr


# [S5] [S6] one live frame
def features_one(codes: np.ndarray, remove_dc: bool = True) -> tuple[float, float]:
    n = len(codes)
    total = codes.sum()
    energy_db = _level_db(np.dot(codes, codes), total, n, remove_dc)
    above = codes * n > (total if remove_dc else 0)
    return float(energy_db), np.count_nonzero(above[1:] != above[:-1]) / (n - 1)
