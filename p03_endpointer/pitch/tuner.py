"""A tuner: which note is this, and how many cents off?

What it is: YIN on a sliding window, turned into a note name. One octave is
1200 cents, one semitone is 100: cents = 1200 * log2(f / f_reference).

Why it exists in a voice agent: it is the smallest complete real-time audio
program. Chunks arrive, a window slides, an answer leaves on time.
"""
from __future__ import annotations

import time

import numpy as np

from p03_endpointer import SAMPLE_RATE_HZ
from p03_endpointer.pitch import yin

A4_HZ, A4_MIDI = 440.0, 69
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
TUNER_F0_MAX_HZ = 1000.0
QUIET_RMS = 0.003             # about -50 dBFS: do not name the pitch of silence


# [S19] frequency to the nearest note, plus the distance to it
def note_and_cents(freq_hz: float) -> tuple[str, float]:
    midi = A4_MIDI + 12 * np.log2(freq_hz / A4_HZ)
    nearest = int(round(midi))
    return f"{NOTE_NAMES[nearest % 12]}{nearest // 12 - 1}", float(100 * (midi - nearest))


class Tuner:
    def __init__(self, sample_rate_hz: int = SAMPLE_RATE_HZ, median: int = 5):
        self.rate = sample_rate_hz
        self.buffer = np.zeros(yin.FRAME_LEN)
        self.filled = 0
        self.recent: list[float] = []
        self.median = median

    def process(self, chunk: np.ndarray) -> dict | None:
        """Feed any chunk; get a reading, or None while filling up, in silence or without a clear pitch."""
        start = time.perf_counter()
        self.buffer = np.concatenate([self.buffer, chunk])[-yin.FRAME_LEN:]
        self.filled += len(chunk)
        if self.filled < yin.FRAME_LEN or np.sqrt(np.mean(self.buffer ** 2)) < QUIET_RMS:
            return None
        f0, aperiodicity = yin.yin_frames(self.buffer[None], self.rate, f0_max=TUNER_F0_MAX_HZ)
        if aperiodicity[0] > yin.VOICED_BELOW:
            self.recent.clear()
            return None
        self.recent = (self.recent + [float(f0[0])])[-self.median:]
        freq = float(np.median(self.recent))
        note, cents = note_and_cents(freq)
        return {"freq_hz": freq, "note": note, "cents": cents, "compute_ms": 1000 * (time.perf_counter() - start)}
