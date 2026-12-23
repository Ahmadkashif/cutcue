"""How loud is the room right now? A noise floor that follows the background.

What it is: two causal trackers. "percentile" takes a low percentile of the
last few seconds of frame levels. "ema" is a moving average that falls fast
and rises slowly.

Why it exists in a voice agent: a fixed threshold tuned in a quiet office
fails in a kitchen. The threshold has to ride on top of the current noise.
"""
from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque

import numpy as np

EMA_FALL = 0.2        # share of the gap closed per 10 ms frame when the level drops
EMA_RISE = 0.004      # and when it rises: slow, so words do not lift the floor much


def _rank(n: int, percentile: float) -> int:
    return int(percentile / 100 * (n - 1))


# [S11] streaming: keep the window sorted, read off one entry
class PercentileFloor:
    def __init__(self, window_frames: int, percentile: float):
        self.window, self.percentile = window_frames, percentile
        self.recent: deque[float] = deque()
        self.ordered: list[float] = []

    def update(self, energy_db: float) -> float:
        self.recent.append(energy_db)
        insort(self.ordered, energy_db)
        if len(self.recent) > self.window:
            del self.ordered[bisect_left(self.ordered, self.recent.popleft())]
        return self.ordered[_rank(len(self.ordered), self.percentile)]


class EmaFloor:
    def __init__(self):
        self.floor: float | None = None

    def update(self, energy_db: float) -> float:
        if self.floor is None:
            self.floor = energy_db
        rate = EMA_FALL if energy_db < self.floor else EMA_RISE
        self.floor += rate * (energy_db - self.floor)
        return self.floor


# [S11] offline: the same answer from sorted sliding windows
def percentile_floor_offline(energy_db: np.ndarray, window: int, percentile: float) -> np.ndarray:
    n = len(energy_db)
    floor = np.empty(n)
    warmup = min(window - 1, n)
    for i in range(warmup):                       # the window is still filling up
        floor[i] = np.partition(energy_db[:i + 1], _rank(i + 1, percentile))[_rank(i + 1, percentile)]
    if n >= window:
        rank = _rank(window, percentile)
        views = np.lib.stride_tricks.sliding_window_view(energy_db, window)
        for start in range(0, len(views), 4096):  # in blocks, to cap memory on long files
            block = views[start:start + 4096]
            floor[warmup + start:warmup + start + len(block)] = np.partition(block, rank, axis=1)[:, rank]
    return floor


def ema_floor_offline(energy_db: np.ndarray) -> np.ndarray:
    tracker = EmaFloor()
    return np.array([tracker.update(float(e)) for e in energy_db])
