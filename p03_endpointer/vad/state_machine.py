"""From flickering frame decisions to clean speech_start and speech_end events.

What it is: hysteresis (a high bar to start, a lower bar to continue), a
minimum speech length, and a hangover (how long to wait in silence before
declaring the end). One streaming version, one offline version written a
different way.

Why it exists in a voice agent: the hangover IS the endpointing delay. Every
caller waits that long before the agent may answer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p03_endpointer import LABEL_HOP_MS


@dataclass(frozen=True)
class Event:
    """time_s is where speech began or ended; emitted_s is when we were sure of it."""
    kind: str
    time_s: float
    emitted_s: float


HOP_S = LABEL_HOP_MS / 1000


# [S12] the streaming state machine: one call per 10 ms frame
class SpeechStateMachine:
    def __init__(self, hangover_frames: int, min_speech_frames: int):
        self.hangover, self.min_speech = max(1, hangover_frames), max(1, min_speech_frames)
        self.active = False           # hysteresis output
        self.in_speech = False        # have we announced a start?
        self.index = -1
        self.run_start = 0
        self.run_has_voice = False
        self.last_active = -1

    def update(self, above_onset: bool, above_offset: bool, low_zcr: bool) -> Event | None:
        self.index += 1
        was_active = self.active
        self.active = above_onset or (was_active and above_offset)
        if not self.active:
            return self._maybe_end()
        if not was_active:
            self.run_start, self.run_has_voice = self.index, False
        self.run_has_voice = self.run_has_voice or low_zcr
        self.last_active = self.index
        long_enough = self.index - self.run_start + 1 >= self.min_speech
        if not self.in_speech and long_enough and self.run_has_voice:
            self.in_speech = True
            return Event("speech_start", round(self.run_start * HOP_S, 3), round((self.index + 1) * HOP_S, 3))
        return None

    def _maybe_end(self) -> Event | None:
        if self.in_speech and self.index - self.last_active >= self.hangover:
            return self._end()
        return None

    def _end(self) -> Event:
        self.in_speech = False
        return Event("speech_end", round((self.last_active + 1) * HOP_S, 3), round((self.index + 1) * HOP_S, 3))

    def flush(self) -> Event | None:
        """The recording stopped: close an open segment."""
        return self._end() if self.in_speech else None


def hysteresis(above_onset: np.ndarray, above_offset: np.ndarray) -> np.ndarray:
    """Each frame copies the most recent decisive frame: onset says yes, below-offset says no."""
    decisive = above_onset | ~above_offset
    latest = np.maximum.accumulate(np.where(decisive, np.arange(len(decisive)), -1))
    return np.where(latest >= 0, above_onset[latest], False)


def runs(flags: np.ndarray) -> np.ndarray:
    """(start, end) index pairs of every True stretch; end is exclusive."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, dtype=np.int8), [0]])))
    return edges.reshape(-1, 2)


# [S12] the same rules, applied to whole runs of frames
def events_offline(active: np.ndarray, low_zcr: np.ndarray, hangover: int, min_speech: int) -> list[Event]:
    hangover, min_speech = max(1, hangover), max(1, min_speech)
    events: list[Event] = []
    open_end = None                # end of the last active run while a segment is open
    for start, end in runs(active):
        if open_end is not None and start - open_end >= hangover:
            events.append(_end_event(open_end, open_end + hangover))
            open_end = None
        if open_end is None:
            voiced = np.flatnonzero(low_zcr[start:end])
            if len(voiced) == 0:
                continue
            confirmed = max(start + min_speech - 1, start + voiced[0])
            if confirmed >= end:
                continue
            events.append(Event("speech_start", round(start * HOP_S, 3), round((confirmed + 1) * HOP_S, 3)))
        open_end = end
    if open_end is not None:
        events.append(_end_event(open_end, min(len(active), open_end + hangover)))
    return events


def _end_event(last: int, emitted: int) -> Event:
    return Event("speech_end", round(last * HOP_S, 3), round(emitted * HOP_S, 3))


def labels_from_events(events: list[Event], n_frames: int) -> np.ndarray:
    labels = np.zeros(n_frames, dtype=bool)
    start = None
    for e in events:
        if e.kind == "speech_start":
            start = round(e.time_s / HOP_S)
        else:
            labels[start:round(e.time_s / HOP_S)] = True
            start = None
    if start is not None:
        labels[start:] = True
    return labels


def smooth(raw: np.ndarray, hangover: int, min_speech: int) -> list[Event]:
    """Give any detector's raw decisions the same hangover and minimum length."""
    return events_offline(np.asarray(raw, dtype=bool), np.ones(len(raw), dtype=bool), hangover, min_speech)
