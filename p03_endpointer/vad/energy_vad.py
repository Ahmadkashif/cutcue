"""EnergyVAD: the from-scratch detector, for live chunks or a whole file.

What it is: frame level minus tracked noise floor, compared with two
thresholds, then the state machine. process() takes chunks of any size and
returns events; label() marks a whole file by a separate vectorised route.

Why it exists in a voice agent: this is the "build a VAD from scratch"
interview exercise, and the component that decides when the agent may speak.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p03_endpointer import LABEL_HOP_MS, SAMPLE_RATE_HZ
from p03_endpointer.vad.features import features_offline, features_one, to_codes
from p03_endpointer.vad.noise_floor import EmaFloor, PercentileFloor, ema_floor_offline, percentile_floor_offline
from p03_endpointer.vad.state_machine import (Event, SpeechStateMachine, events_offline, hysteresis,
                                              labels_from_events)


@dataclass(frozen=True)
class VadConfig:
    """Every knob, tuned on the dev split only (see the `tune` subcommand)."""
    frame_ms: int = 20
    hop_ms: int = LABEL_HOP_MS
    floor_method: str = "percentile"     # or "ema"
    floor_window_s: float = 5.0
    floor_percentile: float = 20.0
    onset_db: float = 4.0                # above the floor: speech may start
    offset_db: float = 0.0               # above the floor: speech may continue
    zcr_max: float = 0.25                # a start needs one frame below this
    hangover_ms: int = 200
    min_speech_ms: int = 50
    remove_dc: bool = True
    fixed_threshold_dbfs: float | None = None   # fault: ignore the floor


# [S4] The phone agent's settings, tuned on dev sentences for waiting time against early cut-offs.
AGENT_PROFILE = VadConfig(onset_db=8.0, offset_db=2.0, hangover_ms=900)


class EnergyVAD:
    def __init__(self, sr: int = SAMPLE_RATE_HZ, frame_ms: int | None = None, config: VadConfig = VadConfig(), **knobs):
        if frame_ms is not None:
            knobs["frame_ms"] = frame_ms
        self.config = c = VadConfig(**{**config.__dict__, **knobs})
        if c.frame_ms < c.hop_ms or c.hop_ms != LABEL_HOP_MS:
            raise ValueError("frame_ms must be at least hop_ms, and hop_ms must be 10")
        self.sr = sr
        self.hop, self.frame_len = sr * c.hop_ms // 1000, sr * c.frame_ms // 1000
        self.hangover, self.min_speech = c.hangover_ms // c.hop_ms, c.min_speech_ms // c.hop_ms
        self.window = int(c.floor_window_s * 1000 / c.hop_ms)
        self.reset()

    def reset(self) -> None:
        c = self.config
        self.machine = SpeechStateMachine(self.hangover, self.min_speech)
        self.floor = PercentileFloor(self.window, c.floor_percentile) if c.floor_method == "percentile" else EmaFloor()
        self.buffer = np.zeros(self.frame_len - self.hop, dtype=np.int64)
        self.trace: list[tuple[float, float]] = []     # (energy, floor) per frame, for the demo

    # [S13] live audio: buffer, then one decision per complete 10 ms hop
    def process(self, chunk: np.ndarray) -> list[Event]:
        self.buffer = np.concatenate([self.buffer, to_codes(chunk)])
        events, start = [], 0
        while start + self.frame_len <= len(self.buffer):
            energy_db, zcr = features_one(self.buffer[start:start + self.frame_len], self.config.remove_dc)
            floor_db = self.floor.update(energy_db)
            self.trace.append((energy_db, floor_db))
            event = self.machine.update(*self._bars(energy_db, floor_db), zcr <= self.config.zcr_max)
            if event:
                events.append(event)
            start += self.hop
        self.buffer = self.buffer[start:]
        return events

    def flush(self) -> list[Event]:
        event = self.machine.flush()
        return [event] if event else []

    def _bars(self, energy_db, floor_db):
        c = self.config
        if c.fixed_threshold_dbfs is not None:
            return energy_db > c.fixed_threshold_dbfs, energy_db > c.fixed_threshold_dbfs - (c.onset_db - c.offset_db)
        return energy_db > floor_db + c.onset_db, energy_db > floor_db + c.offset_db

    # [S13] a whole file: no loop over frames
    def analyse(self, x: np.ndarray) -> dict[str, np.ndarray]:
        c = self.config
        energy_db, zcr = features_offline(x, self.frame_len, self.hop, c.remove_dc)
        floor_db = (percentile_floor_offline(energy_db, self.window, c.floor_percentile)
                    if c.floor_method == "percentile" else ema_floor_offline(energy_db))
        active = hysteresis(*self._bars(energy_db, floor_db)) if len(energy_db) else np.zeros(0, dtype=bool)
        return {"energy_db": energy_db, "zcr": zcr, "floor_db": floor_db, "active": active}

    def events(self, x: np.ndarray) -> list[Event]:
        a = self.analyse(x)
        return events_offline(a["active"], a["zcr"] <= self.config.zcr_max, self.hangover, self.min_speech)

    def label(self, x: np.ndarray) -> np.ndarray:
        """One True/False per 10 ms frame."""
        return labels_from_events(self.events(x), len(x) // self.hop)
