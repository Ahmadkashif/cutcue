"""From detections to an edit: which spans to remove, and the audio without them.

What it is: everything that is not speech for long enough becomes a "dead air"
cut, minus a short pause so the show still breathes. Loud stretches that the
crowd classifier is sure about become "crowd" cuts. Padding protects word
edges.

Why it exists in a voice agent: the same VAD serves a phone agent and an
editor. Only the costs differ. The agent hates waiting; the editor hates a
lost word, so every default here leans towards keeping audio.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from p03_endpointer import FRAMES_PER_S, LABEL_HOP, SAMPLE_RATE_HZ
from p03_endpointer.crowd.classifier import crowd_score
from p03_endpointer.vad import baselines, eval as ev
from p03_endpointer.vad.energy_vad import EnergyVAD, VadConfig
from p03_endpointer.vad.state_machine import labels_from_events, runs

CROSSFADE_S = 0.01
ROOM_PERCENTILE = 10          # the quietest tenth of a recording is the bare room
LOUDNESS_WINDOW_FRAMES = 51   # about half a second
DEAD_AIR, CROWD_ONLY = "dead air", "crowd"


@dataclass(frozen=True)
class CutConfig:
    """The editor's knobs. Defaults come from `tune` on a separate dev show."""
    min_dead_air_s: float = 0.7      # shorter gaps are normal rhythm
    keep_pause_s: float = 0.3        # leave this much silence in each cut
    pad_ms: int = 200                # protect both edges of detected speech
    hangover_ms: int = 300
    min_crowd_s: float = 0.8
    crowd_margin: float = 2.0        # log-likelihood ratio needed to call it crowd
    use_crowd: bool = True
    room_margin_db: float = 6.0      # a cut is named "crowd" only where it is this much louder than the room


@dataclass(frozen=True)
class Cut:
    start_s: float
    end_s: float
    label: str


def dilate(mask: np.ndarray, frames: int) -> np.ndarray:
    """Grow every True stretch by `frames` on both sides."""
    if frames <= 0:
        return mask.copy()
    return np.convolve(mask.astype(int), np.ones(2 * frames + 1, dtype=int), mode="full")[frames:-frames] > 0


def detect_speech(x: np.ndarray, system: str, config: CutConfig, vad: VadConfig = VadConfig(),
                  cached: dict | None = None) -> np.ndarray:
    """Speech per 10 ms frame from any of the detectors, with the same hangover for all."""
    n = len(x) // LABEL_HOP
    if system == "energy":
        return EnergyVAD(config=replace(vad, hangover_ms=config.hangover_ms)).label(x)
    if system == "webrtc":
        raw = cached["webrtc"] if cached else baselines.webrtc_flags(x, 3)
    else:
        raw = ev.silero_flags(cached["silero"] if cached else baselines.silero_probs(x))
    return labels_from_events(ev.shared_smoothing(raw, config.hangover_ms), n)


# [S18] the crowd rule: the average score of a long enough stretch must clear the margin
def find_crowd(score: np.ndarray, config: CutConfig) -> np.ndarray:
    crowd = np.zeros(len(score), dtype=bool)
    for start, end in runs(score > config.crowd_margin):
        if end - start >= config.min_crowd_s * FRAMES_PER_S:
            crowd[start:end] = True
    return crowd


def louder_than_room(x: np.ndarray, margin_db: float) -> np.ndarray:
    """True where the half-second level is well above the quietest tenth of the recording.

    Room hiss has no pitch, so the crowd model alone would call dead air "crowd".
    """
    blocks = x[:len(x) // LABEL_HOP * LABEL_HOP].reshape(-1, LABEL_HOP)
    window = np.ones(LOUDNESS_WINDOW_FRAMES)
    covered = np.convolve(np.ones(len(blocks)), window, mode="same")      # fewer blocks under the window at the ends
    power = np.convolve(np.var(blocks, axis=1), window, mode="same") / covered
    return power > np.percentile(power, ROOM_PERCENTILE) * 10 ** (margin_db / 10)


# [S18] keep = speech (padded) that is not crowd; cut = everything else that lasts
def plan_cuts(speech: np.ndarray, score: np.ndarray | None, config: CutConfig,
              loud: np.ndarray | None = None) -> list[Cut]:
    """`loud` only decides the name of a cut, never what is cut."""
    pad = ev.ms_to_frames(config.pad_ms)
    crowd = find_crowd(score, config) if score is not None and config.use_crowd else np.zeros(len(speech), dtype=bool)
    keep = dilate(speech & ~crowd, pad)
    trim = int(config.keep_pause_s * FRAMES_PER_S / 2)
    cuts = []
    for start, end in runs(~keep):
        if end - start < config.min_dead_air_s * FRAMES_PER_S:
            continue
        # At the very start and end of the file there is no neighbour to breathe with.
        a = start + (trim if start > 0 else 0)
        b = end - (trim if end < len(keep) else 0)
        cuts += _split_by_label(a, b, crowd if loud is None else crowd & loud)
    return cuts


def _split_by_label(start: int, end: int, crowd: np.ndarray) -> list[Cut]:
    """One removed stretch can hold silence, then applause. Label each part."""
    edges = [start, *(start + 1 + np.flatnonzero(np.diff(crowd[start:end].astype(int)))), end]
    return [Cut(a / FRAMES_PER_S, b / FRAMES_PER_S, CROWD_ONLY if crowd[a] else DEAD_AIR)
            for a, b in zip(edges, edges[1:]) if b > a]


def cut_mask(cuts: list[Cut], n_frames: int) -> np.ndarray:
    mask = np.zeros(n_frames, dtype=bool)
    for c in cuts:
        mask[round(c.start_s * FRAMES_PER_S):round(c.end_s * FRAMES_PER_S)] = True
    return mask


def render(x: np.ndarray, cuts: list[Cut]) -> np.ndarray:
    """Join the kept parts with 10 ms crossfades, so no join clicks."""
    fade = int(CROSSFADE_S * SAMPLE_RATE_HZ)
    kept = runs(~np.repeat(cut_mask(cuts, len(x) // LABEL_HOP), LABEL_HOP))
    if len(kept) == 0:
        return np.zeros(0)
    pieces, ramp = [], np.linspace(0, 1, fade)
    for start, end in kept:
        piece = np.asarray(x[start:end], dtype=np.float64).copy()
        if pieces and len(piece) >= fade and len(pieces[-1]) >= fade:
            piece[:fade] = piece[:fade] * ramp + pieces[-1][-fade:] * (1 - ramp)
            pieces[-1] = pieces[-1][:-fade]
        pieces.append(piece)
    return np.concatenate(pieces)


def find_cuts(x: np.ndarray, system: str = "energy", config: CutConfig = CutConfig(),
              vad: VadConfig = VadConfig()) -> list[Cut]:
    """The whole path for one recording at 16 kHz."""
    score = crowd_score(x) if config.use_crowd else None
    return plan_cuts(detect_speech(x, system, config, vad), score, config, louder_than_room(x, config.room_margin_db))
