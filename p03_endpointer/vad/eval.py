"""Scoring detectors: frames, segments, ROC curves and the hangover trade-off.

What it is: one harness that runs our VAD, WebRTC and Silero on identical
clips and scores them with identical rules.

Why it exists in a voice agent: frame accuracy is easy to compute and easy to
misread. Callers feel two other things: how long the agent waits after they
stop, and how often it cuts them off.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from p01_phoneline.io import read_wav
from p03_endpointer import BENCH_DIR, FRAMES_PER_S, MAX_WORKERS, SAMPLE_RATE_HZ, SPEECH
from p03_endpointer.vad import baselines
from p03_endpointer.vad.state_machine import Event, hysteresis, labels_from_events, runs, smooth

SHARED_HANGOVER_MS = 100      # the same clean-up for every system in the frame comparison
SHARED_MIN_SPEECH_MS = 50
MATCH_EARLY_S = 0.10          # a start this much before the word still belongs to it
MID_WORD_SLACK_S = 0.05       # an end this close to the true end is not a cut-off


# [S14] the four counts and the five rates built from them
def frame_metrics(truth: np.ndarray, guess: np.ndarray) -> dict[str, float]:
    truth, guess = np.asarray(truth, dtype=bool), np.asarray(guess, dtype=bool)
    hit, false_alarm = np.sum(truth & guess), np.sum(~truth & guess)
    miss, quiet = np.sum(truth & ~guess), np.sum(~truth & ~guess)
    precision = hit / max(hit + false_alarm, 1)
    recall = hit / max(hit + miss, 1)
    return {"precision": float(precision), "recall": float(recall),
            "f1": float(2 * hit / max(2 * hit + false_alarm + miss, 1)),
            "far": float(false_alarm / max(false_alarm + quiet, 1)), "miss": float(miss / max(hit + miss, 1))}


# [S15] slide the threshold through every score
def roc_curve(truth: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """False-alarm rate, hit rate and threshold, one point per distinct score."""
    order = np.argsort(-score, kind="stable")
    truth, score = np.asarray(truth, dtype=bool)[order], score[order]
    last_of_tie = np.append(np.flatnonzero(np.diff(score)), len(score) - 1)
    hits, alarms = np.cumsum(truth)[last_of_tie], np.cumsum(~truth)[last_of_tie]
    return (np.append(0, alarms / max(alarms[-1], 1)), np.append(0, hits / max(hits[-1], 1)),
            np.append(np.inf, score[last_of_tie]))


def area_under(far: np.ndarray, hit: np.ndarray) -> float:
    return float(np.sum(np.diff(far) * (hit[1:] + hit[:-1]) / 2))


def equal_error_rate(far: np.ndarray, hit: np.ndarray) -> float:
    i = int(np.argmin(np.abs(far - (1 - hit))))
    return float((far[i] + 1 - hit[i]) / 2)


# ---------------------------------------------------------------- baseline scores, cached once
def _score_clip(row: dict) -> None:
    path = BENCH_DIR / "scores" / f"{row['clip_id']}.npz"
    x, _ = read_wav(row["wav"])
    webrtc = np.array([baselines.webrtc_flags(x, mode) for mode in baselines.WEBRTC_MODES])
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, webrtc=webrtc, silero=baselines.silero_probs(x).astype(np.float32))


def ensure_scores(rows: list[dict], workers: int = MAX_WORKERS, force: bool = False) -> None:
    """Run both baselines on clips we have not scored yet, at most 4 at a time."""
    def stale(row):
        path = BENCH_DIR / "scores" / f"{row['clip_id']}.npz"
        return force or not path.exists() or path.stat().st_mtime < (BENCH_DIR / "manifest.jsonl").stat().st_mtime
    todo = [r for r in rows if stale(r)]
    if todo:
        with ProcessPoolExecutor(min(workers, MAX_WORKERS)) as pool:
            list(pool.map(_score_clip, todo, chunksize=8))


def load_scores(row: dict) -> dict[str, np.ndarray]:
    with np.load(BENCH_DIR / "scores" / f"{row['clip_id']}.npz") as z:
        return {"webrtc": z["webrtc"], "silero": z["silero"]}


def silero_flags(prob: np.ndarray, threshold: float = baselines.SILERO_THRESHOLD) -> np.ndarray:
    return hysteresis(prob >= threshold, prob >= threshold - baselines.SILERO_HYSTERESIS)


# ---------------------------------------------------------------- segments
@dataclass
class SegmentTally:
    """Collected over many clips, then summarised."""
    onset_delays: list
    end_delays: list
    words: int = 0
    missed: int = 0
    mid_word_ends: int = 0
    false_triggers: int = 0
    minutes: float = 0.0

    def summary(self) -> dict[str, float]:
        median = lambda v: float(np.median(v) * 1000) if len(v) else float("nan")
        return {"onset_delay_ms": median(self.onset_delays), "end_delay_ms": median(self.end_delays),
                "missed_words_pct": 100 * self.missed / max(self.words, 1),
                "mid_word_ends_pct": 100 * self.mid_word_ends / max(self.words, 1),
                "false_triggers_per_min": self.false_triggers / max(self.minutes, 1e-9)}


def pair_events(events: list[Event]) -> list[tuple[Event, Event]]:
    return [(a, b) for a, b in zip(events, events[1:]) if a.kind == "speech_start" and b.kind == "speech_end"]


def speech_spans(row: dict) -> list[tuple[float, float]]:
    return [(s["start_sample"] / SAMPLE_RATE_HZ, s["end_sample"] / SAMPLE_RATE_HZ)
            for s in row["segments"] if s["kind"] == "speech"]


def tally_segments(tally: SegmentTally, row: dict, events: list[Event]) -> None:
    words, pairs = speech_spans(row), pair_events(events)
    tally.minutes += row["n_samples"] / SAMPLE_RATE_HZ / 60
    for a, b in pairs:
        if not any(a.time_s < end and b.time_s > start for start, end in words):
            tally.false_triggers += 1
    for start, end in words:
        tally.words += 1
        if not any(a.time_s < end and b.time_s > start for a, b in pairs):
            tally.missed += 1
            continue
        starts = [a.emitted_s - start for a, _ in pairs if start - MATCH_EARLY_S <= a.time_s < end]
        if starts:
            tally.onset_delays.append(starts[0])
        if any(start < b.emitted_s < end - MID_WORD_SLACK_S and b.time_s > start for _, b in pairs):
            tally.mid_word_ends += 1
        ends = [b.emitted_s - end for a, b in pairs if a.time_s < end and end - MID_WORD_SLACK_S <= b.emitted_s
                and b.time_s >= start]
        if ends:
            tally.end_delays.append(ends[0])


# ---------------------------------------------------------------- endpointing
def group_turns(words: list[tuple[float, float]], turn_gap_s: float) -> list[tuple[float, float]]:
    """Words closer than turn_gap_s belong to one turn. The gaps inside a turn are pauses."""
    turns = [list(words[0])]
    for start, end in words[1:]:
        if start - turns[-1][1] < turn_gap_s:
            turns[-1][1] = end
        else:
            turns.append([start, end])
    return [tuple(t) for t in turns]


# [S16] did we end the turn too early, and if not, how long did we wait?
def endpoint_outcomes(turns: list[tuple[float, float]], events: list[Event]) -> tuple[int, int, list[float]]:
    """Return (turns cut off early, turns heard at all, waiting times of the turns ended correctly)."""
    pairs, early, heard, waits = pair_events(events), 0, 0, []
    for start, end in turns:
        inside = [b for a, b in pairs if a.time_s < end and b.time_s > start]
        if not inside:
            continue
        heard += 1
        if any(b.emitted_s < end - MID_WORD_SLACK_S for b in inside):
            early += 1
        else:
            waits.append(inside[-1].emitted_s - end)
    return early, heard, waits


def ms_to_frames(ms: float) -> int:
    return round(ms * FRAMES_PER_S / 1000)


def shared_smoothing(raw: np.ndarray, hangover_ms: float = SHARED_HANGOVER_MS,
                     min_speech_ms: float = SHARED_MIN_SPEECH_MS) -> list[Event]:
    return smooth(raw, ms_to_frames(hangover_ms), ms_to_frames(min_speech_ms))


def truth_labels(row: dict) -> np.ndarray:
    return np.load(row["labels"]) == SPEECH



