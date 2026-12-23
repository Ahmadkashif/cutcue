"""Where every sound comes from, and which half of it may be used for tuning.

What it is: loaders for FSDD digits, LibriSpeech sentences, Speech Commands
background noise and ESC-50 audience sounds, all returned at 16 kHz.

Why it exists in a voice agent: a detector tuned on its own test set looks
better than it is. This file is the single place that decides what is "dev"
(tuning allowed) and what is "test" (measure once).
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from p01_phoneline.io import load_audio
from p01_phoneline.resample import resample_to
from p03_endpointer import DATA_DIR, LABEL_HOP, SAMPLE_RATE_HZ

FSDD_DIR = DATA_DIR / "fsdd" / "recordings"
LIBRI_DIR = DATA_DIR / "LibriSpeech" / "dev-clean"
NOISE_DIR = DATA_DIR / "speech_commands_v0.02" / "_background_noise_"
ESC_DIR = DATA_DIR / "esc50"

FSDD_SPEAKERS = {"dev": ("jackson", "yweweler"), "test": ("george", "lucas", "nicolas", "theo")}
ESC_FOLDS = {"dev": ("1", "2", "3"), "test": ("4", "5")}
CROWD_KINDS = ("clapping", "laughing")
TRIM_BELOW_PEAK_DB = 35.0    # quieter than this next to the loudest frame counts as silence
CROWD_TRIM_BELOW_PEAK_DB = 30.0
POWER_FLOOR = 1e-12


def frame_power(x: np.ndarray, hop: int = LABEL_HOP) -> np.ndarray:
    """Mean power of consecutive, non-overlapping 10 ms blocks."""
    n_frames = len(x) // hop
    return np.mean(np.asarray(x[:n_frames * hop], dtype=np.float64).reshape(n_frames, hop) ** 2, axis=1)


def trim_silence(x: np.ndarray, below_peak_db: float = TRIM_BELOW_PEAK_DB) -> np.ndarray:
    """Cut quiet edges so the segment boundaries in the labels are the real ones."""
    level_db = 10 * np.log10(frame_power(x) + POWER_FLOOR)
    loud = np.flatnonzero(level_db > level_db.max() - below_peak_db)
    return x[loud[0] * LABEL_HOP:(loud[-1] + 1) * LABEL_HOP]


def fsdd_files(split: str) -> list[Path]:
    """FSDD names look like 7_jackson_0.wav: digit, speaker, take."""
    return sorted(p for p in FSDD_DIR.glob("*.wav") if p.stem.split("_")[1] in FSDD_SPEAKERS[split])


@lru_cache(maxsize=4000)
def load_digit(path: Path) -> np.ndarray:
    """One spoken digit at 16 kHz, trimmed. The 8k to 16k step is P1's resampler."""
    x, rate_hz = load_audio(path)
    return trim_silence(resample_to(x, rate_hz, SAMPLE_RATE_HZ))


def noise_files() -> list[Path]:
    return sorted(NOISE_DIR.glob("*.wav"))


@lru_cache(maxsize=16)
def load_noise_half(path: Path, split: str) -> tuple[np.ndarray, int]:
    """First half of a noise file for dev, second half for test. Also returns the start sample."""
    x, _ = load_audio(path)
    middle = len(x) // 2
    return (x[:middle], 0) if split == "dev" else (x[middle:], middle)


@lru_cache(maxsize=4)
def crowd_files(split: str, kind: str) -> tuple[Path, ...]:
    with open(ESC_DIR / "meta" / "esc50.csv") as handle:
        rows = [r for r in csv.DictReader(handle) if r["category"] == kind and r["fold"] in ESC_FOLDS[split]]
    return tuple(ESC_DIR / "audio" / r["filename"] for r in sorted(rows, key=lambda r: r["filename"]))


@lru_cache(maxsize=100)
def load_crowd(path: Path) -> np.ndarray:
    """An audience clip at 16 kHz without its silent padding."""
    x, rate_hz = load_audio(path)
    return trim_silence(resample_to(x, rate_hz, SAMPLE_RATE_HZ), CROWD_TRIM_BELOW_PEAK_DB)


@lru_cache(maxsize=4)
def libri_speakers(split: str) -> tuple[str, ...]:
    """Even positions in the sorted speaker list are dev, odd are test."""
    names = sorted(p.name for p in LIBRI_DIR.iterdir() if p.is_dir())
    return tuple(names[0::2] if split == "dev" else names[1::2])


def libri_files(speaker: str) -> list[Path]:
    return sorted((LIBRI_DIR / speaker).rglob("*.flac"))


def load_sentence(path: Path) -> np.ndarray:
    x, _ = load_audio(path)
    return trim_silence(np.asarray(x, dtype=np.float64))


PAUSE_MIN_S = 0.2            # a dip shorter than this inside a sentence still counts as speech
ACTIVE_BELOW_LOUD_DB = 35.0


def active_speech(clean: np.ndarray) -> np.ndarray:
    """Per 10 ms frame: is the clean voice sounding? Used where a sentence holds its own pauses.

    Measured on the voice before any noise is added, so it is ground truth for
    the mix. Dips under 200 ms (stops, breaths between words) are filled in.
    """
    level_db = 10 * np.log10(frame_power(clean) + POWER_FLOOR)
    active = level_db > np.percentile(level_db, 95) - ACTIVE_BELOW_LOUD_DB
    padded = np.concatenate([[True], active, [True]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    for start, end in edges.reshape(-1, 2):          # each quiet stretch
        if end - start < PAUSE_MIN_S * SAMPLE_RATE_HZ / LABEL_HOP and start > 0 and end < len(active):
            active[start:end] = True
    return active
