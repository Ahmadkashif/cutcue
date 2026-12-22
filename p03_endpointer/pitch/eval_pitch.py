"""How wrong is the pitch? Known tones first, then real speech against librosa's pyin.

What it is: gross pitch error (more than 20% off), median error, and a count
of octave errors (close to half or double the reference).

Why it exists in a voice agent: a pitch feature that jumps an octave tells a
turn-taking model that the caller's voice rose when it did not.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from p01_phoneline.io import load_audio
from p03_endpointer import DATA_DIR, DEFAULT_SEED, LABEL_HOP, MAX_WORKERS, SAMPLE_RATE_HZ, sources
from p03_endpointer.mixing import mean_power, noise_gain
from p03_endpointer.pitch import autocorr, yin

METHODS = ("autocorr-flat", "autocorr", "yin")
GROSS_ERROR = 0.20
OCTAVE_TOLERANCE = 0.10
SYNTH_TONES, SYNTH_SECONDS = 60, 0.5
SYNTH_F0_HZ = (80.0, 400.0)
PYIN_DIR = DATA_DIR / "p03_bench" / "pyin"


def harmonic_tone(f0_hz: float, rng, seconds: float = SYNTH_SECONDS) -> np.ndarray:
    """A buzz with random harmonic strengths: sometimes the second harmonic beats the first."""
    t = np.arange(int(seconds * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ
    x = np.zeros(len(t))
    for k in range(1, min(12, int(4000 / f0_hz)) + 1):
        x += rng.uniform(0.2, 1.0) / k ** 0.7 * np.sin(2 * np.pi * (k * f0_hz * t + rng.random()))
    return 0.3 * x / np.max(np.abs(x))


def pitch_of(x: np.ndarray, method: str, threshold: float, median: int) -> np.ndarray:
    frames = yin.centred_frames(x, LABEL_HOP)
    if method == "autocorr":
        f0 = autocorr.autocorr_pitch(frames, SAMPLE_RATE_HZ)[0]
    elif method == "autocorr-flat":
        f0 = autocorr.autocorr_flat_pitch(frames, SAMPLE_RATE_HZ)
    else:
        f0 = yin.yin_frames(frames, SAMPLE_RATE_HZ, threshold)[0]
    return yin.median_smooth(f0, median)


def error_summary(guess: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    ratio = guess / truth
    wrong = np.abs(ratio - 1)
    near = lambda target: float(100 * np.mean(np.abs(ratio / target - 1) < OCTAVE_TOLERANCE))
    return {"frames": len(truth), "median_err_pct": float(100 * np.median(wrong)),
            "gross_err_pct": float(100 * np.mean(wrong > GROSS_ERROR)), "octave_down_pct": near(0.5), "octave_up_pct": near(2.0)}


def synthetic(method: str, snr_db: float | None, threshold: float = yin.YIN_THRESHOLD, median: int = 5) -> dict:
    rng = np.random.default_rng(DEFAULT_SEED)
    guesses, truths = [], []
    edge = yin.FRAME_LEN // LABEL_HOP                     # skip frames that hang over the ends
    for f0 in np.geomspace(*SYNTH_F0_HZ, SYNTH_TONES):
        x = harmonic_tone(f0, rng)
        if snr_db is not None:
            noise = rng.standard_normal(len(x))
            x = x + noise * noise_gain(mean_power(x), mean_power(noise), snr_db)
        guess = pitch_of(x, method, threshold, median)[edge:-edge]
        guesses.append(guess)
        truths.append(np.full(len(guess), f0))
    return error_summary(np.concatenate(guesses), np.concatenate(truths))


def pitch_utterances(count: int = 5) -> list[Path]:
    """The first sentence of five test speakers."""
    return [sources.libri_files(s)[0] for s in sources.libri_speakers("test")[:count]]


def _run_pyin(path: Path) -> None:
    import librosa

    x, rate = load_audio(path)
    f0, voiced, _ = librosa.pyin(np.asarray(x), fmin=autocorr.F0_MIN_HZ, fmax=autocorr.F0_MAX_HZ, sr=rate,
                                 frame_length=yin.FRAME_LEN, hop_length=LABEL_HOP)
    PYIN_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(PYIN_DIR / f"{path.stem}.npz", f0=f0, voiced=voiced)


def ensure_pyin(paths: list[Path]) -> None:
    """pyin takes about 3 s per second of audio, so run each file once, side by side."""
    todo = [p for p in paths if not (PYIN_DIR / f"{p.stem}.npz").exists()]
    if todo:
        with ProcessPoolExecutor(MAX_WORKERS) as pool:
            list(pool.map(_run_pyin, todo))


def librispeech(method: str, threshold: float = yin.YIN_THRESHOLD, median: int = 5) -> list[dict]:
    """Compare on frames both trackers call voiced. pyin is a reference, not the truth."""
    paths = pitch_utterances()
    ensure_pyin(paths)
    rows, all_guess, all_truth = [], [], []
    for path in paths:
        x, _ = load_audio(path)
        saved = np.load(PYIN_DIR / f"{path.stem}.npz")
        guess = pitch_of(x, method, threshold, median)
        voiced = yin.yin_frames(yin.centred_frames(x, LABEL_HOP), SAMPLE_RATE_HZ, threshold)[1] < yin.VOICED_BELOW
        n = min(len(guess), len(saved["f0"]))
        both = voiced[:n] & saved["voiced"][:n]
        rows.append({"utterance": path.stem, "both_voiced_pct": float(100 * both.mean()),
                     **error_summary(guess[:n][both], saved["f0"][:n][both])})
        all_guess.append(guess[:n][both])
        all_truth.append(saved["f0"][:n][both])
    rows.append({"utterance": "all", "both_voiced_pct": float("nan"),
                 **error_summary(np.concatenate(all_guess), np.concatenate(all_truth))})
    return rows
