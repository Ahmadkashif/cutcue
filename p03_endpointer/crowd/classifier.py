"""Is this loud stretch a person talking, or an audience?

What it is: a Gaussian per class (speech, clapping, laughing) over five
features averaged across half a second. The score is the log-likelihood ratio:
how much better the best crowd class explains the sound than speech does.

Why it exists in a voice agent: energy says "something is loud", never what.
A phone agent hears a television; an editor hears applause. This reuses the
two-hills idea from stats.py, in more than one dimension.

Fitted on LibriSpeech dev speakers and ESC-50 folds 1 to 3 only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from p01_phoneline.stft import frame
from p03_endpointer import DEFAULT_SEED, LABEL_HOP, OUTPUT_DIR, SAMPLE_RATE_HZ, sources
from p03_endpointer.mixing import mean_power, noise_gain, scale_to_rms_dbfs
from p03_endpointer.pitch.yin import FRAME_LEN, yin_frames

FEATURES = ("zcr", "zcr spread", "flatness", "aperiodicity", "level spread")
FEATURE_HOP = 2 * LABEL_HOP              # one feature row every 20 ms
SMOOTH_S = 0.5
CLASSES = ("speech", "clapping", "laughing")
MODEL_FILE = OUTPUT_DIR / "crowd_model.json"
FIT_SNRS_DB = (30.0, 20.0, 10.0)         # a little room noise under the fitting audio
COVARIANCE_RIDGE = 1e-3


def _spread(values: np.ndarray, width: int) -> np.ndarray:
    return np.sqrt(np.maximum(_mean(values ** 2, width) - _mean(values, width) ** 2, 0))


def _mean(values: np.ndarray, width: int) -> np.ndarray:
    """Centred moving average: a convolution with a flat window."""
    padded = np.pad(values, width // 2, mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")[:len(values)]


# [S17] five numbers every 20 ms, each averaged over half a second
def crowd_features(x: np.ndarray) -> np.ndarray:
    frames = frame(np.pad(np.asarray(x, dtype=np.float64), FRAME_LEN // 2), FRAME_LEN, FEATURE_HOP)
    middle = frames[:, FRAME_LEN // 2 - LABEL_HOP:FRAME_LEN // 2 + LABEL_HOP]     # 20 ms at the centre
    signs = middle > middle.mean(axis=1, keepdims=True)
    zcr = np.count_nonzero(signs[:, 1:] != signs[:, :-1], axis=1) / (middle.shape[1] - 1)
    level_db = 10 * np.log10(np.mean(middle ** 2, axis=1) + 1e-10)
    power = np.abs(np.fft.rfft(middle * np.hanning(middle.shape[1]), axis=1)) ** 2 + 1e-12
    flatness_db = 10 * np.log10(np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1))
    aperiodicity = np.concatenate([yin_frames(frames[i:i + 2000], SAMPLE_RATE_HZ)[1]
                                   for i in range(0, len(frames), 2000)])
    width = int(SMOOTH_S * SAMPLE_RATE_HZ / FEATURE_HOP) | 1
    return np.column_stack([_mean(zcr, width), _spread(zcr, width), _mean(flatness_db, width),
                            _mean(aperiodicity, width), _spread(level_db, width)])


def _fit_material(kind: str) -> list[np.ndarray]:
    if kind == "speech":
        clips = []
        for i, speaker in enumerate(sources.libri_speakers("dev")):
            files = sources.libri_files(speaker)
            picks = np.random.default_rng([DEFAULT_SEED, 9, i]).choice(len(files), 2, replace=False)
            clips += [sources.load_sentence(files[j]) for j in picks]
        return clips
    return [sources.load_crowd(p) for p in sources.crowd_files("dev", kind)]


def _with_room_noise(clip: np.ndarray, index: int) -> np.ndarray:
    paths = sources.noise_files()
    noise = np.resize(sources.load_noise_half(paths[index % len(paths)], "dev")[0], len(clip))
    clip = scale_to_rms_dbfs(clip, -26.0)
    return clip + noise * noise_gain(mean_power(clip), mean_power(noise), FIT_SNRS_DB[index % len(FIT_SNRS_DB)])


# [S17] fitting = a mean vector and a covariance matrix per class
def fit() -> dict:
    model = {"features": FEATURES, "classes": {}}
    for kind in CLASSES:
        rows = np.concatenate([crowd_features(_with_room_noise(c, i)) for i, c in enumerate(_fit_material(kind))
                               if len(c) > SMOOTH_S * SAMPLE_RATE_HZ])
        covariance = np.cov(rows.T) + COVARIANCE_RIDGE * np.eye(len(FEATURES))
        model["classes"][kind] = {"mean": rows.mean(axis=0).tolist(), "covariance": covariance.tolist(),
                                  "rows": len(rows)}
    return model


def load_model(path: Path = MODEL_FILE) -> dict:
    """The fitted numbers are committed: 5 means and a 5x5 matrix per class, no audio."""
    if not path.exists():
        path.write_text(json.dumps(fit(), indent=1))
    return json.loads(path.read_text())


def log_likelihood(rows: np.ndarray, mean: list, covariance: list) -> np.ndarray:
    covariance, offset = np.array(covariance), rows - np.array(mean)
    distance = np.sum(offset @ np.linalg.inv(covariance) * offset, axis=1)
    return -0.5 * (distance + np.linalg.slogdet(covariance)[1] + len(mean) * np.log(2 * np.pi))


# [S17] above 0: crowd explains it better. The cutter asks for a margin on top.
def crowd_score(x: np.ndarray, model: dict | None = None) -> np.ndarray:
    """Log-likelihood ratio per 10 ms label frame."""
    classes = (model or load_model())["classes"]
    rows = crowd_features(x)
    scores = {k: log_likelihood(rows, c["mean"], c["covariance"]) for k, c in classes.items()}
    ratio = np.maximum(scores["clapping"], scores["laughing"]) - scores["speech"]
    n = len(x) // LABEL_HOP
    return np.repeat(ratio, FEATURE_HOP // LABEL_HOP)[:n]


def evaluate(margins=(0.0, 1.0, 2.0, 4.0), split: str = "test") -> list[dict]:
    """Share of half-second windows called crowd, by true class, on held-out audio at 20 dB."""
    model, by_class = load_model(), {}
    paths = {"speech": [sources.libri_files(s)[1] for s in sources.libri_speakers(split)],
             **{k: list(sources.crowd_files(split, k)) for k in sources.CROWD_KINDS}}
    noises = sources.noise_files()
    for kind, files in paths.items():
        parts = []
        for i, path in enumerate(files):
            clip = scale_to_rms_dbfs(sources.load_sentence(path) if kind == "speech" else sources.load_crowd(path), -26.0)
            if len(clip) < SMOOTH_S * SAMPLE_RATE_HZ:
                continue
            noise = np.resize(sources.load_noise_half(noises[i % len(noises)], split)[0], len(clip))
            parts.append(crowd_score(clip + noise * noise_gain(mean_power(clip), mean_power(noise), 20.0), model))
        by_class[kind] = np.concatenate(parts)
    return [{"margin": m, **{k: float(100 * np.mean(v > m)) for k, v in by_class.items()}} for m in margins]
