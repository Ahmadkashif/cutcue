"""Speech and noise as two overlapping hills, and the best place to cut between them.

What it is: histograms of frame features for speech and non-speech, a Gaussian
fitted to each by maximum likelihood (the sample mean and variance), and the
Bayes threshold: the level where both explanations are equally probable once
you account for how common speech is.

Why it exists in a voice agent: it predicts the best any single threshold can
do. When the hills overlap, no amount of tuning saves an energy detector.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p01_phoneline.io import read_wav
from p03_endpointer.vad import bench, eval as ev
from p03_endpointer.vad.energy_vad import EnergyVAD


@dataclass(frozen=True)
class Gaussian:
    mean: float
    std: float

    def pdf(self, x: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * ((x - self.mean) / self.std) ** 2) / (self.std * np.sqrt(2 * np.pi))


# [S9] maximum likelihood for a Gaussian is just the mean and the standard deviation
def fit_gaussian(values: np.ndarray) -> Gaussian:
    return Gaussian(float(np.mean(values)), float(np.std(values)))


def overlap(speech: np.ndarray, other: np.ndarray, bins: int = 60) -> float:
    """Shared area under the two histograms: 0 = fully separate, 1 = identical."""
    edges = np.histogram_bin_edges(np.concatenate([speech, other]), bins)
    a, b = (np.histogram(v, edges)[0] / len(v) for v in (speech, other))
    return float(np.minimum(a, b).sum())


# [S10] where prior * speech density equals (1 - prior) * noise density
def bayes_threshold(speech: Gaussian, other: Gaussian, prior: float) -> float:
    """Solve the quadratic from setting the two log-probabilities equal. NaN when the weighted curves never cross."""
    a = 1 / (2 * other.std ** 2) - 1 / (2 * speech.std ** 2)
    b = speech.mean / speech.std ** 2 - other.mean / other.std ** 2
    c = (other.mean ** 2 / (2 * other.std ** 2) - speech.mean ** 2 / (2 * speech.std ** 2)
         + np.log(prior / (1 - prior)) + np.log(other.std / speech.std))
    if abs(a) < 1e-12:
        return float(-c / b)
    roots = np.roots([a, b, c])
    roots = roots[np.isreal(roots)].real
    between = [r for r in roots if min(speech.mean, other.mean) <= r <= max(speech.mean, other.mean)]
    if between:
        return float(between[0])
    return float(max(roots)) if len(roots) else float("nan")


def error_rate(speech: np.ndarray, other: np.ndarray, threshold: float, prior: float) -> float:
    """Share of frames on the wrong side. Speech is above the line for energy, below it for ZCR.

    NaN means no threshold exists: the best guess is then the more common class every time.
    """
    if np.isnan(threshold):
        return float(min(prior, 1 - prior))
    if np.mean(speech) < np.mean(other):
        speech, other, threshold = -speech, -other, -threshold
    return float(prior * np.mean(speech <= threshold) + (1 - prior) * np.mean(other > threshold))


def best_threshold(speech: np.ndarray, other: np.ndarray, prior: float) -> tuple[float, float]:
    """Brute force: the threshold with the fewest real mistakes, to check the formula."""
    candidates = np.quantile(np.concatenate([speech, other]), np.linspace(0, 1, 801))
    errors = [error_rate(speech, other, t, prior) for t in candidates]
    return float(candidates[int(np.argmin(errors))]), float(min(errors))


def collect(snr_db: float, feature: str, split: str = "test") -> tuple[np.ndarray, np.ndarray]:
    """Frame features of (speech, non-speech). energy is the level above the tracked floor."""
    vad, speech, other = EnergyVAD(), [], []
    for row in bench.load_manifest("noise", split, snr_db):
        a = vad.analyse(read_wav(row["wav"])[0])
        values = {"energy": a["energy_db"] - a["floor_db"], "level": a["energy_db"], "zcr": a["zcr"]}[feature]
        truth = ev.truth_labels(row)
        speech.append(values[truth])
        other.append(values[~truth])
    return np.concatenate(speech), np.concatenate(other)


def summarise(snr_db: float, feature: str, prior: float | None = None) -> dict:
    speech, other = collect(snr_db, feature)
    prior = prior or len(speech) / (len(speech) + len(other))
    s, o = fit_gaussian(speech), fit_gaussian(other)
    threshold = bayes_threshold(s, o, prior)
    real_threshold, real_error = best_threshold(speech, other, prior)
    return {"snr_db": snr_db, "feature": feature, "prior": prior, "speech_mean": s.mean, "speech_std": s.std,
            "other_mean": o.mean, "other_std": o.std, "overlap": overlap(speech, other), "bayes_threshold": threshold,
            "bayes_error": error_rate(speech, other, threshold, prior),
            "best_threshold": real_threshold, "best_error": real_error, "values": (speech, other)}
