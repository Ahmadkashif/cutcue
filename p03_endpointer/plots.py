"""Every figure in the report and the deck, drawn from saved results.

What it is: one function per figure, using P1's plot style.
Why it exists in a voice agent: thresholds, delays and overlaps are easier to
argue about when everybody looks at the same picture.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p01_phoneline.plots import INK_2, SERIES_COLORS, new_figure, save_figure
from p03_endpointer import FRAMES_PER_S, OUTPUT_DIR, SAMPLE_RATE_HZ
from p03_endpointer.vad.state_machine import runs
from p03_endpointer.vad.stats import Gaussian

BLUE, ORANGE, GREEN, PURPLE = SERIES_COLORS
SYSTEM_COLORS = {"ours": BLUE, "ours-frame": PURPLE, "webrtc": ORANGE, "silero": GREEN}
SYSTEM_LABELS = {"ours": "ours, agent settings", "ours-frame": "ours, frame-F1 settings", "webrtc": "WebRTC mode 3",
                 "silero": "Silero"}


def _save(fig, name: str) -> Path:
    return save_figure(fig, name, OUTPUT_DIR / f"{name}.png")


def _shade(ax, mask: np.ndarray, color: str, label: str, low: float = 0.0, high: float = 1.0) -> None:
    for i, (start, end) in enumerate(runs(mask)):
        ax.axvspan(start / FRAMES_PER_S, end / FRAMES_PER_S, ymin=low, ymax=high, color=color, alpha=0.25, lw=0,
                   label=label if i == 0 else None)


def histograms(rows: list[dict], feature: str) -> Path:
    fig, axes = new_figure(2, 2, 2.5, sharex=True)
    unit = "dB above the tracked noise floor" if feature == "energy" else "zero-crossing rate"
    for ax, r in zip(axes.flat, rows):
        speech, other = r["values"]
        edges = np.histogram_bin_edges(np.concatenate([speech, other]), 60)
        width = edges[1] - edges[0]
        grid = np.linspace(edges[0], edges[-1], 400)
        for values, share, color, name in ((other, 1 - r["prior"], ORANGE, "not speech"), (speech, r["prior"], BLUE, "speech")):
            ax.hist(values, edges, weights=np.full(len(values), share / len(values)), color=color, alpha=0.35, label=name)
            ax.plot(grid, share * width * Gaussian(values.mean(), values.std()).pdf(grid), color=color)
        if np.isfinite(r["bayes_threshold"]):
            ax.axvline(r["bayes_threshold"], color=INK_2, ls="--", lw=1.1, label=f"Bayes threshold {r['bayes_threshold']:.2f}")
        ax.set_title(f"{r['snr_db']:.0f} dB SNR: overlap {r['overlap']:.2f}", loc="left")
        ax.set_xlabel(unit)
        ax.set_ylabel("share of frames")
        ax.legend()
    return _save(fig, f"hist_{feature}")


def roc(result: dict) -> Path:
    fig, axes = new_figure(1, 4, 3.0, sharey=True)
    for ax, (snr, curves) in zip(axes.flat, result["roc"].items()):
        for name in ("ours", "silero"):
            ax.plot(curves[name]["far"], curves[name]["hit"], color=SYSTEM_COLORS[name],
                    label=f"{name} (area {curves[name]['auc']:.2f})")
        ax.plot(curves["webrtc"]["far"], curves["webrtc"]["hit"], "o", ms=4, color=ORANGE, label="WebRTC modes 0-3")
        ax.set_title(f"{snr} dB SNR", loc="left")
        ax.set_xlabel("false-alarm rate")
        ax.legend(loc="lower right", fontsize=7)
    axes[0, 0].set_ylabel("speech frames found")
    return _save(fig, f"roc_{result['subset']}")


def endpoint(rows: list[dict]) -> Path:
    fig, axes = new_figure(1, 2, 3.4)
    titles = {"libri": "Read sentences: natural pauses", "bench": "Digits: random gaps, pause = under 1 s"}
    for ax, source in zip(axes.flat, ("libri", "bench")):
        for system in dict.fromkeys(r["system"] for r in rows):
            part = [r for r in rows if r["source"] == source and r["system"] == system]
            ax.plot([r["mean_wait_ms"] for r in part], [r["early_pct"] for r in part], "o-", ms=2.5,
                    color=SYSTEM_COLORS[system], label=SYSTEM_LABELS[system])
        ax.set_title(titles[source], loc="left")
        ax.set_xlabel("mean wait after the turn ends (ms)")
        ax.set_ylabel("turns cut off early (%)")
        ax.legend()
    return _save(fig, "endpoint_curve")


def detector_trace(x: np.ndarray, analysis: dict, bars: tuple[float, float], truth: np.ndarray, guess: np.ndarray,
                   name: str = "detector_trace") -> Path:
    fig, axes = new_figure(2, 1, 2.1, sharex=True)
    top, low = axes[:, 0]
    top.plot(np.arange(len(x)) / SAMPLE_RATE_HZ, x, color=INK_2, lw=0.4)
    _shade(top, truth, GREEN, "true speech", 0.5, 1.0)
    _shade(top, guess, BLUE, "detected", 0.0, 0.5)
    top.legend(loc="upper right")
    t = np.arange(len(analysis["energy_db"])) / FRAMES_PER_S
    low.plot(t, analysis["energy_db"], color=BLUE, lw=0.9, label="frame level")
    low.plot(t, analysis["floor_db"], color=INK_2, lw=1.2, label="noise floor")
    low.plot(t, analysis["floor_db"] + bars[0], color=ORANGE, lw=1.0, ls="--", label=f"onset, +{bars[0]:g} dB")
    if bars[1] > 0:
        low.plot(t, analysis["floor_db"] + bars[1], color=GREEN, lw=1.0, ls=":", label=f"offset, +{bars[1]:g} dB")
    low.set_xlabel("time (s)")
    low.set_ylabel("level (dBFS)")
    low.legend(loc="upper right", ncol=4)
    return _save(fig, name)


def cut_timeline(show, cuts: dict, start_s: float = 0.0, end_s: float | None = None, name: str = "cut_timeline") -> Path:
    from p03_endpointer import CROWD, SPEECH
    from p03_endpointer.cut.cutter import cut_mask

    n = len(show.labels)
    lanes = [("speech (truth)", show.labels == SPEECH, GREEN), ("crowd only (truth)", show.labels == CROWD, ORANGE)]
    lanes += [(f"cut by {system}", cut_mask(c, n), color) for (system, c), color in zip(cuts.items(), (BLUE, ORANGE, GREEN, PURPLE))]
    fig, axes = new_figure(1, 1, 0.42 * len(lanes) + 0.8)
    ax = axes[0, 0]
    for lane, (label, mask, color) in enumerate(lanes):
        spans = [(a / FRAMES_PER_S, (b - a) / FRAMES_PER_S) for a, b in runs(mask)]
        ax.broken_barh(spans, (len(lanes) - lane - 0.85, 0.7), color=color)
    ax.set_yticks([len(lanes) - i - 0.5 for i in range(len(lanes))], [label for label, _, _ in lanes])
    ax.set_xlim(start_s, end_s or n / FRAMES_PER_S)
    ax.set_xlabel("time in the show (s)")
    ax.grid(axis="y", visible=False)
    return _save(fig, name)


def crowd_margins(rows: list[dict]) -> Path:
    fig, axes = new_figure(1, 1, 2.8)
    ax = axes[0, 0]
    for kind, color in (("clapping", ORANGE), ("laughing", PURPLE), ("speech", BLUE)):
        ax.plot([r["margin"] for r in rows], [r[kind] for r in rows], "o-", ms=3, color=color, label=f"{kind} called crowd")
    ax.set_xlabel("margin: how much better crowd must explain the sound (log-likelihood ratio)")
    ax.set_ylabel("share of held-out frames (%)")
    ax.legend()
    return _save(fig, "crowd_margins")


def pitch_track(times: np.ndarray, tracks: dict[str, np.ndarray]) -> Path:
    fig, axes = new_figure(1, 1, 3.0)
    ax = axes[0, 0]
    for (name, f0), color, size in zip(tracks.items(), (INK_2, ORANGE, BLUE), (5.0, 2.5, 1.5)):
        ax.plot(times, f0, ".", ms=size, color=color, label=name)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("pitch (Hz)")
    ax.legend()
    return _save(fig, "pitch_track")
