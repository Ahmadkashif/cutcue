"""Pick the detector's settings on the dev split. The test split is never read here.

What it is: a grid search for our VAD, a mode choice for WebRTC and a
threshold choice for Silero, all by mean F1 over the four SNRs.

Our VAD is tuned on two dev sets at once: the sparse digits, and "dense"
LibriSpeech sentences with hardly any gaps. Digits alone pick a noise floor
at the 45th percentile, which climbs into the voice as soon as someone talks
without stopping. `digits_only` in the result keeps that choice for comparison.

Each set is scored twice: with a 100 ms hangover, and with a 500 ms hangover
against labels whose gaps under 500 ms are filled. The second score punishes
settings where background noise keeps a finished sentence open.

Why it exists in a voice agent: tuning on the test set is the easiest way to
publish a number that disappears in production.
"""
from __future__ import annotations

import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from p01_phoneline.io import read_wav
from p03_endpointer import DEFAULT_SEED, LABEL_HOP, MAX_WORKERS, OUTPUT_DIR, SAMPLE_RATE_HZ, sources
from p03_endpointer.mixing import mean_power, noise_gain, scale_to_rms_dbfs, shared_peak_scale
from p03_endpointer.vad import bench, eval as ev
from p03_endpointer.vad.energy_vad import EnergyVAD
from p03_endpointer.vad.features import features_offline
from p03_endpointer.vad.noise_floor import percentile_floor_offline
from p03_endpointer.vad.state_machine import events_offline, hysteresis, labels_from_events, runs

GRID = {"floor_window_s": (2.0, 3.0, 5.0, 8.0), "floor_percentile": (10.0, 20.0, 30.0, 45.0),
        "onset_db": (3.0, 4.0, 5.0, 6.0, 8.0, 10.0), "gap_db": (1.0, 2.0, 3.0, 4.0), "zcr_max": (0.15, 0.25, 0.35, 1.0)}
DENSE_CLIPS, DENSE_SECONDS = 12, 18.0
LONG_HANGOVER_MS = 500
SILERO_THRESHOLDS = tuple(np.round(np.arange(0.2, 0.95, 0.05), 2))
RESULT_FILE = OUTPUT_DIR / "tuned.json"
PARTS = ("frame", "agent", "baselines")


def _counts(truth, guess):
    return np.array([np.sum(truth & guess), np.sum(~truth & guess), np.sum(truth & ~guess)], dtype=float)


def _mean_f1(counts_by_snr: dict) -> float:
    return float(np.mean([2 * h / (2 * h + f + m) for h, f, m in counts_by_snr.values()]))


def dense_clips(count: int = DENSE_CLIPS) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """(SNR, truth, mix): sentences back to back, so the gaps are only the reader's own pauses."""
    clips = []
    for i in range(count):
        rng = np.random.default_rng([DEFAULT_SEED, 77, i])
        files = sources.libri_files(sources.libri_speakers("dev")[i])
        parts, n = [np.zeros(8000)], int(DENSE_SECONDS * SAMPLE_RATE_HZ)
        while sum(map(len, parts)) < n:
            parts.append(scale_to_rms_dbfs(sources.load_sentence(files[rng.integers(len(files))]), -26.0))
        speech = np.concatenate(parts)[:n]
        truth = sources.active_speech(speech)
        noise_paths = sources.noise_files()
        noise = sources.load_noise_half(noise_paths[i % len(noise_paths)], "dev")[0][:n]
        speech_power = mean_power(speech[:len(truth) * LABEL_HOP][np.repeat(truth, LABEL_HOP)])
        for snr_db in bench.SNRS_DB:
            mix = speech + noise * noise_gain(speech_power, mean_power(noise), snr_db)
            clips.append((float(snr_db), truth, mix * shared_peak_scale(mix)))
    return clips


def fill_gaps(truth: np.ndarray, shorter_than: int) -> np.ndarray:
    """Labels as an ideal detector with a long hangover would draw them."""
    filled = truth.copy()
    for start, end in runs(~truth):
        if end - start < shorter_than and start > 0 and end < len(truth):
            filled[start:end] = True
    return filled


def _grid_part(window_s: float) -> list[dict]:
    """Every threshold setting for one floor window; features are computed once."""
    vad = EnergyVAD(floor_window_s=window_s)
    digits = [(r["snr_target_db"], ev.truth_labels(r), read_wav(r["wav"])[0]) for r in bench.load_manifest("noise", "dev")]
    clips = []
    hang, long = ev.ms_to_frames(ev.SHARED_HANGOVER_MS), ev.ms_to_frames(LONG_HANGOVER_MS)
    short = ev.ms_to_frames(ev.SHARED_MIN_SPEECH_MS)
    for name, group in (("digits", digits), ("dense", dense_clips())):
        for snr, truth, x in group:
            energy, zcr = features_offline(x, vad.frame_len, vad.hop)
            floors = {p: percentile_floor_offline(energy, vad.window, p) for p in GRID["floor_percentile"]}
            clips.append(((name, snr), (truth, fill_gaps(truth, long)), energy, zcr, floors))
    results = []
    for pct, onset, gap in itertools.product(GRID["floor_percentile"], GRID["onset_db"], GRID["gap_db"]):
        active = [hysteresis(e - f[pct] > onset, e - f[pct] > onset - gap) for _, _, e, _, f in clips]
        for zcr_max in GRID["zcr_max"]:
            counts = {}
            for (key, truths, _, zcr, _), a in zip(clips, active):
                for label, truth, wait in zip(("", "_long"), truths, (hang, long)):
                    guess = labels_from_events(events_offline(a, zcr <= zcr_max, wait, short), len(truth))
                    k = (key[0] + label, key[1])
                    counts[k] = counts.get(k, 0) + _counts(truth, guess)
            names = ("digits", "dense", "digits_long", "dense_long")
            f1 = {f"{n}_f1": _mean_f1({k: v for k, v in counts.items() if k[0] == n}) for n in names}
            results.append({**f1, "score": float(np.mean(list(f1.values()))),
                            "knobs": dict(floor_window_s=window_s, floor_percentile=pct, onset_db=onset,
                                          offset_db=onset - gap, zcr_max=zcr_max)})
    return results


AGENT_GRID = {"onset_db": (4.0, 5.0, 6.0, 8.0), "offset_db": (0.0, 1.0, 2.0, 3.0, 4.0),
              "hangover_ms": tuple(range(300, 1001, 100))}
AGENT_SNRS_DB = (20.0, 10.0)
CUT_OFF_COST_MS = 4000       # our judgement: one interruption annoys like 4 s of extra waiting


# [S4] same detector, a different cost: the phone agent hates cutting people off
def tune_agent() -> dict:
    """Pick thresholds and hangover for endpointing, on dev sentences: mean wait + cost x early cut-offs."""
    from p03_endpointer.vad.experiments import libri_turns

    vad, clips = EnergyVAD(), []
    for snr_db in AGENT_SNRS_DB:
        for c in libri_turns("dev", snr_db, baselines_too=False):
            a = vad.analyse(c["x"])
            clips.append((a["energy_db"] - a["floor_db"], a["zcr"] <= vad.config.zcr_max, c["turns"]))
    results = []
    for onset, offset in itertools.product(AGENT_GRID["onset_db"], AGENT_GRID["offset_db"]):
        if offset > onset:
            continue
        active = [hysteresis(margin > onset, margin > offset) for margin, _, _ in clips]
        for hangover_ms in AGENT_GRID["hangover_ms"]:
            early, heard, waits = 0, 0, []
            for (_, low, turns), flags in zip(clips, active):
                events = events_offline(flags, low, ev.ms_to_frames(hangover_ms), vad.min_speech)
                e, h, w = ev.endpoint_outcomes(turns, events)
                early, heard, waits = early + e, heard + h, waits + w
            wait_ms = 1000 * float(np.mean(waits)) if waits else 1e9
            results.append({"cost_ms": wait_ms + CUT_OFF_COST_MS * early / max(heard, 1), "mean_wait_ms": wait_ms,
                            "early_pct": 100 * early / max(heard, 1), "turns_heard": heard,
                            "knobs": {"onset_db": onset, "offset_db": offset, "hangover_ms": hangover_ms}})
    results.sort(key=lambda r: r["cost_ms"])
    return {**results[0], "settings_tried": len(results), "runners_up": results[1:5]}


def _baseline_f1(rows, flags_of) -> float:
    counts = {}
    for r in rows:
        truth = ev.truth_labels(r)
        guess = labels_from_events(ev.shared_smoothing(flags_of(ev.load_scores(r))), len(truth))
        counts[r["snr_target_db"]] = counts.get(r["snr_target_db"], 0) + _counts(truth, guess)
    return _mean_f1(counts)


def tune_frame(workers: int = MAX_WORKERS) -> dict:
    with ProcessPoolExecutor(workers) as pool:
        results = [r for part in pool.map(_grid_part, GRID["floor_window_s"]) for r in part]
    results.sort(key=lambda r: -r["score"])
    return {**results[0], "settings_tried": len(results), "runners_up": results[1:6],
            "digits_only": max(results, key=lambda r: r["digits_f1"])}


def tune_baselines() -> dict:
    rows = bench.load_manifest("noise", "dev")
    ev.ensure_scores(rows)
    modes = {m: _baseline_f1(rows, lambda s, m=m: s["webrtc"][m]) for m in range(4)}
    silero = {float(t): _baseline_f1(rows, lambda s, t=t: ev.silero_flags(s["silero"], t)) for t in SILERO_THRESHOLDS}
    return {"webrtc": {"mode": max(modes, key=modes.get), "f1_by_mode": modes},
            "silero": {"threshold": max(silero, key=silero.get), "f1_by_threshold": silero}}


def run_tuning(parts: tuple[str, ...] = PARTS, workers: int = MAX_WORKERS) -> dict:
    """Tune the chosen parts. A part that is left out keeps its saved settings."""
    result = json.loads(RESULT_FILE.read_text()) if RESULT_FILE.exists() else {}
    if "frame" in parts:
        result["energy"] = tune_frame(workers)
    if "agent" in parts:
        result["agent"] = tune_agent()
    if "baselines" in parts:
        result |= tune_baselines()
    RESULT_FILE.write_text(json.dumps(result, indent=1))
    return result
