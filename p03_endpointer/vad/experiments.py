"""The measurements behind the report: comparison, endpointing, faults and speed.

What it is: functions that run detectors over the benchmark and return plain
dictionaries. The CLI prints them, saves them as JSON, and the report and the
deck read that JSON, so every published number has one source.

Why it exists in a voice agent: a number you cannot regenerate with one
command is a rumour.
"""
from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

import numpy as np

from p01_phoneline.io import float_to_int16, read_wav
from p03_endpointer import DEFAULT_SEED, LABEL_HOP, MAX_WORKERS, SAMPLE_RATE_HZ, sources
from p03_endpointer.mixing import mean_power, measured_snr_db, noise_gain, scale_to_rms_dbfs, shared_peak_scale
from p03_endpointer.vad import baselines, bench, eval as ev, faults
from p03_endpointer.vad.energy_vad import AGENT_PROFILE, EnergyVAD, VadConfig
from p03_endpointer.vad.state_machine import events_offline, labels_from_events

WEBRTC_MODE = 3              # best of four on the dev split
SILERO_TUNED = 0.65          # best threshold on the dev split
SYSTEMS = ("ours", "webrtc", "silero", "silero-tuned")
SYSTEM_NAMES = {"ours": "ours (energy + ZCR)", "webrtc": f"WebRTC mode {WEBRTC_MODE}",
                "silero": "Silero, default 0.5", "silero-tuned": f"Silero, tuned {SILERO_TUNED}"}
ROC_POINTS_KEPT = 200
LIBRI_TAIL_S = 3.0
LIBRI_SNR_DB = 20.0
SENTENCES_PER_SPEAKER = 3


def side_by_side(function, jobs: list[tuple]) -> list:
    """Run independent jobs in up to 4 processes, results in order. Forked, so children reuse loaded audio."""
    with ProcessPoolExecutor(min(MAX_WORKERS, len(jobs)), multiprocessing.get_context("fork")) as pool:
        return [f.result() for f in [pool.submit(function, *job) for job in jobs]]


# ---------------------------------------------------------------- one clip, one system
def raw_and_events(system: str, x: np.ndarray, scores: dict | None, config: VadConfig,
                   hangover_ms: float) -> tuple[np.ndarray, list]:
    """Unsmoothed frame decisions, and events after the given hangover."""
    if system == "ours":
        vad = EnergyVAD(config=replace(config, hangover_ms=int(hangover_ms)))
        a = vad.analyse(x)
        return a["active"], events_offline(a["active"], a["zcr"] <= config.zcr_max, vad.hangover, vad.min_speech)
    if system == "webrtc":
        raw = scores["webrtc"][WEBRTC_MODE] if scores else baselines.webrtc_flags(x, WEBRTC_MODE)
    else:
        prob = scores["silero"] if scores else baselines.silero_probs(x)
        raw = ev.silero_flags(prob, SILERO_TUNED if system == "silero-tuned" else baselines.SILERO_THRESHOLD)
    return raw, ev.shared_smoothing(raw, hangover_ms)


# ---------------------------------------------------------------- [S14] head to head
def compare(subset: str, systems=SYSTEMS, config: VadConfig = VadConfig(), smoothing: str = "shared",
            split: str = "test") -> dict:
    result = {"subset": subset, "split": split, "smoothing": smoothing, "rows": [], "roc": {}}
    rows = bench.load_manifest(subset, split)
    ev.ensure_scores(rows)
    snrs = sorted({r["snr_target_db"] for r in rows}, reverse=True)
    jobs = [([r for r in rows if r["snr_target_db"] == snr_db], snr_db, systems, config, smoothing) for snr_db in snrs]
    for snr_db, (scored, roc) in zip(snrs, side_by_side(_compare_at, jobs)):
        result["rows"] += scored
        result["roc"][str(int(snr_db))] = roc
    return result


def _compare_at(rows: list[dict], snr_db: float, systems, config: VadConfig, smoothing: str) -> tuple[list[dict], dict]:
    """Every system on the clips of one SNR."""
    clips = [(r, read_wav(r["wav"])[0], ev.load_scores(r), ev.truth_labels(r)) for r in rows]
    truth_all, scored = np.concatenate([c[3] for c in clips]), []
    for system in systems:
        guesses, tally = [], ev.SegmentTally([], [])
        for r, x, scores, truth in clips:
            raw, events = raw_and_events(system, x, scores, config, ev.SHARED_HANGOVER_MS)
            guesses.append(raw if smoothing == "raw" else labels_from_events(events, len(truth)))
            ev.tally_segments(tally, r, events)
        scored.append({"snr_db": snr_db, "system": system, **ev.frame_metrics(truth_all, np.concatenate(guesses)), **tally.summary()})
    return scored, _roc_set(clips, config, truth_all)


# [S15] scores: ours is dB above the floor, Silero's is its probability, WebRTC has only 4 modes
def _roc_set(clips: list, config: VadConfig, truth: np.ndarray) -> dict:
    margins = []
    for _, x, _, _ in clips:
        a = EnergyVAD(config=config).analyse(x)
        margins.append(a["energy_db"] - a["floor_db"])
    out = {}
    for name, score in (("ours", np.concatenate(margins)), ("silero", np.concatenate([c[2]["silero"] for c in clips]))):
        far, hit, threshold = ev.roc_curve(truth, score)
        keep = np.unique(np.linspace(0, len(far) - 1, ROC_POINTS_KEPT).astype(int))
        out[name] = {"far": far[keep].round(4).tolist(), "hit": hit[keep].round(4).tolist(),
                     "threshold": [None if np.isinf(t) else round(float(t), 3) for t in threshold[keep]],
                     "auc": ev.area_under(far, hit), "eer": ev.equal_error_rate(far, hit)}
    modes = [ev.frame_metrics(truth, np.concatenate([c[2]["webrtc"][m] for c in clips])) for m in range(4)]
    out["webrtc"] = {"far": [m["far"] for m in modes], "hit": [m["recall"] for m in modes]}
    return out


# ---------------------------------------------------------------- [S16] endpointing
@lru_cache(maxsize=8)
def libri_turns(split: str = "test", snr_db: float = LIBRI_SNR_DB, baselines_too: bool = True) -> list[dict]:
    """Whole sentences plus silence. Each sentence is one turn with natural pauses inside."""
    turns = []
    for i, speaker in enumerate(sources.libri_speakers(split)):
        rng = np.random.default_rng([DEFAULT_SEED, 5, i])
        files = sources.libri_files(speaker)
        for j in rng.choice(len(files), SENTENCES_PER_SPEAKER, replace=False):
            voice = scale_to_rms_dbfs(sources.load_sentence(files[j]), -26.0)
            lead = SAMPLE_RATE_HZ
            clean = np.concatenate([np.zeros(lead), voice, np.zeros(int(LIBRI_TAIL_S * SAMPLE_RATE_HZ))])
            paths = sources.noise_files()
            noise = np.resize(sources.load_noise_half(paths[i % len(paths)], split)[0], len(clean))
            mix = clean + noise * noise_gain(mean_power(voice), mean_power(noise), snr_db)
            mix = mix * shared_peak_scale(mix)
            scores = {"webrtc": np.array([baselines.webrtc_flags(mix, m) for m in range(4)]),
                      "silero": baselines.silero_probs(mix)} if baselines_too else None
            span = (lead / SAMPLE_RATE_HZ, (lead + len(voice)) / SAMPLE_RATE_HZ)
            turns.append({"x": mix, "turns": [span], "scores": scores})
    return turns


@lru_cache(maxsize=4)
def _bench_turns(snr_db: float, turn_gap_s: float) -> list[dict]:
    rows = bench.load_manifest("noise", "test", snr_db)
    ev.ensure_scores(rows)
    return [{"x": read_wav(r["wav"])[0], "turns": ev.group_turns(ev.speech_spans(r), turn_gap_s),
             "scores": ev.load_scores(r)} for r in rows]


def endpoint_curve(source: str, hangovers_ms: list[int], systems=("ours", "ours-frame", "webrtc", "silero"), snr_db: float = 20.0,
                   turn_gap_s: float = 1.0, config: VadConfig = AGENT_PROFILE) -> list[dict]:
    """Sweep the hangover. "ours-frame" is our VAD with the settings tuned for frame F1, for contrast."""
    _turns(source, snr_db, turn_gap_s)              # load once here; the forked workers inherit it
    parts = side_by_side(_endpoint_part, [(source, system, hangovers_ms, snr_db, turn_gap_s, config) for system in systems])
    return [row for part in parts for row in part]


def _turns(source: str, snr_db: float, turn_gap_s: float) -> list[dict]:
    return libri_turns("test", snr_db) if source == "libri" else _bench_turns(snr_db, turn_gap_s)


def _endpoint_part(source: str, system: str, hangovers_ms: list[int], snr_db: float, turn_gap_s: float,
                   config: VadConfig) -> list[dict]:
    """One system at every hangover."""
    rows = []
    for hangover_ms in hangovers_ms:
        early, heard, waits = 0, 0, []
        for c in _turns(source, snr_db, turn_gap_s):
            _, events = raw_and_events("ours" if system == "ours-frame" else system, c["x"], c["scores"],
                                       VadConfig() if system == "ours-frame" else config, hangover_ms)
            e, h, w = ev.endpoint_outcomes(c["turns"], events)
            early, heard, waits = early + e, heard + h, waits + w
        rows.append({"source": source, "system": system, "hangover_ms": hangover_ms, "turns": heard,
                     "early_pct": 100 * early / max(heard, 1),
                     "mean_wait_ms": 1000 * float(np.mean(waits)) if waits else float("nan"),
                     "p95_wait_ms": 1000 * float(np.percentile(waits, 95)) if waits else float("nan")})
    return rows


def choose_hangover(rows: list[dict], system: str, max_early_pct: float) -> dict | None:
    """The shortest hangover that keeps early cut-offs under the limit."""
    good = [r for r in rows if r["system"] == system and r["early_pct"] <= max_early_pct]
    return min(good, key=lambda r: r["hangover_ms"]) if good else None


# ---------------------------------------------------------------- [S20] faults
def score_fault(name: str, snr_db: float, config: VadConfig = VadConfig()) -> dict:
    vad = EnergyVAD(config=replace(config, **{"hangover_ms": ev.SHARED_HANGOVER_MS, **faults.fault_knobs(name, config.onset_db)}))
    truths, guesses, tally, n_events = [], [], ev.SegmentTally([], []), 0
    for r in bench.load_manifest("noise", "test", snr_db):
        x = faults.damage_audio(read_wav(r["wav"])[0], name, r["index"], r["speech_rms_dbfs"])
        events, truth = vad.events(x), ev.truth_labels(r)
        guess = labels_from_events(events, len(x) // LABEL_HOP)
        guesses.append(np.pad(guess, (0, len(truth) - len(guess))) if len(guess) < len(truth) else guess[:len(truth)])
        truths.append(truth)
        n_events += len(events) // 2
        ev.tally_segments(tally, r, events)
    return {"fault": name, "snr_db": snr_db, **ev.frame_metrics(np.concatenate(truths), np.concatenate(guesses)),
            "segments": n_events, "words": tally.words, **tally.summary()}


def score_faults(names: list[str], snrs_db: list[float]) -> list[dict]:
    return side_by_side(score_fault, [(name, float(snr_db)) for snr_db in snrs_db for name in names])


def snr_bug_rows() -> list[dict]:
    """Ask for each SNR with the wrong formula and measure what comes out."""
    rows = []
    for snr_db in bench.SNRS_DB:
        stems = bench.build_stems("test", "noise", 0)
        got = [bench.mix_at_snr(stems, snr_db, bug)[1]["snr_true_db"] for bug in (False, True)]
        rows.append({"asked_db": snr_db, "correct_db": got[0], "bug_db": got[1]})
    return rows


# ---------------------------------------------------------------- [S13] speed
def speed(chunk_ms: int = 20, seconds: float = 60.0) -> dict:
    """Time every process() call on real benchmark audio, after a warm-up."""
    parts, total = [], 0
    for r in bench.load_manifest("noise", "test", 10.0):
        parts.append(read_wav(r["wav"])[0])
        total += len(parts[-1])
        if total >= seconds * SAMPLE_RATE_HZ:
            break
    codes = float_to_int16(np.concatenate(parts))[:int(seconds * SAMPLE_RATE_HZ)]
    chunk = SAMPLE_RATE_HZ * chunk_ms // 1000
    vad, times = EnergyVAD(), []
    for start in range(0, len(codes) - chunk + 1, chunk):
        begin = time.perf_counter()
        vad.process(codes[start:start + chunk])
        times.append(time.perf_counter() - begin)
        if len(vad.trace) > 10_000:
            vad.trace.clear()
    times_us = np.array(times[50:]) * 1e6
    return {"chunk_ms": chunk_ms, "chunks": len(times_us), "median_us": float(np.median(times_us)),
            "p99_us": float(np.percentile(times_us, 99)), "max_us": float(times_us.max()),
            "rtf": float(times_us.mean() / 1000 / chunk_ms)}
