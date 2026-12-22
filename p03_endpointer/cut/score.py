"""The customer's numbers: time removed, words damaged, dead air found.

What it is: compare a cut list with the known truth.
  - speech wrongly cut, in ms per minute of recording
  - dead air found: share of the removable dead air that was removed
  - crowd found: share of crowd-only time that was removed
Removable dead air = labelled quiet of at least min_dead_air_s, minus the
pause the cutter is told to keep. So a perfect cutter scores 100%.

Why it exists in a voice agent: "95% frame accuracy" says nothing to an
editor. Minutes saved and words lost do.
"""
from __future__ import annotations

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from p03_endpointer import BACKGROUND, CROWD, FRAMES_PER_S, MAX_WORKERS, OUTPUT_DIR, SPEECH
from p03_endpointer.crowd.classifier import MODEL_FILE, crowd_score, load_model
from p03_endpointer.cut.cutter import CROWD_ONLY, Cut, CutConfig, cut_mask, detect_speech, louder_than_room, plan_cuts
from p03_endpointer.cut.liveshow import Show, ShowConfig, build_show
from p03_endpointer.vad import baselines
from p03_endpointer.vad.energy_vad import VadConfig
from p03_endpointer.vad.state_machine import runs

WORD_DAMAGE_MS = 50           # a cut that removes at least this much of one speech stretch counts as damage
LOST_SPEECH_COST = 20         # our judgement for tuning: 1 ms of lost speech outweighs 20 ms of saved time
TUNED_FILE = OUTPUT_DIR / "tuned_cutter.json"
VARIANTS = {"ours": ("energy", True), "ours, no crowd step": ("energy", False), "WebRTC mode 3": ("webrtc", False),
            "Silero": ("silero", False), "Silero + our crowd step": ("silero", True)}


# [S18] scoring a cut list against the truth
def score_cuts(cuts: list[Cut], show: Show, config: CutConfig) -> dict[str, float]:
    labels, removed = show.labels, cut_mask(cuts, len(show.labels))
    minutes = len(labels) / FRAMES_PER_S / 60
    lost = labels == SPEECH
    keep = config.keep_pause_s * FRAMES_PER_S
    target = found = 0.0
    for start, end in runs(labels == BACKGROUND):
        if end - start >= config.min_dead_air_s * FRAMES_PER_S:
            target += end - start - keep
            found += min(removed[start:end].sum(), end - start - keep)
    crowd_only = labels == CROWD
    share = lambda kind: float(100 * removed[crowd_only & (show.crowd_kind == kind)].mean())
    damaged = sum(removed[a:b].sum() * 1000 / FRAMES_PER_S >= WORD_DAMAGE_MS for a, b in runs(lost))
    named_crowd = cut_mask([c for c in cuts if c.label == CROWD_ONLY], len(labels))
    not_speech = removed & ~lost
    return {"right_name_pct": float(100 * (named_crowd == crowd_only)[not_speech].mean()) if not_speech.any() else 0.0,
            "removed_min": float(removed.sum() / FRAMES_PER_S / 60), "cuts": len(cuts),
            "lost_speech_ms_per_min": float((removed & lost).sum() * 1000 / FRAMES_PER_S / minutes),
            "damaged_stretches": int(damaged), "speech_stretches": len(runs(lost)),
            "dead_air_found_pct": 100 * found / max(target, 1), "crowd_found_pct": float(100 * removed[crowd_only].mean()),
            "claps_found_pct": share(1), "laughs_found_pct": share(2)}


def show_signals(show: Show) -> dict:
    """The slow parts, computed once per show: baseline decisions and crowd scores."""
    path = show.path.with_suffix(".signals.npz")
    newest_input = max(show.path.stat().st_mtime, MODEL_FILE.stat().st_mtime if MODEL_FILE.exists() else 0)
    if not path.exists() or path.stat().st_mtime < newest_input:
        np.savez(path, webrtc=baselines.webrtc_flags(show.audio, 3), silero=baselines.silero_probs(show.audio),
                 crowd=crowd_score(show.audio))
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}


def run_variant(name: str, show: Show, signals: dict, config: CutConfig, vad: VadConfig) -> tuple[list[Cut], dict]:
    system, use_crowd = VARIANTS[name]
    config = replace(config, use_crowd=use_crowd)
    cuts = plan_cuts(detect_speech(show.audio, system, config, vad, signals), signals["crowd"], config,
                     louder_than_room(show.audio, config.room_margin_db))
    return cuts, score_cuts(cuts, show, config)


# ---------------------------------------------------------------- tuning, on a dev show only
DEV_SEEDS, TEST_SEEDS = (1, 2, 8, 9), (3, 4, 5, 6, 7)
PADS_MS, HANGOVERS_MS, MARGINS = (100, 200, 300, 400, 500, 600), (100, 200, 300, 500), (1.0, 2.0, 3.0, 4.0, 6.0)
MIN_CROWD_S = (0.8, 1.2)
VAD_BARS = ((4.0, 0.0), (4.0, 2.0), (6.0, 2.0), (6.0, 4.0), (8.0, 2.0), (8.0, 4.0))


def _prepare(split_seed: tuple[str, int]) -> None:
    show_signals(build_show(ShowConfig(split=split_seed[0], seed=split_seed[1])))


def prepare_shows(split: str, seeds: tuple[int, ...], workers: int = MAX_WORKERS) -> None:
    """Build shows and their slow signals side by side."""
    load_model()
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(_prepare, [(split, seed) for seed in seeds]))


def _tune_part(job: tuple) -> tuple[str, float, dict]:
    """Best padding and crowd settings for one system, one pair of bars and one hangover."""
    name, (onset, offset), hangover = job
    system, use_crowd = VARIANTS[name]
    vad, best = VadConfig(onset_db=onset, offset_db=offset), None
    material = []
    for seed in DEV_SEEDS:
        show = build_show(ShowConfig(split="dev", seed=seed))
        signals = show_signals(show)
        material.append((show, signals, detect_speech(show.audio, system, CutConfig(hangover_ms=hangover), vad, signals)))
    crowd_grid = itertools.product(MARGINS, MIN_CROWD_S) if use_crowd else [(0.0, 1.0)]
    for pad, (margin, min_crowd) in itertools.product(PADS_MS, list(crowd_grid)):
        config = CutConfig(pad_ms=pad, hangover_ms=hangover, crowd_margin=margin, min_crowd_s=min_crowd, use_crowd=use_crowd)
        value = 0.0
        for show, signals, speech in material:
            removed = cut_mask(plan_cuts(speech, signals["crowd"], config), len(show.labels))
            lost = (removed & (show.labels == SPEECH)).sum()
            value += (removed.sum() - lost) - LOST_SPEECH_COST * lost
        if best is None or value > best[0]:
            best = (float(value), {"pad_ms": pad, "hangover_ms": hangover, "crowd_margin": margin, "min_crowd_s": min_crowd})
    return name, best[0], {"net_saved_s": best[0] / FRAMES_PER_S, "cut": best[1],
                           "vad": {"onset_db": onset, "offset_db": offset}}


def tune_cutter(workers: int = MAX_WORKERS) -> dict:
    """Every system gets its own best padding and hangover, chosen by the same rule on the same dev shows."""
    prepare_shows("dev", DEV_SEEDS, workers)
    jobs = [(name, bars, hangover) for name in VARIANTS
            for bars in (VAD_BARS if VARIANTS[name][0] == "energy" else VAD_BARS[:1]) for hangover in HANGOVERS_MS]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_tune_part, jobs))
    result = {name: max((p for p in parts if p[0] == name), key=lambda p: p[1])[2] for name in VARIANTS}
    TUNED_FILE.write_text(json.dumps(result, indent=1))
    return result


def tuned(name: str) -> tuple[CutConfig, VadConfig]:
    """The dev-tuned settings for one system."""
    saved = json.loads(TUNED_FILE.read_text())[name]
    return CutConfig(**saved["cut"]), VadConfig(**saved["vad"])


def compare_on_show(show: Show) -> dict[str, dict]:
    signals, result = show_signals(show), {}
    for name in VARIANTS:
        config, vad = tuned(name)
        cuts, facts = run_variant(name, show, signals, config, vad)
        result[name] = {**facts, "cut_list": cuts}
    return result


def compare_over_shows(seeds: tuple[int, ...] = TEST_SEEDS) -> dict:
    """The same table over several test shows: the mean of each number, and the rows behind it."""
    prepare_shows("test", seeds)
    per_show = [compare_on_show(build_show(ShowConfig(seed=seed))) for seed in seeds]
    keys = [k for k in per_show[0]["ours"] if k != "cut_list"]
    return {"seeds": list(seeds),
            "mean": {name: {k: float(np.mean([s[name][k] for s in per_show])) for k in keys} for name in VARIANTS},
            "shows": [{name: {k: s[name][k] for k in keys} for name in VARIANTS} for s in per_show]}
