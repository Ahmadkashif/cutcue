"""What each CLI subcommand does: run an experiment, print it, save it.

What it is: thin functions between the command line and the modules. Results
go to outputs/results/*.json, which the report and the deck read.

Why it exists in a voice agent: you study this system by running it. Every
number should be one command away.
"""
from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from p01_phoneline import player
from p01_phoneline.console import heading, kv, print_table, short_path
from p01_phoneline.io import load_audio, write_wav
from p01_phoneline.resample import resample_to
from p03_endpointer import FRAMES_PER_S, OUTPUT_DIR, OWN_VOICE_DIR, SAMPLE_RATE_HZ
from p03_endpointer.vad.energy_vad import AGENT_PROFILE, EnergyVAD, VadConfig

RESULTS_DIR = OUTPUT_DIR / "results"


def save_result(name: str, value) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(value))
    return path


def load_result(name: str):
    return json.loads((RESULTS_DIR / f"{name}.json").read_text())


def vad_config(args) -> VadConfig:
    """Start from the chosen profile, then apply any knob given on the command line."""
    base = AGENT_PROFILE if getattr(args, "profile", "frame") == "agent" else VadConfig()
    given = {f.name: getattr(args, f.name) for f in fields(VadConfig) if getattr(args, f.name, None) is not None}
    return replace(base, **given)


def load_16k(path: Path) -> np.ndarray:
    x, rate_hz = load_audio(path)
    return resample_to(x, rate_hz, SAMPLE_RATE_HZ)


def _rows(rows: list[dict], columns: dict[str, str]) -> None:
    """Print chosen keys of each row under readable headings."""
    print_table(list(columns.values()), [[r[k] for k in columns] for r in rows])


# ---------------------------------------------------------------- benchmark
def run_bench(args) -> None:
    from p03_endpointer.vad import bench

    config = bench.BenchConfig(gap_min_s=args.gap_min_s, gap_max_s=args.gap_max_s, crowd_overlap=args.crowd_overlap,
                               crowd_level_db=tuple(args.crowd_level_db), seed=args.seed)
    subsets = bench.SUBSETS if args.subset == "both" else (args.subset,)
    if (bench.BENCH_DIR / "manifest.jsonl").exists() and not args.force:
        print("benchmark already built; use --force to rebuild it")
    else:
        bench.build(subsets, {"dev": args.n_dev, "test": args.n_test}, args.snrs, config)
    rows = bench.load_manifest()
    heading("The benchmark")
    table = []
    for subset in dict.fromkeys(r["subset"] for r in rows):
        for split in bench.SPLITS:
            part = [r for r in rows if r["subset"] == subset and r["split"] == split]
            labels = np.concatenate([np.load(bench.BENCH_DIR / r["labels"]) for r in part])
            table.append([subset, split, len(part), sum(r["n_samples"] for r in part) / SAMPLE_RATE_HZ / 60,
                          *(f"{100 * np.mean(labels == k):.1f}%" for k in range(3)),
                          f"{max(abs(r['snr_true_db'] - r['snr_target_db']) for r in part):.1e}"])
    print_table(["subset", "split", "clips", "minutes", "background", "speech", "crowd only", "worst SNR error (dB)"], table)
    save_result("bench", {"clips": len(rows), "table": table})
    print("\nThe SNR error above is measured on the layers before the file is written.")
    print("tests/test_bench.py measures it again from the 16-bit files.")


def run_listen(args) -> None:
    from p03_endpointer.vad import bench

    row = next(r for r in bench.load_manifest() if r["clip_id"] == args.clip)
    heading(f"Clip {args.clip}")
    kv("requested SNR", row["snr_target_db"], "dB")
    kv("true SNR", row["snr_true_db"], "dB")
    kv("background", row["noise_file"])
    print_table(["start (s)", "end (s)", "kind", "source"], [[s["start_sample"] / SAMPLE_RATE_HZ, s["end_sample"] / SAMPLE_RATE_HZ,
                 s["kind"], s["source"]] for s in row["segments"]])
    path = bench.BENCH_DIR / row["wav"]
    print("file:", path)
    if not args.no_play:
        player.play(path)


# ---------------------------------------------------------------- statistics
def run_stats(args) -> None:
    from p03_endpointer import plots
    from p03_endpointer.vad import stats
    from p03_endpointer.vad.experiments import side_by_side

    rows = side_by_side(stats.summarise, [(snr, args.feature, args.prior) for snr in (20.0, 10.0, 5.0, 0.0)])
    heading(f"Speech and non-speech as two Gaussians: {args.feature}")
    _rows(rows, {"snr_db": "SNR (dB)", "prior": "speech share", "speech_mean": "speech mean", "speech_std": "speech std",
                 "other_mean": "other mean", "other_std": "other std", "overlap": "overlap", "bayes_threshold": "Bayes threshold",
                 "bayes_error": "its error", "best_threshold": "best by search", "best_error": "its error "})
    if any(np.isnan(r["bayes_threshold"]) for r in rows):
        print("nan: the weighted curves never cross, so the best guess is always non-speech")
    if args.feature != "level":
        print("plot:", short_path(plots.histograms(rows, args.feature)))
    save_result(f"stats_{args.feature}", [{k: v for k, v in r.items() if k != "values"} for r in rows])


def run_tune(args) -> None:
    from p03_endpointer.cut import score
    from p03_endpointer.vad import tune

    if frame_parts := tuple(p for p in tune.PARTS if p in args.only):
        r = tune.run_tuning(frame_parts, args.workers)
    if "frame" in args.only:
        heading("Frame decisions: best mean score on the dev split")
        names = ["digits_f1", "dense_f1", "digits_long_f1", "dense_long_f1", "score"]
        print_table(["chosen on", *names, "settings"], [
            ["digits and dense speech", *(r["energy"][n] for n in names), _short(r["energy"]["knobs"])],
            ["digits only", *(r["energy"]["digits_only"][n] for n in names), _short(r["energy"]["digits_only"]["knobs"])]])
    if "agent" in args.only:
        heading("Phone agent: mean wait plus the cost of cutting people off")
        a = r["agent"]
        print(f"{_short(a['knobs'])}: mean wait {a['mean_wait_ms']:.0f} ms, {a['early_pct']:.1f}% cut off early")
    if "baselines" in args.only:
        heading("Baselines")
        by_mode = {m: round(v, 3) for m, v in r["webrtc"]["f1_by_mode"].items()}
        print(f"WebRTC mode {r['webrtc']['mode']}, F1 by mode {by_mode}")
        print(f"Silero threshold {r['silero']['threshold']}, F1 {max(r['silero']['f1_by_threshold'].values()):.3f}")
    if "cutter" in args.only:
        heading("Cutter: each system's best settings on four dev shows")
        cutter = score.tune_cutter(args.workers)
        print_table(["system", "net time saved (s)", "settings", "thresholds"],
                    [[n, v["net_saved_s"], _short(v["cut"]), _short(v["vad"]) if "ours" in n else "-"]
                     for n, v in cutter.items()])


def _short(knobs: dict) -> str:
    return " ".join(f"{k}={v:g}" for k, v in knobs.items())


# ---------------------------------------------------------------- one file
def _print_events(events) -> None:
    print_table(["event", "happened at (s)", "known at (s)", "delay (ms)"],
                [[e.kind, e.time_s, e.emitted_s, 1000 * (e.emitted_s - e.time_s)] for e in events])


def run_vad(args) -> None:
    from p03_endpointer.vad import bench, faults

    config = replace(vad_config(args), **faults.fault_knobs(args.inject, vad_config(args).onset_db))
    if args.input:
        x, name = load_16k(args.input), str(args.input)
    else:
        row = next(r for r in bench.load_manifest() if r["clip_id"] == args.clip)
        x, name = load_16k(Path(row["wav"]) if Path(row["wav"]).is_absolute() else bench.BENCH_DIR / row["wav"]), args.clip
    x = faults.damage_audio(x, args.inject)
    vad, chunk = EnergyVAD(config=config), SAMPLE_RATE_HZ * args.chunk_ms // 1000
    events = [e for i in range(0, len(x), chunk) for e in vad.process(x[i:i + chunk])] + vad.flush()
    heading(f"Events in {name} ({args.chunk_ms} ms chunks, fault: {args.inject})")
    _print_events(events)
    print("same as the offline path:", events == EnergyVAD(config=config).events(x))


# ---------------------------------------------------------------- experiments
FRAME_COLUMNS = {"snr_db": "SNR (dB)", "system": "system", "precision": "precision", "recall": "recall", "f1": "F1", "far": "FAR",
                 "miss": "miss"}
SEGMENT_COLUMNS = {"snr_db": "SNR (dB)", "system": "system", "onset_delay_ms": "onset delay (ms)", "end_delay_ms": "end delay (ms)",
                   "missed_words_pct": "words missed (%)", "mid_word_ends_pct": "ended mid-word (%)",
                   "false_triggers_per_min": "false triggers/min"}


def run_compare(args) -> None:
    from p03_endpointer import plots
    from p03_endpointer.vad import experiments

    subsets = ("noise", "crowd") if args.subset == "both" else (args.subset,)
    for subset in subsets:
        r = experiments.compare(subset, args.systems, vad_config(args), args.smoothing)
        heading(f"Frame scores, test split, '{subset}' subset, {args.smoothing} decisions")
        _rows(r["rows"], FRAME_COLUMNS)
        heading("The same runs, counted in words and events")
        _rows(r["rows"], SEGMENT_COLUMNS)
        heading("ROC: area under the curve, and equal error rate")
        print_table(["SNR (dB)", "ours area", "ours EER", "Silero area", "Silero EER"],
                    [[k, v["ours"]["auc"], v["ours"]["eer"], v["silero"]["auc"], v["silero"]["eer"]] for k, v in r["roc"].items()])
        print("plot:", short_path(plots.roc(r)))
        save_result(f"compare_{subset}" + ("_raw" if args.smoothing == "raw" else ""), r)


def run_endpoint(args) -> None:
    from p03_endpointer import plots
    from p03_endpointer.vad import experiments

    low, high, step = (int(v) for v in args.hangovers.split(":"))
    config = replace(AGENT_PROFILE, **{f.name: getattr(args, f.name) for f in fields(VadConfig)
                                       if getattr(args, f.name, None) is not None})
    sources_ = ("libri", "bench") if args.source == "both" else (args.source,)
    rows = [r for s in sources_ for r in experiments.endpoint_curve(s, list(range(low, high + 1, step)), snr_db=args.snr_db,
                                                                    turn_gap_s=args.turn_gap_s, config=config)]
    heading(f"Hangover sweep at {args.snr_db:g} dB SNR")
    shown = [r for r in rows if r["hangover_ms"] % 100 == 0]
    _rows(shown, {"source": "source", "system": "system", "hangover_ms": "hangover (ms)", "turns": "turns",
                  "early_pct": "cut off early (%)", "mean_wait_ms": "mean wait (ms)", "p95_wait_ms": "p95 wait (ms)"})
    heading(f"Shortest hangover with at most {args.max_early_pct:g}% of sentences cut off early")
    picks = {s: experiments.choose_hangover([r for r in rows if r["source"] == "libri"], s, args.max_early_pct)
             for s in dict.fromkeys(r["system"] for r in rows)}
    print_table(["system", "hangover (ms)", "cut off early (%)", "mean wait (ms)", "p95 wait (ms)"],
                [[s, p["hangover_ms"], p["early_pct"], p["mean_wait_ms"], p["p95_wait_ms"]] for s, p in picks.items() if p])
    save_result("endpoint", {"rows": rows, "picks": picks, "max_early_pct": args.max_early_pct, "snr_db": args.snr_db,
                             "turn_gap_s": args.turn_gap_s})
    if args.source == "both":
        print("plot:", short_path(plots.endpoint(rows)))


def run_faults(args) -> None:
    from p03_endpointer.vad import experiments, faults

    names = faults.AUDIO_FAULTS if args.inject == "all" else [n for n in ("none", args.inject) if n in faults.AUDIO_FAULTS]
    rows = experiments.score_faults(list(dict.fromkeys(names)), args.snrs)
    heading("Break it: every fault on the same test clips")
    _rows(rows, {"snr_db": "SNR (dB)", "fault": "fault", "f1": "F1", "far": "FAR", "miss": "miss", "segments": "segments",
                 "words": "true words", "mid_word_ends_pct": "ended mid-word (%)", "false_triggers_per_min": "false triggers/min",
                 "missed_words_pct": "words missed (%)"})
    for name in dict.fromkeys(names):
        print(f"  {name:<16} {faults.FAULTS[name]}")
    bug = experiments.snr_bug_rows()
    heading("snr-power-bug: ask for an SNR, measure what you got")
    _rows(bug, {"asked_db": "asked (dB)", "correct_db": "correct formula (dB)", "bug_db": "with the bug (dB)"})
    save_result("faults", {"rows": rows, "snr_bug": bug})


def run_speed(args) -> None:
    from p03_endpointer.vad import experiments

    rows = [experiments.speed(ms, args.seconds) for ms in args.chunk_ms]
    heading("Compute per chunk (this machine was shared with other jobs)")
    _rows(rows, {"chunk_ms": "chunk (ms)", "chunks": "chunks", "median_us": "median (us)", "p99_us": "p99 (us)", "max_us": "max (us)"})
    for r in rows:
        print(f"real-time factor at {r['chunk_ms']} ms: {r['rtf']:.4f}")
    save_result("speed", rows)


# ---------------------------------------------------------------- crowd and cuts
def run_crowd(_args) -> None:
    from p03_endpointer import plots
    from p03_endpointer.crowd import classifier

    model, rows = classifier.load_model(), classifier.evaluate((0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0))
    heading("Class means of the five features (fitted on dev audio)")
    print_table(["class", *model["features"]], [[k, *v["mean"]] for k, v in model["classes"].items()])
    heading("Held-out audio called crowd, by true class (%)")
    _rows(rows, {"margin": "margin", "clapping": "clapping", "laughing": "laughing", "speech": "speech (wrong)"})
    print("plot:", short_path(plots.crowd_margins(rows)))
    save_result("crowd", {"means": {k: v["mean"] for k, v in model["classes"].items()}, "features": model["features"], "rows": rows})


def show_config(args):
    from p03_endpointer.cut.liveshow import ShowConfig

    return ShowConfig(args.minutes, args.snr_db, tuple(args.crowd_level_db), "test", args.seed)


def run_liveshow(args) -> None:
    from p03_endpointer.cut.liveshow import build_show

    show = build_show(show_config(args), args.force)
    heading("A synthetic live show")
    print("file:", show.path)
    minutes = [np.mean(show.labels == k) * len(show.labels) / FRAMES_PER_S / 60 for k in range(3)]
    print_table(["quiet (min)", "speech (min)", "crowd only (min)"], [minutes])


CUT_COLUMNS = {"system": "system", "removed_min": "removed (min)", "lost_speech_ms_per_min": "speech cut (ms/min)",
               "damaged_stretches": "damaged", "dead_air_found_pct": "dead air found (%)", "crowd_found_pct": "crowd found (%)",
               "claps_found_pct": "claps (%)", "laughs_found_pct": "laughs (%)"}


def print_cut_table(rows: dict[str, dict]) -> None:
    _rows([{"system": name, **facts} for name, facts in rows.items()], CUT_COLUMNS)


def run_cut_compare(_args) -> None:
    from p03_endpointer.cut import score

    r = score.compare_over_shows()
    heading(f"The customer's numbers: mean of {len(r['seeds'])} synthetic 10-minute shows")
    print_cut_table(r["mean"])
    print("'damaged' counts speech stretches that lost 50 ms or more, out of about "
          f"{r['mean']['ours']['speech_stretches']:.0f} per show")
    print(f"cut time given the right name, dead air or crowd: {r['mean']['ours']['right_name_pct']:.1f}% (ours)")
    heading("Our cutter, show by show")
    print_table(["seed", "removed (min)", "speech cut (ms/min)", "dead air found (%)"],
                [[seed, s["ours"]["removed_min"], s["ours"]["lost_speech_ms_per_min"], s["ours"]["dead_air_found_pct"]]
                 for seed, s in zip(r["seeds"], r["shows"])])
    save_result("cuts", r)


def cutter_settings(args):
    """Tuned defaults for the chosen system, changed by any knob on the command line."""
    from p03_endpointer.cut import score
    from p03_endpointer.cut.cutter import CutConfig

    name = {"energy": "ours", "webrtc": "WebRTC mode 3", "silero": "Silero + our crowd step"}[args.system]
    config, vad = score.tuned(name)
    given = {f.name: getattr(args, f.name) for f in fields(CutConfig) if getattr(args, f.name, None) is not None}
    config = replace(config, use_crowd=not args.no_crowd, **given)
    return config, replace(vad, **{f.name: getattr(args, f.name) for f in fields(VadConfig)
                                   if getattr(args, f.name, None) is not None and f.name != "hangover_ms"})


def run_cut(args) -> None:
    from p03_endpointer.cut import cutter, labels, score
    from p03_endpointer.cut.liveshow import build_show

    show = None if args.input else build_show(show_config(args))
    x = load_16k(args.input) if args.input else show.audio
    config, vad = cutter_settings(args)
    cuts = cutter.find_cuts(x, args.system, config, vad)
    minutes = len(x) / SAMPLE_RATE_HZ / 60
    heading(f"Cuts found by {args.system} in {args.input or show.path.name}")
    print_table(["start (s)", "end (s)", "length (s)", "label"], [[c.start_s, c.end_s, c.end_s - c.start_s, c.label] for c in cuts[:12]])
    if len(cuts) > 12:
        print(f"... and {len(cuts) - 12} more")
    kv("recording", minutes, "min")
    kv("removed", sum(c.end_s - c.start_s for c in cuts) / 60, "min")
    if show:
        print_cut_table({args.system: score.score_cuts(cuts, show, config)})
    if args.export_cuts:
        print("Audacity label track:", short_path(labels.write_labels(args.export_cuts, cuts)))
    if args.render:
        print("edited audio:", short_path(write_wav(args.render, cutter.render(x, cuts), SAMPLE_RATE_HZ)))


# ---------------------------------------------------------------- pitch
def run_pitch(args) -> None:
    from p03_endpointer import LABEL_HOP, plots
    from p03_endpointer.pitch import eval_pitch, yin

    methods = eval_pitch.METHODS if args.method == "all" else (args.method,)
    synth = [{"method": m, "noise": "clean" if s is None else f"{s:g} dB", **eval_pitch.synthetic(m, s, args.yin_threshold, args.median)}
             for m in methods for s in (None, args.snr_db)]
    columns = {"frames": "frames", "median_err_pct": "median error (%)", "gross_err_pct": "gross error (%)",
               "octave_down_pct": "octave down (%)", "octave_up_pct": "octave up (%)"}
    heading("Synthetic tones, 80 to 400 Hz, exact pitch known")
    _rows(synth, {"method": "method", "noise": "noise", **columns})
    libri = {m: eval_pitch.librispeech(m, args.yin_threshold, args.median) for m in methods}
    heading("Five LibriSpeech sentences against librosa pyin, frames both call voiced")
    _rows([{"method": m, **r} for m, rows in libri.items() for r in rows], {"method": "method", "utterance": "utterance", **columns})
    path = eval_pitch.pitch_utterances()[0]
    x, _ = load_audio(path)
    saved = np.load(eval_pitch.PYIN_DIR / f"{path.stem}.npz")
    flat = eval_pitch.pitch_of(x, "autocorr-flat", args.yin_threshold, 1)
    ours, voiced = yin.track(x, SAMPLE_RATE_HZ, LABEL_HOP, args.yin_threshold, args.median)
    n = min(len(flat), len(saved["f0"]), 6 * FRAMES_PER_S)
    masked = lambda f0: np.where(voiced[:n], f0[:n], np.nan)
    print("plot:", short_path(plots.pitch_track(np.arange(n) / FRAMES_PER_S, {
        "librosa pyin": np.where(saved["voiced"][:n], saved["f0"][:n], np.nan), "naive autocorrelation": masked(flat), "our YIN": masked(ours)})))
    save_result("pitch", {"synthetic": synth, "librispeech": libri})


def run_tuner(args) -> int:
    from p03_endpointer import live
    from p03_endpointer.pitch.tuner import Tuner

    if args.mic:
        return live.run_tuner(args.seconds, args.chunk_ms)
    t = np.arange(int(args.seconds * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ
    x = load_16k(args.input) if args.input else 0.3 * np.sin(2 * np.pi * args.tone_hz * t)
    tuner, chunk, readings = Tuner(), SAMPLE_RATE_HZ * args.chunk_ms // 1000, []
    for i in range(0, len(x) - chunk + 1, chunk):
        reading = tuner.process(x[i:i + chunk])
        if reading:
            readings.append({"time_s": (i + chunk) / SAMPLE_RATE_HZ, **reading})
    heading(f"Tuner: {args.input or f'{args.tone_hz:g} Hz test tone'}")
    _rows(readings[::max(1, len(readings) // 8)], {"time_s": "time (s)", "note": "note", "cents": "cents", "freq_hz": "Hz",
                                                    "compute_ms": "compute (ms)"})
    if readings:
        print(f"median compute {np.median([r['compute_ms'] for r in readings]):.2f} ms per {args.chunk_ms} ms chunk")
    return 0


# ---------------------------------------------------------------- the owner's own voice
def run_live(args) -> int:
    from p03_endpointer import live
    return live.run_vad(args.seconds, args.chunk_ms, vad_config(args))


def run_record(args) -> int:
    """Personal data: recordings stay in ./data, which git ignores."""
    path = args.out or OWN_VOICE_DIR / f"{args.place}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"recording {args.seconds:.0f} s from the microphone, speak now ...")
    if not player.record(path, args.seconds, SAMPLE_RATE_HZ):
        print("recording failed: arecord or the microphone is not available")
        return 1
    print("wrote", path)
    print("Next: open it in Audacity, select each stretch of speech, press Ctrl+B, type 'speech'.")
    print(f"Then File > Export Other > Export Labels, and save it as {path.with_suffix('.txt')}")
    return 0


def run_check_own(args) -> int:
    """Score the detector on a hand-labelled recording."""
    from p03_endpointer.cut.labels import read_labels
    from p03_endpointer.vad.eval import frame_metrics

    pairs = [(args.input, args.labels or args.input.with_suffix(".txt"))] if args.input else [
        (p, p.with_suffix(".txt")) for p in sorted(OWN_VOICE_DIR.glob("*.wav"))]
    pairs = [(wav, txt) for wav, txt in pairs if wav.exists() and txt.exists()]
    if not pairs:
        print("NOT RUN: no hand-labelled recordings yet.")
        print("Record one with: ./vl -m p03_endpointer record --place kitchen --seconds 40")
        return 0
    rows = []
    for wav, txt in pairs:
        x = load_16k(wav)
        guess, truth = EnergyVAD(config=vad_config(args)).label(x), np.zeros(len(x) // 160, dtype=bool)
        for c in read_labels(txt):
            truth[round(c.start_s * FRAMES_PER_S):round(c.end_s * FRAMES_PER_S)] = True
        rows.append([wav.stem, len(x) / SAMPLE_RATE_HZ, *frame_metrics(truth, guess).values()])
    print_table(["recording", "seconds", "precision", "recall", "F1", "FAR", "miss"], rows)
    return 0


def run_report(_args) -> None:
    from p03_endpointer import report
    print("wrote", short_path(report.write_report()))


def run_deck_data(args) -> None:
    from p03_endpointer import deck_data
    print("wrote", deck_data.write_deck_data(args.out))


def run_demo(args) -> int:
    from p03_endpointer import demo
    return demo.run_demo(args)
