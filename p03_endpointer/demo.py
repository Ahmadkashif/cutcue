"""The guided demo: a 10-minute live show goes in, a cut list comes out.

What it is: eight short steps. Each prints what happened in plain numbers and
plays the part you should hear.

    ./vl -m p03_endpointer demo
    ./vl -m p03_endpointer demo --no-pause --no-play
    ./vl -m p03_endpointer demo --full            play the whole show, twice

Why it exists in a voice agent: the last step turns the same detector around
and points it at a phone call.
"""
from __future__ import annotations

import time

import numpy as np

from p01_phoneline.console import kv, print_table, short_path
from p01_phoneline.demo import Stepper
from p01_phoneline.io import float_to_int16, write_wav
from p03_endpointer import (BACKGROUND, CROWD, FRAMES_PER_S, LABEL_HOP, OUTPUT_DIR, SAMPLE_RATE_HZ, SHOW_DIR, SPEECH)
from p03_endpointer import commands, plots
from p03_endpointer.cut import labels as audacity, score
from p03_endpointer.cut.cutter import cut_mask, render
from p03_endpointer.cut.liveshow import Show, ShowConfig, build_show
from p03_endpointer.vad.energy_vad import EnergyVAD
from p03_endpointer.vad.state_machine import runs

EXCERPT_S = 20.0
TIMELINE_WIDTH = 75
DEMO_DIR = SHOW_DIR / "demo"          # holds ESC-50 audio, so it stays out of git


def clip(show: Show, start_s: float, end_s: float) -> np.ndarray:
    return show.audio[int(start_s * SAMPLE_RATE_HZ):int(end_s * SAMPLE_RATE_HZ)]


def save(name: str, x: np.ndarray):
    return write_wav(DEMO_DIR / f"{name}.wav", x, SAMPLE_RATE_HZ)


def timeline(marks: list[tuple[np.ndarray, str]], n: int, start: int = 0) -> str:
    """One character per slice of time: the mark that fills most of it."""
    edges = np.linspace(start, start + n, TIMELINE_WIDTH + 1).astype(int)
    line = ""
    for a, b in zip(edges, edges[1:]):
        shares = [mask[a:b].mean() for mask, _ in marks]
        line += marks[int(np.argmax(shares))][1] if max(shares) > 0 else " "
    return line


def truth_marks(show: Show) -> list[tuple[np.ndarray, str]]:
    return [(show.labels == SPEECH, "#"), (show.labels == BACKGROUND, "."),
            ((show.labels == CROWD) & (show.crowd_kind == 1), "c"), ((show.labels == CROWD) & (show.crowd_kind == 2), "l")]


def best_excerpt(removed: np.ndarray) -> float:
    """Start time of the 20 s with the most removed audio, so the edit is easy to hear."""
    width = int(EXCERPT_S * FRAMES_PER_S)
    totals = np.convolve(removed, np.ones(width), mode="valid")
    return int(np.argmax(totals)) / FRAMES_PER_S


def step_show(step: Stepper, show: Show, start_s: float) -> None:
    step.start("A 10-minute live show, with every second labelled",
               "Two hosts, dead air, clapping, laughing and a steady room hum.\n"
               "This is a synthetic mix of public recordings, not a real podcast.")
    minutes = [np.mean(show.labels == k) * len(show.labels) / FRAMES_PER_S / 60 for k in (SPEECH, BACKGROUND, CROWD)]
    kv("speech", minutes[0], "min")
    kv("quiet", minutes[1], "min")
    kv("crowd with nobody talking", minutes[2], "min")
    print("\n  # speech   . quiet   c clapping   l laughing")
    print("  " + timeline(truth_marks(show), len(show.labels)))
    step.listen(f"the raw show, 20 s from {start_s:.0f} s", save("1_raw", clip(show, start_s, start_s + EXCERPT_S)))
    step.wait()


def step_floor(step: Stepper, show: Show, vad: EnergyVAD, start_s: float) -> None:
    step.start("How loud is speech next to the room?",
               "The detector never uses a fixed level. It tracks the quiet part of the last few\n"
               "seconds (the noise floor) and compares each 20 ms frame with it.")
    a = vad.analyse(show.audio)
    margin = a["energy_db"] - a["floor_db"]
    for name, mask in (("speech", show.labels == SPEECH), ("quiet", show.labels == BACKGROUND), ("crowd", show.labels == CROWD)):
        kv(f"typical level above the floor: {name}", float(np.median(margin[mask])), "dB")
    kv("bar to start speech", vad.config.onset_db, "dB above the floor")
    kv("bar to continue speech", vad.config.offset_db, "dB above the floor")
    first, last = int(start_s * FRAMES_PER_S), int((start_s + EXCERPT_S) * FRAMES_PER_S)
    part = {k: v[first:last] for k, v in a.items()}
    picture = plots.detector_trace(clip(show, start_s, start_s + EXCERPT_S), part, (vad.config.onset_db, vad.config.offset_db),
                                   show.labels[first:last] == SPEECH, vad.label(show.audio)[first:last], "demo_trace")
    print("  picture:", short_path(picture))
    print("  Crowd noise clears the bar too. Loudness alone cannot tell applause from a host.")
    step.wait()


def step_stream(step: Stepper, show: Show, vad: EnergyVAD, start_s: float) -> None:
    step.start("The same audio, 20 ms at a time",
               "A live system gets small chunks and must answer before the next one arrives.")
    codes, chunk, times = float_to_int16(clip(show, start_s, start_s + EXCERPT_S)), SAMPLE_RATE_HZ // 50, []
    vad.reset()
    events = []
    for i in range(0, len(codes), chunk):
        begin = time.perf_counter()
        events += vad.process(codes[i:i + chunk])
        times.append(time.perf_counter() - begin)
    rows = [[e.kind, start_s + e.time_s, start_s + e.emitted_s, 1000 * (e.emitted_s - e.time_s)] for e in events + vad.flush()]
    print_table(["event", "happened at (s)", "known at (s)", "delay (ms)"], rows)
    kv("typical compute per 20 ms chunk", 1000 * float(np.median(times)), "ms (shared machine)")
    step.wait()


def step_crowd(step: Stepper, show: Show, crowd_score: np.ndarray, margin: float) -> None:
    step.start("Is it a host or the audience?",
               "Five features (hiss, its steadiness, flatness, lack of pitch, level swings) feed one\n"
               f"bell curve per class. Crowd must win by a margin of {margin:g}.")
    for value, name in ((1, "clapping"), (2, "laughing")):
        found = float(100 * np.mean(crowd_score[(show.crowd_kind == value) & (show.labels == CROWD)] > margin))
        kv(f"{name}: frames recognised", found, "%")
        spans = runs((show.crowd_kind == value) & (show.labels == CROWD))
        if len(spans):
            a, b = max(spans, key=lambda s: s[1] - s[0]) / FRAMES_PER_S
            step.listen(f"{name} from the show", save(f"4_{name}", clip(show, a, b)))
    kv("speech wrongly called crowd", float(100 * np.mean(crowd_score[show.labels == SPEECH] > margin)), "% of frames")
    print("  Laughter has pitch and rhythm, like speech. Our simple model mostly leaves it in.")
    step.wait()


def step_cuts(step: Stepper, show: Show, cuts: list) -> None:
    step.start("The cut list", "The editor imports this file in Audacity: File > Import > Labels. Nothing is cut\n"
               "until they agree.")
    path = audacity.write_labels(OUTPUT_DIR / "demo_cuts_audacity.txt", cuts)
    print("".join(path.read_text().splitlines(keepends=True)[:6]) + f"... {len(cuts)} labels in all")
    print("  file:", short_path(path))
    print("  The format is tested; the file has not been opened in Audacity here.")
    step.wait()


def step_before_after(step: Stepper, show: Show, cuts: list, start_s: float, full: bool) -> None:
    step.start("Before and after", "The same 20 seconds, then the edited version.")
    n, first = int(EXCERPT_S * FRAMES_PER_S), int(start_s * FRAMES_PER_S)
    removed = cut_mask(cuts, len(show.labels))
    print("  before  " + timeline(truth_marks(show), n, first))
    print("  cut     " + timeline([(removed, "x"), (~removed, " ")], n, first))
    edited = render(show.audio, cuts)
    part_mask = removed[first:first + n]
    part = np.concatenate([show.audio[(first + a) * LABEL_HOP:(first + b) * LABEL_HOP] for a, b in runs(~part_mask)])
    kv("whole show before", len(show.audio) / SAMPLE_RATE_HZ / 60, "min")
    kv("whole show after", len(edited) / SAMPLE_RATE_HZ / 60, "min")
    before, after = clip(show, start_s, start_s + EXCERPT_S), part
    if full:
        before, after = show.audio, edited
    step.listen("before", save("6_before", before))
    step.listen("after", save("6_after", after))
    step.wait()


def step_result(step: Stepper, results: dict) -> None:
    step.start("The numbers an editor cares about", "Every system had its padding tuned the same way, on other shows.")
    commands.print_cut_table(results)
    ours, silero = results["ours"], results["Silero"]
    print(f"\n  Ours removed {ours['removed_min']:.2f} of 10 minutes and cut {ours['lost_speech_ms_per_min']:.0f} ms of speech per minute.")
    print(f"  Silero removed {silero['removed_min']:.2f} minutes and cut {silero['lost_speech_ms_per_min']:.0f} ms per minute.")
    step.wait()


def step_agent(step: Stepper) -> None:
    step.start("The same detector on a phone call", "An editor hates a lost word. A caller hates being cut off, and also hates waiting.")
    try:
        picks = commands.load_result("endpoint")
    except FileNotFoundError:
        print("  Run ./vl -m p03_endpointer endpoint first to see the measured trade-off.")
        return
    pick = picks["picks"]["ours"]
    if pick:
        print(f"  Waiting {pick['hangover_ms']} ms of silence cuts off {pick['early_pct']:.1f}% of read sentences")
        print(f"  and makes the caller wait {pick['mean_wait_ms']:.0f} ms on average (from the endpoint command).")
    print("  Same code, different costs, different settings.")


def run_demo(args) -> int:
    step = Stepper(pause=not args.no_pause, play=not args.no_play, total=8)
    print("An editor's problem, paraphrased: a 90-minute live show takes days to edit")
    print("because of dead air and crowd noise. Building the show (cached after the first run) ...")
    show = build_show(ShowConfig(seed=args.seed))
    signals = score.show_signals(show)
    config, vad_config = score.tuned("ours")
    results = score.compare_on_show(show)
    cuts = results["ours"]["cut_list"]
    vad = EnergyVAD(config=vad_config, hangover_ms=config.hangover_ms)
    start_s = best_excerpt(cut_mask(cuts, len(show.labels)))
    step_show(step, show, start_s)
    step_floor(step, show, vad, start_s)
    step_stream(step, show, vad, start_s)
    step_crowd(step, show, signals["crowd"], config.crowd_margin)
    step_cuts(step, show, cuts)
    step_before_after(step, show, cuts, start_s, args.full)
    step_result(step, results)
    step_agent(step)
    plots.cut_timeline(show, {name: results[name]["cut_list"] for name in ("ours", "WebRTC mode 3", "Silero")}, 0, 150)
    commands.save_result("demo", {name: {k: v for k, v in r.items() if k != "cut_list"} for name, r in results.items()})
    return 0
