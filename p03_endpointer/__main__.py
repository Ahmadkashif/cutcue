"""Command line for P3 Endpointer (Cutcue).

    ./vl -m p03_endpointer demo            the guided demo
    ./vl -m p03_endpointer cut --input show.wav --export-cuts cuts.txt
    ./vl -m p03_endpointer <subcommand> -h

Every knob of the detector and the cutter is a flag here.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
from pathlib import Path

from p03_endpointer import DEFAULT_SEED, MAX_WORKERS, OUTPUT_DIR, PACKAGE_DIR
from p03_endpointer import commands as c

DEFAULT_CLIP = "noise-test-002-snr10"
SYSTEMS = ("ours", "webrtc", "silero", "silero-tuned")
FAULT_NAMES = ("none", "fixed-threshold", "no-hysteresis", "no-hangover", "gain-jump", "dc-offset", "babble", "wrong-rate",
               "snr-power-bug")

# Everything the deck shows. `all` runs these and saves each printout to outputs/<name>.txt.
ALL_RUNS = [
    ("bench", ["bench"]), ("tune", ["tune"]), ("stats_energy", ["stats"]), ("stats_zcr", ["stats", "--feature", "zcr"]),
    ("vad", ["vad"]), ("compare", ["compare"]), ("compare_raw", ["compare", "--subset", "noise", "--smoothing", "raw"]),
    ("endpoint", ["endpoint"]), ("faults", ["faults"]), ("crowd", ["crowd"]), ("cut_compare", ["cut-compare"]),
    ("cut", ["cut", "--export-cuts", "p03_endpointer/outputs/cuts_audacity.txt"]), ("pitch", ["pitch"]), ("tuner", ["tuner"]),
    ("check_own", ["check-own"]), ("speed", ["speed"]), ("demo", ["demo", "--no-pause", "--no-play"]), ("report", ["report"]),
]


def add_vad_knobs(p: argparse.ArgumentParser, profile: str | None = "frame") -> None:
    """Unset knobs keep the tuned value of the profile."""
    g = p.add_argument_group("detector knobs")
    if profile:
        g.add_argument("--profile", choices=("frame", "agent"), default=profile, help="tuned for frame F1, or for endpointing")
    g.add_argument("--frame-ms", type=int)
    g.add_argument("--hop-ms", type=int, choices=(10,), help="fixed at 10: the label grid")
    g.add_argument("--floor-method", choices=("percentile", "ema"))
    g.add_argument("--floor-window-s", type=float)
    g.add_argument("--floor-percentile", type=float)
    g.add_argument("--onset-db", type=float, help="dB above the noise floor to start")
    g.add_argument("--offset-db", type=float, help="dB above the noise floor to continue")
    g.add_argument("--zcr-max", type=float, help="a start needs one frame with a crossing rate below this")
    g.add_argument("--hangover-ms", type=int, help="silence to wait for before ending speech")
    g.add_argument("--min-speech-ms", type=int)


def add_show_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--minutes", type=float, default=10.0)
    p.add_argument("--snr-db", type=float, default=20.0)
    p.add_argument("--crowd-level-db", type=float, nargs=2, default=(-6.0, 3.0), metavar=("LOW", "HIGH"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)


def add_benchmark_commands(sub) -> None:
    p = sub.add_parser("bench", help="build the noisy benchmark")
    p.add_argument("--n-test", type=int, default=50)
    p.add_argument("--n-dev", type=int, default=20)
    p.add_argument("--snrs", type=lambda s: [float(v) for v in s.split(",")], default=[20, 10, 5, 0])
    p.add_argument("--subset", choices=("noise", "crowd", "both"), default="both")
    p.add_argument("--gap-min-s", type=float, default=0.2)
    p.add_argument("--gap-max-s", type=float, default=2.0)
    p.add_argument("--crowd-level-db", type=float, nargs=2, default=(-6.0, 3.0), metavar=("LOW", "HIGH"))
    p.add_argument("--crowd-overlap", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--force", action="store_true", help="rebuild even if it exists")
    p.set_defaults(run=c.run_bench)
    p = sub.add_parser("listen", help="play one benchmark clip and print its labels")
    p.add_argument("--clip", default=DEFAULT_CLIP)
    p.add_argument("--no-play", action="store_true")
    p.set_defaults(run=c.run_listen)
    p = sub.add_parser("stats", help="histograms, Gaussian fits and the Bayes threshold")
    p.add_argument("--feature", choices=("energy", "level", "zcr"), default="energy", help="energy = dB above the floor; level = raw dBFS")
    p.add_argument("--prior", type=float, help="assumed share of speech (default: the real share)")
    p.set_defaults(run=c.run_stats)
    p = sub.add_parser("tune", help="choose settings on the dev split")
    parts = ("frame", "agent", "baselines", "cutter")
    p.add_argument("--only", nargs="+", choices=parts, default=parts, help="tune these parts, keep the rest as saved")
    p.add_argument("--workers", type=int, default=MAX_WORKERS, help="processes to run side by side")
    p.set_defaults(run=c.run_tune)


def add_detector_commands(sub) -> None:
    p = sub.add_parser("vad", help="run our detector on one file and print its events")
    p.add_argument("--input", type=Path)
    p.add_argument("--clip", default=DEFAULT_CLIP)
    p.add_argument("--chunk-ms", type=int, default=20)
    p.add_argument("--inject", choices=[f for f in FAULT_NAMES if f != "snr-power-bug"], default="none")
    add_vad_knobs(p)
    p.set_defaults(run=c.run_vad)
    p = sub.add_parser("compare", help="our VAD against WebRTC and Silero")
    p.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    p.add_argument("--subset", choices=("noise", "crowd", "both"), default="both")
    p.add_argument("--smoothing", choices=("shared", "raw"), default="shared")
    add_vad_knobs(p)
    p.set_defaults(run=c.run_compare)
    p = sub.add_parser("endpoint", help="hangover against early cut-offs")
    p.add_argument("--hangovers", default="100:1000:50", help="low:high:step in ms")
    p.add_argument("--turn-gap-s", type=float, default=1.0, help="digits only: shorter gaps are pauses inside a turn")
    p.add_argument("--source", choices=("bench", "libri", "both"), default="both")
    p.add_argument("--snr-db", type=float, default=20.0, choices=(20.0, 10.0, 5.0, 0.0))
    p.add_argument("--max-early-pct", type=float, default=5.0)
    add_vad_knobs(p, None)
    p.set_defaults(run=c.run_endpoint)
    p = sub.add_parser("faults", help="score every injected fault")
    p.add_argument("--inject", choices=("all", *FAULT_NAMES), default="all")
    p.add_argument("--snrs", type=lambda s: [float(v) for v in s.split(",")], default=[20, 5])
    p.set_defaults(run=c.run_faults)
    p = sub.add_parser("speed", help="compute time per chunk")
    p.add_argument("--chunk-ms", type=int, nargs="+", default=[10, 20, 100])
    p.add_argument("--seconds", type=float, default=60.0)
    p.set_defaults(run=c.run_speed)
    p = sub.add_parser("live", help="microphone to events")
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--chunk-ms", type=int, default=20)
    add_vad_knobs(p, "agent")
    p.set_defaults(run=c.run_live)


def add_customer_commands(sub) -> None:
    sub.add_parser("crowd", help="how well clapping and laughing are recognised").set_defaults(run=c.run_crowd)
    p = sub.add_parser("liveshow", help="build the synthetic live show")
    add_show_flags(p)
    p.add_argument("--force", action="store_true")
    p.set_defaults(run=c.run_liveshow)
    p = sub.add_parser("cut", help="find the cuts in a recording")
    p.add_argument("--input", type=Path, help="a WAV or FLAC file (default: the synthetic show)")
    add_show_flags(p)
    p.add_argument("--export-cuts", type=Path, help="write an Audacity label track")
    p.add_argument("--render", type=Path, help="write the edited audio")
    p.add_argument("--system", choices=("energy", "webrtc", "silero"), default="energy")
    p.add_argument("--min-dead-air-s", type=float)
    p.add_argument("--keep-pause-s", type=float)
    p.add_argument("--pad-ms", type=int)
    p.add_argument("--crowd-margin", type=float)
    p.add_argument("--room-margin-db", type=float, help="how much louder than the room a cut must be to be named crowd")
    p.add_argument("--min-crowd-s", type=float)
    p.add_argument("--no-crowd", action="store_true", help="switch the crowd step off")
    add_vad_knobs(p, None)
    p.set_defaults(run=c.run_cut)
    sub.add_parser("cut-compare", help="the customer's numbers over five test shows").set_defaults(run=c.run_cut_compare)


def add_pitch_and_voice_commands(sub) -> None:
    p = sub.add_parser("pitch", help="pitch error on known tones and on speech")
    p.add_argument("--method", choices=("all", "autocorr-flat", "autocorr", "yin"), default="all")
    p.add_argument("--yin-threshold", type=float, default=0.15)
    p.add_argument("--median", type=int, default=5, help="median filter width in frames; 1 = off")
    p.add_argument("--snr-db", type=float, default=10.0)
    p.set_defaults(run=c.run_pitch)
    p = sub.add_parser("tuner", help="note and cents")
    p.add_argument("--input", type=Path)
    p.add_argument("--tone-hz", type=float, default=440.0)
    p.add_argument("--mic", action="store_true")
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--chunk-ms", type=int, default=20)
    p.set_defaults(run=c.run_tuner)
    p = sub.add_parser("record", help="record your own voice (stays in ./data, never committed)")
    p.add_argument("--place", default="quiet_room")
    p.add_argument("--seconds", type=float, default=40.0)
    p.add_argument("--out", type=Path)
    p.set_defaults(run=c.run_record)
    p = sub.add_parser("check-own", help="score hand-labelled recordings of your own")
    p.add_argument("--input", type=Path)
    p.add_argument("--labels", type=Path)
    add_vad_knobs(p)
    p.set_defaults(run=c.run_check_own)


class Tee:
    """Write to the terminal and to a log. The log is public, so it gets paths relative to this repo."""

    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, text: str) -> int:
        self.terminal.write(text)
        self.log.write(text.replace(f"{PACKAGE_DIR.parent}/", ""))
        return len(text)

    def flush(self) -> None:
        self.terminal.flush()
        self.log.flush()


def run_all(args) -> None:
    for name, argv in ALL_RUNS:
        if args.only and name not in args.only:
            continue
        with open(OUTPUT_DIR / f"{name}.txt", "w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
            print("$ ./vl -m p03_endpointer " + " ".join(argv))
            if name == "speed":
                print(f"load average before the run: {os.getloadavg()[0]:.1f}")
            main(argv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="./vl -m p03_endpointer", description="Find speech, dead air and crowd noise.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="the guided customer demo")
    p.add_argument("--no-pause", action="store_true")
    p.add_argument("--no-play", action="store_true")
    p.add_argument("--full", action="store_true", help="play the whole show before and after")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.set_defaults(run=c.run_demo)
    add_benchmark_commands(sub)
    add_detector_commands(sub)
    add_customer_commands(sub)
    add_pitch_and_voice_commands(sub)
    sub.add_parser("report", help="rebuild REPORT.md from saved results").set_defaults(run=c.run_report)
    p = sub.add_parser("deck-data", help="write the data and audio behind the deck's sliders")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=c.run_deck_data)
    p = sub.add_parser("all", help="run everything the deck shows and save the printouts")
    p.add_argument("--only", nargs="*")
    p.set_defaults(run=run_all)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return args.run(args) or 0


if __name__ == "__main__":
    sys.exit(main())
