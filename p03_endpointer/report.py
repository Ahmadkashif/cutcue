"""Build REPORT.md from the saved results.

What it is: a page of tables where every number is read from
outputs/results/*.json, so the text cannot drift from the runs.

Why it exists in a voice agent: a customer reads the report, not the code.
"""
from __future__ import annotations

from pathlib import Path

from p03_endpointer import PACKAGE_DIR
from p03_endpointer.commands import load_result
from p03_endpointer.vad.energy_vad import AGENT_PROFILE, VadConfig
from p03_endpointer.vad.experiments import SYSTEM_NAMES
from p03_endpointer.vad.faults import FAULTS

REPORT_FILE = PACKAGE_DIR / "REPORT.md"


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


def picture(name: str, alt: str) -> str:
    return f"![{alt}](outputs/{name}.png)"


def cuts_section() -> str:
    r = load_result("cuts")
    rows = [[name, f"{m['removed_min']:.2f}", f"{m['lost_speech_ms_per_min']:.0f}", f"{m['damaged_stretches']:.1f}",
             f"{m['dead_air_found_pct']:.0f}", f"{m['claps_found_pct']:.0f}", f"{m['laughs_found_pct']:.0f}"]
            for name, m in r["mean"].items()]
    return f"""## 1. The customer's numbers

Mean of {len(r['seeds'])} synthetic 10-minute live shows. The shows are mixes of public recordings, not a real podcast.
Every system's padding, hangover and crowd settings were chosen the same way, on four other shows with other speakers.

{table(["system", "minutes removed", "speech cut (ms per min)", "speech stretches that lost 50 ms or more", "dead air found (%)", "claps found (%)", "laughs found (%)"], rows)}

An editor who can install a neural detector should use Silero with our crowd step or on its own, whichever row above
suits them. Our detector needs no model and no GPU, and it is the one you can read and explain line by line.

{picture("cut_timeline", "Cuts by each system on the first 150 seconds of one show")}

The brief quotes "15-25 hours" to edit a 90-minute show. That is an unsourced claim, and nothing here measures editing time."""


def compare_section() -> str:
    parts = []
    for subset, title in (("noise", "Speech in background noise (the clean SNR target)"), ("crowd", "The same, with clapping and laughing added")):
        r = load_result(f"compare_{subset}")
        rows = [[f"{v['snr_db']:g}", SYSTEM_NAMES[v["system"]], *(f"{v[k]:.3f}" for k in ("f1", "far", "miss")),
                 *(f"{v[k]:.1f}" for k in ("missed_words_pct", "mid_word_ends_pct", "false_triggers_per_min"))] for v in r["rows"]]
        roc = [[k, *(f"{v[s][m]:.3f}" for s in ("ours", "silero") for m in ("auc", "eer"))] for k, v in r["roc"].items()]
        parts.append(f"### {title}\n\n" + table(["SNR (dB)", "system", "F1", "FAR", "miss", "words missed (%)", "ended mid-word (%)",
                     "false triggers per min"], rows) + "\n\n" + table(["SNR (dB)", "ours: ROC area", "ours: EER", "Silero: ROC area",
                     "Silero: EER"], roc) + "\n\n" + picture(f"roc_{subset}", f"ROC curves on the {subset} subset"))
    return """## 2. Our detector against WebRTC and Silero

Test split only: speakers, crowd clips and noise passages that no setting was chosen on. Every system gets the same
smoothing (100 ms hangover, 50 ms minimum speech). FAR is the share of non-speech frames called speech. Silero decides
once per 32 ms, and that decision is spread over the 10 ms label grid.

""" + "\n\n".join(parts)


def stats_section() -> str:
    rows = [[f"{r['snr_db']:g}", f"{r['overlap']:.2f}", f"{r['bayes_threshold']:.1f}", f"{r['bayes_error']:.3f}",
             f"{r['best_threshold']:.1f}", f"{r['best_error']:.3f}"] for r in load_result("stats_energy")]
    return f"""## 3. Why it gets harder as noise rises

Each frame's level above the tracked noise floor, fitted with one bell curve for speech and one for everything else.

{table(["SNR (dB)", "overlap of the curves", "Bayes threshold (dB)", "its error", "best threshold by search (dB)", "its error"], rows)}

{picture("hist_energy", "Histograms of frame level for speech and non-speech at four SNRs")}"""


def endpoint_section() -> str:
    r = load_result("endpoint")
    rows = [[s, f"{p['hangover_ms']}", f"{p['early_pct']:.1f}", f"{p['mean_wait_ms']:.0f}", f"{p['p95_wait_ms']:.0f}"] if p else [s, "none", "", "", ""]
            for s, p in r["picks"].items()]
    return f"""## 4. When has the caller finished?

The shortest hangover that cuts off at most {r['max_early_pct']:g}% of 60 read LibriSpeech sentences at {r['snr_db']:g} dB SNR.
Any end declared inside a sentence counts as a cut-off. The audio holds 3 s of quiet after each sentence, so no wait
can read longer than 3,000 ms. Read sentences are not phone calls, so treat this as a method, not a setting.

{table(["system", "hangover (ms)", "cut off early (%)", "mean wait (ms)", "p95 wait (ms)"], rows)}

"ours" uses the settings tuned for endpointing: {_knobs(AGENT_PROFILE)}. "ours-frame" uses the settings tuned for frame F1.

{picture("endpoint_curve", "Early cut-offs against mean wait for each system")}"""


def _knobs(c: VadConfig) -> str:
    return f"start at +{c.onset_db:g} dB, continue at +{c.offset_db:g} dB"


def faults_section() -> str:
    r = load_result("faults")
    rows = [[f"{v['snr_db']:g}", v["fault"], f"{v['f1']:.2f}", f"{v['far']:.2f}", f"{v['miss']:.2f}", f"{v['mid_word_ends_pct']:.1f}",
             f"{v['missed_words_pct']:.1f}"] for v in r["rows"]]
    bug = ", ".join(f"{b['asked_db']:g} gives {b['bug_db']:.1f}" for b in r["snr_bug"])
    return f"""## 5. Break it

{table(["SNR (dB)", "fault", "F1", "FAR", "miss", "ended mid-word (%)", "words missed (%)"], rows)}

""" + "\n".join(f"- `{k}`: {v}" for k, v in FAULTS.items() if k != "none") + f"\n\nWith `snr-power-bug`, asking for an SNR in dB: {bug}."


def crowd_section() -> str:
    rows = [[f"{r['margin']:g}", *(f"{r[k]:.1f}" for k in ("clapping", "laughing", "speech"))] for r in load_result("crowd")["rows"]]
    return f"""## 6. Clapping and laughing

Share of held-out half-second windows called crowd. Clapping is easy. Laughter is not: it has pitch and rhythm, like
speech, and any margin that catches most of it also eats speech.

{table(["margin", "clapping (%)", "laughing (%)", "speech, wrongly (%)"], rows)}

{picture("crowd_margins", "Crowd recognition against the margin")}"""


def pitch_section() -> str:
    r = load_result("pitch")
    synth = [["tones, " + v["noise"], v["method"], f"{v['median_err_pct']:.3f}", f"{v['gross_err_pct']:.2f}"] for v in r["synthetic"]]
    speech = [["five sentences vs pyin", m, f"{rows[-1]['median_err_pct']:.3f}", f"{rows[-1]['gross_err_pct']:.2f}"] for m, rows in r["librispeech"].items()]
    return f"""## 7. Pitch

Gross error means more than 20% away from the reference.

{table(["audio", "method", "median error (%)", "gross error (%)"], synth + speech)}

{picture("pitch_track", "Pitch of one sentence from three methods")}"""


def speed_section() -> str:
    rows = [[r["chunk_ms"], f"{r['median_us']:.0f}", f"{r['p99_us']:.0f}", f"{r['rtf']:.4f}"] for r in load_result("speed")]
    return f"""## 8. Speed

One core of a laptop CPU. The machine was shared with other jobs, so read the medians.

{table(["chunk (ms)", "median (us)", "p99 (us)", "real-time factor"], rows)}"""


LIMITS = """## 9. What this does not show

- No real podcast and no real phone call was used. The owner's own recordings (`record`, `check-own`) have not been made, so that check is **not run**.
- The Audacity label file is tested against the documented format. It has not been opened in Audacity.
- There are only six background noise recordings. Dev and test use different halves of the same files.
- LibriSpeech is read speech, and FSDD is ten isolated digits. Neither is conversation."""


def write_report() -> Path:
    sections = [cuts_section, compare_section, stats_section, endpoint_section, faults_section, crowd_section, pitch_section, speed_section]
    intro = ("# P3 Endpointer (Cutcue): results\n\nGenerated by `./vl -m p03_endpointer report` from `outputs/results/*.json`. "
             "Regenerate everything with `./vl -m p03_endpointer all`.")
    REPORT_FILE.write_text("\n\n".join([intro, *(s() for s in sections), LIMITS]) + "\n")
    return REPORT_FILE
