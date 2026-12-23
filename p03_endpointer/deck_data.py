"""Real measurements for the deck's sliders, written as one JavaScript file.

What it is: levels of one real sentence, histograms, ROC points, cut lists and
one pitch frame, all taken from the same code and saved results as the report.
The audio it writes is LibriSpeech speech with Speech Commands background noise
(both CC BY 4.0). No ESC-50 audio is written.

Why it exists in a voice agent: a slider teaches only if the data behind it is
real.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from p01_phoneline.io import load_audio, write_wav
from p03_endpointer import BACKGROUND, CROWD, FRAMES_PER_S, LABEL_HOP, SAMPLE_RATE_HZ, SPEECH, sources
from p03_endpointer.commands import load_result
from p03_endpointer.mixing import mean_power, noise_gain, scale_to_rms_dbfs, shared_peak_scale
from p03_endpointer.vad import bench
from p03_endpointer.vad.energy_vad import EnergyVAD
from p03_endpointer.vad.state_machine import runs

LEAD_S, TAIL_S = 1.5, 1.5
FINE_HOP = 16                    # 1 ms of samples, so a slider can rebuild any frame size
JUMP_DB = 15.0                   # someone turns a fan on halfway
SCATTER_POINTS = 120
TIMELINE_S = 150


def _sentence() -> tuple[np.ndarray, np.ndarray, str]:
    """(speech with silence around it, background noise of the same length, source name)"""
    path = sources.libri_files(sources.libri_speakers("test")[0])[1]
    voice = scale_to_rms_dbfs(sources.load_sentence(path)[:6 * SAMPLE_RATE_HZ], -26.0)
    clean = np.concatenate([np.zeros(int(LEAD_S * SAMPLE_RATE_HZ)), voice, np.zeros(int(TAIL_S * SAMPLE_RATE_HZ))])
    noise = np.resize(sources.load_noise_half(sources.noise_files()[2], "test")[0], len(clean))
    return clean, noise * noise_gain(mean_power(voice), mean_power(noise), 0.0), path.stem


def _trace(x: np.ndarray) -> dict:
    a = EnergyVAD().analyse(x)
    return {k: np.round(a[k], 3).tolist() for k in ("energy_db", "floor_db", "zcr")}


def clip_data(audio_dir: Path) -> dict:
    clean, noise, name = _sentence()
    quiet_room = noise * 10 ** (-30 / 20)
    truth = sources.active_speech(clean)
    out = {"name": name, "seconds": len(clean) / SAMPLE_RATE_HZ, "truth": np.asarray(truth, dtype=int).tolist(), "snr": {}}
    blocks = (clean + quiet_room)[:len(clean) // FINE_HOP * FINE_HOP].reshape(-1, FINE_HOP)
    out["power_1ms"] = [float(f"{v:.3g}") for v in np.mean(blocks ** 2, axis=1)]
    out["peak_10ms"] = np.round(np.abs((clean + quiet_room)[:len(clean) // 160 * 160].reshape(-1, 160)).max(axis=1), 4).tolist()
    for snr_db in bench.SNRS_DB:
        mix = clean + noise * 10 ** (-snr_db / 20)
        mix = mix * shared_peak_scale(mix)
        out["snr"][f"{snr_db:g}"] = _trace(mix)
        write_wav(audio_dir / f"mix_{snr_db:g}db.wav", mix, SAMPLE_RATE_HZ)
    write_wav(audio_dir / "clean.wav", clean, SAMPLE_RATE_HZ)
    gain = np.where(np.arange(len(clean)) < len(clean) // 2, 1.0, 10 ** (JUMP_DB / 20))
    out["jump"] = _trace(clean + noise * 10 ** (-25 / 20) * gain)
    return out


def histogram_data() -> dict:
    from p03_endpointer.vad import stats

    out = {}
    for snr_db in bench.SNRS_DB:
        speech, other = stats.collect(snr_db, "energy")
        edges = np.linspace(-6, 45, 52)
        clipped = [np.histogram(np.clip(v, -6, 45), edges, density=True)[0].round(5).tolist() for v in (speech, other)]
        out[f"{snr_db:g}"] = {"speech": clipped[0], "other": clipped[1]}
    return {"edges": edges.tolist(), "snr": out, "fits": load_result("stats_energy")}


def crowd_points() -> dict:
    from p03_endpointer.crowd import classifier

    rng, out = np.random.default_rng(0), {}
    paths = {"speech": [sources.libri_files(s)[1] for s in sources.libri_speakers("test")],
             **{k: list(sources.crowd_files("test", k)) for k in sources.CROWD_KINDS}}
    for kind, files in paths.items():
        rows = np.concatenate([classifier.crowd_features(sources.load_sentence(p) if kind == "speech" else sources.load_crowd(p))
                               for p in files])
        out[kind] = np.round(rows[rng.choice(len(rows), SCATTER_POINTS, replace=False)], 3).tolist()
    return {"features": classifier.FEATURES, "points": out}


def timeline_data() -> dict:
    from p03_endpointer.cut import score
    from p03_endpointer.cut.cutter import cut_mask
    from p03_endpointer.cut.liveshow import ShowConfig, build_show

    show, n = build_show(ShowConfig()), TIMELINE_S * FRAMES_PER_S
    spans = lambda mask: (runs(mask[:n]) / FRAMES_PER_S).round(2).tolist()
    result = score.compare_on_show(show)
    lanes = {"speech": show.labels == SPEECH, "quiet": show.labels == BACKGROUND,
             "claps": (show.labels == CROWD) & (show.crowd_kind == 1), "laughs": (show.labels == CROWD) & (show.crowd_kind == 2)}
    return {"seconds": TIMELINE_S, "truth": {k: spans(m) for k, m in lanes.items()},
            "cuts": {k: spans(cut_mask(v["cut_list"], len(show.labels))) for k, v in result.items()}}


def pitch_data() -> dict:
    """A real voiced frame where picking the tallest correlation peak lands an octave low."""
    from p03_endpointer.pitch import eval_pitch, yin

    x, _ = load_audio(eval_pitch.pitch_utterances()[0])
    naive = eval_pitch.pitch_of(x, "autocorr-flat", yin.YIN_THRESHOLD, 1)
    ours, voiced = yin.track(x, SAMPLE_RATE_HZ, LABEL_HOP)
    n = min(len(naive), len(ours))
    wrong = np.flatnonzero(voiced[:n] & (np.abs(naive[:n] / ours[:n] - 0.5) < 0.03))
    i = int(wrong[len(wrong) // 2])
    f = yin.centred_frames(x, LABEL_HOP)[i:i + 1]
    d = yin.difference(f, 320)
    window = f.shape[1] - 320
    correlation = np.array([np.dot(f[0, :window], f[0, lag:lag + window]) for lag in range(321)])
    return {"time_s": i / FRAMES_PER_S, "samples": np.round(f[0] / np.abs(f).max(), 3).tolist(),
            "correlation": np.round(correlation / correlation[0], 4).tolist(),
            "cmnd": np.round(yin.cumulative_mean_normalised(d)[0], 4).tolist(),
            "naive_hz": float(naive[i]), "yin_hz": float(ours[i]), "octave_errors": len(wrong), "voiced": int(voiced[:n].sum())}


def write_deck_data(out_dir: Path) -> Path:
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    roc = {s: load_result(f"compare_{s}") for s in ("noise", "crowd")}
    data = {"clip": clip_data(out_dir / "audio"), "hist": histogram_data(), "compare": roc, "endpoint": load_result("endpoint"),
            "crowd": {**crowd_points(), "margins": load_result("crowd")["rows"]}, "timeline": timeline_data(), "pitch": pitch_data(),
            "cuts": load_result("cuts")["mean"]}
    path = out_dir / "data.js"
    path.write_text("window.P03 = " + json.dumps(data, separators=(",", ":")) + ";\n")
    return path
