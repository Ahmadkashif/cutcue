"""The noisy benchmark: conversations whose labels are exact by construction.

What it is: each clip is 10 to 20 s of spoken digits separated by random gaps,
mixed with background noise at an exact SNR. The "crowd" subset also puts
clapping or laughing into some gaps. We placed every sound, so we know where
speech starts and stops to the sample.

Why it exists in a voice agent: hand labels are slow and disagree with each
other by tens of milliseconds, which is the size of the delays we measure.

P4 reads this data through load_manifest(). The format is in PLAN.md section d.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from p01_phoneline.io import write_wav
from p03_endpointer import (BACKGROUND, BENCH_DIR, CROWD, DEFAULT_SEED, LABEL_HOP, MAX_WORKERS,
                            SAMPLE_RATE_HZ, SPEECH, sources)
from p03_endpointer.mixing import mean_power, measured_snr_db, noise_gain, scale_to_rms_dbfs, shared_peak_scale

SNRS_DB = (20, 10, 5, 0)
SUBSETS = ("noise", "crowd")
SPLITS = ("dev", "test")
CLIPS_PER_SPLIT = {"dev": 20, "test": 50}
CLIP_SECONDS = (10.0, 20.0)
SPEECH_RMS_DBFS = (-29.0, -23.0)      # talkers differ in level by up to 6 dB
CROWD_CHANCE_PER_GAP = 0.6
CROWD_MIN_GAP_S = 0.6                 # shorter gaps stay free of crowd
CROWD_FADE_S = 0.02


@dataclass(frozen=True)
class BenchConfig:
    gap_min_s: float = 0.2
    gap_max_s: float = 2.0
    crowd_level_db: tuple[float, float] = (-6.0, 3.0)   # crowd level next to the speech level
    crowd_overlap: float = 0.2                          # chance that a crowd sound runs into the next word
    seed: int = DEFAULT_SEED


@dataclass
class Stems:
    """The separate layers of one clip, before they are added together."""
    speech: np.ndarray
    background: np.ndarray
    crowd: np.ndarray
    segments: list[dict]
    noise_file: str
    noise_start: int

    @property
    def speech_mask(self) -> np.ndarray:
        mask = np.zeros(len(self.speech), dtype=bool)
        for s in self.segments:
            if s["kind"] == "speech":
                mask[s["start_sample"]:s["end_sample"]] = True
        return mask


def _segment(start: int, end: int, kind: str, path: Path, speaker=None, digit=None) -> dict:
    return {"start_sample": int(start), "end_sample": int(end), "kind": kind, "source": path.name,
            "speaker": speaker, "digit": digit}


def _place_speech(rng, split: str, config: BenchConfig) -> tuple[list, list[dict], int]:
    """Alternate gap, word, gap, word ... until the clip is long enough."""
    target = int(rng.uniform(*CLIP_SECONDS) * SAMPLE_RATE_HZ)
    files = sources.fsdd_files(split)
    speaker = rng.choice(sources.FSDD_SPEAKERS[split])
    files = [f for f in files if f.stem.split("_")[1] == speaker]
    level_dbfs = rng.uniform(*SPEECH_RMS_DBFS)
    pieces, segments, position = [], [], 0
    while True:
        position += int(rng.uniform(config.gap_min_s, config.gap_max_s) * SAMPLE_RATE_HZ)
        path = files[rng.integers(len(files))]
        word = scale_to_rms_dbfs(sources.load_digit(path), level_dbfs)
        if position + len(word) > target and segments:
            return pieces, segments, max(target, segments[-1]["end_sample"])
        pieces.append((position, word))
        segments.append(_segment(position, position + len(word), "speech", path, str(speaker),
                                 int(path.stem.split("_")[0])))
        position += len(word)


def _fade_edges(x: np.ndarray) -> np.ndarray:
    n = min(int(CROWD_FADE_S * SAMPLE_RATE_HZ), len(x) // 2)
    x = x.copy()
    x[:n] *= np.linspace(0, 1, n)
    x[-n:] *= np.linspace(1, 0, n)
    return x


def _place_crowd(rng, split: str, words: list[dict], n_samples: int, speech_power: float,
                 config: BenchConfig) -> tuple[np.ndarray, list[dict]]:
    """Put clapping or laughing into some of the longer gaps."""
    crowd, segments = np.zeros(n_samples), []
    edges = [0] + [e for w in words for e in (w["start_sample"], w["end_sample"])] + [n_samples]
    for gap_start, gap_end in zip(edges[0::2], edges[1::2]):
        if gap_end - gap_start < CROWD_MIN_GAP_S * SAMPLE_RATE_HZ or rng.random() > CROWD_CHANCE_PER_GAP:
            continue
        kind = sources.CROWD_KINDS[rng.integers(2)]
        files = sources.crowd_files(split, kind)
        path = files[rng.integers(len(files))]
        margin = int(0.1 * SAMPLE_RATE_HZ)
        end_limit = gap_end - margin
        if rng.random() < config.crowd_overlap:
            end_limit = min(n_samples, gap_end + int(0.3 * SAMPLE_RATE_HZ))
        clip = sources.load_crowd(path)[:end_limit - (gap_start + margin)]
        level_db = 10 * np.log10(speech_power) + rng.uniform(*config.crowd_level_db)
        start = gap_start + margin
        crowd[start:start + len(clip)] += _fade_edges(scale_to_rms_dbfs(clip, level_db))
        segments.append(_segment(start, start + len(clip), "crowd", path))
        segments[-1]["crowd_kind"] = kind
    return crowd, segments


# [S8] every random choice comes from (seed, split, clip), never from the SNR
def build_stems(split: str, subset: str, index: int, config: BenchConfig = BenchConfig()) -> Stems:
    rng = np.random.default_rng([config.seed, SPLITS.index(split), index])
    pieces, segments, n_samples = _place_speech(rng, split, config)
    speech = np.zeros(n_samples)
    for start, word in pieces:
        speech[start:start + len(word)] = word
    files = sources.noise_files()
    noise_path = files[index % len(files)]
    noise, offset = sources.load_noise_half(noise_path, split)
    start = int(rng.integers(len(noise) - n_samples))
    stems = Stems(speech, noise[start:start + n_samples].astype(np.float64), np.zeros(n_samples),
                  segments, noise_path.name, offset + start)
    if subset == "crowd":
        power = mean_power(speech[stems.speech_mask])
        stems.crowd, extra = _place_crowd(rng, split, segments, n_samples, power, config)
        stems.segments = sorted(segments + extra, key=lambda s: s["start_sample"])
    return stems


# [S8] 10 ms labels straight from the segment list
def frame_labels(segments: list[dict], n_samples: int) -> np.ndarray:
    """0 background, 1 speech, 2 crowd only. A frame needs half its samples; speech wins."""
    labels = np.full(n_samples // LABEL_HOP, BACKGROUND, dtype=np.int8)
    for kind, value in (("crowd", CROWD), ("speech", SPEECH)):
        mask = np.zeros(n_samples)
        for s in segments:
            if s["kind"] == kind:
                mask[s["start_sample"]:s["end_sample"]] = 1
        share = mask[:len(labels) * LABEL_HOP].reshape(-1, LABEL_HOP).mean(axis=1)
        labels[share >= 0.5] = value
    return labels


def mix_at_snr(stems: Stems, snr_db: float, power_bug: bool = False) -> tuple[np.ndarray, dict]:
    """Scale the background, add the layers, and measure what we got."""
    mask = stems.speech_mask
    gain = noise_gain(mean_power(stems.speech[mask]), mean_power(stems.background), snr_db, power_bug)
    background = stems.background * gain
    mix = stems.speech + background + stems.crowd
    scale = shared_peak_scale(mix)
    # In-speech noise for snr_total_db: the background everywhere plus crowd under words.
    under_speech = background[mask] + stems.crowd[mask]
    speech_power = mean_power(stems.speech[mask])
    facts = {
        "snr_target_db": float(snr_db),
        "snr_true_db": measured_snr_db(stems.speech, background, mask),
        "snr_total_db": 10 * np.log10(speech_power / mean_power(under_speech)),
        "speech_rms_dbfs": 10 * np.log10(speech_power * scale ** 2),
        "noise_rms_dbfs": 10 * np.log10(mean_power(background) * scale ** 2),
        "peak_scale": scale, "background_gain": gain,
    }
    return mix * scale, facts


def _write_conversation(job: tuple) -> list[dict]:
    """Write one conversation at every SNR and return its manifest rows."""
    split, subset, index, snrs_db, config = job
    stems = build_stems(split, subset, index, config)
    labels = frame_labels(stems.segments, len(stems.speech))
    rows = []
    for snr_db in snrs_db:
        mix, facts = mix_at_snr(stems, snr_db)
        base = f"{subset}/{split}/snr{int(snr_db):02d}/conv_{index:03d}"
        write_wav(BENCH_DIR / f"{base}.wav", mix, SAMPLE_RATE_HZ)
        np.save(BENCH_DIR / f"{base}.labels.npy", labels)
        row = {"clip_id": f"{subset}-{split}-{index:03d}-snr{int(snr_db):02d}", "subset": subset, "split": split,
               "index": index, "seed": config.seed, "wav": f"{base}.wav", "labels": f"{base}.labels.npy",
               "sample_rate_hz": SAMPLE_RATE_HZ, "n_samples": len(mix), **facts,
               "noise_file": stems.noise_file, "noise_start_sample": stems.noise_start, "segments": stems.segments}
        (BENCH_DIR / f"{base}.json").write_text(json.dumps(row, indent=1))
        rows.append(row)
    return rows


def build(subsets=SUBSETS, clips=CLIPS_PER_SPLIT, snrs_db=SNRS_DB, config: BenchConfig = BenchConfig(),
          workers: int = MAX_WORKERS) -> list[dict]:
    jobs = [(split, subset, i, snrs_db, config) for subset in subsets for split in SPLITS for i in range(clips[split])]
    with ProcessPoolExecutor(min(workers, MAX_WORKERS)) as pool:
        rows = [row for group in pool.map(_write_conversation, jobs, chunksize=5) for row in group]
    manifest = BENCH_DIR / "manifest.jsonl"
    kept = []
    if manifest.exists():
        kept = [r for r in map(json.loads, manifest.read_text().splitlines()) if r["subset"] not in subsets]
    rows = kept + rows
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def load_manifest(subset: str | None = None, split: str | None = None, snr_db: float | None = None,
                  root: Path = BENCH_DIR) -> list[dict]:
    """Manifest rows with absolute `wav` and `labels` paths. This is P4's way in.

    subset "noise" is the clean SNR target; "crowd" adds bursts of audience sound.
    """
    manifest = Path(root) / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} is missing. Build it with: ./vl -m p03_endpointer bench")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    wanted = [r for r in rows if (subset is None or r["subset"] == subset) and (split is None or r["split"] == split)
              and (snr_db is None or r["snr_target_db"] == snr_db)]
    for r in wanted:
        r["wav"], r["labels"] = str(Path(root) / r["wav"]), str(Path(root) / r["labels"])
    return wanted
