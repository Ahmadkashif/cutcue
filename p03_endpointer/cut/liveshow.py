"""A synthetic 10-minute live show, with exact knowledge of every second.

What it is: two LibriSpeech readers play the hosts. Between their sentences we
place short pauses, dead air, clapping and laughing (ESC-50), all over a steady
room noise. It is a stand-in, not a real podcast.

Why it exists in a voice agent: a real recording would need days of hand
labelling before you could say how many words a tool destroyed. Here the
answer comes from the clean voice track, before anything is mixed.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from p01_phoneline.io import read_wav, write_wav
from p03_endpointer import (BACKGROUND, CROWD, DEFAULT_SEED, LABEL_HOP, SAMPLE_RATE_HZ, SHOW_DIR, SPEECH, sources)
from p03_endpointer.mixing import mean_power, noise_gain, scale_to_rms_dbfs, shared_peak_scale
from p03_endpointer.vad.bench import _fade_edges

HOST_RMS_DBFS = -24.0
EVENTS = ("pause", "dead air", "clapping", "laughing")
EVENT_ODDS = (0.40, 0.30, 0.15, 0.15)
PAUSE_S, DEAD_AIR_S, CROWD_S = (0.2, 0.7), (1.5, 6.0), (1.5, 5.0)
AFTER_CROWD_S = (0.2, 1.5)
TALK_OVER_CHANCE = 0.25      # a host starts before the audience has finished
TALK_OVER_S = 0.8


@dataclass(frozen=True)
class ShowConfig:
    minutes: float = 10.0
    snr_db: float = 20.0
    crowd_level_db: tuple[float, float] = (-6.0, 3.0)
    split: str = "test"
    seed: int = DEFAULT_SEED

    @property
    def name(self) -> str:
        levels = "_".join(f"{v:g}" for v in self.crowd_level_db)
        return f"show_{self.split}_{self.minutes:g}min_{self.snr_db:g}db_crowd{levels}_seed{self.seed}"


@dataclass
class Show:
    audio: np.ndarray
    labels: np.ndarray          # 0 background, 1 speech, 2 crowd only, per 10 ms
    crowd_kind: np.ndarray      # 0 none, 1 clapping, 2 laughing, per 10 ms (also under speech)
    path: Path
    segments: list[dict]


def _timeline(rng, config: ShowConfig) -> tuple[list, list, int]:
    """Decide what happens when: (start, audio) for each voice and each crowd sound."""
    speakers = rng.choice(sources.libri_speakers(config.split), 2, replace=False)
    total = int(config.minutes * 60 * SAMPLE_RATE_HZ)
    voices, crowds, position = [], [], int(2.0 * SAMPLE_RATE_HZ)
    seconds = lambda low_high: int(rng.uniform(*low_high) * SAMPLE_RATE_HZ)
    while True:
        speaker = str(speakers[int(rng.random() < 0.4)])
        files = sources.libri_files(speaker)
        path = files[rng.integers(len(files))]
        voice = scale_to_rms_dbfs(sources.load_sentence(path), HOST_RMS_DBFS)
        if position + len(voice) > total:
            return voices, crowds, total
        voices.append((position, voice, path.stem))
        position += len(voice)
        event = str(rng.choice(EVENTS, p=EVENT_ODDS))
        if event in ("pause", "dead air"):
            position += seconds(PAUSE_S if event == "pause" else DEAD_AIR_S)
            continue
        files = sources.crowd_files(config.split, event)
        source = files[rng.integers(len(files))]
        clip = sources.load_crowd(source)[:seconds(CROWD_S)]
        level_db = HOST_RMS_DBFS + rng.uniform(*config.crowd_level_db)
        start = position + seconds((0.05, 0.4))
        crowds.append((start, _fade_edges(scale_to_rms_dbfs(clip, level_db)), event, source.name))
        position = start + len(clip) + seconds(AFTER_CROWD_S)
        if rng.random() < TALK_OVER_CHANCE:
            position = max(start, start + len(clip) - int(TALK_OVER_S * SAMPLE_RATE_HZ))


# [S18] truth comes from the clean stems, so a reader's own pauses are not "lost words"
def _assemble(voices: list, crowds: list, total: int, config: ShowConfig) -> tuple:
    speech, crowd = np.zeros(total), np.zeros(total)
    n_frames = total // LABEL_HOP
    is_speech, kind_of, segments = np.zeros(n_frames, dtype=bool), np.zeros(n_frames, dtype=np.int8), []
    for start, voice, name in voices:
        speech[start:start + len(voice)] += voice
        active = sources.active_speech(voice)
        first = round(start / LABEL_HOP)
        is_speech[first:first + len(active)] |= active[:n_frames - first]
        segments.append({"start_s": start / SAMPLE_RATE_HZ, "end_s": (start + len(voice)) / SAMPLE_RATE_HZ,
                         "kind": "speech", "source": name})
    for start, clip, kind, name in crowds:
        clip = clip[:total - start]
        crowd[start:start + len(clip)] += clip
        kind_of[round(start / LABEL_HOP):round((start + len(clip)) / LABEL_HOP)] = 1 + sources.CROWD_KINDS.index(kind)
        segments.append({"start_s": start / SAMPLE_RATE_HZ, "end_s": (start + len(clip)) / SAMPLE_RATE_HZ,
                         "kind": kind, "source": name})
    labels = np.where(is_speech, SPEECH, np.where(kind_of > 0, CROWD, BACKGROUND)).astype(np.int8)
    speech_power = mean_power(speech[np.repeat(is_speech, LABEL_HOP)])
    return speech + crowd, labels, kind_of, sorted(segments, key=lambda s: s["start_s"]), speech_power


def _room_noise(n: int, split: str) -> np.ndarray:
    """Pink noise as a steady venue hum. The half we may use is 30 s, so it repeats."""
    return np.resize(sources.load_noise_half(sources.NOISE_DIR / "pink_noise.wav", split)[0], n).astype(np.float64)


def build_show(config: ShowConfig = ShowConfig(), force: bool = False) -> Show:
    """Build the mix, or load it if the same settings were built before."""
    base = SHOW_DIR / config.name
    wav = base.with_name(base.name + ".wav")
    if force or not wav.exists():
        voices, crowds, total = _timeline(np.random.default_rng([config.seed, 41, config.split == "test"]), config)
        mix, labels, kind_of, segments, speech_power = _assemble(voices, crowds, total, config)
        noise = _room_noise(total, config.split)
        mix = mix + noise * noise_gain(speech_power, mean_power(noise), config.snr_db)
        write_wav(wav, mix * shared_peak_scale(mix), SAMPLE_RATE_HZ)
        np.savez(base.with_name(base.name + ".npz"), labels=labels, crowd_kind=kind_of)
        base.with_name(base.name + ".json").write_text(json.dumps({"config": asdict(config), "segments": segments}, indent=1))
    saved = np.load(base.with_name(base.name + ".npz"))
    segments = json.loads(base.with_name(base.name + ".json").read_text())["segments"]
    return Show(read_wav(wav)[0], saved["labels"], saved["crowd_kind"], wav, segments)
