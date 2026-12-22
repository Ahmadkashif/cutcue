"""The microphone loop: raw audio in, events out, one 20 ms chunk at a time.

What it is: reads 16-bit samples from `arecord` through a pipe and feeds each
chunk to EnergyVAD or the tuner.

Why it exists in a voice agent: this is the real shape of the job. Audio
arrives whether you are ready or not, so each chunk must be handled well
inside its own 20 ms.
"""
from __future__ import annotations

import subprocess
import time
from typing import Iterator

import numpy as np

from p01_phoneline import player
from p01_phoneline.io import int16_to_float
from p03_endpointer import SAMPLE_RATE_HZ
from p03_endpointer.vad.energy_vad import EnergyVAD, VadConfig


def microphone_chunks(seconds: float, chunk_ms: int) -> Iterator[np.ndarray]:
    """Yield int16 chunks from the default microphone."""
    chunk_bytes = SAMPLE_RATE_HZ * chunk_ms // 1000 * 2
    command = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(SAMPLE_RATE_HZ)]
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    try:
        for _ in range(int(seconds * 1000 / chunk_ms)):
            data = process.stdout.read(chunk_bytes)
            if len(data) < chunk_bytes:
                return
            yield np.frombuffer(data, dtype="<i2").astype(np.int16)
    finally:
        process.terminate()
        process.wait()


def run_vad(seconds: float, chunk_ms: int, config: VadConfig) -> int:
    if not player.can_record():
        print("arecord is not available. Try a file instead: ./vl -m p03_endpointer vad --input FILE")
        return 1
    vad, times = EnergyVAD(config=config), []
    print(f"listening for {seconds:.0f} s. Stay quiet for the first second, then talk.")
    for chunk in microphone_chunks(seconds, chunk_ms):
        start = time.perf_counter()
        events = vad.process(chunk)
        times.append(time.perf_counter() - start)
        for e in events:
            print(f"  {e.emitted_s:7.2f} s  {e.kind:<12}  happened at {e.time_s:.2f} s, "
                  f"known {1000 * (e.emitted_s - e.time_s):.0f} ms later")
    if not times:
        print("no audio arrived from the microphone")
        return 1
    print(f"median {1e6 * np.median(times):.0f} us per {chunk_ms} ms chunk, "
          f"real-time factor {np.mean(times) * 1000 / chunk_ms:.4f}")
    return 0


def run_tuner(seconds: float, chunk_ms: int) -> int:
    from p03_endpointer.pitch.tuner import Tuner

    if not player.can_record():
        print("arecord is not available. Try: ./vl -m p03_endpointer tuner --tone-hz 440")
        return 1
    tuner = Tuner()
    for i, chunk in enumerate(microphone_chunks(seconds, chunk_ms)):
        reading = tuner.process(int16_to_float(chunk))
        if reading and i % 10 == 0:
            print(f"  {reading['note']:<4} {reading['cents']:+6.1f} cents  {reading['freq_hz']:7.1f} Hz  "
                  f"{reading['compute_ms']:.2f} ms")
    return 0
