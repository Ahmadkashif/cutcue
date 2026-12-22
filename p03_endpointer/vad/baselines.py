"""WebRTC VAD and Silero VAD, put on the same 10 ms grid as our detector.

What it is: adapters. WebRTC gives a yes or no per 10 ms frame in four
strictness modes. Silero is a small neural network that gives a probability
per 32 ms chunk; every 10 ms frame takes the value of the chunk that holds
its centre.

Why it exists in a voice agent: these two are what most agents ship. A
detector you wrote is only interesting next to them, on identical audio.
"""
from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np

from p01_phoneline.io import float_to_int16
from p03_endpointer import LABEL_HOP, SAMPLE_RATE_HZ

SILERO_CHUNK = 512            # 32 ms, the only size Silero accepts at 16 kHz
SILERO_THRESHOLD = 0.5        # its documented default
SILERO_HYSTERESIS = 0.15      # its own code continues speech down to threshold - 0.15
WEBRTC_MODES = (0, 1, 2, 3)


def webrtc_flags(x: np.ndarray, mode: int) -> np.ndarray:
    """One decision per 10 ms frame. WebRTC only takes 16-bit mono PCM."""
    import webrtcvad

    vad = webrtcvad.Vad(mode)
    codes = float_to_int16(x).astype("<i2")
    n = len(codes) // LABEL_HOP
    return np.array([vad.is_speech(codes[i * LABEL_HOP:(i + 1) * LABEL_HOP].tobytes(), SAMPLE_RATE_HZ)
                     for i in range(n)], dtype=bool)


@lru_cache(maxsize=1)
def silero_model():
    import torch

    torch.set_num_threads(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from silero_vad import load_silero_vad
        return load_silero_vad()


def silero_probs(x: np.ndarray) -> np.ndarray:
    """Speech probability per 10 ms frame."""
    import torch

    model = silero_model()
    model.reset_states()
    n = len(x) // LABEL_HOP
    padded = np.concatenate([np.asarray(x, dtype=np.float32), np.zeros(SILERO_CHUNK, dtype=np.float32)])
    n_chunks = -(-len(x) // SILERO_CHUNK)
    with torch.no_grad():
        chunks = [float(model(torch.from_numpy(padded[i * SILERO_CHUNK:(i + 1) * SILERO_CHUNK]), SAMPLE_RATE_HZ))
                  for i in range(n_chunks)]
    centres = np.arange(n) * LABEL_HOP + LABEL_HOP // 2
    return np.array(chunks)[centres // SILERO_CHUNK]
