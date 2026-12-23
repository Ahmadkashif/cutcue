"""P3 Endpointer: find speech, dead air and crowd noise in a recording.

What it is: a streaming voice activity detector (VAD) and endpointer written
from scratch, a noisy benchmark with exact labels, a crowd classifier, a cut
list for audio editors, and a YIN pitch tracker.

Why it exists in a voice agent: before an agent can answer, it must decide
when the caller started and stopped talking. An editor needs the same
decision for a different reason: to find the dead air worth cutting.

Everything runs at 16 kHz and is labelled on one grid of 10 ms frames.
"""
from pathlib import Path

SAMPLE_RATE_HZ = 16_000
LABEL_HOP_MS = 10
LABEL_HOP = SAMPLE_RATE_HZ * LABEL_HOP_MS // 1000   # 160 samples
FRAMES_PER_S = 1000 // LABEL_HOP_MS

# Values stored in every label file.
BACKGROUND, SPEECH, CROWD = 0, 1, 2

PACKAGE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PACKAGE_DIR / "outputs"
DATA_DIR = PACKAGE_DIR.parent / "data"
BENCH_DIR = DATA_DIR / "p03_bench" / "v1"
SHOW_DIR = DATA_DIR / "p03_liveshow"
OWN_VOICE_DIR = DATA_DIR / "p03_own_voice"   # personal recordings, never committed

DEFAULT_SEED = 3
MAX_WORKERS = 4          # shared machine: at most 4 single-thread processes
