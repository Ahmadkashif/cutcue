"""[V] The SNR of every written file, plus labels, determinism and the loader P4 uses."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from p01_phoneline.io import read_wav
from p03_endpointer import MAX_WORKERS
from p03_endpointer.mixing import mean_power, measured_snr_db, noise_gain
from p03_endpointer.vad import bench


def _check_talk(rows: list[dict]) -> list[tuple[float, bool]]:
    """All SNRs of one talk. Subtract the known layers from each 16-bit file; the rest is the background as written."""
    stems, results = bench.build_stems(rows[0]["split"], rows[0]["subset"], rows[0]["index"]), []
    for row in rows:
        mix, _ = read_wav(row["wav"])
        background = mix / row["peak_scale"] - stems.speech - stems.crowd
        snr = measured_snr_db(stems.speech, background, stems.speech_mask)
        labels_match = np.array_equal(np.load(row["labels"]), bench.frame_labels(stems.segments, len(mix)))
        results.append((abs(snr - row["snr_target_db"]), labels_match))
    return results


def test_every_file_is_within_a_tenth_of_a_db(manifest):
    talks = {}
    for row in manifest:
        talks.setdefault((row["split"], row["subset"], row["index"]), []).append(row)
    with ProcessPoolExecutor(MAX_WORKERS) as pool:
        results = [r for part in pool.map(_check_talk, talks.values(), chunksize=5) for r in part]
    assert len(results) == len(manifest)
    print(f"\n{len(results)} files, worst SNR error {max(e for e, _ in results):.4f} dB")
    assert max(e for e, _ in results) < 0.1
    assert all(match for _, match in results)


def test_same_speech_at_every_snr(manifest):
    group = [r for r in manifest if r["subset"] == "noise" and r["split"] == "test" and r["index"] == 0]
    assert len(group) == 4
    assert all(r["segments"] == group[0]["segments"] and r["noise_start_sample"] == group[0]["noise_start_sample"] for r in group)


def test_loader_filters_and_gives_absolute_paths(manifest):
    rows = bench.load_manifest("noise", "test", 5)
    assert len(rows) == 50
    assert all(Path(r["wav"]).is_absolute() and Path(r["wav"]).exists() and Path(r["labels"]).exists() for r in rows)
    assert {(r["subset"], r["split"], r["snr_target_db"]) for r in rows} == {("noise", "test", 5.0)}


def test_dev_and_test_share_no_speaker_or_crowd_file(manifest):
    used = lambda split, key: {s[key] for r in manifest if r["split"] == split for s in r["segments"] if s[key]}
    assert not used("dev", "speaker") & used("test", "speaker")
    assert not used("dev", "source") & used("test", "source")


def test_labels_from_segments():
    segments = [{"start_sample": 160, "end_sample": 400, "kind": "speech"}, {"start_sample": 300, "end_sample": 800, "kind": "crowd"}]
    # Speech fills frame 1 and exactly half of frame 2, and speech wins over crowd.
    assert bench.frame_labels(segments, 1000).tolist() == [0, 1, 1, 2, 2, 0]


@pytest.mark.parametrize("snr_db", [20, 0, -5])
def test_mixing_gain(snr_db):
    rng = np.random.default_rng(0)
    speech, noise = rng.standard_normal(8000), 0.1 * rng.standard_normal(8000)
    scaled = noise * noise_gain(mean_power(speech), mean_power(noise), snr_db)
    assert measured_snr_db(speech, scaled, np.ones(8000, dtype=bool)) == pytest.approx(snr_db, abs=1e-9)
