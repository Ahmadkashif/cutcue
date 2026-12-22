"""Shared fixtures. Tests that need ./data skip with a reason when it is missing."""
import pytest

from p03_endpointer import BENCH_DIR


@pytest.fixture(scope="session")
def manifest():
    if not (BENCH_DIR / "manifest.jsonl").exists():
        pytest.skip("benchmark not built: run ./vl -m p03_endpointer bench (needs the public datasets in ./data)")
    from p03_endpointer.vad.bench import load_manifest
    return load_manifest()
