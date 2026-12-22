"""[E] Under 1 ms per 20 ms chunk. The machine is shared, so the assertion is on the median."""
from p03_endpointer.vad import experiments


def test_compute_per_chunk(manifest):
    r = experiments.speed(20, 30.0)
    print(f"\nmedian {r['median_us']:.0f} us, p99 {r['p99_us']:.0f} us, real-time factor {r['rtf']:.4f}")
    assert r["median_us"] < 1000
    assert r["rtf"] < 0.05
