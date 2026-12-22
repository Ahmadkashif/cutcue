"""Each fault must show its own symptom."""
import pytest

from p03_endpointer.vad import experiments


# (fault, SNR, number that must get worse)
SYMPTOMS = [("fixed-threshold", 5.0, "far"), ("no-hysteresis", 5.0, "mid_word_ends_pct"), ("no-hangover", 20.0, "mid_word_ends_pct"),
            ("gain-jump", 20.0, "far"), ("dc-offset", 20.0, "miss"), ("babble", 20.0, "false_triggers_per_min"),
            ("wrong-rate", 20.0, "missed_words_pct")]


@pytest.fixture(scope="module")
def scored(manifest):
    jobs = [("none", 20.0), ("none", 5.0)] + [(fault, snr_db) for fault, snr_db, _ in SYMPTOMS]
    return dict(zip(jobs, experiments.side_by_side(experiments.score_fault, jobs)))


@pytest.mark.parametrize("fault,snr_db,symptom", SYMPTOMS)
def test_symptom(scored, fault, snr_db, symptom):
    assert scored[fault, snr_db][symptom] > 1.5 * scored["none", snr_db][symptom] + 0.01


def test_snr_power_bug_gives_half_the_decibels(manifest):
    for row in experiments.snr_bug_rows():
        assert row["correct_db"] == pytest.approx(row["asked_db"], abs=0.1)
        assert row["bug_db"] == pytest.approx(row["asked_db"] / 2, abs=0.1)
