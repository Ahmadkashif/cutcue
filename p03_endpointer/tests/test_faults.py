"""Each fault must show its own symptom."""
import pytest

from p03_endpointer.vad import experiments


@pytest.fixture(scope="module")
def healthy(manifest):
    return {snr: experiments.score_fault("none", snr) for snr in (20.0, 5.0)}


# (fault, SNR, number that must get worse)
SYMPTOMS = [("fixed-threshold", 5.0, "far"), ("no-hysteresis", 5.0, "mid_word_ends_pct"), ("no-hangover", 20.0, "mid_word_ends_pct"),
            ("gain-jump", 20.0, "far"), ("dc-offset", 20.0, "miss"), ("babble", 20.0, "false_triggers_per_min"),
            ("wrong-rate", 20.0, "missed_words_pct")]


@pytest.mark.parametrize("fault,snr_db,symptom", SYMPTOMS)
def test_symptom(healthy, fault, snr_db, symptom):
    assert experiments.score_fault(fault, snr_db)[symptom] > 1.5 * healthy[snr_db][symptom] + 0.01


def test_snr_power_bug_gives_half_the_decibels(manifest):
    for row in experiments.snr_bug_rows():
        assert row["correct_db"] == pytest.approx(row["asked_db"], abs=0.1)
        assert row["bug_db"] == pytest.approx(row["asked_db"] / 2, abs=0.1)
