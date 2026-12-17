import numpy as np
import pandas as pd

from fakenews.monitoring.drift import drift_report, psi
from fakenews.monitoring.signals import SIGNALS


def frame(rng, n=2000):
    return pd.DataFrame({name: rng.normal(size=n) for name in SIGNALS})


def test_psi_is_near_zero_for_the_same_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(size=5000)) < 0.02


def test_psi_is_large_for_a_shifted_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(loc=2, size=5000)) > 0.2


def test_report_flags_only_the_signal_that_moved():
    rng = np.random.default_rng(0)
    reference, current = frame(rng), frame(rng)
    current["oov_rate"] += 3
    report = drift_report(reference, current, threshold=0.2)
    assert report["signals"]["word_count"]["drift"] is False
    assert report["signals"]["oov_rate"]["drift"] is True
    assert report["status"] == "drift"
