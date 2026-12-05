import json

import numpy as np
import pandas as pd

from fakenews.monitoring.drift import drift_report, load_current, psi
from fakenews.monitoring.signals import SIGNALS


def frame(rng, n=2000):
    return pd.DataFrame({name: rng.normal(size=n) for name in SIGNALS})


def test_psi_is_near_zero_for_the_same_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(size=5000)) < 0.02


def test_psi_is_large_for_a_shifted_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(loc=2, size=5000)) > 0.2


def test_psi_handles_a_constant_reference():
    assert psi(np.zeros(100), np.zeros(100)) == 0.0
    assert psi(np.ones(100), np.zeros(100)) > 0.2


def test_report_flags_only_the_signal_that_moved():
    rng = np.random.default_rng(0)
    reference, current = frame(rng), frame(rng)
    current["oov_rate"] += 3
    report = drift_report(reference, current, threshold=0.2)
    assert report["signals"]["word_count"]["drift"] is False
    assert report["signals"]["oov_rate"]["drift"] is True
    assert report["status"] == "drift"


def test_report_is_stable_without_a_shift():
    rng = np.random.default_rng(1)
    assert drift_report(frame(rng), frame(rng), threshold=0.2)["status"] == "stable"


def test_prediction_log_is_read_without_recomputing_signals(tmp_path):
    log = tmp_path / "predictions.jsonl"
    records = [
        {
            "timestamp": "2026-12-01T10:00:00+00:00",
            "word_count": 120,
            "oov_rate": 0.02,
            "fake_probability": 0.4,
            "label": "real",
        },
        {
            "timestamp": "2026-12-01T10:00:05+00:00",
            "word_count": 300,
            "oov_rate": 0.1,
            "fake_probability": 0.9,
            "label": "fake",
        },
    ]
    log.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    current = load_current(log, model=None)
    assert list(current.columns) == SIGNALS and len(current) == 2
