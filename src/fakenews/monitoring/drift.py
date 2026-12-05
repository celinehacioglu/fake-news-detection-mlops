"""Data drift monitoring.

Compares incoming articles with reference data on the three signals defined in
signals.py. The reference is the validation split: data from the training
distribution that the model did not learn from, so its predictions there look
like predictions on live data that has not drifted.

Each signal is summarised with the Population Stability Index (PSI). By common
convention a PSI above 0.2 indicates a significant shift; at that point the
model should be re-evaluated on fresh labelled data before it is trusted.

Usage:
    python -m fakenews.monitoring.drift                                   # the API's prediction log
    python -m fakenews.monitoring.drift data/external/gossipcop.parquet   # a file of articles
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fakenews.config import load_params, resolve
from fakenews.features import build_input
from fakenews.monitoring.signals import SIGNALS, batch_signals

logger = logging.getLogger(__name__)


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two samples of one variable.

    The reference is cut into bins of equal population; PSI grows with the
    difference between the share of each sample that falls into every bin.
    """
    cuts = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.concatenate(([-np.inf], cuts, [np.inf]))
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    # empty bins would make the logarithm undefined
    ref_share, cur_share = np.clip(ref_share, 1e-4, None), np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, threshold: float) -> dict:
    """PSI per signal and an overall verdict."""
    signals = {}
    for name in SIGNALS:
        value = psi(reference[name].to_numpy(), current[name].to_numpy())
        signals[name] = {
            "psi": round(value, 4),
            "reference_mean": round(float(reference[name].mean()), 4),
            "current_mean": round(float(current[name].mean()), 4),
            "drift": bool(value > threshold),
        }
    return {
        "status": "drift" if any(s["drift"] for s in signals.values()) else "stable",
        "threshold": threshold,
        "rows": {"reference": len(reference), "current": len(current)},
        "signals": signals,
    }


def load_current(path: Path, model) -> pd.DataFrame:
    """Signals of the batch to check.

    A .jsonl file is the API's prediction log, which already holds the signals.
    A .parquet file holds articles (title, text), for which they are computed.
    """
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)[SIGNALS]
    return batch_signals(model, build_input(pd.read_parquet(path)))


def run(current_path: Path) -> dict:
    params = load_params()
    cfg = params["monitoring"]
    model = joblib.load(resolve(params["train"]["model_path"]))
    current = load_current(current_path, model)

    if len(current) < cfg["min_rows"]:
        report = {
            "status": "insufficient_data",
            "rows": {"current": len(current), "required": cfg["min_rows"]},
        }
    else:
        validation = pd.read_parquet(resolve(params["clean"]["output_dir"]) / "val.parquet")
        reference = batch_signals(model, build_input(validation))
        report = drift_report(reference, current, cfg["psi_threshold"])
    report["checked"] = current_path.name

    out_path = resolve(cfg["report_dir"]) / f"drift_{current_path.stem}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] == "drift":
        logger.warning("DRIFT DETECTED in %s (report: %s)", current_path.name, out_path)
    else:
        logger.info("Status of %s: %s (report: %s)", current_path.name, report["status"], out_path)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if len(sys.argv) > 2:
        sys.exit(
            "Usage: python -m fakenews.monitoring.drift [predictions.jsonl | articles.parquet]"
        )
    target = sys.argv[1] if len(sys.argv) == 2 else load_params()["monitoring"]["prediction_log"]
    print(json.dumps(run(resolve(target)), indent=2))
