"""Stage 4: train the candidate models, track every run and keep the best one.

Each candidate is trained twice, once on the raw text and once on the cleaned
text, using the same splits. Comparing the two shows how much of the raw score
comes from source artefacts. Only models trained on cleaned text can be
selected for deployment.
"""

import json
import logging
import subprocess
from datetime import UTC, datetime

import joblib
import mlflow
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from fakenews.config import PROJECT_ROOT, load_params, resolve
from fakenews.features import build_input
from fakenews.models.metrics import classification_metrics

logger = logging.getLogger(__name__)


def build_classifier(name: str, settings: dict, seed: int):
    """Create an untrained classifier from its name and hyperparameters."""
    if name == "naive_bayes":
        return MultinomialNB(alpha=settings["alpha"])
    if name == "logistic_regression":
        return LogisticRegression(C=settings["C"], max_iter=1000, random_state=seed)
    if name == "linear_svm":
        # LinearSVC has no probabilities, so it is wrapped in a calibrator.
        svm = LinearSVC(C=settings["C"], random_state=seed)
        return CalibratedClassifierCV(svm, cv=3)
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(name: str, settings: dict, tfidf: dict, seed: int) -> Pipeline:
    """TF-IDF features followed by a linear classifier."""
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, tfidf["ngram_max"]),
        min_df=tfidf["min_df"],
        max_features=tfidf["max_features"],
        sublinear_tf=True,
    )
    return Pipeline([("tfidf", vectorizer), ("classifier", build_classifier(name, settings, seed))])


def git_commit() -> str:
    """Current commit hash, recorded with the model for traceability."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def train() -> dict:
    """Run all experiments and persist the selected model."""
    params = load_params()
    cfg = params["train"]
    seed = params["clean"]["seed"]
    data_dir = resolve(params["clean"]["output_dir"])
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment"])

    runs, fitted = [], {}
    for variant in cfg["variants"]:
        x_train, x_val = build_input(train_df, variant), build_input(val_df, variant)
        for name, settings in cfg["models"].items():
            with mlflow.start_run(run_name=f"{name}-{variant}"):
                pipeline = build_pipeline(name, settings, cfg["tfidf"], seed)
                pipeline.fit(x_train, train_df["label"])
                scores = pipeline.predict_proba(x_val)[:, 1]
                metrics = classification_metrics(val_df["label"], scores >= 0.5, scores)

                mlflow.log_params({"model": name, "variant": variant, **settings, **cfg["tfidf"]})
                mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
                runs.append({"model": name, "variant": variant, **metrics})
                fitted[(name, variant)] = pipeline
                logger.info("%-20s %-5s val F1 = %.4f", name, variant, metrics["f1"])

    # Model selection: best validation score among models trained on cleaned text.
    metric = cfg["selection_metric"]
    best = max((r for r in runs if r["variant"] == "clean"), key=lambda r: r[metric])
    model = fitted[(best["model"], "clean")]

    model_path = resolve(cfg["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    # The same model trained on raw text is kept for the evaluation stage only.
    joblib.dump(fitted[(best["model"], "raw")], resolve(cfg["raw_model_path"]))

    metadata = {
        "model": best["model"],
        "variant": "clean",
        "selection_metric": metric,
        "validation_metrics": {k: v for k, v in best.items() if k not in ("model", "variant")},
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "data_md5": params["data"]["md5"],
        "train_rows": len(train_df),
    }
    resolve(cfg["metadata_path"]).write_text(json.dumps(metadata, indent=2) + "\n")

    with mlflow.start_run(run_name="selected-model"):
        mlflow.log_params({"model": best["model"], "variant": "clean"})
        mlflow.log_metrics({f"val_{k}": v for k, v in metadata["validation_metrics"].items()})
        # cloudpickle instead of the default skops format, which takes minutes to
        # serialise a vocabulary of this size.
        mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=cfg["registered_name"],
            serialization_format="cloudpickle",
        )

    report = {"runs": runs, "selected": {"model": best["model"], "variant": "clean"}}
    report_path = resolve(cfg["report_path"])
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Selected %s, saved to %s", best["model"], model_path)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train()
