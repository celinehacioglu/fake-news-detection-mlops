"""Stage 4: train the candidate models, log every run, release the best one.

Each candidate is trained twice on the same split (once on raw text, once on cleaned text). The
gap between the two scores is the contribution of the source artefacts. Hyperparameters are
selected on the validation split. A model can only be released if it was trained on the cleaned
text.
"""

import itertools
import json
import logging
import platform
import subprocess
from datetime import UTC, datetime

import joblib
import mlflow
import pandas as pd
import sklearn
from mlflow import MlflowClient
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


def build_vectorizer(tfidf: dict) -> TfidfVectorizer:
    """TF-IDF features from single words and short n-grams."""
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, tfidf["ngram_max"]),
        min_df=tfidf["min_df"],
        max_features=tfidf["max_features"],
        sublinear_tf=True,
    )


def build_classifier(name: str, settings: dict, seed: int):
    """Build an untrained classifier given its name and hyperparameters."""
    if name == "naive_bayes":
        return MultinomialNB(alpha=settings["alpha"])
    if name == "logistic_regression":
        return LogisticRegression(C=settings["C"], max_iter=1000, random_state=seed)
    if name == "linear_svm":
        # LinearSVC can't produce probabilities so it gets fed into a calibrator.
        svm = LinearSVC(C=settings["C"], random_state=seed)
        return CalibratedClassifierCV(svm, cv=3)
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(name: str, settings: dict, tfidf: dict, seed: int) -> Pipeline:
    """TF-IDF features, then a linear classifier on top."""
    return Pipeline(
        [("tfidf", build_vectorizer(tfidf)), ("classifier", build_classifier(name, settings, seed))]
    )


def expand_grid(grid: dict[str, list]) -> list[dict]:
    """All combinations of the given values: {"C": [1, 10]} -> [{"C": 1}, {"C": 10}]."""
    names = list(grid)
    return [dict(zip(names, values, strict=True)) for values in itertools.product(*grid.values())]


def select_best(runs: list[dict], metric: str, tolerance: float, prefer: list[str]) -> dict:
    """Choose which run to release from the models trained on the cleaned text.

    If a score is within ``tolerance`` of the best score we call it a tie (a gap that small is
    less than the noise in the validation split). When there is a tie we go with the model type
    that comes first in ``prefer``.
    """
    candidates = [run for run in runs if run["variant"] == "clean"]
    top_score = max(run[metric] for run in candidates)
    near_best = [run for run in candidates if run[metric] >= top_score - tolerance]
    return min(near_best, key=lambda run: (prefer.index(run["model"]), -run[metric]))


def check_quality_gate(run: dict, metric: str, minimum: float) -> None:
    """Halt the release if the model is below the agreed minimum score."""
    if run[metric] < minimum:
        raise RuntimeError(
            f"Quality gate failed: validation {metric} is {run[metric]:.4f}, "
            f"the minimum for a release is {minimum:.2f}. No model was released."
        )


def git_commit() -> str:
    """Current commit hash. Saved with the model so it can be traced later."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def train() -> dict:
    """Run all the experiments and then release the model you've chosen."""
    params = load_params()
    cfg = params["train"]
    seed = params["clean"]["seed"]
    data_dir = resolve(params["clean"]["output_dir"])
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment"])
    tags = {"git_commit": git_commit(), "data_md5": params["data"]["md5"]}

    runs, fitted = [], {}
    for variant in cfg["variants"]:
        # Vectorise the text once per variant and allow each candidate to re-use the features.
        vectorizer = build_vectorizer(cfg["tfidf"])
        x_train = vectorizer.fit_transform(build_input(train_df, variant))
        x_val = vectorizer.transform(build_input(val_df, variant))

        for name, grid in cfg["models"].items():
            for settings in expand_grid(grid):
                with mlflow.start_run(run_name=f"{name}-{variant}") as run:
                    classifier = build_classifier(name, settings, seed)
                    classifier.fit(x_train, train_df["label"])
                    scores = classifier.predict_proba(x_val)[:, 1]
                    metrics = classification_metrics(val_df["label"], scores >= 0.5, scores)

                    mlflow.set_tags(tags)
                    mlflow.log_params(
                        {"model": name, "variant": variant, **settings, **cfg["tfidf"]}
                    )
                    mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})

                run_id = run.info.run_id
                runs.append(
                    {"run_id": run_id, "model": name, "variant": variant, "settings": settings}
                    | metrics
                )
                fitted[run_id] = Pipeline([("tfidf", vectorizer), ("classifier", classifier)])
                logger.info(
                    "%-20s %-5s %-16s val F1 = %.4f", name, variant, settings, metrics["f1"]
                )

    # --- Selection and release -------------------------------------------------
    selection = cfg["selection"]
    metric = selection["metric"]
    best = select_best(runs, metric, selection["tolerance"], selection["prefer"])
    check_quality_gate(best, metric, cfg["quality_gate"]["min_score"])
    model = fitted[best["run_id"]]

    model_path = resolve(cfg["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    # Same model, same settings, just trained on raw text. Only the evaluation stage requires it.
    raw_twin = next(
        run
        for run in runs
        if (run["variant"], run["model"], run["settings"])
        == ("raw", best["model"], best["settings"])
    )
    joblib.dump(fitted[raw_twin["run_id"]], resolve(cfg["raw_model_path"]))

    # Register the model under the run that produced it and flag that version as released.
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.set_tag("released", "true")
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=cfg["registered_name"],
            # Using cloudpickle here. The default skops format needs minutes
            # to serialise a vocabulary this big.
            serialization_format="cloudpickle",
        )
    version = int(info.registered_model_version)
    MlflowClient().set_registered_model_alias(cfg["registered_name"], cfg["release_alias"], version)

    metric_names = [k for k in best if k not in ("run_id", "model", "variant", "settings")]
    metadata = {
        "model": best["model"],
        "settings": best["settings"],
        "variant": "clean",
        "selection_metric": metric,
        "validation_metrics": {k: best[k] for k in metric_names},
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": tags["git_commit"],
        "data_md5": tags["data_md5"],
        "train_rows": len(train_df),
        "mlflow": {
            "experiment": cfg["experiment"],
            "run_id": best["run_id"],
            "registered_model": cfg["registered_name"],
            "version": version,
            "alias": cfg["release_alias"],
        },
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
    }
    resolve(cfg["metadata_path"]).write_text(json.dumps(metadata, indent=2) + "\n")

    # Run ids are random so I don't include them in the report that goes into git.
    report = {
        "runs": [{k: v for k, v in run.items() if k != "run_id"} for run in runs],
        "selected": {"model": best["model"], "settings": best["settings"], "variant": "clean"},
    }
    resolve(cfg["report_path"]).write_text(json.dumps(report, indent=2) + "\n")
    logger.info(
        "Released %s %s as version %d (%s)", best["model"], best["settings"], version, model_path
    )
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train()
