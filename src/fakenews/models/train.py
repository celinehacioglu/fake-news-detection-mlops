"""
This file contains the model training step of the project.
Three different models are tested: logistic regression, Naive Bayes, and linear SVM.
For each model, four different settings inparams.yaml”are tested.
Each test is run twice, once with the raw news data and once with the cleaned data.
This allows us to see how much the source traces affect the results.
A total of 24 tests are run, and the results of all of them are recorded in MLflow.
Then, the best model is selected from among those trained on the cleaned text.
If the scores are very close, the model with the simplest explanation is preferred. If the selected
model fails to meet the minimum quality score,
it is not deployed. If it passes, the model is saved and marked as “production” in MLflow.
Additionally, details  like the data used and the code version are recorded alongside it.
For comparison, a version of the same model trained on the raw text is also saved.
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
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, tfidf["ngram_max"]),
        min_df=tfidf["min_df"],
        max_features=tfidf["max_features"],
        sublinear_tf=True,
    )


def build_classifier(name: str, settings: dict, seed: int):
    if name == "naive_bayes":
        return MultinomialNB(alpha=settings["alpha"])
    if name == "logistic_regression":
        return LogisticRegression(C=settings["C"], max_iter=1000, random_state=seed)
    if name == "linear_svm":
        # LinearSVC gives no probabilities, so it is wrapped in a calibrator.
        svm = LinearSVC(C=settings["C"], random_state=seed)
        return CalibratedClassifierCV(svm, cv=3)
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(name: str, settings: dict, tfidf: dict, seed: int) -> Pipeline:
    return Pipeline(
        [("tfidf", build_vectorizer(tfidf)), ("classifier", build_classifier(name, settings, seed))]
    )


def expand_grid(grid: dict[str, list]) -> list[dict]:
    names = list(grid)
    return [dict(zip(names, values, strict=True)) for values in itertools.product(*grid.values())]


def select_best(runs: list[dict], metric: str, tolerance: float, prefer: list[str]) -> dict:
    candidates = [run for run in runs if run["variant"] == "clean"]
    top_score = max(run[metric] for run in candidates)
    near_best = [run for run in candidates if run[metric] >= top_score - tolerance]
    return min(near_best, key=lambda run: (prefer.index(run["model"]), -run[metric]))


def check_quality_gate(run: dict, metric: str, minimum: float) -> None:
    if run[metric] < minimum:
        raise RuntimeError(
            f"Quality gate failed: validation {metric} is {run[metric]:.4f}, "
            f"the minimum for a release is {minimum:.2f}. No model was released."
        )


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def train() -> dict:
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

    selection = cfg["selection"]
    metric = selection["metric"]
    best = select_best(runs, metric, selection["tolerance"], selection["prefer"])
    check_quality_gate(best, metric, cfg["quality_gate"]["min_score"])
    model = fitted[best["run_id"]]

    model_path = resolve(cfg["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    raw_twin = next(
        run
        for run in runs
        if (run["variant"], run["model"], run["settings"])
        == ("raw", best["model"], best["settings"])
    )
    joblib.dump(fitted[raw_twin["run_id"]], resolve(cfg["raw_model_path"]))

    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.set_tag("released", "true")
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=cfg["registered_name"],
            # cloudpickle, because the default skops format takes minutes for this vocabulary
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
