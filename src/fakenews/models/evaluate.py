"""Stage 5: evaluate the released model.

Three questions here, getting progressively harder:

1. How good is the model on the held out test split?
2. What proportion of the raw text score is actually just source artefacts?
3. Does it still work on news from sources it has never seen?

The main metrics are reported with a 95% bootstrap confidence interval and with the spread across
the cross validation folds. The test result is also broken down by article length and by
publisher.
"""

import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from fakenews.config import load_params, resolve
from fakenews.data.validate import FAKE, REAL
from fakenews.features import build_input
from fakenews.models.explain import top_terms
from fakenews.models.metrics import classification_metrics
from fakenews.models.train import build_pipeline
from fakenews.text import normalise

logger = logging.getLogger(__name__)
BLUE, RED, GREY = "#2a78d6", "#e34948", "#8a8f98"

# Publishers we can spot in the raw data: (column, pattern).
# Only real news has these marks, so this is a breakdown of real news only.
PUBLISHERS = {
    "reuters": ("text_raw", r"\(Reuters\)"),
    "new_york_times": ("title_raw", r"\s[-|]\sThe New York Times\s*$"),
    "breitbart": ("title_raw", r"\s[-|]\sBreitbart\s*$"),
}


def share(values: np.ndarray) -> float | None:
    """Mean of a boolean array, rounded to 4 decimal places. Returns None if the group is empty."""
    return round(float(values.mean()), 4) if len(values) else None


def bootstrap_ci(labels, scores, n_samples: int, seed: int) -> dict[str, list[float]]:
    """95% confidence intervals from resampling the evaluation set."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    rng = np.random.default_rng(seed)
    samples = {"accuracy": [], "f1": [], "roc_auc": []}
    for _ in range(n_samples):
        idx = rng.integers(0, len(labels), len(labels))
        y, s = labels[idx], scores[idx]
        samples["accuracy"].append(accuracy_score(y, s >= 0.5))
        samples["f1"].append(f1_score(y, s >= 0.5, zero_division=0))
        samples["roc_auc"].append(roc_auc_score(y, s))
    return {
        name: [round(float(np.quantile(values, q)), 4) for q in (0.025, 0.975)]
        for name, values in samples.items()
    }


def review_coverage(labels, scores, budgets=(0.1, 0.2, 0.3, 0.4, 0.5)) -> dict[str, float]:
    """How many of the fake articles you'd find if you only read the top scored ones.

    That's the metric that actually matters to a review team. Suppose they can only read 20% of
    the stuff that comes in. If they read it in order of the model's score, what proportion of
    the fakes would they catch? 20% if they were reading at random.
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    found = np.cumsum(labels[np.argsort(-scores, kind="stable")]) / labels.sum()
    return {
        f"top_{round(budget * 100)}%": round(
            float(found[max(round(len(labels) * budget), 1) - 1]), 4
        )
        for budget in budgets
    }


def score(model, texts: pd.Series, labels: pd.Series, n_samples: int, seed: int) -> dict:
    """Metrics for one model on one dataset (including confidence intervals)."""
    probabilities = model.predict_proba(texts)[:, 1]
    metrics = classification_metrics(labels, probabilities >= 0.5, probabilities)
    metrics["ci95"] = bootstrap_ci(labels, probabilities, n_samples, seed)
    metrics["review_coverage"] = review_coverage(labels, probabilities)
    metrics["mean_fake_probability"] = round(float(probabilities.mean()), 4)
    return metrics


def cross_validate(
    articles: pd.DataFrame, metadata: dict, tfidf: dict, folds: int, seed: int
) -> dict:
    """Retrain the released config on several partitions of the corpus.

    A single split only gives you one number. By doing several splits you can see how much that
    number varies just due to the way the split fell and that tells you how big a gap between two
    models needs to be before you'd actually believe it. Note that the config was selected on the
    validation split and that split is part of the data we're looking at. So this is only
    measuring spread. It's not a second independent test.
    """
    texts, labels = build_input(articles, "clean"), articles["label"]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = []
    for train_idx, test_idx in splitter.split(texts, labels):
        pipeline = build_pipeline(metadata["model"], metadata["settings"], tfidf, seed)
        pipeline.fit(texts.iloc[train_idx], labels.iloc[train_idx])
        probabilities = pipeline.predict_proba(texts.iloc[test_idx])[:, 1]
        scores.append(
            classification_metrics(labels.iloc[test_idx], probabilities >= 0.5, probabilities)
        )
        logger.info("Fold %d of %d: accuracy = %.4f", len(scores), folds, scores[-1]["accuracy"])

    result = {"folds": folds, "rows": len(articles)}
    for metric in ("accuracy", "f1", "roc_auc"):
        values = np.array([fold[metric] for fold in scores])
        result[metric] = {
            "mean": round(float(values.mean()), 4),
            "std": round(float(values.std(ddof=1)), 4),
            "min": round(float(values.min()), 4),
            "max": round(float(values.max()), 4),
            "values": values.tolist(),
        }
    return result


def majority_baseline(labels: pd.Series) -> dict[str, float]:
    """Always predict the most common class. That's the baseline you have to beat."""
    majority = int(labels.mean() >= 0.5)
    return classification_metrics(labels, np.full(len(labels), majority))


def reuters_rule(test: pd.DataFrame) -> dict[str, float]:
    """A one line 'classifier' (if the article has the Reuters tag then it's real)."""
    predictions = np.where(test["text_raw"].str.contains("(Reuters)", regex=False), REAL, FAKE)
    return classification_metrics(test["label"], predictions)


def by_length(predictions: np.ndarray, test: pd.DataFrame) -> dict[str, dict]:
    """Accuracy on short, medium and long articles separately."""
    words = test["text"].str.split().str.len()
    buckets = pd.cut(words, [0, 150, 500, np.inf], labels=["under_150", "150_to_500", "over_500"])
    correct = predictions == test["label"].to_numpy()
    return {
        bucket: {
            "rows": int((buckets == bucket).sum()),
            "accuracy": share(correct[(buckets == bucket).to_numpy()]),
        }
        for bucket in buckets.cat.categories
    }


def by_publisher(predictions: np.ndarray, test: pd.DataFrame) -> dict[str, dict]:
    """Real news only: how often does the model accept each publisher's reporting as real?

    If the value is low then the model is constantly flagging that publisher's real articles as
    fake. That's the worst kind of error for a publisher.
    """
    publisher = pd.Series("other", index=test.index)
    for name, (column, pattern) in PUBLISHERS.items():
        publisher[test[column].str.contains(pattern, regex=True)] = name
    is_real = test["label"] == REAL
    result = {}
    for name in [*PUBLISHERS, "other"]:
        mask = (is_real & (publisher == name)).to_numpy()
        result[name] = {"rows": int(mask.sum()), "accuracy": share(predictions[mask] == REAL)}
    return result


def near_duplicate_check(
    predictions: np.ndarray, train: pd.DataFrame, test: pd.DataFrame, n_chars: int = 300
) -> dict:
    """Check for leakage that exact deduplication misses.

    A test article is treated as a near-duplicate if its title, its opening or its ending (first
    or last 300 normalised characters) is the same as in some training article. Reports how many
    of these there are and what the accuracy is when they are left out.
    """

    def keys(df: pd.DataFrame) -> list[pd.Series]:
        text, title = df["text"].map(normalise), df["title"].map(normalise)
        return [text.str[:n_chars], text.str[-n_chars:], title.where(title.str.len() > 20)]

    twin = np.zeros(len(test), dtype=bool)
    for train_key, test_key in zip(keys(train), keys(test), strict=True):
        twin |= test_key.isin(set(train_key.dropna())).to_numpy()
    correct = predictions == test["label"].to_numpy()
    return {
        "near_duplicates": int(twin.sum()),
        "share_of_test": share(twin),
        "accuracy_all": share(correct),
        "accuracy_without_near_duplicates": share(correct[~twin]),
    }


def confident_errors(probabilities: np.ndarray, test: pd.DataFrame, k: int = 5) -> dict:
    """The errors where the model was most confident. For a human to read through."""
    frame = test.assign(probability=probabilities)
    flagged = frame[(frame["label"] == REAL) & (frame["probability"] >= 0.5)]
    missed = frame[(frame["label"] == FAKE) & (frame["probability"] < 0.5)]

    def rows(part: pd.DataFrame) -> list[dict]:
        return [
            {"title": title[:120], "fake_probability": round(float(p), 4)}
            for title, p in zip(part["title_raw"], part["probability"], strict=True)
        ]

    return {
        "real_flagged_as_fake": rows(flagged.nlargest(k, "probability")),
        "fake_accepted_as_real": rows(missed.nsmallest(k, "probability")),
    }


def plot_confusion(matrix: np.ndarray, path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(matrix, display_labels=["Real", "Fake"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format=","
    )
    ax.set_title("Confusion matrix (test split)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_generalisation(report: dict, path) -> None:
    """Plot ROC-AUC per dataset with its confidence interval. 0.5 is chance."""
    names = [
        "WELFake test\n(same sources)",
        "GossipCop\n(celebrity news)",
        "LIAR2\n(political claims)",
    ]
    entries = [
        report["test"]["released_model"],
        report["external"]["gossipcop"]["model"],
        report["external"]["liar2"]["model"],
    ]
    auc = [e["roc_auc"] for e in entries]
    lower = [e["roc_auc"] - e["ci95"]["roc_auc"][0] for e in entries]
    upper = [e["ci95"]["roc_auc"][1] - e["roc_auc"] for e in entries]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, auc, width=0.5, color=BLUE, yerr=[lower, upper], capsize=4)
    ax.bar_label(bars, fmt="%.2f", padding=6)
    ax.axhline(0.5, color=GREY, linestyle="--", linewidth=1)
    ax.text(2.42, 0.515, "chance", color=GREY, ha="right", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Generalisation to unseen sources")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_top_terms(terms: dict, path, n: int = 15) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, name, color in ((axes[0], "real", BLUE), (axes[1], "fake", RED)):
        labels, weights = zip(*terms[name][:n][::-1], strict=True)
        ax.barh(labels, np.abs(weights), color=color)
        ax.set_title(f"Strongest indicators of {name} news")
        ax.set_xlabel("Absolute model weight")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def log_to_released_run(params: dict, metadata: dict, report: dict) -> None:
    """Log the test results to the MLflow run for the released model."""
    mlflow.set_tracking_uri(params["train"]["tracking_uri"])
    released, folds = report["test"]["released_model"], report["cross_validation"]
    try:
        with mlflow.start_run(run_id=metadata["mlflow"]["run_id"]):
            for m in ("accuracy", "f1", "roc_auc"):
                mlflow.log_metric(f"test_{m}", released[m])
                mlflow.log_metric(f"cv_{m}_mean", folds[m]["mean"])
                mlflow.log_metric(f"cv_{m}_std", folds[m]["std"])
            for name, result in report["external"].items():
                mlflow.log_metric(f"{name}_roc_auc", result["model"]["roc_auc"])
            mlflow.log_artifact(str(resolve(params["evaluate"]["report_path"])))
            # The run description links to the model card (which is in git with the code).
            mlflow.set_tag(
                "mlflow.note.content",
                "Released model. Intended use, limits and results by segment are described "
                f"in MODEL_CARD.md (code version {metadata['git_commit']}).",
            )
    except MlflowException:
        logger.warning("Released MLflow run not found; results were written to reports/ only")


def evaluate() -> dict:
    params = load_params()
    cfg = params["evaluate"]
    n_samples, seed = cfg["bootstrap_samples"], params["clean"]["seed"]
    model = joblib.load(resolve(params["train"]["model_path"]))
    raw_model = joblib.load(resolve(params["train"]["raw_model_path"]))
    metadata = json.loads(resolve(params["train"]["metadata_path"]).read_text())
    data_dir = resolve(params["clean"]["output_dir"])
    train, val, test = (
        pd.read_parquet(data_dir / f"{name}.parquet") for name in ("train", "val", "test")
    )
    labels = test["label"]

    probabilities = model.predict_proba(build_input(test, "clean"))[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    matrix = confusion_matrix(labels, predictions)

    report = {
        "test": {
            # Question 1: the main result.
            "released_model": score(model, build_input(test, "clean"), labels, n_samples, seed),
            # Question 2: how much the artefacts add.
            "raw_model_on_raw_text": score(
                raw_model, build_input(test, "raw"), labels, n_samples, seed
            ),
            "raw_model_on_clean_text": score(
                raw_model, build_input(test, "clean"), labels, n_samples, seed
            ),
            "reuters_rule_on_raw_text": reuters_rule(test),
            "majority_baseline": majority_baseline(labels),
        },
        "confusion_matrix": {
            "real_as_real": int(matrix[0, 0]),
            "real_as_fake": int(matrix[0, 1]),
            "fake_as_real": int(matrix[1, 0]),
            "fake_as_fake": int(matrix[1, 1]),
        },
        "cross_validation": cross_validate(
            pd.concat([train, val, test], ignore_index=True),
            metadata,
            params["train"]["tfidf"],
            cfg["cv_folds"],
            seed,
        ),
        "by_article_length": by_length(predictions, test),
        "real_news_by_publisher": by_publisher(predictions, test),
        "near_duplicate_check": near_duplicate_check(predictions, train, test),
        "confident_errors": confident_errors(probabilities, test),
        "external": {},
    }

    # Question 3: sources the model has not seen.
    for name in ("gossipcop", "liar2"):
        external = pd.read_parquet(resolve(params["external"]["output_dir"]) / f"{name}.parquet")
        report["external"][name] = {
            "rows": len(external),
            "fake_share": round(float(external["label"].mean()), 4),
            "model": score(model, build_input(external), external["label"], n_samples, seed),
            "majority_baseline": majority_baseline(external["label"]),
        }

    terms = top_terms(model, k=20)
    report["top_terms"] = terms

    figure_dir = resolve(cfg["figure_dir"])
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion(matrix, figure_dir / "confusion_matrix.png")
    plot_generalisation(report, figure_dir / "generalisation.png")
    plot_top_terms(terms, figure_dir / "model_top_terms.png")

    resolve(cfg["report_path"]).write_text(json.dumps(report, indent=2) + "\n")
    log_to_released_run(params, metadata, report)
    logger.info("Evaluation written to %s", cfg["report_path"])
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = evaluate()
    keys = ("test", "cross_validation", "real_news_by_publisher", "near_duplicate_check")
    print(json.dumps({k: result[k] for k in keys}, indent=2))
