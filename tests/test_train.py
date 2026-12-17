import pandas as pd
import pytest

from fakenews.models.metrics import classification_metrics
from fakenews.models.train import build_pipeline, check_quality_gate, select_best

TFIDF = {"max_features": 1000, "ngram_max": 2, "min_df": 1}
MODELS = {
    "naive_bayes": {"alpha": 0.1},
    "logistic_regression": {"C": 10},
    "linear_svm": {"C": 1},
}
PREFER = ["logistic_regression", "naive_bayes", "linear_svm"]


def toy_data():
    real = [f"The minister said on Tuesday that budget report {i} was approved." for i in range(12)]
    fake = [f"You will not believe this shocking secret number {i} they hide!" for i in range(12)]
    return pd.Series(real + fake), [0] * 12 + [1] * 12


def run(model, variant, f1):
    return {"model": model, "variant": variant, "settings": {}, "f1": f1}


@pytest.mark.parametrize("name", MODELS)
def test_every_candidate_learns_a_separable_problem(name):
    x, y = toy_data()
    pipeline = build_pipeline(name, MODELS[name], TFIDF, seed=42).fit(x, y)
    probabilities = pipeline.predict_proba(x)
    assert probabilities.shape == (24, 2)
    assert (pipeline.predict(x) == y).mean() == 1.0


def test_metrics_treat_fake_as_positive_class():
    metrics = classification_metrics([1, 1, 0, 0], [1, 0, 0, 0], [0.9, 0.4, 0.2, 0.1])
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5
    assert metrics["roc_auc"] == 1.0


def test_selection_never_releases_a_model_trained_on_raw_text():
    runs = [run("logistic_regression", "raw", 0.99), run("logistic_regression", "clean", 0.90)]
    assert select_best(runs, "f1", 0.002, PREFER)["variant"] == "clean"


def test_selection_prefers_the_explainable_model_among_near_ties():
    runs = [run("linear_svm", "clean", 0.9470), run("logistic_regression", "clean", 0.9460)]
    assert select_best(runs, "f1", 0.002, PREFER)["model"] == "logistic_regression"


def test_quality_gate_blocks_a_weak_model():
    check_quality_gate(run("logistic_regression", "clean", 0.95), "f1", 0.90)
    with pytest.raises(RuntimeError, match="Quality gate failed"):
        check_quality_gate(run("logistic_regression", "clean", 0.85), "f1", 0.90)
