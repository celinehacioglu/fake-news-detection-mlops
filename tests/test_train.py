import pandas as pd
import pytest

from fakenews.features import build_input, combine
from fakenews.models.metrics import classification_metrics
from fakenews.models.train import build_pipeline

TFIDF = {"max_features": 1000, "ngram_max": 2, "min_df": 1}
MODELS = {
    "naive_bayes": {"alpha": 0.1},
    "logistic_regression": {"C": 10},
    "linear_svm": {"C": 1},
}


def toy_data():
    real = [
        f"The minister said on Tuesday that the budget report number {i} was approved."
        for i in range(12)
    ]
    fake = [
        f"You will not believe this shocking secret number {i} they are hiding!" for i in range(12)
    ]
    return pd.Series(real + fake), [0] * 12 + [1] * 12


def test_combine_handles_missing_title():
    assert combine("", "Body text") == "Body text"
    assert combine("Headline", "Body text") == "Headline. Body text"


def test_build_input_uses_the_requested_variant():
    df = pd.DataFrame(
        {
            "title": ["T"],
            "text": ["clean body"],
            "title_raw": ["T - Source"],
            "text_raw": ["raw body"],
        }
    )
    assert build_input(df, "clean").iloc[0] == "T. clean body"
    assert build_input(df, "raw").iloc[0] == "T - Source. raw body"


@pytest.mark.parametrize("name", MODELS)
def test_every_candidate_learns_a_separable_problem(name):
    x, y = toy_data()
    pipeline = build_pipeline(name, MODELS[name], TFIDF, seed=42).fit(x, y)
    probabilities = pipeline.predict_proba(x)
    assert probabilities.shape == (24, 2)
    assert (pipeline.predict(x) == y).mean() == 1.0


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        build_pipeline("random_forest", {}, TFIDF, seed=42)


def test_metrics_treat_fake_as_positive_class():
    metrics = classification_metrics([1, 1, 0, 0], [1, 0, 0, 0], [0.9, 0.4, 0.2, 0.1])
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5
    assert metrics["roc_auc"] == 1.0
