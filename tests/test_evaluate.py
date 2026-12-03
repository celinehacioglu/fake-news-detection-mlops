import numpy as np
import pandas as pd

from fakenews.data.external import prepare
from fakenews.models.evaluate import (
    bootstrap_ci,
    by_publisher,
    confident_errors,
    cross_validate,
    majority_baseline,
    near_duplicate_check,
    reuters_rule,
    review_coverage,
)
from fakenews.models.explain import explain, linear_weights, top_terms
from fakenews.models.train import build_pipeline
from fakenews.text import fingerprint

TFIDF = {"max_features": 1000, "ngram_max": 1, "min_df": 1}
BODY = "A long enough article body about a celebrity wedding in California. " * 6


def fitted(name="logistic_regression", settings=None):
    real = [f"The minister said the budget report {i} was approved on Tuesday." for i in range(12)]
    fake = [f"Shocking secret {i} they are hiding will amaze you!" for i in range(12)]
    return build_pipeline(name, settings or {"C": 10}, TFIDF, seed=42).fit(
        real + fake, [0] * 12 + [1] * 12
    )


def test_top_terms_separate_the_classes():
    terms = top_terms(fitted(), k=5)
    assert "shocking" in [t for t, _ in terms["fake"]]
    assert "minister" in [t for t, _ in terms["real"]]


def test_local_explanation_sums_to_the_decision_score():
    pipeline = fitted()
    text = "Shocking secret about the minister"
    row = pipeline.named_steps["tfidf"].transform([text])
    total = (row.data * linear_weights(pipeline)[row.indices]).sum()
    intercept = pipeline.named_steps["classifier"].intercept_[0]
    assert abs(total + intercept - pipeline.decision_function([text])[0]) < 1e-9
    assert explain(pipeline, text, k=1)[0]["direction"] in {"fake", "real"}


def test_weights_are_available_for_every_model_type():
    for name, settings in (("naive_bayes", {"alpha": 0.1}), ("linear_svm", {"C": 1})):
        pipeline = fitted(name, settings)
        assert len(linear_weights(pipeline)) == len(pipeline.named_steps["tfidf"].vocabulary_)


def test_baselines():
    labels = pd.Series([0, 0, 0, 1])
    assert majority_baseline(labels)["accuracy"] == 0.75
    test = pd.DataFrame({"text_raw": ["LONDON (Reuters) - News", "Unbelievable!"], "label": [0, 1]})
    assert reuters_rule(test)["accuracy"] == 1.0


def test_confidence_interval_contains_the_point_estimate():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 500)
    scores = np.clip(labels * 0.6 + rng.normal(0.2, 0.2, 500), 0, 1)
    interval = bootstrap_ci(labels, scores, n_samples=200, seed=1)
    accuracy = ((scores >= 0.5) == labels).mean()
    assert interval["accuracy"][0] <= accuracy <= interval["accuracy"][1]
    assert set(interval) == {"accuracy", "f1", "roc_auc"}


def test_review_coverage_rewards_a_good_ranking():
    labels = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    ranked_well = np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert review_coverage(labels, ranked_well)["top_10%"] == 0.5
    assert review_coverage(labels, ranked_well)["top_20%"] == 1.0
    assert review_coverage(labels, 1 - ranked_well)["top_50%"] == 0.0


def test_cross_validation_reports_the_spread_across_folds():
    real = [f"The minister said the budget report {i} was approved on Tuesday." for i in range(12)]
    fake = [f"Shocking secret {i} they are hiding will amaze you!" for i in range(12)]
    articles = pd.DataFrame({"title": "", "text": real + fake, "label": [0] * 12 + [1] * 12})
    metadata = {"model": "logistic_regression", "settings": {"C": 10}}
    result = cross_validate(articles, metadata, TFIDF, folds=3, seed=42)
    accuracy = result["accuracy"]
    assert (result["folds"], result["rows"], len(accuracy["values"])) == (3, 24, 3)
    assert accuracy["min"] <= accuracy["mean"] <= accuracy["max"]


def test_publisher_breakdown_covers_real_news_only():
    test = pd.DataFrame(
        {
            "title_raw": ["A - The New York Times", "B", "C - Breitbart", "D"],
            "text_raw": ["x", "LONDON (Reuters) - y", "z", "w"],
            "label": [0, 0, 0, 1],
        }
    )
    result = by_publisher(np.array([0, 0, 1, 1]), test)
    assert result["new_york_times"] == {"rows": 1, "accuracy": 1.0}
    assert result["reuters"] == {"rows": 1, "accuracy": 1.0}
    assert result["breitbart"] == {"rows": 1, "accuracy": 0.0}
    assert result["other"] == {"rows": 0, "accuracy": None}


def test_near_duplicates_are_found_by_shared_opening():
    train = pd.DataFrame({"title": ["One headline about weddings"], "text": [BODY]})
    test = pd.DataFrame(
        {
            "title": ["Another headline entirely here", "Unrelated story of the day"],
            "text": [BODY + " An extra closing sentence.", "Completely different words. " * 20],
            "label": [0, 1],
        }
    )
    result = near_duplicate_check(np.array([0, 0]), train, test)
    assert result["near_duplicates"] == 1
    assert result["accuracy_all"] == 0.5
    assert result["accuracy_without_near_duplicates"] == 0.0


def test_confident_errors_lists_the_surest_mistakes():
    test = pd.DataFrame({"title_raw": ["a", "b", "c", "d"], "label": [0, 0, 1, 1]})
    result = confident_errors(np.array([0.9, 0.2, 0.1, 0.8]), test, k=5)
    assert result["real_flagged_as_fake"] == [{"title": "a", "fake_probability": 0.9}]
    assert result["fake_accepted_as_real"] == [{"title": "c", "fake_probability": 0.1}]


def test_external_data_never_overlaps_with_training_data():
    df = pd.DataFrame({"title": ["a", "b"], "text": [BODY, "Another " + BODY], "label": [0, 1]})
    prepared = prepare(df, min_text_chars=50, train_fingerprints={fingerprint(BODY.strip())})
    assert len(prepared) == 1 and prepared.loc[0, "label"] == 1
