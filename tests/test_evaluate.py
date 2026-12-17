import numpy as np
import pandas as pd

from fakenews.models.evaluate import (
    by_publisher,
    majority_baseline,
    reuters_rule,
    review_coverage,
)
from fakenews.models.explain import explain, linear_weights, top_terms
from fakenews.models.train import build_pipeline

TFIDF = {"max_features": 1000, "ngram_max": 1, "min_df": 1}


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


def test_baselines():
    labels = pd.Series([0, 0, 0, 1])
    assert majority_baseline(labels)["accuracy"] == 0.75
    test = pd.DataFrame({"text_raw": ["LONDON (Reuters) - News", "Unbelievable!"], "label": [0, 1]})
    assert reuters_rule(test)["accuracy"] == 1.0


def test_review_coverage_rewards_a_good_ranking():
    labels = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    ranked_well = np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert review_coverage(labels, ranked_well)["top_10%"] == 0.5
    assert review_coverage(labels, ranked_well)["top_20%"] == 1.0
    assert review_coverage(labels, 1 - ranked_well)["top_50%"] == 0.0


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
