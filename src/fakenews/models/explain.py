"""Explanations for the linear text classifiers used in this project.

Every candidate model scores an article as a weighted sum of its TF-IDF
features, so a prediction can be broken down term by term: the contribution of
a term is its TF-IDF value multiplied by the weight the model learned for it.

For logistic regression and Naive Bayes this breakdown is exact: the
contributions plus the intercept equal the model's decision score. The linear
SVM is wrapped in a calibrator that averages several fitted copies, so for
that model the weights are the average over the copies and the breakdown is
an approximation.
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def linear_weights(pipeline: Pipeline) -> np.ndarray:
    """One weight per vocabulary term; positive values push towards 'fake'."""
    classifier = pipeline.named_steps["classifier"]
    if isinstance(classifier, MultinomialNB):
        return classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    if isinstance(classifier, CalibratedClassifierCV):
        folds = [c.estimator.coef_[0] for c in classifier.calibrated_classifiers_]
        return np.mean(folds, axis=0)
    return classifier.coef_[0]


def top_terms(pipeline: Pipeline, k: int = 20) -> dict[str, list[tuple[str, float]]]:
    """Global explanation: the terms with the largest weights for each class."""
    terms = pipeline.named_steps["tfidf"].get_feature_names_out()
    weights = linear_weights(pipeline)
    order = np.argsort(weights)
    return {
        "real": [(terms[i], round(float(weights[i]), 3)) for i in order[:k]],
        "fake": [(terms[i], round(float(weights[i]), 3)) for i in order[::-1][:k]],
    }


def explain(pipeline: Pipeline, text: str, k: int = 10) -> list[dict]:
    """Local explanation: the terms of one article that moved the prediction most."""
    vectorizer = pipeline.named_steps["tfidf"]
    row = vectorizer.transform([text])
    contributions = row.data * linear_weights(pipeline)[row.indices]
    terms = vectorizer.get_feature_names_out()
    order = np.argsort(-np.abs(contributions))[:k]
    return [
        {
            "term": terms[row.indices[i]],
            "contribution": round(float(contributions[i]), 4),
            "direction": "fake" if contributions[i] > 0 else "real",
        }
        for i in order
    ]
