"""Explanations of the linear text classifiers in this project.

All the candidate models operate in the same way at the core: the score of an article is a
weighted sum of its TF-IDF features. You can therefore split the prediction up term by term. The
contribution of one term is simply its TF-IDF value multiplied by the weight that the model has
learned for that term.

With logistic regression and Naive Bayes this is exact: the sum of all the term contributions
plus the intercept is the decision score. With the linear SVM it's different as it's inside a
calibrator which takes the average of a number of fitted copies. For the SVM we average the
weights over those copies so the breakdown is only approximate.
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def linear_weights(pipeline: Pipeline) -> np.ndarray:
    """One weight per term in the vocabulary. A positive weight encourages 'fake'."""
    classifier = pipeline.named_steps["classifier"]
    if isinstance(classifier, MultinomialNB):
        return classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    if isinstance(classifier, CalibratedClassifierCV):
        folds = [c.estimator.coef_[0] for c in classifier.calibrated_classifiers_]
        return np.mean(folds, axis=0)
    return classifier.coef_[0]


def top_terms(pipeline: Pipeline, k: int = 20) -> dict[str, list[tuple[str, float]]]:
    """Global explanation: the terms with the highest weights for each class."""
    terms = pipeline.named_steps["tfidf"].get_feature_names_out()
    weights = linear_weights(pipeline)
    order = np.argsort(weights)
    return {
        "real": [(terms[i], round(float(weights[i]), 3)) for i in order[:k]],
        "fake": [(terms[i], round(float(weights[i]), 3)) for i in order[::-1][:k]],
    }


def explain(pipeline: Pipeline, text: str, k: int = 10) -> list[dict]:
    """Local explanation: for one article the terms that moved its prediction the most."""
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
