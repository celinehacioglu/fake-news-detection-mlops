"""Signals that describe an article so the article itself doesn't have to be stored.

The API logs these three numbers with every prediction. The drift monitor then compares the
distribution of those three numbers against the reference data. No label is required for any of
them so they're effectively there as soon as an article comes in.
"""

import pandas as pd
from sklearn.pipeline import Pipeline

SIGNALS = ["word_count", "oov_rate", "fake_probability"]


def batch_signals(model: Pipeline, texts: pd.Series) -> pd.DataFrame:
    """Compute the batch of signals that we're monitoring for the model inputs.

    - word_count: how long the article is
    - oov_rate: the proportion of its words that were not in the training vocabulary
    - fake_probability: what the model itself predicted
    """
    vectorizer = model.named_steps["tfidf"]
    analyzer, vocabulary = vectorizer.build_analyzer(), vectorizer.vocabulary_
    oov_rates = []
    for text in texts:
        words = [term for term in analyzer(text) if " " not in term]  # single words only
        unknown = sum(word not in vocabulary for word in words)
        oov_rates.append(unknown / len(words) if words else 0.0)
    return pd.DataFrame(
        {
            "word_count": texts.str.split().str.len().to_numpy(),
            "oov_rate": oov_rates,
            "fake_probability": model.predict_proba(texts)[:, 1],
        }
    )


def article_signals(model: Pipeline, text: str) -> dict[str, float]:
    """Same signals for one article, returned as plain Python numbers."""
    row = batch_signals(model, pd.Series([text])).iloc[0]
    return {
        "word_count": int(row["word_count"]),
        "oov_rate": round(float(row["oov_rate"]), 4),
        "fake_probability": round(float(row["fake_probability"]), 4),
    }
