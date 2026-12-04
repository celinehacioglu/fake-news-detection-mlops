"""Signals that describe an article without storing it.

The API logs these three numbers for every prediction, and the drift monitor
compares their distribution with reference data. None of them needs a label,
so they are available the moment an article arrives.
"""

import pandas as pd
from sklearn.pipeline import Pipeline

SIGNALS = ["word_count", "oov_rate", "fake_probability"]


def batch_signals(model: Pipeline, texts: pd.Series) -> pd.DataFrame:
    """Compute the monitored signals for a batch of model inputs.

    - word_count: length of the article
    - oov_rate: share of its words the model never saw in training
    - fake_probability: the model's own output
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
    """The monitored signals for a single article, as plain Python numbers."""
    row = batch_signals(model, pd.Series([text])).iloc[0]
    return {
        "word_count": int(row["word_count"]),
        "oov_rate": round(float(row["oov_rate"]), 4),
        "fake_probability": round(float(row["fake_probability"]), 4),
    }
