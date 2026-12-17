"""
Calculates three numbers per article: word count, share of unknown words and fake
probability.
"""

import pandas as pd
from sklearn.pipeline import Pipeline

SIGNALS = ["word_count", "oov_rate", "fake_probability"]


def batch_signals(model: Pipeline, texts: pd.Series) -> pd.DataFrame:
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
    row = batch_signals(model, pd.Series([text])).iloc[0]
    return {
        "word_count": int(row["word_count"]),
        "oov_rate": round(float(row["oov_rate"]), 4),
        "fake_probability": round(float(row["fake_probability"]), 4),
    }
