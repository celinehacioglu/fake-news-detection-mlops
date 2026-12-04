import json

import pandas as pd

from fakenews.models.train import build_pipeline
from fakenews.monitoring.signals import SIGNALS, article_signals, batch_signals


def tiny_model():
    tfidf = {"max_features": 100, "ngram_max": 1, "min_df": 1}
    return build_pipeline("logistic_regression", {"C": 1}, tfidf, seed=0).fit(
        ["budget report approved", "shocking secret revealed"], [0, 1]
    )


def test_signals_measure_unknown_words():
    texts = pd.Series(["budget report approved", "zebra giraffe budget"])
    result = batch_signals(tiny_model(), texts)
    assert result["oov_rate"].tolist() == [0.0, 2 / 3]
    assert result["word_count"].tolist() == [3, 3]
    assert list(result.columns) == SIGNALS


def test_text_without_known_tokens_does_not_divide_by_zero():
    result = batch_signals(tiny_model(), pd.Series(["the of and"]))
    assert result["oov_rate"].tolist() == [0.0]


def test_article_signals_are_plain_numbers():
    signals = article_signals(tiny_model(), "budget report zebra")
    assert list(signals) == SIGNALS
    assert json.dumps(signals)  # serialisable for the prediction log
    assert signals["oov_rate"] == 0.3333
    assert isinstance(signals["word_count"], int)
