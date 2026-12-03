import pytest

from fakenews.analysis.ablation import VARIANTS
from fakenews.models.train import build_vectorizer

TFIDF = {"max_features": 1000, "ngram_max": 2, "min_df": 1}
TEXTS = ["budget report approved by the minister", "shocking secret revealed today"]


@pytest.mark.parametrize("name", VARIANTS)
def test_every_variant_is_a_valid_vectorizer_setting(name):
    vectorizer = build_vectorizer(TFIDF).set_params(**VARIANTS[name])
    assert vectorizer.fit_transform(TEXTS).shape[0] == 2


def test_reference_variant_changes_nothing():
    assert VARIANTS["as_configured"] == {}
