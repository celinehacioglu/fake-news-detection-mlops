import pytest
from fastapi.testclient import TestClient

from fakenews.models.train import build_pipeline
from fakenews.serving import api

REAL_TEXT = (
    "The minister said on Tuesday that the budget report was approved by the committee "
    "after a long debate and that the government would publish the figures next week."
)


@pytest.fixture
def client(tmp_path):
    real = [f"The minister said the budget report {i} was approved on Tuesday." for i in range(12)]
    fake = [f"Shocking secret {i} they are hiding will amaze you!" for i in range(12)]
    tfidf = {"max_features": 1000, "ngram_max": 1, "min_df": 1}
    model = build_pipeline("logistic_regression", {"C": 10}, tfidf, seed=42)
    api.state.update(
        model=model.fit(real + fake, [0] * 12 + [1] * 12),
        metadata={"model": "logistic_regression", "git_commit": "test"},
        log_path=tmp_path / "predictions.jsonl",
    )
    with TestClient(api.app) as test_client:
        yield test_client
    api.state.clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_label_probability_and_explanation(client):
    response = client.post("/predict", json={"title": "Budget approved", "text": REAL_TEXT})
    body = response.json()
    assert response.status_code == 200
    assert body["label"] == "real"
    assert 0 <= body["fake_probability"] < 0.5
    assert body["top_terms"] and {"term", "contribution", "direction"} <= set(body["top_terms"][0])


def test_source_artefacts_do_not_change_the_prediction(client):
    plain = client.post("/predict", json={"text": REAL_TEXT}).json()
    tagged = client.post("/predict", json={"text": "LONDON (Reuters) - " + REAL_TEXT}).json()
    assert plain["fake_probability"] == tagged["fake_probability"]


def test_short_text_is_rejected(client):
    assert client.post("/predict", json={"text": "Too short."}).status_code == 422


def test_missing_text_is_rejected(client):
    assert client.post("/predict", json={"title": "Only a title"}).status_code == 422


def test_predictions_are_logged_without_the_article(client, tmp_path):
    client.post("/predict", json={"text": REAL_TEXT})
    log = (tmp_path / "predictions.jsonl").read_text()
    assert '"fake_probability"' in log and '"oov_rate"' in log
    assert "minister" not in log
