"""
This file runs the trained model as a web service. The model loads once when the program opens.
There are three endpoints. “Health” indicates whether the service is running.
“Model Info” displays the model type, its score, and the code version used to train it.
“Predict” takes a news article and predicts whether it is real or fake. As a first step,
the news article is cleaned using the rules from the training data. If it is shorter than 20 words,
no prediction is made, because
such a short text is ot sufficient to make a decision. The response includes the result, the
probability of it being fake,
and the words that most influenced the decision. For each prediction, only three numbers are saved,
not the news article itself.
These three are length, the ratio of words the model does not recognize, and the probability. The
drift monitor uses these records.
"""

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fakenews import __version__
from fakenews.config import load_params, resolve
from fakenews.features import combine
from fakenews.models.explain import explain
from fakenews.monitoring.signals import article_signals
from fakenews.text import TEXT_PATTERNS, TITLE_PATTERNS, strip_artifacts

logger = logging.getLogger(__name__)
MIN_WORDS = 20  # shorter than this and the model does not have enough text to go on

state: dict = {}


class Article(BaseModel):
    title: str = Field(default="", max_length=500, description="Headline (optional)")
    text: str = Field(min_length=1, max_length=100_000, description="Body of the article")


class TermContribution(BaseModel):
    term: str
    contribution: float
    direction: str


class Prediction(BaseModel):
    label: str
    fake_probability: float
    word_count: int
    top_terms: list[TermContribution]
    model: str
    model_commit: str


def load_artifacts() -> None:
    params = load_params()
    state["model"] = joblib.load(resolve(params["train"]["model_path"]))
    state["metadata"] = json.loads(resolve(params["train"]["metadata_path"]).read_text())
    default_log = resolve(params["monitoring"]["prediction_log"])
    state["log_path"] = Path(os.getenv("PREDICTION_LOG", default_log))


def log_prediction(signals: dict, label: str) -> None:
    log_path: Path | None = state.get("log_path")
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        **signals,
        "label": label,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@asynccontextmanager
async def lifespan(_: FastAPI):
    if "model" not in state:
        load_artifacts()
        logger.info("Model loaded: %s", state["metadata"]["model"])
    yield


app = FastAPI(
    title="Fake News Detection API",
    description="Classifies English news articles as real or fake.",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info() -> dict:
    return state["metadata"]


@app.post("/predict", response_model=Prediction)
def predict(article: Article) -> Prediction:
    title = strip_artifacts(article.title, TITLE_PATTERNS)
    text = strip_artifacts(article.text, TEXT_PATTERNS)
    body_words = len(text.split())
    if body_words < MIN_WORDS:
        raise HTTPException(
            status_code=422,
            detail=f"Article too short ({body_words} words); at least {MIN_WORDS} are needed.",
        )

    model_input = combine(title, text)
    signals = article_signals(state["model"], model_input)
    label = "fake" if signals["fake_probability"] >= 0.5 else "real"
    log_prediction(signals, label)

    return Prediction(
        label=label,
        fake_probability=signals["fake_probability"],
        word_count=signals["word_count"],
        top_terms=explain(state["model"], model_input, k=10),
        model=state["metadata"]["model"],
        model_commit=state["metadata"]["git_commit"],
    )
