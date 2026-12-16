"""
This file checks whether the TF-IDF settings in "params.yaml"actually work.
Each time, only a single setting is changed, and the selected model is retrained and evaluated using
the validation data.
The changes tested are as follows: using only single words, setting the number of words to 50,000 or
200,000, not removing stop words,
and using raw word counts without scaling. The test data is not used here at all,
because these results are only intended to support the choice of settings; they are not the main
results.
The results are saved to the "feature_ablation.json" file.

"""

import json
import logging

import pandas as pd

from fakenews.config import load_params, resolve
from fakenews.features import build_input
from fakenews.models.metrics import classification_metrics
from fakenews.models.train import build_classifier, build_vectorizer

logger = logging.getLogger(__name__)


VARIANTS = {
    "as_configured": {},
    "single_words_only": {"ngram_range": (1, 1)},
    "vocabulary_50k": {"max_features": 50_000},
    "vocabulary_200k": {"max_features": 200_000},
    "stop_words_kept": {"stop_words": None},
    "raw_term_counts": {"sublinear_tf": False},
}


def run() -> dict:
    params = load_params()
    cfg, seed = params["train"], params["clean"]["seed"]
    metadata = json.loads(resolve(cfg["metadata_path"]).read_text())
    data_dir = resolve(params["clean"]["output_dir"])
    train = pd.read_parquet(data_dir / "train.parquet")
    val = pd.read_parquet(data_dir / "val.parquet")
    x_train, x_val = build_input(train), build_input(val)

    results = {}
    for name, change in VARIANTS.items():
        vectorizer = build_vectorizer(cfg["tfidf"]).set_params(**change)
        classifier = build_classifier(metadata["model"], metadata["settings"], seed)
        classifier.fit(vectorizer.fit_transform(x_train), train["label"])
        scores = classifier.predict_proba(vectorizer.transform(x_val))[:, 1]
        metrics = classification_metrics(val["label"], scores >= 0.5, scores)
        results[name] = {
            "f1": metrics["f1"],
            "accuracy": metrics["accuracy"],
            "roc_auc": metrics["roc_auc"],
            "features": len(vectorizer.vocabulary_),
        }
        logger.info("%-20s validation F1 = %.4f", name, metrics["f1"])

    report = {"model": metadata["model"], "settings": metadata["settings"], "variants": results}
    report_path = resolve(params["ablation"]["report_path"])
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Ablation written to %s", report_path)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run()
