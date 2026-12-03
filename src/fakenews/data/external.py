"""Download two independent datasets used only to test generalisation.

Neither dataset is used for training or model selection. They answer one
question: does a model trained on WELFake still work on news it has never
seen, from other sources and domains?

- GossipCop (Shu et al., 2020; text version from Su et al., 2023): full
  celebrity news articles labelled by fact-checkers.
- LIAR2 (Xu and Kechadi, 2024): short political statements rated by
  PolitiFact on a six-level scale.

Both downloads are pinned to a fixed revision and verified by checksum.
"""

import logging
from pathlib import Path

import pandas as pd

from fakenews.config import load_params, resolve
from fakenews.data.ingest import fetch_verified
from fakenews.data.validate import FAKE, REAL
from fakenews.text import TEXT_PATTERNS, TITLE_PATTERNS, fingerprint, strip_artifacts

logger = logging.getLogger(__name__)

# LIAR2 labels: 0 pants on fire, 1 false, 2 mostly false, 3 half true, 4 mostly true, 5 true.
# Statements rated mostly false or worse are treated as fake.
LIAR2_FAKE_LEVELS = {0, 1, 2}


def load_gossipcop(cfg: dict, raw_dir: Path) -> pd.DataFrame:
    """Human-written fake and real articles; machine-generated splits are ignored."""
    parts = []
    for split, label in (("fake", FAKE), ("real", REAL)):
        path = fetch_verified(
            cfg[split]["url"], raw_dir / f"gossipcop_{split}.parquet", cfg[split]["md5"]
        )
        parts.append(pd.read_parquet(path)[["title", "text"]].assign(label=label))
    return pd.concat(parts, ignore_index=True)


def load_liar2(cfg: dict, raw_dir: Path) -> pd.DataFrame:
    """Short statements; there is no separate title."""
    df = pd.read_csv(fetch_verified(cfg["url"], raw_dir / "liar2_test.csv", cfg["md5"]))
    label = df["label"].isin(LIAR2_FAKE_LEVELS).map({True: FAKE, False: REAL})
    return pd.DataFrame({"title": "", "text": df["statement"], "label": label})


def prepare(df: pd.DataFrame, min_text_chars: int, train_fingerprints: set[str]) -> pd.DataFrame:
    """Apply the same cleaning as the training data and drop any article that
    also occurs in the training set."""
    df = df.dropna(subset=["text"]).copy()
    df["title"] = df["title"].fillna("").map(lambda s: strip_artifacts(s, TITLE_PATTERNS))
    df["text"] = df["text"].map(lambda s: strip_artifacts(s, TEXT_PATTERNS))
    df = df[df["text"].str.len() >= min_text_chars]
    keys = df["text"].map(fingerprint)
    df = df[~keys.isin(train_fingerprints) & ~keys.duplicated()]
    return df.reset_index(drop=True)


def build_external() -> dict[str, int]:
    params = load_params()
    cfg = params["external"]
    raw_dir = resolve(cfg["raw_dir"])
    out_dir = resolve(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(resolve(params["clean"]["output_dir"]) / "train.parquet")
    train_fingerprints = set(train["text"].map(fingerprint))

    datasets = {
        "gossipcop": load_gossipcop(cfg["gossipcop"], raw_dir),
        "liar2": load_liar2(cfg["liar2"], raw_dir),
    }
    sizes = {}
    for name, df in datasets.items():
        prepared = prepare(df, cfg[name]["min_text_chars"], train_fingerprints)
        prepared.to_parquet(out_dir / f"{name}.parquet", index=False)
        sizes[name] = len(prepared)
        logger.info("%s: %d rows, %.1f%% fake", name, len(prepared), prepared["label"].mean() * 100)
    return sizes


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_external()
