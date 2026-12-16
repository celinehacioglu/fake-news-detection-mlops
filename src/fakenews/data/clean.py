"""Stage 3: clean the raw data, strip the source artefacts, make the splits.

The raw corpus is full of strings that reveal the publisher. The most obvious of these is the
(Reuters) tag: 61% of the real articles have it and virtually none of the fake ones do. A model
could just learn to recognise these and get a very high score indeed without having to read a
single word of the article so we simply strip them out at this stage. We also remove duplicates
(as otherwise the same article could end up in both the train and test sets) and then go on to
put each article into train, validation or test.

The raw version of each article is then kept alongside the cleaned version (``*_raw``) so that we
can make a direct comparison on the same splits and see just how much value the artefacts
actually had.
"""

import hashlib
import json
import logging

import pandas as pd

from fakenews.config import load_params, resolve
from fakenews.data.validate import FAKE, REAL, load_raw
from fakenews.text import TEXT_PATTERNS, TITLE_PATTERNS, fingerprint, strip_artifacts

logger = logging.getLogger(__name__)


def clean_frame(df: pd.DataFrame, min_text_chars: int) -> tuple[pd.DataFrame, dict]:
    """Run every cleaning step. Returns the cleaned frame plus the number of rows each step
    removed.
    """
    counts = {"raw": len(df)}

    df = df.dropna(subset=["text"]).copy()
    df["title"] = df["title"].fillna("")
    counts["after_dropping_missing_text"] = len(df)

    df = df.rename(columns={"title": "title_raw", "text": "text_raw"})
    df["title"] = df["title_raw"].map(lambda s: strip_artifacts(s, TITLE_PATTERNS))
    df["text"] = df["text_raw"].map(lambda s: strip_artifacts(s, TEXT_PATTERNS))

    df = df[df["text"].str.len() >= min_text_chars]
    counts["after_dropping_short_texts"] = len(df)

    # Duplicates: if the same text has both labels we can't tell which is right,
    # so all copies go. Otherwise keep the first one.
    df["fingerprint"] = df["text"].map(fingerprint)
    labels_per_text = df.groupby("fingerprint")["label"].transform("nunique")
    counts["conflicting_label_rows"] = int((labels_per_text > 1).sum())
    df = df[labels_per_text == 1].drop_duplicates("fingerprint")
    counts["after_deduplication"] = len(df)

    columns = ["title", "text", "title_raw", "text_raw", "label"]
    return df[columns].reset_index(drop=True), counts


def assign_split(key: str, val_size: float, test_size: float, seed: int) -> str:
    """Pick the split for one article by hashing its content.

    The hash is turned into a number between 0 and 1 which is constant for that article. So an
    article will always be in the same set regardless of whether I've subsequently changed a
    cleaning rule or added more data. Old and new results can then be compared.
    """
    digest = hashlib.md5(f"{seed}:{key}".encode()).hexdigest()
    position = int(digest, 16) % 10_000 / 10_000
    if position < test_size:
        return "test"
    if position < test_size + val_size:
        return "val"
    return "train"


def split_frame(df: pd.DataFrame, val_size: float, test_size: float, seed: int):
    """Split the frame into train, validation and test using the hash of the raw text."""
    split = df["text_raw"].map(
        lambda text: assign_split(fingerprint(text), val_size, test_size, seed)
    )
    return tuple(df[split == name].reset_index(drop=True) for name in ("train", "val", "test"))


def reuters_share(df: pd.DataFrame, column: str) -> dict[str, float]:
    """For each class, what fraction of the articles still have the Reuters tag in them?"""
    has_tag = df[column].str.contains("(Reuters)", regex=False)
    share = has_tag.groupby(df["label"]).mean()
    return {
        "real": round(float(share.get(REAL, 0)), 4),
        "fake": round(float(share.get(FAKE, 0)), 4),
    }


def clean() -> dict:
    """Run the full cleaning stage."""
    params = load_params()
    cfg = params["clean"]

    raw = load_raw(resolve(params["data"]["raw_path"]))
    df, counts = clean_frame(raw, cfg["min_text_chars"])
    train, val, test = split_frame(df, cfg["val_size"], cfg["test_size"], cfg["seed"])

    out_dir = resolve(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in {"train": train, "val": val, "test": test}.items():
        part.to_parquet(out_dir / f"{name}.parquet", index=False)

    report = {
        "row_counts": counts,
        "splits": {
            name: {"rows": len(part), "fake_share": round(float(part["label"].mean()), 4)}
            for name, part in {"train": train, "val": val, "test": test}.items()
        },
        "reuters_tag_share_before": reuters_share(df, "text_raw"),
        "reuters_tag_share_after": reuters_share(df, "text"),
    }
    report_path = resolve(cfg["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("Cleaning finished, report written to %s", report_path)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(json.dumps(clean(), indent=2))
