"""
This file is the third step of the project. It cleans the raw data and prepares it for the model.
It removes rows with empty text. Then it deletes any traces that reveal which website the news
article came from,
for example, the “(Reuters)” tag, links, and author notes. If these traces remained, the model would
learn to make predictions based
only on the source, without reading the news article itself. Next, it removes text segments shorter
than 200 characters,
as these are not actual news stories. After that it deletes duplicate copies of the same news story.
This ensures the same story does not appear in both the training and test sets. If the same text is
labeled with two different tags and
it’s unclear which one is correct, it discards all such duplicates.
Finally, it splits the data into a 70% training set, a 15% validation set, and a 15% test set.
It determines which group each news article belongs to by examining the hash of its text.
This means that even if a rule changes, each news article always remains in the same group.
The unprocessed version of each news article is also stored, so the effect of the cleaning process
on the results can be measured.
Upon completing the process, it saves a brief report showing how many lines were discarded.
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

    counts = {"raw": len(df)}

    df = df.dropna(subset=["text"]).copy()
    df["title"] = df["title"].fillna("")
    counts["after_dropping_missing_text"] = len(df)

    df = df.rename(columns={"title": "title_raw", "text": "text_raw"})
    df["title"] = df["title_raw"].map(lambda s: strip_artifacts(s, TITLE_PATTERNS))
    df["text"] = df["text_raw"].map(lambda s: strip_artifacts(s, TEXT_PATTERNS))

    df = df[df["text"].str.len() >= min_text_chars]
    counts["after_dropping_short_texts"] = len(df)

    df["fingerprint"] = df["text"].map(fingerprint)
    labels_per_text = df.groupby("fingerprint")["label"].transform("nunique")
    counts["conflicting_label_rows"] = int((labels_per_text > 1).sum())
    df = df[labels_per_text == 1].drop_duplicates("fingerprint")
    counts["after_deduplication"] = len(df)

    columns = ["title", "text", "title_raw", "text_raw", "label"]
    return df[columns].reset_index(drop=True), counts


def assign_split(key: str, val_size: float, test_size: float, seed: int) -> str:

    digest = hashlib.md5(f"{seed}:{key}".encode()).hexdigest()
    position = int(digest, 16) % 10_000 / 10_000
    if position < test_size:
        return "test"
    if position < test_size + val_size:
        return "val"
    return "train"


def split_frame(df: pd.DataFrame, val_size: float, test_size: float, seed: int):

    split = df["text_raw"].map(
        lambda text: assign_split(fingerprint(text), val_size, test_size, seed)
    )
    return tuple(df[split == name].reset_index(drop=True) for name in ("train", "val", "test"))


def reuters_share(df: pd.DataFrame, column: str) -> dict[str, float]:

    has_tag = df[column].str.contains("(Reuters)", regex=False)
    share = has_tag.groupby(df["label"]).mean()
    return {
        "real": round(float(share.get(REAL, 0)), 4),
        "fake": round(float(share.get(FAKE, 0)), 4),
    }


def clean() -> dict:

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
