"""Stage 3: clean the raw dataset, remove source artefacts and create the splits.

The raw corpus contains strings that reveal where an article was published
(for example the "(Reuters)" agency tag, which occurs in 61% of real and almost
no fake articles). A model can reach a very high score by memorising those
strings without learning anything about the content. This stage removes them,
drops duplicates so that the same article cannot land in both the training
and the test set, and writes stratified train/validation/test splits.

Both versions of each article are kept (``*_raw`` and cleaned), so that the
effect of the artefacts on model performance can be measured on identical
splits.
"""

import hashlib
import json
import logging
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from fakenews.config import load_params, resolve
from fakenews.data.validate import FAKE, REAL, load_raw

logger = logging.getLogger(__name__)

# --- Source artefacts in the article body -----------------------------------
TEXT_PATTERNS = [
    # "WASHINGTON (Reuters) - " dateline at the start of an article
    re.compile(r"^.{0,150}?\(Reuters\)\s*[-–—]?\s*"),
    # any remaining agency tag
    re.compile(r"\(Reuters\)"),
    # site-specific openers
    re.compile(r"^21st Century Wire says\s*"),
    # image credits and syndication footers close to the end of an article
    re.compile(r"Featured image.{0,300}$", re.IGNORECASE | re.DOTALL),
    re.compile(r"(Via|Read more|Source):.{0,200}$", re.DOTALL),
    re.compile(r"\(?(Photo|Image)s? by [^.()]{0,80}Getty Images\)?", re.IGNORECASE),
    re.compile(r"Getty Images"),
    # links, embedded tweets and user handles
    re.compile(r"(https?://|www\.)\S+"),
    re.compile(r"pic\.twitter\.com/\S+"),
    re.compile(r"@\w{2,}"),
    re.compile(r"https?:"),
    # author footers such as "Follow him on Twitter and Facebook."
    re.compile(r"(You can )?[Ff]ollow [^.]{0,60}\bon (Twitter|Facebook)[^.]{0,60}\."),
]

# --- Source artefacts in the title ------------------------------------------
TITLE_PATTERNS = [
    # publisher appended to the headline
    re.compile(r"\s[-|]\s(The New York Times|Breitbart)\s*$"),
    # media tags such as [VIDEO] or (IMAGES)
    re.compile(r"[\[(](VIDEO|WATCH|IMAGES?|TWEETS?|AUDIO|DETAILS)[\])]", re.IGNORECASE),
]

WHITESPACE = re.compile(r"\s+")
NON_ALNUM = re.compile(r"[^a-z0-9]+")


def strip_artifacts(value: str, patterns: list[re.Pattern]) -> str:
    """Remove every pattern from a string and normalise whitespace."""
    for pattern in patterns:
        value = pattern.sub(" ", value)
    return WHITESPACE.sub(" ", value).strip()


def fingerprint(value: str) -> str:
    """Hash of the text with case, punctuation and spacing ignored, so that
    trivially different copies of the same article get the same key."""
    return hashlib.md5(NON_ALNUM.sub("", value.lower()).encode()).hexdigest()


def clean_frame(df: pd.DataFrame, min_text_chars: int) -> tuple[pd.DataFrame, dict]:
    """Apply all cleaning steps and return the cleaned frame with step counts."""
    counts = {"raw": len(df)}

    df = df.dropna(subset=["text"]).copy()
    df["title"] = df["title"].fillna("")
    counts["after_dropping_missing_text"] = len(df)

    df = df.rename(columns={"title": "title_raw", "text": "text_raw"})
    df["title"] = df["title_raw"].map(lambda s: strip_artifacts(s, TITLE_PATTERNS))
    df["text"] = df["text_raw"].map(lambda s: strip_artifacts(s, TEXT_PATTERNS))

    df = df[df["text"].str.len() >= min_text_chars]
    counts["after_dropping_short_texts"] = len(df)

    # Duplicates: a text that appears with both labels is ambiguous and removed
    # entirely; otherwise the first copy is kept.
    df["fingerprint"] = df["text"].map(fingerprint)
    labels_per_text = df.groupby("fingerprint")["label"].transform("nunique")
    counts["conflicting_label_rows"] = int((labels_per_text > 1).sum())
    df = df[labels_per_text == 1].drop_duplicates("fingerprint")
    counts["after_deduplication"] = len(df)

    columns = ["title", "text", "title_raw", "text_raw", "label"]
    return df[columns].reset_index(drop=True), counts


def split_frame(df: pd.DataFrame, val_size: float, test_size: float, seed: int):
    """Stratified train/validation/test split."""
    train, holdout = train_test_split(
        df, test_size=val_size + test_size, stratify=df["label"], random_state=seed
    )
    val, test = train_test_split(
        holdout,
        test_size=test_size / (val_size + test_size),
        stratify=holdout["label"],
        random_state=seed,
    )
    return train, val, test


def reuters_share(df: pd.DataFrame, column: str) -> dict[str, float]:
    """Share of articles per class that still contain the Reuters agency tag."""
    has_tag = df[column].str.contains("(Reuters)", regex=False)
    share = has_tag.groupby(df["label"]).mean()
    return {
        "real": round(float(share.get(REAL, 0)), 4),
        "fake": round(float(share.get(FAKE, 0)), 4),
    }


def clean() -> dict:
    """Run the cleaning stage end to end."""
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
