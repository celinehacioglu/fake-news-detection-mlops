# This file is the second step of the project. It checks the raw data before anything else is built
# on top of it.
# It deletes the extra row number column that comes with the CSV file.
# Then, it examines the columns and their types, the number of rows, and the balance between real
# and fake news.
# If there is a problem, the step stops and returns an error. It also verifies which label
# corresponds to real news.
# The class that contains the “Reuters” tag more often must be the real news class. Since the labels
# are reversed on the dataset page,
# this check ensures that all subsequent results are not reversed. As final step,
# it saves a brief report containing statistics such as missing values and duplicate rows.

import json
import logging
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

from fakenews.config import load_params, resolve

logger = logging.getLogger(__name__)


REAL, FAKE = 0, 1

RAW_SCHEMA = pa.DataFrameSchema(
    {
        "title": pa.Column(str, nullable=True),
        "text": pa.Column(str, nullable=True),
        "label": pa.Column(int, pa.Check.isin([REAL, FAKE])),
    },
    strict=True,
)


def load_raw(path: Path) -> pd.DataFrame:

    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def check_label_semantics(df: pd.DataFrame) -> dict[str, float]:

    has_tag = df["text"].fillna("").str.contains("(Reuters)", regex=False)
    share = has_tag.groupby(df["label"]).mean()
    if share[REAL] <= share[FAKE]:
        raise ValueError(
            f"Label semantics look inverted: Reuters share by label = {share.to_dict()}"
        )
    return {
        "reuters_share_real": round(float(share[REAL]), 4),
        "reuters_share_fake": round(float(share[FAKE]), 4),
    }


def build_report(df: pd.DataFrame) -> dict:

    text = df["text"].fillna("")
    return {
        "rows": int(len(df)),
        "label_counts": {
            "real": int((df["label"] == REAL).sum()),
            "fake": int((df["label"] == FAKE).sum()),
        },
        "missing_title": int(df["title"].isna().sum()),
        "missing_text": int(df["text"].isna().sum()),
        "duplicate_rows": int(df.duplicated(["title", "text", "label"]).sum()),
        "duplicate_texts": int(df["text"].duplicated().sum()),
        "texts_under_50_chars": int((text.str.len() < 50).sum()),
        "label_semantics": check_label_semantics(df),
    }


def validate() -> dict:

    params = load_params()
    cfg = params["validation"]
    df = load_raw(resolve(params["data"]["raw_path"]))

    RAW_SCHEMA.validate(df)

    if len(df) != cfg["expected_rows"]:
        raise ValueError(f"Expected {cfg['expected_rows']} rows, found {len(df)}")

    minority_share = df["label"].value_counts(normalize=True).min()
    if minority_share < cfg["min_class_share"]:
        raise ValueError(f"Minority class share {minority_share:.2f} is below the threshold")

    report = build_report(df)
    report_path = resolve(cfg["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("Validation passed, report written to %s", report_path)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(json.dumps(validate(), indent=2))
