import pandas as pd
import pandera.errors
import pytest

from fakenews.data.validate import FAKE, RAW_SCHEMA, REAL, build_report, check_label_semantics


def make_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "title": [
                "Senate passes bill",
                "SHOCKING truth revealed",
                None,
                "SHOCKING truth revealed",
            ],
            "text": [
                "WASHINGTON (Reuters) - The Senate passed a bill on Tuesday.",
                "You will not believe what happened next.",
                "LONDON (Reuters) - Markets rose on Monday.",
                "You will not believe what happened next.",
            ],
            "label": [REAL, FAKE, REAL, FAKE],
        }
    )


def test_schema_accepts_valid_frame():
    RAW_SCHEMA.validate(make_df())


def test_schema_rejects_unknown_label():
    df = make_df()
    df.loc[0, "label"] = 2
    with pytest.raises(pandera.errors.SchemaError):
        RAW_SCHEMA.validate(df)


def test_schema_rejects_unexpected_column():
    df = make_df().assign(subject="politics")
    with pytest.raises((pandera.errors.SchemaError, pandera.errors.SchemaErrors)):
        RAW_SCHEMA.validate(df)


def test_label_semantics_detects_inverted_labels():
    df = make_df()
    df["label"] = 1 - df["label"]
    with pytest.raises(ValueError, match="inverted"):
        check_label_semantics(df)


def test_report_counts_quality_issues():
    report = build_report(make_df())
    assert report["rows"] == 4
    assert report["label_counts"] == {"real": 2, "fake": 2}
    assert report["missing_title"] == 1
    assert report["duplicate_rows"] == 1
