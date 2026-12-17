import pandas as pd

from fakenews.data.clean import assign_split, clean_frame, split_frame
from fakenews.data.validate import FAKE, REAL
from fakenews.text import TEXT_PATTERNS, TITLE_PATTERNS, strip_artifacts

BODY = "The Senate passed a bill on Tuesday after a long debate about the federal budget. " * 4


def test_reuters_dateline_is_removed():
    cleaned = strip_artifacts("WASHINGTON (Reuters) - The Senate passed a bill.", TEXT_PATTERNS)
    assert cleaned == "The Senate passed a bill."


def test_links_handles_and_image_credits_are_removed():
    raw = "He said so @realDonaldTrump https://t.co/abc today. Featured image via Getty Images"
    cleaned = strip_artifacts(raw, TEXT_PATTERNS)
    assert "@" not in cleaned and "http" not in cleaned and "Featured image" not in cleaned
    assert cleaned.startswith("He said so")


def test_publisher_suffix_and_media_tags_are_removed_from_titles():
    assert strip_artifacts("Budget Deal Reached - The New York Times", TITLE_PATTERNS) == (
        "Budget Deal Reached"
    )
    assert strip_artifacts("Senator SLAMS rival [VIDEO]", TITLE_PATTERNS) == "Senator SLAMS rival"


def test_clean_frame_removes_duplicates_short_and_conflicting_rows():
    df = pd.DataFrame(
        {
            "title": ["a", "b", "c", "d", "e", None],
            "text": [
                "WASHINGTON (Reuters) - " + BODY,  # kept
                BODY,  # duplicate of the first row once the dateline is gone
                "too short",  # dropped: below the length threshold
                "Conflict " + BODY,  # same text with two labels: both dropped
                "Conflict " + BODY,
                None,  # dropped: missing text
            ],
            "label": [REAL, REAL, FAKE, REAL, FAKE, FAKE],
        }
    )
    cleaned, counts = clean_frame(df, min_text_chars=200)
    assert len(cleaned) == 1
    assert counts["conflicting_label_rows"] == 2
    assert "(Reuters)" not in cleaned.loc[0, "text"]
    assert "(Reuters)" in cleaned.loc[0, "text_raw"]


def test_split_is_disjoint_and_close_to_the_requested_sizes():
    df = pd.DataFrame({"text_raw": [f"Article number {i} about the budget." for i in range(4000)]})
    train, val, test = split_frame(df, val_size=0.15, test_size=0.15, seed=42)
    assert len(train) + len(val) + len(test) == 4000
    assert not set(train["text_raw"]) & set(test["text_raw"])
    assert not set(val["text_raw"]) & set(test["text_raw"])
    assert 0.67 < len(train) / 4000 < 0.73
    assert 0.13 < len(test) / 4000 < 0.17


def test_split_of_an_article_does_not_depend_on_the_other_articles():
    df = pd.DataFrame({"text_raw": [f"Article number {i} about the budget." for i in range(1000)]})
    _, _, test_full = split_frame(df, val_size=0.15, test_size=0.15, seed=42)
    _, _, test_half = split_frame(df.iloc[::2], val_size=0.15, test_size=0.15, seed=42)
    assert set(test_half["text_raw"]) <= set(test_full["text_raw"])
    assert assign_split("same article", 0.15, 0.15, seed=42) == assign_split(
        "same article", 0.15, 0.15, seed=42
    )
