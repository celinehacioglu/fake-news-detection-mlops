# This file prepares the text that the model will read.
# It combines the headline and body of each news article into a single text, separating them with a
# period.
# This same combination is used in both training and the API,
# so the model reads a new news article in the same format it encountered during training.
# There are two options: the cleaned version of the news article or the raw version.
# The raw version is used solely to measure the effect of cleaning on the results.

import pandas as pd

VARIANTS = {
    "raw": ("title_raw", "text_raw"),
    "clean": ("title", "text"),
}


def combine(title: str, text: str) -> str:

    return f"{title}. {text}" if title else text


def build_input(df: pd.DataFrame, variant: str = "clean") -> pd.Series:

    title_col, text_col = VARIANTS[variant]
    return pd.Series(
        [combine(t, x) for t, x in zip(df[title_col], df[text_col], strict=True)], index=df.index
    )
