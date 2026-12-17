# Builds the text the model reads: headline and body joined into one string.
# The same function is used in training and in the API.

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
