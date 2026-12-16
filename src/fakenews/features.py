"""Build the one text field that the models actually train on."""

import pandas as pd

# Columns used by each data variant: (title column, body column)
VARIANTS = {
    "raw": ("title_raw", "text_raw"),  # the text as published, artefacts still in it
    "clean": ("title", "text"),  # the text after cleaning
}


def combine(title: str, text: str) -> str:
    """Stick the title and the body together. Both training and live predictions use this."""
    return f"{title}. {text}" if title else text


def build_input(df: pd.DataFrame, variant: str = "clean") -> pd.Series:
    """Build the model input for each row in a split."""
    title_col, text_col = VARIANTS[variant]
    return pd.Series(
        [combine(t, x) for t, x in zip(df[title_col], df[text_col], strict=True)], index=df.index
    )
