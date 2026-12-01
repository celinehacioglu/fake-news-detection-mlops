"""Turn articles into the single text field the models are trained on."""

import pandas as pd

# Which columns each data variant uses: (title column, body column)
VARIANTS = {
    "raw": ("title_raw", "text_raw"),  # as published, source artefacts included
    "clean": ("title", "text"),  # after the cleaning stage
}


def combine(title: str, text: str) -> str:
    """Join title and body. Used for training and for live predictions alike."""
    return f"{title}. {text}" if title else text


def build_input(df: pd.DataFrame, variant: str = "clean") -> pd.Series:
    """Return the model input for every row of a split."""
    title_col, text_col = VARIANTS[variant]
    return pd.Series(
        [combine(t, x) for t, x in zip(df[title_col], df[text_col], strict=True)], index=df.index
    )
