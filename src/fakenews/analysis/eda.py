"""
This file plots the initial graphs to explore the dataset.
It shows the number of real and fake news articles, article lengths,
source traces in the raw data, and the most frequently occurring words in each class.
The source traces graph illustrates why the cleaning step is necessary. The graphs are saved in the
"reports/figures" folder.

"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from fakenews.config import load_params, resolve
from fakenews.data.validate import FAKE, REAL
from fakenews.plotting import COLORS, INK, apply_style, horizontal_bars, save, vertical_bars

logger = logging.getLogger(__name__)

# (name, column, regex) for each artefact I count in the raw data
ARTIFACTS = [
    ("(Reuters) tag", "text_raw", r"\(Reuters\)"),
    ("Publisher in title", "title_raw", r"\s[-|]\s(?:The New York Times|Breitbart)\s*$"),
    ("Media tag in title", "title_raw", r"[\[(](?:VIDEO|WATCH|IMAGES?|TWEETS?)[\])]"),
    ("'Featured image' credit", "text_raw", r"Featured image"),
    ("URL", "text_raw", r"https?://|www\."),
    ("Twitter handle", "text_raw", r"@\w{2,}"),
]


def load_all() -> pd.DataFrame:
    out_dir = resolve(load_params()["clean"]["output_dir"])
    return pd.concat(
        [pd.read_parquet(out_dir / f"{name}.parquet") for name in ("train", "val", "test")],
        ignore_index=True,
    )


def plot_class_balance(df: pd.DataFrame, ax) -> None:
    counts = [int((df["label"] == REAL).sum()), int((df["label"] == FAKE).sum())]
    bars = ax.bar(list(COLORS), counts, color=list(COLORS.values()), width=0.55)
    ax.bar_label(bars, labels=[f"{c:,}" for c in counts], padding=3)
    ax.set_title("Class balance after cleaning")
    ax.set_ylabel("Articles")
    vertical_bars(ax)


def plot_length(df: pd.DataFrame, ax) -> None:
    words = df["text"].str.split().str.len()
    bins = np.logspace(1.3, 4.2, 50)
    for name, label in (("Real", REAL), ("Fake", FAKE)):
        ax.hist(words[df["label"] == label], bins=bins, alpha=0.6, color=COLORS[name], label=name)
    ax.grid(axis="y")
    ax.set_xscale("log")
    ax.set_title("Article length")
    ax.set_xlabel("Words per article (log scale)")
    ax.set_ylabel("Articles")
    ax.legend(frameon=False)


def plot_artifacts(df: pd.DataFrame, ax) -> None:
    rows = []
    for name, column, pattern in ARTIFACTS:
        share = df[column].str.contains(pattern, regex=True).groupby(df["label"]).mean() * 100
        rows.append((name, share[REAL], share[FAKE]))
    names, real, fake = zip(*rows[::-1], strict=True)
    y = np.arange(len(names))
    for offset, values, name in ((0.2, real, "Real"), (-0.2, fake, "Fake")):
        bars = ax.barh(y + offset, values, height=0.36, color=COLORS[name], label=name)
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=4, fontsize=8, color=INK)
    ax.set_yticks(y, names)
    ax.set_xlim(0, max(real + fake) * 1.12)
    ax.set_xlabel("Articles containing the artefact (%)")
    ax.set_title("Source artefacts in the raw data")
    ax.legend(loc="lower right")
    horizontal_bars(ax)


def plot_top_terms(df: pd.DataFrame, ax_real, ax_fake, n: int = 15) -> None:

    vectorizer = CountVectorizer(stop_words="english", min_df=50, binary=True, max_features=20000)
    matrix = vectorizer.fit_transform(df["text"])
    terms = vectorizer.get_feature_names_out()
    is_fake = (df["label"] == FAKE).to_numpy()
    diff = (
        np.asarray(matrix[is_fake].mean(axis=0)).ravel()
        - np.asarray(matrix[~is_fake].mean(axis=0)).ravel()
    ) * 100
    order = np.argsort(diff)
    for ax, idx, name in ((ax_real, order[:n], "Real"), (ax_fake, order[-n:][::-1], "Fake")):
        ax.barh(terms[idx][::-1], np.abs(diff[idx])[::-1], color=COLORS[name])
        ax.set_title(f"Terms over-represented in {name.lower()} articles")
        ax.set_xlabel("Difference in document frequency (pp)")
        horizontal_bars(ax)


def run() -> None:
    df = load_all()
    fig_dir = resolve(load_params()["eda"]["figure_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    apply_style()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    plot_class_balance(df, axes[0])
    plot_length(df, axes[1])
    save(fig, fig_dir / "eda_overview.png")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    plot_artifacts(df, ax)
    save(fig, fig_dir / "eda_source_artifacts.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    plot_top_terms(df, axes[0], axes[1])
    save(fig, fig_dir / "eda_top_terms.png")
    logger.info("Figures written to %s", fig_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run()
