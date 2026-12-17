# This file keeps the look of every figure in one place.
# The EDA figures and the evaluation figures use the same colours, the same fonts and the same
# light grid, so the figures in the reports folder look like one set.
# Real news is always blue and fake news is always red.
# The helper functions here only change how a figure looks, they never change the numbers.

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED, GREY = "#2a78d6", "#e34948", "#8a8f98"
INK, MUTED, GRID = "#1f2430", "#5f6673", "#e3e6eb"
COLORS = {"Real": BLUE, "Fake": RED}
DPI = 200


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "axes.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def horizontal_bars(ax) -> None:
    ax.grid(axis="x")
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.tick_params(axis="y", colors=INK)


def vertical_bars(ax) -> None:
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="x", colors=INK)


def save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
