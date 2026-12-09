"""Shared chart style so every figure in the project looks the same."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

FIG_DIR = Path(__file__).resolve().parents[1] / "figures"

# Categorical colours, used in this fixed order (colour-blind-safe pairing)
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"

TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"

# Single-hue sequential scale for magnitudes (goal rate, xG): light = low, dark = high
SEQ_BLUES = LinearSegmentedColormap.from_list(
    "seq_blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": TEXT_MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "text.color": TEXT,
        "legend.frameon": False,
    })


def save(fig, name: str) -> Path:
    """Save a figure as figures/<name>.png and return the path."""
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, facecolor="white")
    return path
