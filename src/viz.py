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


def shot_map(ax, pitch, shots, title: str, subtitle: str = "", size_scale: float = 700):
    """Draw shots on a half pitch: marker size = xG, filled orange = goal, hollow blue = no goal.

    `shots` needs x, y, xg and is_goal columns (StatsBomb coordinates).
    """
    misses = shots[shots["is_goal"] == 0]
    goals = shots[shots["is_goal"] == 1]
    pitch.scatter(misses.x, misses.y, s=misses.xg * size_scale + 12, ax=ax, facecolor="none",
                  edgecolor=BLUE, linewidth=1.2, alpha=0.8, zorder=3)
    pitch.scatter(goals.x, goals.y, s=goals.xg * size_scale + 12, ax=ax, color=ORANGE,
                  edgecolor="white", linewidth=0.8, zorder=4)
    lines = subtitle.count("\n") + 1 if subtitle else 0
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT, pad=6 + 13 * lines)
    if subtitle:
        ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=9, color=TEXT_MUTED, va="bottom",
                linespacing=1.4)


def shot_map_legend(ax, pitch, size_scale: float = 700):
    """Legend explaining marker size (xG) and colour (goal / no goal)."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor=ORANGE, markeredgecolor="white", markersize=9, label="Goal"),
               Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=BLUE, markersize=9, label="No goal")]
    for v in (0.05, 0.2, 0.5):
        handles.append(Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=TEXT_MUTED,
                              markersize=((v * size_scale + 12) ** 0.5), label=f"xG {v}"))
    ax.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.0), frameon=False,
              fontsize=8.5, handletextpad=0.3, columnspacing=1.2)
