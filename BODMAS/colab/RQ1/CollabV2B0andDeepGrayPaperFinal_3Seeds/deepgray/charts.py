# -*- coding: utf-8 -*-
"""Chart style and drawing/saving helpers shared by both stages (the single place that defines colours and line styles).

Conventions (light mode only, card background #fcfcfb so that charts stay readable even when the notebook uses a dark theme):
- Colour by entity, fixed in every chart: train blue, val orange, test teal.
- Thin strokes, solid hairline grid, gaps between bars, a legend when there are 2 or more series, a single y axis.
- Every chart comes with a table of its numbers (CSV) because the teal colour has a contrast below 3:1 on a light background.
"""
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

BACKGROUND = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SPLIT_COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}   # slot 1, 2, 3
SPLIT_LABELS = {"train": "Training", "val": "Validation", "test": "Test"}   # display names of the subsets
SERIES = list(SPLIT_COLORS.values())
_BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]   # steps 100 to 700
BLUE_CMAP = LinearSegmentedColormap.from_list("blue", _BLUE_RAMP)

# rcParams that apply only inside `with plt.rc_context(STYLE):` so the notebook's global plotting style is not changed
STYLE = {
    "figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND, "savefig.facecolor": BACKGROUND,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_SECONDARY, "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
    "text.color": INK, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "legend.frameon": False, "figure.dpi": 100, "image.interpolation": "nearest",
}


def show_table(df):
    """Display a DataFrame nicely in a notebook, or print it as text when running outside a notebook."""
    try:
        from IPython.display import display
        display(df)
    except ImportError:
        print(df.to_string())


def ensure_dir(folder):
    if not folder:
        return None
    p = Path(folder)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save(fig, table, folder, name):
    """Save the figure (PNG) and the table (CSV, UTF-8 with BOM) if a folder is given."""
    if folder is None:
        return
    if fig is not None:
        fig.savefig(folder / f"{name}.png", dpi=150, bbox_inches="tight", facecolor=BACKGROUND)
    if table is not None:
        table.to_csv(folder / f"{name}.csv", encoding="utf-8-sig")
    print(f"Saved to {folder}: {name}" + (".png" if fig is not None else "") + (" and .csv" if table is not None else ""))


def new_figure(width, height, **kw):
    return plt.subplots(figsize=(width, height), facecolor=BACKGROUND, **kw)


def style_axes(ax, grid_axis):
    """'Whisper' style axes: no top and right spines, solid hairline grid along `grid_axis`."""
    ax.set_facecolor(BACKGROUND)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=AXIS, labelcolor=INK_SECONDARY, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def add_title(ax, title, subtitle=None):
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=24 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=INK_SECONDARY, fontsize=9, va="bottom")


def short_number(v, _pos=None):
    """Compact number on an axis: 0, 500, 1K, 12K."""
    return f"{v / 1000:g}K" if abs(v) >= 1000 else f"{v:g}"


def show_figure(fig):
    """Show the figure in a notebook; outside a notebook (no display) silently skip it."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*non-interactive.*")
        plt.show()
    plt.close(fig)


def bar_chart(ax, cats, series, stacked=False, title="", ylabel="", annotate=True):
    """Thin bars, one fixed colour per series; background-coloured gap between segments; value labels; legend when >= 2 series."""
    x = np.arange(len(cats))
    names = list(series)
    n = len(names)
    width = 0.62 if stacked else 0.8 / n
    bottom = np.zeros(len(cats))
    for i, name in enumerate(names):
        vals = np.asarray(series[name], dtype=float)
        pos = x if stacked else x - 0.4 + width * (i + 0.5)
        ax.bar(pos, vals, width=width * 0.92, bottom=bottom if stacked else None, color=SERIES[i % 3],
               edgecolor=BACKGROUND, linewidth=1.5, label=name)
        if annotate and not stacked:
            for px, v in zip(pos, vals):
                if v > 0:
                    ax.text(px, v, f"{int(v):,}", ha="center", va="bottom", fontsize=7, color=INK_SECONDARY)
        if stacked:
            bottom = bottom + vals
    if annotate and stacked:
        for px, v in zip(x, bottom):
            ax.text(px, v, f"{int(v):,}", ha="center", va="bottom", fontsize=7, color=INK_SECONDARY)
    ax.set_xticks(x, cats, rotation=25 if len(cats) > 6 else 0, ha="right" if len(cats) > 6 else "center")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if n >= 2:
        ax.legend(loc="upper right", ncol=n)
    ax.margins(y=0.12)
