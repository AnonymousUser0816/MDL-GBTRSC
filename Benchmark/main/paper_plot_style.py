# -*- coding: utf-8 -*-
"""Unified paper-style plotting system for MDL-GBTRSC experiments.

The module deliberately contains only presentation logic. It does not alter
algorithms, metrics, data preprocessing, statistical tests, or experiment paths.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# Muted, color-blind-conscious palette designed to remain legible in print.
COLORS = {
    "primary": "#315B7D",      # steel blue
    "secondary": "#C9872E",    # muted ochre
    "teal": "#3C8875",         # muted teal
    "vermillion": "#B95849",   # muted vermillion
    "purple": "#75638F",       # slate purple
    "olive": "#7B8D55",        # muted olive
    "sky": "#6D9FC2",          # soft blue
    "rose": "#B77A86",         # muted rose
    "gray": "#7D8790",         # medium gray
    "dark": "#30363B",         # near-black
    "mid": "#AAB2B8",          # light-mid gray
    "light": "#E7EBEE",        # light gray
    "very_light": "#F4F6F7",   # panel gray
}

METHOD_COLORS = {
    "MDL-GBTRSC": COLORS["primary"],
    "STSC-FK": COLORS["secondary"],
    "N-DSC": COLORS["teal"],
    "FastSC": COLORS["vermillion"],
    "SC-kNN": COLORS["purple"],
    "SC-RBF": COLORS["olive"],
    "GBCT": "#9A6A52",
    "MDMSC": COLORS["sky"],
    "GBSC": COLORS["rose"],
    "GMM-SC": COLORS["gray"],
}

# 20 coordinated qualitative colors for cluster visualization.
CLASS_PALETTE = (
    "#315B7D", "#C9872E", "#3C8875", "#B95849", "#75638F",
    "#7B8D55", "#6D9FC2", "#B77A86", "#6E7680", "#8B6F47",
    "#4D7897", "#D39A53", "#62A08E", "#C87869", "#9081A7",
    "#96A36F", "#8BB5CF", "#C99AA4", "#91989F", "#AA8B63",
)

MARKERS = ("o", "s", "D", "^", "v", "P", "X", "h", ">")


def apply_paper_style() -> None:
    """Apply a compact journal-style Matplotlib configuration."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 10.0,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.6,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.7,
        "lines.markersize": 5.0,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "axes.edgecolor": COLORS["dark"],
        "axes.labelcolor": COLORS["dark"],
        "text.color": COLORS["dark"],
        "xtick.color": COLORS["dark"],
        "ytick.color": COLORS["dark"],
        "grid.color": COLORS["mid"],
        "grid.linewidth": 0.55,
        "grid.alpha": 0.22,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def polish_axes(ax, *, grid_axis: str | None = "y", remove_spines: Sequence[str] = ("top", "right")):
    for side in remove_spines:
        if side in ax.spines:
            ax.spines[side].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="-", zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)
    return ax


def save_figure(fig, stem: Path, *, dpi: int = 600, tight: bool = True) -> None:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"bbox_inches": "tight", "pad_inches": 0.025} if tight else {}
    fig.savefig(stem.with_suffix(".pdf"), **kwargs)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, **kwargs)
    plt.close(fig)


def class_colors(k: int) -> list[str]:
    if k <= len(CLASS_PALETTE):
        return list(CLASS_PALETTE[:k])
    cmap = plt.get_cmap("tab20", k)
    return [mpl.colors.to_hex(cmap(i)) for i in range(k)]


def method_color(method: str) -> str:
    return METHOD_COLORS.get(str(method), COLORS["gray"])


def marker_for(index: int) -> str:
    return MARKERS[index % len(MARKERS)]


def lighten(hex_color: str, amount: float = 0.65) -> tuple[float, float, float]:
    """Mix a color with white. amount=0 keeps original; amount=1 gives white."""
    rgb = np.asarray(mpl.colors.to_rgb(hex_color), dtype=float)
    return tuple(rgb + (1.0 - rgb) * float(np.clip(amount, 0.0, 1.0)))
