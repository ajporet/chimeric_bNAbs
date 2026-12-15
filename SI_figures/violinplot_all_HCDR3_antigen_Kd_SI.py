#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stacked violin plots of -log Kd for every SNV (H3 / H1 / H9 stacked),
one figure per HCDR3 (CDR3 column: 0 = CR9114, 1 = CR6261).

Single-mutation sites: split violin (WT left, mutant right).
Sites with two alternative mutations: three full violins (WT, mut 1, mut 2).

Each violin shows: KDE shape and a dashed median line. Group sizes (N=) are
printed above each panel, colored to match their violin.
"""

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
DATA_TSV = "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera_annotated_data.tsv"
OUT_TEMPLATE = "snv_violins_{hcdr3}.pdf"

HCDR3_COL = "CDR3"
HCDR3_LABELS = {0: "CR9114", 1: "CR6261"}    # value in the CDR3 column -> HCDR3 name

# thresh : detection limit (bottom of the y-axis, labelled "≤thresh")
# ymax   : top of the y-axis; None = max over the whole dataset, rounded up to 0.5
ANTIGENS = {
    "H1": {"thresh": 7.0, "ymax": None},
    "H9": {"thresh": 7.0, "ymax": None},
    "H3": {"thresh": 6.5, "ymax": 9.5},

}

SAME_SITE_PAIRS = [("S35N", "S35R"), ("N66K", "N66A"), ("S85N", "S85G"), ("K82I", "K82D")]

PLOT_ORDER = ["T29P", "A87V", "S35N_S35R", "N66K_N66A", "K82I_K82D", "S85N_S85G",
              "S83F", "A65T", "F30S", "S36N", "I57S", "T64S"]

WT_COLOR, BLUE, ORANGE, GREY = "#bdbdbd", "#a6cee3", "#fdbf6f", "#636363"
MUT_COLORS = {
    "T29P": [ORANGE],            "A87V": [ORANGE],
    "S35N_S35R": [BLUE, ORANGE], "N66K_N66A": [BLUE, ORANGE],
    "K82I_K82D": [BLUE, ORANGE], "S85N_S85G": [BLUE, ORANGE],
    "S83F": [GREY],              "A65T": [GREY],
    "F30S": [BLUE],              "S36N": [BLUE],
    "I57S": [BLUE],              "T64S": [BLUE],
}

# Optional legend on the top panel, e.g. {WT_COLOR: "Germline", BLUE: "...", ORANGE: "..."}
LEGEND_LABELS = {}

# Layout / style
SNV_SPACE = 1.5            # gap between sites
BETWEEN_SPACE = 1.1        # gap between violins within a paired site
VIOLIN_WIDTH = 0.9
KDE_BW = 0.15
OUTLINE_W = 0.8
MEDIAN_W = 1.3             # dashed median line width
MEDIAN_DASH = (0, (3.5, 2))
FONTSIZE = 12
SMALL_FONT = 6.5
N_DARKEN = 0.35            # 0 = exact violin color; higher = darker (the pale violin colors
                           # are hard to read as text on a white background)
N_LINE_STEP = 8.0          # points between stacked N= lines
BAND_COLOR = "#f5f5f5"
GRID_COLOR = "#e6e6e6"
PANEL_HEIGHT = 2.6
FIG_WIDTH = 13
HSPACE = 0.65              # vertical space between panels (room for x labels + N labels)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
def load_data(path=DATA_TSV):
    df = pd.read_csv(path, sep="\t", dtype={"geno": str, "lm_name": str})
    if HCDR3_COL not in df.columns:
        raise KeyError(f"Column '{HCDR3_COL}' not found. Available columns:\n{list(df.columns)}\n"
                       f"Set HCDR3_COL at the top of the script.")
    df[HCDR3_COL] = pd.to_numeric(df[HCDR3_COL], errors="coerce")
    for a, b in SAME_SITE_PAIRS:   # 0 = WT, 1 = first mutation, 2 = second mutation
        df[f"{a}_{b}"] = np.select([df[a] == 1, df[b] == 1], [1, 2], default=0)
    return df


def antigen_data(df, ant):
    """Reliable, non-censored measurements for one antigen."""
    keep = (df[f"low_Kd_{ant}"] == 0) & (df[f"reliable_data_{ant}"] == 1)
    return df.loc[keep]


def get_y_limits(df):
    limits = {}
    for ant, cfg in ANTIGENS.items():
        hi = cfg["ymax"]
        if hi is None:
            hi = np.ceil(antigen_data(df, ant)[f"kd_mean_chimera_{ant}"].max() * 2) / 2
        limits[ant] = (cfg["thresh"], hi)
    return limits


# ---------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------
def get_layout(order=PLOT_ORDER):
    """[(mutation, [x positions])]: 1 position for split violins, 3 for paired sites."""
    layout, x = [], 0.0
    for mut in order:
        n = 3 if "_" in mut else 1
        x += SNV_SPACE
        positions = [x + i * BETWEEN_SPACE for i in range(n)]
        x = positions[-1]
        layout.append((mut, positions))
    return layout


# ---------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------
def _can_kde(values):
    return len(values) >= 3 and np.ptp(values) > 0


def _profile(values, half_width, n=300):
    y = np.linspace(values.min(), values.max(), n)
    dens = gaussian_kde(values, bw_method=KDE_BW)(y)
    return y, dens / dens.max() * half_width


def _text_color(color):
    """Violin color, optionally darkened so it is legible as text."""
    return tuple(np.array(mcolors.to_rgb(color)) * (1 - N_DARKEN))


def _label_n(ax, x, counts, colors):
    """N labels above the panel, one line per group, each in its violin's color.
    The first group (germline) is the top line."""
    k = len(counts)
    for j, (n, color) in enumerate(zip(counts, colors)):
        ax.annotate(f"N={n}", xy=(x, 1.0), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, 2 + (k - 1 - j) * N_LINE_STEP), textcoords="offset points",
                    ha="center", va="bottom", fontsize=SMALL_FONT,
                    color=_text_color(color), annotation_clip=False)


def draw_group(ax, pos, values, color, side=0):
    """side: 0 = full violin, -1 = left half, +1 = right half."""
    if len(values) == 0:
        return
    hw = VIOLIN_WIDTH / 2
    med = np.median(values)
    med_half_width = hw * 0.8            # fallback when there is no violin shape

    # violin body
    if _can_kde(values):
        y, w = _profile(values, hw)
        left = pos - w if side <= 0 else np.full_like(w, pos)
        right = pos + w if side >= 0 else np.full_like(w, pos)
        ax.fill_betweenx(y, left, right, color=color, alpha=0.9, lw=0, zorder=2)
        if side <= 0:
            ax.plot(left, y, color="k", lw=OUTLINE_W, zorder=3)
        if side >= 0:
            ax.plot(right, y, color="k", lw=OUTLINE_W, zorder=3)
        med_half_width = np.interp(med, y, w)    # violin width at the median

    # dashed median line, spanning the violin at the median height
    x0 = pos - med_half_width if side <= 0 else pos
    x1 = pos + med_half_width if side >= 0 else pos
    ax.hlines(med, x0, x1, color="k", lw=MEDIAN_W, linestyle=MEDIAN_DASH, zorder=6)


def draw_missing(ax, pos, y):
    ax.scatter(pos, y, s=30, c="k", marker="x", zorder=5)


def draw_site(ax, data, kd_col, mut, positions, y_missing):
    colors = [WT_COLOR] + MUT_COLORS[mut]

    if len(positions) == 3:                                    # paired site: full violins
        for state, (pos, color) in enumerate(zip(positions, colors)):
            values = data.loc[data[mut] == state, kd_col].to_numpy()
            if len(values) == 0:
                draw_missing(ax, pos, y_missing)
            else:
                draw_group(ax, pos, values, color, side=0)
            _label_n(ax, pos, [len(values)], [color])          # one violin per position
    else:                                                      # two-allele site: split violin
        pos = positions[0]
        wt = data.loc[data[mut] == 0, kd_col].to_numpy()
        mt = data.loc[data[mut] == 1, kd_col].to_numpy()
        draw_group(ax, pos, wt, colors[0], side=-1)
        draw_group(ax, pos, mt, colors[1], side=+1)
        both = np.concatenate([wt, mt])
        if len(both):
            ax.vlines(pos, both.min(), both.max(), color="k", lw=0.5, alpha=0.5, zorder=3)
        _label_n(ax, pos, [len(wt), len(mt)], colors[:2])      # germline line, then mutant line


# ---------------------------------------------------------------------
# Panels and figures
# ---------------------------------------------------------------------
def plot_panel(ax, data, ant, y_lim, layout):
    kd_col = f"kd_mean_chimera_{ant}"
    y_lo, y_hi = y_lim
    y_missing = y_lo + 0.1 * (y_hi - y_lo)

    for i, (mut, positions) in enumerate(layout):
        if i % 2 == 0:                                         # alternating background bands
            ax.axvspan(positions[0] - SNV_SPACE / 2, positions[-1] + SNV_SPACE / 2,
                       color=BAND_COLOR, lw=0, zorder=0)
        draw_site(ax, data, kd_col, mut, positions, y_missing)

    # x axis (labels on every panel)
    ax.set_xticks([np.mean(p) for _, p in layout])
    ax.set_xticklabels([m.replace("_", "\n") for m, _ in layout], fontsize=FONTSIZE - 1)
    ax.set_xlim(layout[0][1][0] - SNV_SPACE, layout[-1][1][-1] + SNV_SPACE)

    # y axis
    ticks = np.arange(y_lo, y_hi + 1e-9, 1.0)
    ax.set_yticks(ticks)
    ax.set_yticklabels([("\u2264" if i == 0 else "") + f"{t:g}" for i, t in enumerate(ticks)],
                       fontsize=FONTSIZE)
    ax.set_ylim(y_lo, y_hi)
    ax.set_ylabel(rf"$-\log K_D$ ({ant})", fontsize=FONTSIZE)

    ax.yaxis.grid(True, color=GRID_COLOR, lw=0.6, zorder=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", length=4, width=0.8)


def make_figure(df, code, y_limits):
    label = HCDR3_LABELS[code]
    layout = get_layout()
    sub = df.loc[df[HCDR3_COL] == code]
    print(f"{label} HCDR3: {len(sub)} variants")

    n_ant = len(ANTIGENS)
    fig, axes = plt.subplots(n_ant, 1, sharex=False, dpi=300,
                             figsize=(FIG_WIDTH, PANEL_HEIGHT * n_ant + 0.8),
                             gridspec_kw={"hspace": HSPACE})
    axes = np.atleast_1d(axes)

    for ax, ant in zip(axes, ANTIGENS):
        plot_panel(ax, antigen_data(sub, ant), ant, y_limits[ant], layout)

    axes[-1].set_xlabel("SNV", fontsize=FONTSIZE)
    axes[0].set_title(f"{label} HCDR3", fontsize=FONTSIZE + 2, loc="left", pad=28)

    if LEGEND_LABELS:
        handles = [Patch(facecolor=c, edgecolor="k", lw=0.6, label=l)
                   for c, l in LEGEND_LABELS.items()]
        axes[0].legend(handles=handles, frameon=False, fontsize=FONTSIZE - 2,
                       loc="lower right", bbox_to_anchor=(1.0, 1.12), ncol=len(handles))

    # key for the summary glyphs
    fig.text(0.99, 0.005,
             "dashed line = median   "
             "N = variants per group (two-allele sites: top = germline, bottom = mutant)",
             ha="right", va="bottom", fontsize=SMALL_FONT + 0.5, color="#555555")
    return fig


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    df = load_data()
    y_limits = get_y_limits(df)               # same axes for both figures

    for code, label in HCDR3_LABELS.items():
        fig = make_figure(df, code, y_limits)
        fig.savefig(OUT_TEMPLATE.format(hcdr3=label), bbox_inches="tight")
        plt.show()


if __name__ == "__main__":
    main()