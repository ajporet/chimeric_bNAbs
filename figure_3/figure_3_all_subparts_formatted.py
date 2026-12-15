#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Final figure pieces (matched fonts / line weights / colors):
  1) figure_row_delta_firstorder.pdf : [H1 delta vs fraction CR9114] [H9 delta ...] [first-order beta scatter]
  2) 2nd_order_heatmap_{H1,H9}_figure_3cd.pdf : separate heatmaps with SNV-origin tracks, same style block

Created on Fri Jun  5 16:20:46 2026
@author: Alexandra
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats
import seaborn as sns
from statsmodels.nonparametric.smoothers_lowess import lowess

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import offset_copy, blended_transform_factory, ScaledTranslation

sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts')
plt.style.use('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera.mplstyle')
from common_chimera_variables import lm_input_mut_order, CR9114_muts, CR6261_muts

np.random.seed(464729)

# =====================================================================
# STYLE: one place controls every figure below
# =====================================================================
SAVE = True
OUT_DIR = Path(".")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY = "#1f77b4", "#ff7f00", "#808080"
GUIDE = "0.3"                          # dashed / zero / reference lines

S = dict(
    font=10,          # axis labels, titles
    tick=8,           # tick labels, n= tags, legend text
    spine=0.8,        # axes outlines (also heatmap outlines, colorbar outline, brackets)
    tick_len=3, tick_w=0.8,
    dash=0.8,         # dashed guides, zero lines
    divider=1.5,      # heatmap group dividers
    pt_delta=5,       # point area, delta scatters
    pt_first=30,      # point area, first-order scatter
    pt_first_lw=0.8,  # marker edge width, first-order scatter
)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "font.size": S["font"],
    "axes.labelsize": S["font"], "axes.titlesize": S["font"],
    "xtick.labelsize": S["tick"], "ytick.labelsize": S["tick"],
    "legend.fontsize": S["tick"], "legend.title_fontsize": S["font"],
    "axes.linewidth": S["spine"],
    "xtick.major.size": S["tick_len"], "ytick.major.size": S["tick_len"],
    "xtick.major.width": S["tick_w"], "ytick.major.width": S["tick_w"],
    "axes.unicode_minus": True,
    "text.usetex": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
})

# ---- Top row layout ----
ROW_FIGSIZE = (12, 2.75)       # inches; build at final size so text isn't rescaled later

# ---- Delta scatter settings ----
FLOOR = 7                      # non-binders sit exactly here (no jitter) before differencing
EXCLUDE_BOTH_NONBINDERS = True
DELTA_ALPHA = 0.5
X_JITTER = 0.01
DELTA_ASPECT = 0.85            # height/width of the two delta panels (1 = square; smaller = wider)

# ---- LOWESS trend line (drawn on the graph; numbers are printed to the console only) ----
LOWESS_FRAC = 0.4              # fraction of points used for each local fit (bigger = smoother)
LOWESS_ITER = 0                # robustness iterations; 0 = plain local regression (the data are bimodal)
LOWESS_DELTA = 0.01            # speeds up the fit by skipping points closer than this in x
LOWESS_COLOR = "black"
LOWESS_LW = 1.5

# ---- Direction arrows next to the H1 delta y axis ----
ARROW_X_PTS = -20              # arrow position left of the axes, in points
ARROW_LEN = 0.50               # arrow length, fraction of axes height
ARROW_GAP = 0.04               # gap between the zero line and each arrow's tail, fraction of axes height
ARROW_LW = S["dash"]
UP_LABEL = "better on\nCR9114 HCDR3"
DOWN_LABEL = "better on\nCR6261 HCDR3"

# Explicit y label for the delta panels
DELTA_YLABEL = (r"$(-\log K_D)$ CR9114 $-$" + "\n"
                + r"$(-\log K_D)$ CR6261 HCDR3" + "\n" + "\n" + "\n")

# ---- Heatmap size / SNV-origin track settings ----
HEATMAP_HEIGHT = 2.75           # inches (was 3.0); bigger to compensate for the track text
HEATMAP_PAD_W = 1.4            # extra figure width for y-bracket + labels + colorbar text
HEATMAP_PAD_H = 1.0            # extra figure height for x-bracket + labels + title
BRACKET_OFFSET_PTS = 37        # distance of each bracket from the heatmap edge (clears the tick labels)
BRACKET_LEG_PTS = 3.5          # length of the little end legs
BRACKET_INSET = 0.15           # shrink each bracket slightly (in cells) so neighbors don't touch
BRACKET_COLORS = ("k", "k", "k")   # CR9114, parallel, CR6261; e.g. (BLUE, "k", ORANGE) to color them

frac_cmap = LinearSegmentedColormap.from_list("orange_grey_blue", [ORANGE, GREY, BLUE])
frac_norm = TwoSlopeNorm(vmin=0, vcenter=0.5, vmax=1)

HEATMAP_LABEL = S["font"]      # heatmap tick labels + bracket labels (same size as axis labels)
# =====================================================================
# DATA
# =====================================================================
merged_data_clean = pd.read_csv(
    "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera_annotated_data.tsv",
    sep="\t", dtype={"geno": str, "lm_name": str}
).sample(frac=1, random_state=83030).reset_index(drop=True)

std_dev = 0.1
mask_H1 = merged_data_clean.low_Kd_H1 == 1
mask_H9 = merged_data_clean.low_Kd_H9 == 1
mask_H3 = merged_data_clean.low_Kd_H3 == 1
merged_data_clean.loc[mask_H1, "kd_mean_chimera_H1"] = 6.5 + np.random.normal(0, std_dev, size=mask_H1.sum())
merged_data_clean.loc[mask_H9, "kd_mean_chimera_H9"] = 6.5 + np.random.normal(0, std_dev, size=mask_H9.sum())
merged_data_clean.loc[mask_H3, "kd_mean_chimera_H3"] = 6.5
merged_data_clean = merged_data_clean.loc[merged_data_clean.reliable_data_H1 & merged_data_clean.reliable_data_H9]

all_model_betas = pd.read_csv("/Users/Alexandra/Desktop/Github/chimeric_bNAbs/run_tobit_model/all_model_betas.csv")
coef_dct = {}
for model in all_model_betas.antigen.unique():
    tmp = all_model_betas.loc[all_model_betas.antigen == model]
    coef_dct[model] = dict(zip(tmp["beta_SNV"], tmp["beta_val"]))

CR9114_set, CR6261_set = {str(m) for m in CR9114_muts}, {str(m) for m in CR6261_muts}

# =====================================================================
# HELPERS
# =====================================================================
def darker(color, factor=0.7):
    return tuple(c * factor for c in mcolors.to_rgb(color))


def add_n(ax, n):
    ax.text(0.04, 0.96, f"n={n}", transform=ax.transAxes, ha="left", va="top",
            fontsize=S["tick"], color="0.2", zorder=50000)


def style_axes(ax):
    ax.tick_params(axis="both", which="major", direction="out", bottom=True, left=True,
                   length=S["tick_len"], width=S["tick_w"], labelsize=S["tick"])
    ax.spines[["top", "right"]].set_visible(False)


def make_paired(df, kd_col):
    """One row per lm_name with the CR9114-HCDR3 and CR6261-HCDR3 values side by side."""
    c0 = (df.loc[df.CDR3 == 0].set_index("lm_name")
          [[kd_col, "mut_num", "CR6261_mut_num", "CR9114_mut_num"]]
          .rename(columns={kd_col: "CDR3_0"}))
    c1 = (df.loc[df.CDR3 == 1].set_index("lm_name")[[kd_col]]
          .rename(columns={kd_col: "CDR3_1"}))
    paired = c0.join(c1, how="inner").dropna().sample(frac=1, random_state=3737)

    num_parallel = paired["mut_num"] - paired["CR9114_mut_num"] - paired["CR6261_mut_num"]
    species_snvs = paired["mut_num"] - num_parallel
    paired["ratio_species_SNV"] = paired["CR9114_mut_num"] / species_snvs.replace(0, np.nan)

    paired["_ext"] = (paired["ratio_species_SNV"] - 0.5).abs()      # extreme colors drawn last
    paired = paired.sort_values(["_ext", "mut_num"], na_position="first")
    return paired.drop(columns="_ext")


def lowess_by_fraction(frac, delta):
    """LOWESS fit of delta vs fraction; one row per unique fraction value."""
    fit = lowess(delta, frac, frac=LOWESS_FRAC, it=LOWESS_ITER,
                 delta=LOWESS_DELTA, return_sorted=True)
    out = pd.DataFrame(fit, columns=["fraction_CR9114", "lowess_delta"])
    out["fraction_CR9114"] = out["fraction_CR9114"].round(6)
    out = out.drop_duplicates("fraction_CR9114").reset_index(drop=True)
    counts = pd.Series(np.round(frac, 6)).value_counts()
    out["n_variants"] = out["fraction_CR9114"].map(counts).astype(int)
    return out


def add_direction_arrows(ax, fig):
    """Up arrow (better on CR9114 HCDR3) and down arrow (better on CR6261 HCDR3) left of the y axis."""
    lo, hi = ax.get_ylim()
    y0 = (0 - lo) / (hi - lo)                       # where delta = 0 sits, in axes fraction
    trans = offset_copy(ax.transAxes, fig=fig, x=ARROW_X_PTS, units="points")

    up_start, up_end = y0 + ARROW_GAP, min(0.98, y0 + ARROW_GAP + ARROW_LEN)
    dn_start, dn_end = y0 - ARROW_GAP, max(0.02, y0 - ARROW_GAP - ARROW_LEN)
    for start, end, label in ((up_start, up_end, UP_LABEL), (dn_start, dn_end, DOWN_LABEL)):
        ax.annotate("", xy=(0, end), xytext=(0, start), xycoords=trans, textcoords=trans,
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=ARROW_LW,
                                    shrinkA=0, shrinkB=0, mutation_scale=7),
                    annotation_clip=False)
        ax.text(0, (start + end) / 2, label, transform=offset_copy(trans, fig=fig, x=-4, units="points"),
                rotation=90, ha="right", va="center", fontsize=S["tick"], linespacing=1.0,
                clip_on=False)


def add_group_brackets(ax, fig, groups):
    """SNV-origin tracks: brackets + labels under the columns and left of the rows.
    groups = [(label, start_index, end_index), ...] in cell units."""
    fig_w, fig_h = fig.get_size_inches()
    pos = ax.get_position()
    w_in, h_in = pos.width * fig_w, pos.height * fig_h
    leg_for_x = BRACKET_LEG_PTS / 72 / h_in        # leg length as a fraction of axes height
    leg_for_y = BRACKET_LEG_PTS / 72 / w_in        # ... and of axes width

    off = BRACKET_OFFSET_PTS / 72
    tr_bottom = (blended_transform_factory(ax.transData, ax.transAxes)
                 + ScaledTranslation(0, -off, fig.dpi_scale_trans))
    tr_left = (blended_transform_factory(ax.transAxes, ax.transData)
               + ScaledTranslation(-off, 0, fig.dpi_scale_trans))

    ax.set_autoscale_on(False)                     # keep the heatmap limits fixed
    for (label, a, b), color in zip(groups, BRACKET_COLORS):
        lo, hi = a + BRACKET_INSET, b - BRACKET_INSET
        mid = (a + b) / 2

        # bottom bracket (legs point up toward the heatmap) + label below it
        ax.plot([lo, lo, hi, hi], [leg_for_x, 0, 0, leg_for_x], transform=tr_bottom,
                color=color, lw=S["spine"], clip_on=False, solid_capstyle="butt")
        ax.annotate(label, xy=(mid, 0), xycoords=tr_bottom, xytext=(0, -2),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=HEATMAP_LABEL, color=color, annotation_clip=False)

        # left bracket (legs point right toward the heatmap) + rotated label beside it
        ax.plot([leg_for_y, 0, 0, leg_for_y], [lo, lo, hi, hi], transform=tr_left,
                color=color, lw=S["spine"], clip_on=False, solid_capstyle="butt")
        ax.annotate(label, xy=(0, mid), xycoords=tr_left, xytext=(-2, 0),
                    textcoords="offset points", ha="right", va="center", rotation=90,
                    fontsize=HEATMAP_LABEL, color=color, annotation_clip=False)


def truncate_colormap(cmap_name, minval=0.0, maxval=1.0, n=100):
    cmap = plt.get_cmap(cmap_name)
    return mcolors.LinearSegmentedColormap.from_list(
        f"trunc({cmap.name},{minval:.2f},{maxval:.2f})", cmap(np.linspace(minval, maxval, n)))


def save(fig, name):
    if SAVE:
        fig.savefig(OUT_DIR / name, transparent=True, bbox_inches="tight", format="pdf")


# =====================================================================
# FIGURE 1: single row  [delta H1] [delta H9] [first-order betas]
# =====================================================================
fig = plt.figure(figsize=ROW_FIGSIZE)
outer = fig.add_gridspec(1, 2, width_ratios=[3, 1], wspace=0.10,
                         left=0.12, right=0.84, bottom=0.20, top=0.88)
inner = outer[0, 0].subgridspec(1, 2, wspace=0.02)     # two delta panels, closer together
ax_h1 = fig.add_subplot(inner[0, 0])
ax_h9 = fig.add_subplot(inner[0, 1])
ax_fo = fig.add_subplot(outer[0, 1])

# ---- Left two panels: HCDR3 affinity difference vs fraction CR9114 SNVs ----
rng = np.random.default_rng(0)
DELTA_ANTIGENS = [("H1", "kd_mean_chimera_H1", "low_Kd_H1", ax_h1),
                  ("H9", "kd_mean_chimera_H9", "low_Kd_H9", ax_h9)]

for name, kd_col, low_col, ax in DELTA_ANTIGENS:
    d = merged_data_clean.copy()
    d.loc[d[low_col] == 1, kd_col] = FLOOR
    paired = make_paired(d, kd_col).dropna(subset=["ratio_species_SNV"])
    paired["delta"] = paired["CDR3_0"] - paired["CDR3_1"]   # positive = CR9114 HCDR3 binds tighter
    if EXCLUDE_BOTH_NONBINDERS:
        paired = paired.loc[~((paired["CDR3_0"] <= FLOOR) & (paired["CDR3_1"] <= FLOOR))]

    x = paired["ratio_species_SNV"].to_numpy()
    xj = x + rng.normal(0, X_JITTER, size=len(x))
    ax.scatter(xj, paired["delta"], c=x, cmap=frac_cmap, norm=frac_norm,
               s=S["pt_delta"], alpha=DELTA_ALPHA, linewidth=0, rasterized=True)

    # LOWESS trend on the true (unjittered) fractions; results go to the console only
    fit_df = lowess_by_fraction(x, paired["delta"].to_numpy())
    ax.plot(fit_df["fraction_CR9114"], fit_df["lowess_delta"], "-", color=LOWESS_COLOR,
            lw=LOWESS_LW, zorder=5)
    print(f"\nLOWESS fit, {name} (frac={LOWESS_FRAC}, it={LOWESS_ITER}, n={len(paired)})")
    print(fit_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    ax.axhline(0, c=GUIDE, lw=S["dash"], zorder=0)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    style_axes(ax)
    ax.set_box_aspect(DELTA_ASPECT)
    ax.set_xlabel("fraction CR9114 SNVs")
    if name == "H1":
        ax.set_ylabel(DELTA_YLABEL, labelpad=2)
        add_direction_arrows(ax, fig)
    ax.set_title(name, pad=3, loc="left", fontweight="bold")
    add_n(ax, len(paired))

    rho = scipy.stats.spearmanr(paired["ratio_species_SNV"], paired["delta"])
    print(f"{name}: n={len(paired)}, Spearman rho = {rho.statistic:.3f} (p = {rho.pvalue:.2g})")

# ---- Right panel: first-order beta for CR6261 vs CR9114 HCDR3 ----
ax_fo.axhline(0, color="k", lw=S["dash"], zorder=0)
ax_fo.axvline(0, color="k", lw=S["dash"], zorder=0)
ax_fo.axline((0, 0), slope=1, color="k", linestyle="--", lw=S["dash"], zorder=0)

def origin_color(m):
    return ORANGE if m in CR6261_set else BLUE if m in CR9114_set else "k"

fo_colors = [origin_color(str(m)) for m in lm_input_mut_order]
fo_edges = [darker(c) for c in fo_colors]
for antigen, marker in zip(["H1", "H9"], ["o", "s"]):
    x6261 = [coef_dct[f"{antigen}_CR6261"][m] for m in lm_input_mut_order]
    y9114 = [coef_dct[f"{antigen}_CR9114"][m] for m in lm_input_mut_order]
    ax_fo.scatter(x6261, y9114, marker=marker, s=S["pt_first"], facecolors=fo_colors,
                  edgecolors=fo_edges, linewidths=S["pt_first_lw"], zorder=3)

ax_fo.set_xticks(np.arange(-2, 2.5, 1))
ax_fo.set_yticks(np.arange(-1, 2, 1))
style_axes(ax_fo)
ax_fo.set_box_aspect(1)


    
ax_fo.set_xlabel(r"CR6261 HCDR3 $\beta_i$")
ax_fo.set_ylabel(r"CR9114 HCDR3 $\beta_i$")
ax_fo.set_title(r"First order $\beta$'s ($-$log $K_D$)", pad=3, loc="left", fontweight="bold")

color_handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=c,
                        markeredgecolor=darker(c), markeredgewidth=S["pt_first_lw"],
                        markersize=5, label=l)
                 for c, l in [(ORANGE, "CR6261"), (BLUE, "CR9114"), ("k", "parallel")]]
shape_handles = [Line2D([0], [0], marker=m, markerfacecolor="white", markeredgecolor="k",
                        markeredgewidth=S["pt_first_lw"], linestyle="none", markersize=5, label=l)
                 for m, l in [("o", "H1"), ("s", "H9")]]
leg1 = ax_fo.legend(handles=color_handles, title="SNV origin", loc="upper left",
                    bbox_to_anchor=(1.04, 1.0), frameon=False, alignment="left")
ax_fo.add_artist(leg1)
ax_fo.legend(handles=shape_handles, title="antigen", loc="upper left",
             bbox_to_anchor=(1.04, 0.52), frameon=False, alignment="left")

save(fig, "figure_row_delta_firstorder.pdf")

# =====================================================================
# FIGURES 2-3: second + first order heatmaps with SNV-origin tracks
# =====================================================================


colormap = truncate_colormap("RdBu", minval=0.075, maxval=0.925, n=1000)

colormap = truncate_colormap("RdGy_r", minval=0.075, maxval=0.925, n=1000)

divider_color = "#626262"

muts_ordered = (['F30S', 'S35N', 'S36N', 'I57S', 'T64S', 'N66A', 'K82I', 'S85N']
                + ['S83F', 'A65T']
                + ['T29P', 'S35R', 'N66K', 'K82D', 'S85G', 'A87V'])

non_intercept = all_model_betas.loc[all_model_betas.beta_SNV != "intercept"].beta_val
max_abs = np.max(np.abs([non_intercept.max(), non_intercept.min()]))

n = len(lm_input_mut_order)
num_cr9114 = len(CR9114_muts)

# SNV-origin groups, in the same cell units as the dividers
GROUPS = [("CR9114", 0, num_cr9114),
          ("parallel", num_cr9114, num_cr9114 + 2),
          ("CR6261", num_cr9114 + 2, n)]

for antigen in ["H1", "H9"]:
    model_9114, model_6261 = f"{antigen}_CR9114", f"{antigen}_CR6261"

    heat = np.full((len(muts_ordered), len(muts_ordered)), np.nan)
    for i, mi in enumerate(muts_ordered):
        for j, mj in enumerate(muts_ordered):
            if i >= j or int(mi[1:3]) == int(mj[1:3]):
                continue
            combo = [mj, mi] if int(mi[1:3]) > int(mj[1:3]) else [mi, mj]
            heat[i, j] = coef_dct[model_9114]["_".join(combo)]   # upper: CR9114 background
            heat[j, i] = coef_dct[model_6261]["_".join(combo)]   # lower: CR6261 background

    first_order = np.asarray([[coef_dct[model_6261][m] for m in muts_ordered],
                              [coef_dct[model_9114][m] for m in muts_ordered]]).T

    n_main, n_side, cbar_r = len(muts_ordered), first_order.shape[1], 0.8
    cell = HEATMAP_HEIGHT / n_main
    figwidth = HEATMAP_HEIGHT + n_side * cell + cbar_r * cell + HEATMAP_PAD_W
    figheight = HEATMAP_HEIGHT + HEATMAP_PAD_H

    fig_h, axs = plt.subplots(1, 3, figsize=(figwidth, figheight), constrained_layout=True,
                              gridspec_kw={"width_ratios": [n_main, n_side, cbar_r], "wspace": 0.05})

    sns.heatmap(heat, ax=axs[0], xticklabels=muts_ordered, yticklabels=muts_ordered,
                cmap=colormap, vmin=-max_abs, vmax=max_abs, cbar=False, square=True)
    sns.heatmap(first_order, ax=axs[1], xticklabels=["CR6261", "CR9114"], yticklabels=muts_ordered,
                cmap=colormap, vmin=-max_abs, vmax=max_abs, cbar=False, square=True)

    sm = plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(vmin=-max_abs, vmax=max_abs))
    cbar = fig_h.colorbar(sm, cax=axs[2])
    cbar.set_label(r"$\beta$ coefficient ($-\log K_D$)", size=S["font"])
    cbar.ax.tick_params(labelsize=S["tick"], width=S["tick_w"], length=S["tick_len"])
    cbar.outline.set_visible(True)
    cbar.outline.set_linewidth(S["spine"])

    # Square cells, and all three axes the same height
    axs[0].set_box_aspect(heat.shape[0] / heat.shape[1])             # 16 rows / 16 cols = 1
    axs[1].set_box_aspect(first_order.shape[0] / first_order.shape[1])  # 16 rows / 2 cols = 8
    axs[2].set_box_aspect(n_main / cbar_r)                           # same height as the heatmaps
    
    
    # X marks on impossible same-position pairs
    nan_y, nan_x = np.where(np.isnan(heat) &
                            (np.arange(heat.shape[0])[:, None] != np.arange(heat.shape[1])[None, :]))
    axs[0].scatter(nan_x + 0.5, nan_y + 0.5, marker="x", color=divider_color, s=25,
                   linewidths=S["dash"])

    # Group dividers (CR9114 | parallel | CR6261)
    for k in [0, 2]:
        axs[0].plot([num_cr9114 + k] * 2, [0, n], color=divider_color, linewidth=S["divider"])
        axs[0].plot([0, n], [num_cr9114 + k] * 2, color=divider_color, linewidth=S["divider"])
        axs[1].plot([0, n_side], [num_cr9114 + k] * 2, color=divider_color, linewidth=S["divider"])

    for k in range(heat.shape[0]):                  # outline diagonal cells
        axs[0].add_patch(Rectangle((k, k), 1, 1, fill=False, edgecolor=divider_color, lw=S["spine"]))

    # Black outlines around both heatmaps
    for a, arr in ((axs[0], heat), (axs[1], first_order)):
        a.axhline(0, color="k", lw=S["spine"])
        a.axhline(arr.shape[0], color="k", lw=S["spine"])
        a.axvline(0, color="k", lw=S["spine"])
        a.axvline(arr.shape[1], color="k", lw=S["spine"])

    for a in (axs[0], axs[1]):
        a.tick_params(axis="both", which="major", labelsize=HEATMAP_LABEL,
                      width=S["tick_w"], length=S["tick_len"] + .2,
                      direction="out", bottom=True, left=True,
                      color="black", pad=2)
        
    axs[0].tick_params(axis="x", rotation=90)
    axs[0].tick_params(axis="y", rotation=0)
    axs[1].tick_params(axis="x", rotation=90)
    axs[1].tick_params(axis="y", rotation=0)

    axs[0].set_title(rf"{antigen}: second and first order $\beta$'s ($-$log $K_D$)",
                     loc="left", fontweight="bold", pad=4)

    # SNV-origin tracks. Draw once first so the axes have their final size, then add brackets.
    fig_h.canvas.draw()
    add_group_brackets(axs[0], fig_h, GROUPS)

    save(fig_h, f"2nd_order_heatmap_{antigen}_figure_3cd.pdf")

plt.show()