#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 18 16:53:17 2026

@author: Alexandra
"""


import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats
import seaborn as sns

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.transforms import offset_copy
from statsmodels.nonparametric.smoothers_lowess import lowess
import matplotlib.font_manager as fm

sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts')

plt.style.use('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera.mplstyle')
font_path = "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/arial.ttf"  # Update with your actual path
fm.fontManager.addfont(font_path)

np.random.seed(464729)

# =====================================================================
# STYLE: edit here and every panel follows
# =====================================================================
SAVE = True
OUT_DIR = Path(".")                    # "." = current working directory
OUT_DIR.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY = "#1f77b4", "#ff7f00", "#808080"

S = dict(
    font=10,          # axis labels, titles
    tick=10,          # tick labels, n= tags
    letter=11,       # panel letters
    spine=0.6,       # axes outline
    tick_len=3, tick_w=0.6,
    dash=0.7,        # dashed guide lines
    kde=1.1,         # KDE line width
    pt_small=6,      # point sizes (area) per figure region
    pt_joint=5,
    pt_paired=4,
    pt_delta=5,
    star=80, star_lw=0.7,
)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    #"font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],

    "font.size": S["font"],
    "axes.labelsize": S["font"], "axes.titlesize": S["font"],
    "xtick.labelsize": S["tick"], "ytick.labelsize": S["tick"],
    "axes.linewidth": S["spine"],
    "xtick.major.size": S["tick_len"], "ytick.major.size": S["tick_len"],
    "xtick.major.width": S["tick_w"], "ytick.major.width": S["tick_w"],
    "axes.unicode_minus": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",     # math text uses the upright regular font, like the rest of the label
})

X, Y = "kd_mean_chimera_H1", "kd_mean_chimera_H9"
GUIDE = "0.3"                          # color of dashed guides

# ---- Layout ----
JOINT_WSPACE = 0.20                    # gap between the two panel-b joint plots (room for y numbers)

VLINE_TOP = 10.2        # the vertical dashed line at 7 stops here (data units)

# ---- Panel a: colors / stars / subsets ----
MUT_MIN = 0
LIGHTEN, MID_POS, DARK_EXTEND, DARK_MIX = 0.55, 0.70, 0.40, 0.25   # gradient shape (only used if the 2 colors differ)
ALPHA_NONCHIM, ALPHA_CROSS = 0.30, 0.50

# ---- Panel b: KDE ----
KDE_BW_ADJUST = 0.5
JOINT_ALPHA = 0.15

# ---- Panel c ----
PAIRED_ALPHA = 0.12

# ---- Panel d ----
FLOOR = 7
EXCLUDE_BOTH_NONBINDERS = True
DELTA_ALPHA = 0.5
X_JITTER = 0.01
SHOW_BIN_MEAN = False
N_BINS = 10

# =====================================================================
# DATA
# =====================================================================
merged_data_clean = pd.read_csv(
    "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera_annotated_data.tsv",
    sep="\t", dtype={"geno": str, "lm_name": str}
).sample(frac=1, random_state=83030).reset_index(drop=True)

# Jitter points below the Kd detection limit (plotting only)
std_dev = 0.1
mask_H1 = merged_data_clean.low_Kd_H1 == 1
mask_H9 = merged_data_clean.low_Kd_H9 == 1
mask_H3 = merged_data_clean.low_Kd_H3 == 1
merged_data_clean.loc[mask_H1, "kd_mean_chimera_H1"] = 6.5 + np.random.normal(0, std_dev, size=mask_H1.sum())
merged_data_clean.loc[mask_H9, "kd_mean_chimera_H9"] = 6.5 + np.random.normal(0, std_dev, size=mask_H9.sum())
merged_data_clean.loc[mask_H3, "kd_mean_chimera_H3"] = 6.5   # no noise for H3

# No jitter for germline / somatic non-binders, so their affinities compare cleanly
merged_data_clean.loc[(merged_data_clean.low_Kd_H9 == 1) & (merged_data_clean.mut_num == 0), "kd_mean_chimera_H9"] = 6.5
merged_data_clean.loc[(merged_data_clean.low_Kd_H9 == 1) & (merged_data_clean.geno == "10200012212100000000"), "kd_mean_chimera_H9"] = 6.5

both_reliable = (merged_data_clean.reliable_data_H1 == 1) & (merged_data_clean.reliable_data_H9 == 1)
df_cr9114 = merged_data_clean.loc[both_reliable & (merged_data_clean.CDR3 == 0)]
df_cr6261 = merged_data_clean.loc[both_reliable & (merged_data_clean.CDR3 == 1)]
df_h1 = merged_data_clean.loc[merged_data_clean.reliable_data_H1 == 1]
df_h9 = merged_data_clean.loc[merged_data_clean.reliable_data_H9 == 1]

PANELS = [
    dict(title="CR9114 HCDR3\nnonchimeras", df=df_cr9114,
         select=lambda d: d.CR6261_mut_num == 0,
         colors=(BLUE, BLUE), alpha=ALPHA_NONCHIM,
         somatic_face=BLUE, somatic_edge="black",
         germline_face="#000000", germline_edge="white"),
    dict(title="CR6261 HCDR3\nnonchimeras", df=df_cr6261,
         select=lambda d: d.CR9114_mut_num == 0,
         colors=(ORANGE, ORANGE), alpha=ALPHA_NONCHIM,
         somatic_face=ORANGE, somatic_edge="black",
         germline_face="#000000", germline_edge="black"),
    dict(title="CR9114 HCDR3 +\nCR6261 SNVs", df=df_cr9114,
         select=lambda d: (d.CR9114_mut_num==0),
         colors=("#000000", "#000000"), alpha=ALPHA_CROSS,
         somatic_face="white", somatic_edge="black",
         germline_face="#000000", germline_edge="white"),
    dict(title="CR6261 HCDR3 +\nCR9114 SNVs", df=df_cr6261,
         select=lambda d: (d.CR6261_mut_num == 0),
         colors=("#000000", "#000000"), alpha=ALPHA_CROSS,
         somatic_face="white", somatic_edge="black",
         germline_face="#000000", germline_edge="white"),
]

JOINTS = [("CR9114 HCDR3", df_cr9114, BLUE),
          ("CR6261 HCDR3", df_cr6261, ORANGE)]

ANTIGENS = [("H1", df_h1, "kd_mean_chimera_H1", "low_Kd_H1", 10),
            ("H9", df_h9, "kd_mean_chimera_H9", "low_Kd_H9", 11)]

frac_cmap = LinearSegmentedColormap.from_list("orange_grey_blue", [ORANGE, GREY, BLUE])
frac_norm = TwoSlopeNorm(vmin=0, vcenter=0.5, vmax=1)


# =====================================================================
# HELPERS
# =====================================================================
def add_n(ax, n):
    ax.text(0.04, 0.96, f"n={n}", transform=ax.transAxes, ha="left", va="top",
            fontsize=S["tick"], color="0.2", zorder=50000,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

def n_points(df, cols=(X, Y)):
    return len(df[list(cols)].dropna())


def panel_letter(fig, x, y, txt):
    fig.text(x, y, txt, fontsize=S["letter"]*2, fontweight="bold", va="top", ha="left")


def make_cmap(colors, name):
    low, high = colors
    if mpl.colors.to_hex(low) == mpl.colors.to_hex(high):
        return LinearSegmentedColormap.from_list(name, [low, high])
    lo, hi = np.array(mpl.colors.to_rgb(low)), np.array(mpl.colors.to_rgb(high))
    dark = tuple(lo + (hi - lo) * DARK_MIX)
    light = tuple(hi + (1 - hi) * LIGHTEN)
    return LinearSegmentedColormap.from_list(
        name, [(0.0, low), (min(DARK_EXTEND, MID_POS - 0.01), dark), (MID_POS, high), (1.0, light)])


def style_scatter(ax, xmax, ymax, box=False, diagonal=False):
    """Shared look: ticks start at '≤ 7', thin grey dashed guides behind the data."""
    ax.set_xlim(6, xmax)
    ax.set_ylim(6, ymax)
    xt, yt = np.arange(7, int(xmax) + 1), np.arange(7, int(ymax) + 1)
    ax.set_xticks(xt)
    ax.set_xticklabels(["≤ 7"] + [str(t) for t in xt[1:]])
    ax.set_yticks(yt)
    ax.set_yticklabels(["≤ 7"] + [str(t) for t in yt[1:]])
    ax.tick_params(axis="both", which="major", direction="out",
                   bottom=True, left=True, labelbottom=True, labelleft=True)
    ax.axhline(7, c=GUIDE, ls="--", lw=S["dash"], zorder=0)
    ax.vlines(7, 6, min(VLINE_TOP, ymax), colors=GUIDE, linestyles="--", linewidth=S["dash"], zorder=0)
    if diagonal:
        ax.axline((8, 8), slope=1, c=GUIDE, ls="--", lw=S["dash"], alpha=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(box)


def star(ax, df, face, edge):
    ax.scatter(df[X], df[Y], marker="*", s=S["star"], facecolors=face, edgecolors=edge,
               linewidth=S["star_lw"], rasterized=True, zorder=40000)


def make_joint(fig, spec, df, line_color, title):
    """Scatter with KDE strips on top and right, built inside an existing grid cell."""
    inner = spec.subgridspec(2, 2, width_ratios=[5, 1], height_ratios=[1, 5],
                             wspace=0.04, hspace=0.04)
    aj = fig.add_subplot(inner[1, 0])
    ax_t = fig.add_subplot(inner[0, 0], sharex=aj)
    ax_r = fig.add_subplot(inner[1, 1], sharey=aj)
    chim, nonchim = df.loc[df.CDR3_chimera == 1], df.loc[df.CDR3_chimera == 0]

    df_sorted = chim.sort_values("CDR3_chimera", ascending=False) # not technically needed
    aj.scatter(df_sorted[X], df_sorted[Y], s=S["pt_joint"], color="k",
               alpha=JOINT_ALPHA, linewidth=0, rasterized=True)
    
    
    print("Chimeras")
    print(f"H9: {1-chim.low_Kd_H9.mean()}")
    print(f"H1: {1-chim.low_Kd_H1.mean()}")
    print("Nonchimeras")
    print(f"H9: {1-nonchim.low_Kd_H9.mean()}")
    print(f"H1: {1-nonchim.low_Kd_H1.mean()}")

    chim_kws = dict(color="k", fill=True, alpha=0.30, linewidth=S["kde"], bw_adjust=KDE_BW_ADJUST)
    non_kws = dict(color=line_color, fill=False, alpha=1, linewidth=S["kde"] + 0.4,
                   bw_adjust=KDE_BW_ADJUST, zorder=3)
    sns.kdeplot(data=chim, x=X, ax=ax_t, **chim_kws)
    sns.kdeplot(data=chim, y=Y, ax=ax_r, **chim_kws)
    sns.kdeplot(data=nonchim, x=X, ax=ax_t, **non_kws)
    sns.kdeplot(data=nonchim, y=Y, ax=ax_r, **non_kws)
    ax_t.axis("off")
    ax_r.axis("off")

    style_scatter(aj, 10, 10.7)
    aj.tick_params(axis="both", which="major", labelbottom=True, labelleft=True)
    aj.set_xlabel(r"$-\log K_D$ (H1)")
    aj.set_ylabel(r"$-\log K_D$ (H9)", labelpad=-2)
    aj.set_box_aspect(1) 
    add_n(aj, n_points(df_sorted))
    return aj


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

    # Draw order: extreme orange (0) / blue (1) points last, on top
    paired["_ext"] = (paired["ratio_species_SNV"] - 0.5).abs()
    paired = paired.sort_values(["_ext", "mut_num"], na_position="first")
    return paired.drop(columns="_ext")


def save(fig, name):
    if SAVE:
        fig.savefig(OUT_DIR / name, transparent=True, bbox_inches="tight", format="pdf")


# ---- panel D helpers / settings ----
# ---- panel D helpers / settings ----
ARROW_X_PTS = -20              # arrow position left of the axes, in points
ARROW_LEN = 0.60               # arrow length, fraction of axes height
ARROW_GAP = 0.04               # gap between the zero line and each arrow's tail, fraction of axes height
ARROW_LW = S["dash"]
UP_LABEL = "CR9114"
DOWN_LABEL = "CR6261"
CENTER_LABEL = "better on which HCDR3"
CENTER_X_PTS = -42             # centered label position left of the axes, in points (more negative = further left)


def add_direction_arrows(ax, fig):
    """Up arrow (CR9114) and down arrow (CR6261) left of the y axis, with one centered
    'better on which HCDR3' label just outside them."""
    lo, hi = ax.get_ylim()
    y0 = (0 - lo) / (hi - lo)                       # where delta = 0 sits, in axes fraction
    trans = offset_copy(ax.transAxes, fig=fig, x=ARROW_X_PTS, units="points")

    up_start, up_end = y0 + ARROW_GAP, min(0.98, y0 + ARROW_GAP + ARROW_LEN)
    dn_start, dn_end = y0 - ARROW_GAP, max(0.02, y0 - ARROW_GAP - ARROW_LEN)
    for start, end, label in ((up_start, up_end, UP_LABEL),
                              (dn_start, dn_end, DOWN_LABEL)):
        ax.annotate("", xy=(0, end), xytext=(0, start), xycoords=trans, textcoords=trans,
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=ARROW_LW,
                                    shrinkA=0, shrinkB=0, mutation_scale=7),
                    annotation_clip=False)
        ax.text(0, (start + end) / 2, label, transform=offset_copy(trans, fig=fig, x=-4, units="points"),
                rotation=90, ha="right", va="center", fontsize=S["tick"], linespacing=1.0,
                clip_on=False)

    # one centered label, on the zero line between the two arrows
    ax.text(0, y0, CENTER_LABEL,
            transform=offset_copy(ax.transAxes, fig=fig, x=CENTER_X_PTS, units="points"),
            rotation=90, ha="right", va="center", fontsize=S["tick"], clip_on=False)
    
SHOW_LOWESS = True
SHOW_BIN_MEAN = False
LOWESS_FRAC, LOWESS_ITER, LOWESS_DELTA = 0.4, 0, 0.01
LOWESS_COLOR, LOWESS_LW = "black", 1.5
BIN_LW = S["kde"]
rng = np.random.default_rng(0)


def style_axes(ax):
    ax.tick_params(axis="both", which="major", direction="out", bottom=True, left=True)
    ax.spines[["top", "right"]].set_visible(False)


def lowess_by_fraction(frac, delta):
    fit = lowess(delta, frac, frac=LOWESS_FRAC, it=LOWESS_ITER,
                 delta=LOWESS_DELTA, return_sorted=True)
    out = pd.DataFrame(fit, columns=["fraction_CR9114", "lowess_delta"])
    out["fraction_CR9114"] = out["fraction_CR9114"].round(6)
    return out.drop_duplicates("fraction_CR9114").reset_index(drop=True)


# =====================================================================
# COMBINED FIGURE: A (top, full width) / B + D (left) / C (right column)
# All positions are figure fractions: edit these to nudge blocks around.
# =====================================================================
fig = plt.figure(figsize=(9.5, 9.0))

# gs_A = fig.add_gridspec(1, len(PANELS),   left=0.08, right=0.98, top=0.91, bottom=0.75, wspace=.15)  # was 0.16
# #gs_B = fig.add_gridspec(1, len(JOINTS),   left=0.01, right=0.73, top=0.7, bottom=0.35, wspace=JOINT_WSPACE)
# gs_B = fig.add_gridspec(1, len(JOINTS),   left=0.03, right=0.73, top=0.66, bottom=0.35, wspace=JOINT_WSPACE)

# gs_D = fig.add_gridspec(1, len(ANTIGENS), left=0.08, right=0.68, top=0.25, bottom=0.1, wspace=.25)  # was 0.15
# gs_C = fig.add_gridspec(len(ANTIGENS), 1, left=0.80, right=0.98, top=0.61, bottom=0.1, hspace=0.35)


gs_A = fig.add_gridspec(1, len(PANELS),   left=0.08, right=0.98, top=0.91, bottom=0.75, wspace=0.15)
gs_B = fig.add_gridspec(1, len(JOINTS), left=0.08, right=0.70, top=0.67, bottom=0.36, wspace=JOINT_WSPACE)
gs_D = fig.add_gridspec(1, len(ANTIGENS), left=0.08, right=0.68, top=0.25, bottom=0.1, wspace=0.23)
gs_C = fig.add_gridspec(len(ANTIGENS), 1, left=0.77, right=0.97, top=0.6, bottom=0.1, hspace=0.35)


# ---- A: four small scatters colored by # mutations ----
for i, cfg in enumerate(PANELS):
    ax = fig.add_subplot(gs_A[0, i])
    full_df = cfg["df"]
    sub = full_df.loc[cfg["select"](full_df)].sort_values("mut_num")

    cmap = make_cmap(cfg["colors"], f"panel{i}")
    norm = mpl.colors.Normalize(vmin=MUT_MIN, vmax=sub["mut_num"].max())

    ax.scatter(sub[X], sub[Y], c=sub["mut_num"], cmap=cmap, norm=norm,
               s=S["pt_small"], alpha=cfg["alpha"], linewidth=0, rasterized=True)
    star(ax, sub.loc[sub.mut_num == sub.mut_num.max()], cfg["somatic_face"], cfg["somatic_edge"])
    star(ax, full_df.loc[full_df.mut_num == 0], cfg["germline_face"], cfg["germline_edge"])

    style_scatter(ax, 10, 11)
    ax.set_box_aspect(1)          # square axes box, whatever the axis limits
    ax.set_anchor("SW")            # keep the squares on the same baseline
    ax.set_title(cfg["title"], pad=3, fontweight="bold", loc="left")
    ax.set_xlabel(r"$-\log K_D$ (H1)")
    ax.set_ylabel(r"$-\log K_D$ (H9)" if i == 0 else "")
    add_n(ax, n_points(sub))

# ---- B: joint plots with chimera (filled) / non-chimera (line) KDEs ----
for i, (title, df, line_color) in enumerate(JOINTS):
    print(title)
    make_joint(fig, gs_B[0, i], df, line_color, title)

# ---- C: paired HCDR3 scatters, right column ----
for i, (name, df, kd_col, low_col, axes_max) in enumerate(ANTIGENS):
    paired = make_paired(df, kd_col)
    ax = fig.add_subplot(gs_C[i, 0])
    ax.set_anchor("N" if i == 0 else "S")

    ax.scatter(paired["CDR3_0"], paired["CDR3_1"], s=S["pt_paired"], color="k",
               alpha=PAIRED_ALPHA, linewidth=0, rasterized=True)
    style_scatter(ax, axes_max, axes_max, box=True, diagonal=True)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("CR9114 HCDR3")
    ax.set_ylabel("CR6261 HCDR3")
    ax.set_title(rf"$-\log K_D$ {name}", loc="right", fontweight="bold")
    if i == 0:
        ax.set_title("Identical SNVs\ndifferent HCDR3\n", loc="left", fontweight="bold")
    add_n(ax, len(paired))
    print(f"CDR3 correlation, {name}: "
          f"{scipy.stats.pearsonr(paired['CDR3_0'], paired['CDR3_1']).statistic:.3f}")

# ---- D: affinity difference vs fraction CR9114 SNVs, bottom-left ----
DELTA_ANTIGENS = [("H1", merged_data_clean.loc[both_reliable], "kd_mean_chimera_H1", "low_Kd_H1"),
                  ("H9", merged_data_clean.loc[both_reliable], "kd_mean_chimera_H9", "low_Kd_H9")]
DELTA_YLABEL = (r"$(-\log K_D)$ CR9114 $-$" + "\n"
                + r"$(-\log K_D)$ CR6261 HCDR3" + "\n" + "\n" + "\n")

axes_d = [fig.add_subplot(gs_D[0, i]) for i in range(len(DELTA_ANTIGENS))]
for ax, (name, df, kd_col, low_col) in zip(axes_d, DELTA_ANTIGENS):
    d = df.copy()
    d.loc[d[low_col] == 1, kd_col] = FLOOR        # non-binders on the floor, no jitter
    paired = make_paired(d, kd_col).dropna(subset=["ratio_species_SNV"])
    paired["delta"] = paired["CDR3_0"] - paired["CDR3_1"]   # positive = CR9114 HCDR3 binds tighter
    if EXCLUDE_BOTH_NONBINDERS:
        paired = paired.loc[~((paired["CDR3_0"] <= FLOOR) & (paired["CDR3_1"] <= FLOOR))]

    x = paired["ratio_species_SNV"].to_numpy()
    xj = x + rng.normal(0, X_JITTER, size=len(x))
    ax.scatter(xj, paired["delta"], c=x, cmap=frac_cmap, norm=frac_norm,
               s=S["pt_delta"], alpha=DELTA_ALPHA, linewidth=0, rasterized=True)

    if SHOW_LOWESS:
        fit_df = lowess_by_fraction(x, paired["delta"].to_numpy())
        ax.plot(fit_df["fraction_CR9114"], fit_df["lowess_delta"], "-",
                color=LOWESS_COLOR, lw=LOWESS_LW, zorder=5)

    if SHOW_BIN_MEAN:
        bins = np.linspace(0, 1, N_BINS + 1)
        binned = paired.groupby(pd.cut(paired["ratio_species_SNV"], bins, include_lowest=True),
                                observed=True)["delta"].mean()
        ax.plot([iv.mid for iv in binned.index], binned.to_numpy(), color="k",
                lw=BIN_LW, marker="o", ms=3, zorder=5)

    ax.axhline(0, c=GUIDE, lw=S["dash"], zorder=0)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks([0,  0.5, 1])
    ax.set_xticklabels(["0",  ".5",  "1"])
    style_axes(ax)
    ax.set_xlabel("fraction CR9114 SNVs")
    if name == "H1":
        add_direction_arrows(ax, fig)
    ax.set_title(name, pad=3, loc="left", fontweight="bold")
    add_n(ax, len(paired))

    rho = scipy.stats.spearmanr(paired["ratio_species_SNV"], paired["delta"])
    print(f"{name} (d): n={len(paired)}, Spearman rho = {rho.statistic:.3f} (p = {rho.pvalue:.2g})")
axes_d[0].set_ylabel(DELTA_YLABEL, labelpad=2)
axes_d[1].set_ylabel("")

# ---- Panel letters (figure coordinates) ----
# panel_letter(fig, 0.005, 0.995, "A")
# panel_letter(fig, 0.005, 0.69, "B")
# panel_letter(fig, 0.73, 0.69, "C")
# panel_letter(fig, 0.005, 0.30, "D")

save(fig, "figure_combined.pdf", bbox_inches="tight", dpi=600, format="pdf")