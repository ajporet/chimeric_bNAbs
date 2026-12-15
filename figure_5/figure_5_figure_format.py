#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
H3 figure: A) modes of H3 binding (box plot)  B) H9 vs H3 across modes (scatter)
           C) effect of CR6261 SNVs on antibodies with measurable H3 binding (split violins)
One style block, built at final size so fonts and line weights match across panels.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory, offset_copy

sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts')
plt.style.use('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera.mplstyle')
from common_chimera_variables import CR6261_muts

np.random.seed(464729)

# =====================================================================
# STYLE: edit here and every panel follows
# =====================================================================
SAVE = True
OUT_DIR = Path(".")
OUT_DIR.mkdir(parents=True, exist_ok=True)

S = dict(
    font=10,            # axis labels, titles, n= labels
    tick=10,            # tick labels
    legend=8,        # legend inside panel B (long labels)
    letter=24,         # panel letters
    spine=0.8,
    tick_len=3, tick_w=0.8,
    dash=0.8,          # dashed guides, box/violin outlines, quartile lines
    pt=8,              # point area, panel B
    flier=3,           # outlier marker size, panel A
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

# ---- Layout ----
FIGSIZE = (7.5, 7.2)
LETTER_OFFSET = (-48, 10)      # points from each axes' top-left corner
TITLE_OFFSET = (-24, 10)

# ---- Colors ----
GREY_BOX = "grey"
C_DARK, C_LIGHT, C_ORANGE, C_RED = '#404040', '#bababa', '#f7941d', '#e41a1c'
VIOLIN_COLORS = {1: "#FF9900", 0: '#808080'}     # 1 = SNV, 0 = germline
GUIDE = "k"

LOGKD_H3 = r"$-\log K_D$ (H3)"
LOGKD_H9 = r"$-\log K_D$ (H9)"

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
merged_data_clean.loc[mask_H1, 'kd_mean_chimera_H1'] = 6.5 + np.random.normal(0, std_dev, size=mask_H1.sum())
merged_data_clean.loc[mask_H9, 'kd_mean_chimera_H9'] = 6.5 + np.random.normal(0, std_dev, size=mask_H9.sum())

triplet = ["I57S", "K82I", "S83F"]
mask_triplet_all = merged_data_clean[triplet].sum(axis=1) == 3
merged_data_clean['has_triplet_CDR3_cat'] = 10 * merged_data_clean.CDR3_chimera + mask_triplet_all
merged_data_clean.loc[merged_data_clean.CDR3 == 1, 'has_triplet_CDR3_cat'] = -1

# x positions for panel A: 0 = CR6261 HCDR3; 2..5 = (chimeric HCDR3 N/Y) x (triplet N/Y)
pos_map = {0: 2, 1: 3, 10: 4, 11: 5, -1: 0}
merged_data_clean['mapped_triplet_cat'] = merged_data_clean.has_triplet_CDR3_cat.map(pos_map)

mask_low_H3 = merged_data_clean.low_Kd_H3 == 1
merged_data_clean.loc[mask_low_H3, 'kd_mean_chimera_H3'] = 6 + np.random.normal(0, 0.1, size=mask_low_H3.sum())

# Panel B / C subset: CR9114 HCDR3 background, reliable H3 and H9
df_h3 = merged_data_clean.loc[
    (merged_data_clean.CDR3 == 0) &
    (merged_data_clean.reliable_data_H3 == 1) &
    (merged_data_clean.reliable_data_H9 == 1)
].copy()
df_h3['has_triplet'] = df_h3[triplet].mean(axis=1) == 1
binds_h3 = df_h3.low_Kd_H3 == 0
has_I57S = df_h3.I57S == 1
has_trip = df_h3['has_triplet']

# Panel A data: non-binders constant at 6.5 (no jitter)
df_const = merged_data_clean.copy()
df_const.loc[df_const.low_Kd_H3 == 1, 'kd_mean_chimera_H3'] = 6.5
df_box = df_const.loc[df_const.reliable_data_H3 == 1]


# =====================================================================
# HELPERS
# =====================================================================
def style_axes(ax):
    ax.tick_params(axis="both", which="major", direction="out", bottom=True, left=True,
                   length=S["tick_len"], width=S["tick_w"], labelsize=S["tick"])
    ax.spines[["top", "right"]].set_visible(False)


def header(ax, letter, title):
    """Bold panel letter and bold title above the top-left corner, in points."""
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=LETTER_OFFSET,
                textcoords="offset points", fontsize=S["letter"], fontweight="bold",
                ha="left", va="bottom", annotation_clip=False)
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=TITLE_OFFSET,
                textcoords="offset points", fontsize=S["font"], fontweight="bold",
                ha="left", va="bottom", annotation_clip=False)


def save(fig, name):
    if SAVE:
        fig.savefig(OUT_DIR / name, transparent=True, bbox_inches="tight", format="pdf")


# =====================================================================
# LAYOUT
# =====================================================================
fig = plt.figure(figsize=FIGSIZE)
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85], hspace=0.62, wspace=.5,
                      left=0.13, right=0.88, top=0.92, bottom=0.09)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, :])

# =====================================================================
# A: box plot
# =====================================================================
ax = ax_a
ax.axhline(6.45, color=GUIDE, ls="--", lw=S["dash"], zorder=-100)

sns.boxplot(
    data=df_box, y='kd_mean_chimera_H3', x='mapped_triplet_cat', ax=ax,
    color=GREY_BOX, saturation=1, native_scale=True, linewidth=S["dash"], linecolor='k',
    flierprops=dict(marker='o', markersize=S["flier"], markeredgewidth=S["dash"]),
)
for container in ax.containers:                       # outliers: box fill, black edge
    for box in container:
        box.fliers.set_markerfacecolor(box.box.get_facecolor())
        box.fliers.set_markeredgecolor('k')

style_axes(ax)
ax.set_box_aspect(1)
ax.set_xlim(-0.6, 5.6)
ax.set_ylim(6.4, 9.5)
ax.set_xticks([0, 2, 3, 4, 5])
ax.set_xticklabels(['CR6261\nHCDR3', "N\nN", "N\nY", "Y\nN", "Y\nY"])
ax.tick_params(axis="x", pad=3.5)
ax.set_yticks([6.5, 7.5, 8.5, 9.5])
ax.set_yticklabels([r'$\leq$ 6.5', '7.5', '8.5', '9.5'])
ax.set_xlabel("")
ax.set_ylabel(LOGKD_H3, labelpad=2)
header(ax, "A", "H3 binding across HCDR3s and chimeras")

# Row labels to the right of the two tick-label lines (": chimera" / ": I57S-K82I-S83F")
line_h = 1.2 * S["tick"]
top_pad = S["tick_len"] + 3.5
for k, txt in enumerate([": chimera", ": I57S-K82I-S83F"]):
    ax.annotate(txt, xy=(1, 0), xycoords="axes fraction",
                xytext=(S["tick"] * 1.5, -top_pad - k * line_h), textcoords="offset points",
                ha="left", va="top", fontsize=S["tick"], annotation_clip=False)

# Bracket + label under the four CR9114-HCDR3 columns
trans = offset_copy(blended_transform_factory(ax.transData, ax.transAxes),
                    fig=fig, y=-(top_pad + 2 * line_h + 4), units="points")
tick_h = 3 / 72                                         # bracket end ticks, in inches
trans_up = offset_copy(trans, fig=fig, y=3, units="points")
ax.plot([1.6, 1.6, 5.4, 5.4], [0, 0, 0, 0], transform=trans, color="k",
        lw=S["dash"], clip_on=False)                    # baseline (end ticks added next)
for x_end in (1.6, 5.4):
    ax.plot([x_end, x_end], [0, 0], transform=trans, color="k", lw=S["dash"], clip_on=False)
    ax.annotate("", xy=(x_end, 0), xycoords=trans, xytext=(x_end, 0), textcoords=trans_up)
ax.annotate("CR9114 HCDR3", xy=(3.5, 0), xycoords=trans, xytext=(0, -3), textcoords="offset points",
            ha="center", va="top", fontsize=S["tick"], annotation_clip=False)

# =====================================================================
# B: H9 vs H3 scatter across modes
# =====================================================================
ax = ax_b
kw = dict(s=S["pt"], linewidths=0, rasterized=True)

def scat(mask, color):
    d = df_h3.loc[mask]
    ax.scatter(d["kd_mean_chimera_H9"], d["kd_mean_chimera_H3"], color=color, **kw)

scat(binds_h3 & has_trip, C_DARK)                       # binds, contains triplet
scat(binds_h3 & ~has_trip & has_I57S, C_ORANGE)         # binds, lacks triplet, has I57S
scat(binds_h3 & ~has_trip & ~has_I57S, C_RED)           # binds, lacks triplet, lacks I57S
scat(~binds_h3 & ~has_trip, C_LIGHT)                    # no binding, lacks triplet
scat(~binds_h3 & has_trip, C_DARK)                      # no binding, contains triplet

ax.axhline(6.5, color=GUIDE, ls="--", lw=S["dash"], zorder=0)
ax.axvline(7, color=GUIDE, ls="--", lw=S["dash"], zorder=0)
style_axes(ax)
ax.set_box_aspect(1)
ax.set_xlim(6, 11)
ax.set_ylim(5.5, 9.5)
ax.set_xticks([7, 8, 9, 10, 11])
ax.set_xticklabels([r'$\leq$ 7', '8', '9', '10', '11'])
ax.set_yticks([6.5, 7.5, 8.5, 9.5])
ax.set_yticklabels([r'$\leq$ 6.5', '7.5', '8.5', '9.5'])
ax.set_xlabel(LOGKD_H9, labelpad=2)
ax.set_ylabel(LOGKD_H3, labelpad=2)
header(ax, "B", r"H9 vs. H3 $-$log $K_D$")

legend_entries = [
    (C_DARK, 'incl. I57S-K82I-S83F'),
    (C_LIGHT, 'no binding\nno I57S-K82I-S83F'),
    (C_ORANGE, 'I57S-K82I+chimeric\nSNVs, no S83F'),
    (C_RED, 'S83F-K82I+chimeric\nSNVs, no I57S'),
]
handles = [Line2D([0], [0], marker='o', linestyle='', markersize=4, markerfacecolor=c,
                  markeredgecolor='none', label=l) for c, l in legend_entries]
leg = ax.legend(handles=handles, loc="upper left", frameon=True, fancybox=False,
                edgecolor="0.6", framealpha=1, fontsize=S["legend"], handletextpad=0.1,
                labelspacing=0.3, borderpad=0.1)      # was labelspacing=0.5, borderpad=0.5
leg.get_frame().set_linewidth(S["dash"])

for t in leg.get_texts():
    t.set_linespacing(0.95)      # gap between the two lines inside one label (default is about 1.2)

# =====================================================================
# C: split violins, germline vs SNV
# =====================================================================
ax = ax_c
df = df_const.loc[(df_const.low_Kd_H3 == 0) & (df_const.reliable_data_H3 == 1) & (df_const.CDR3 == 0)]

same_site_pairs = {'S35N': 'S35R', 'S35R': 'S35N', 'N66K': 'N66A', 'N66A': 'N66K',
                   'S85N': 'S85G', 'S85G': 'S85N', 'K82I': 'K82D', 'K82D': 'K82I'}

pieces = []
for mut in CR6261_muts:
    tmp = df.copy()
    partner = same_site_pairs.get(mut)
    if partner is not None:     # drop rows carrying the alternative SNV from the germline group
        tmp = tmp[(tmp[mut] == 1) | (tmp[partner] == 0)]
    t = tmp[['kd_mean_chimera_H3', mut]].rename(columns={mut: 'bool'})
    t['mutation'] = mut
    pieces.append(t)
df_long = pd.concat(pieces, ignore_index=True)

mut_order = ['T29P', 'S35R', 'N66K', 'S85G', 'A87V', 'K82D']
df_long["mutation"] = pd.Categorical(df_long["mutation"], categories=mut_order, ordered=True)
counts = (df_long.groupby(['mutation', 'bool'], observed=False).size()
          .unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0))

sns.violinplot(
    data=df_long, x="mutation", y='kd_mean_chimera_H3', hue="bool", hue_order=[0, 1],
    split=True, inner="quartile", inner_kws=dict(linewidth=S["dash"]),
    palette=VIOLIN_COLORS, ax=ax, linecolor='k', linewidth=S["dash"],
    bw_adjust=.75, cut=0, density_norm='width', gap=.05,
)
if ax.get_legend() is not None:
    ax.get_legend().remove()

style_axes(ax)
ax.set_ylim(6.4, 9.5)
ax.set_yticks([6.5, 7.5, 8.5, 9.5])
ax.set_yticklabels([r'$\leq$ 6.5', '7.5', '8.5', '9.5'])
ax.yaxis.grid(True, color='0.9', linewidth=S["dash"] * 0.6)
ax.set_axisbelow(True)
ax.tick_params(axis='x', length=0, pad=3.5)
ax.set_ylabel(LOGKD_H3, labelpad=2)
ax.set_xlabel("CR6261 SNV", labelpad=34)
header(ax, "C", "Effect of CR6261 SNVs on antibodies with measurable H3 binding")

# n= rows under the SNV names, with row labels at the left
for line, (group, name) in enumerate([(0, "germline:"), (1, "mutant:")]):
    y_off = -19 - 11 * line
    ax.annotate(name, xy=(-0.55, 0), xycoords=("data", "axes fraction"),
                xytext=(0, y_off), textcoords="offset points",
                ha="right", va="top", fontsize=S["tick"], annotation_clip=False)
    for i, mut in enumerate(mut_order):
        ax.annotate(f"n={counts.loc[mut, group]}", xy=(i, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, y_off), textcoords="offset points", ha="center", va="top",
                    fontsize=S["tick"], color=VIOLIN_COLORS[group], annotation_clip=False)

# A black X where an SNV has no data at all
for i, mut in enumerate(mut_order):
    if counts.loc[mut].sum() == 0:
        ax.scatter([i], [7.5], marker="x", s=120, color="k", linewidths=1.8, zorder=5)

leg_c = ax.legend(handles=[Patch(facecolor=VIOLIN_COLORS[0], edgecolor="k", linewidth=S["dash"], label="germline"),
                           Patch(facecolor=VIOLIN_COLORS[1], edgecolor="k", linewidth=S["dash"], label="SNV")],
                  loc="center left", bbox_to_anchor=(1.01, 0.75), frameon=False,
                  handlelength=1.2, handleheight=1.2)


# Shift B right (same size) so its right edge lines up with the right edge of C's legend
B_EXTRA_SHIFT = 0.0      # figure-fraction nudge; positive = further right

fig.canvas.draw()        # needed so the legend and the square axes have their final positions
leg_right = leg_c.get_window_extent().transformed(fig.transFigure.inverted()).x1
pos = ax_b.get_position()                       # active position (square, after aspect is applied)
ax_b.set_position([leg_right - pos.width + B_EXTRA_SHIFT, pos.y0, pos.width, pos.height])


save(fig, "figure_H3_modes.pdf")
plt.show()