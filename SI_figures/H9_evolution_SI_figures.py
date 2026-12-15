#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun  4 22:13:06 2026

@author: Alexandra
"""

import sys

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.cm as cm
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import pearsonr
from matplotlib.patches import Patch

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


sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts') 
plt.style.use('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera.mplstyle')

from common_chimera_variables import *
from chimera_plotting_functions import *
np.random.seed(464729)  

merged_data_clean = pd.read_csv(f"/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera_annotated_data.tsv", 
                                sep="\t", 
                                dtype={"geno": str, 'lm_name':str}).sample(frac=1, random_state=83030).reset_index(drop=True)

# Sets the seed for reproducibility for added plotting noise to points that fall below a limit of Kd detection
std_dev=.1
# Add noise for plotting
mask_H1 = merged_data_clean.low_Kd_H1 == 1
mask_H9 = merged_data_clean.low_Kd_H9 == 1
mask_H3 = merged_data_clean.low_Kd_H3 == 1

merged_data_clean.loc[mask_H1, 'kd_mean_chimera_H1'] = 6.5 + np.random.normal(loc=0, scale=std_dev, size=mask_H1.sum())
merged_data_clean.loc[mask_H9, 'kd_mean_chimera_H9'] = 6.5 + np.random.normal(loc=0, scale=std_dev, size=mask_H9.sum())
merged_data_clean.loc[mask_H3, 'kd_mean_chimera_H3'] = 6.5  # no noise for H3

# Reliable H9 measurements only
mdc_for_plot = merged_data_clean.loc[(merged_data_clean.reliable_data_H9==1)]

# --- Shared style ---
scale = 3
fontsize = 9
ax_lw = 1.5
box_lw = ax_lw
boxprops      = dict(linewidth=box_lw)
whiskerprops  = dict(linewidth=box_lw)
medianprops   = dict(linewidth=box_lw, color='k')
flierprops    = dict(marker='o', markeredgecolor='k', markersize=6, alpha=1)
ylabelpad = -7
xlabelpad = -1

def style_ax(ax):
    """Apply shared tick and spine styling."""
    ax.tick_params(axis='both', which='major', labelsize=fontsize, width=ax_lw, length=4)
    plt.setp(ax.spines.values(), linewidth=ax_lw)

# --- Figure 1: scatter ---
fig, axes = plt.subplots(figsize=(1 * scale, 1 * scale), dpi=300)

# Pair each genotype's CR6261-CDR3 measurement with its CR9114-CDR3 measurement
merge_on_cdr3 = (
    mdc_for_plot.loc[mdc_for_plot.CDR3 == 1]
    .merge(mdc_for_plot.loc[mdc_for_plot.CDR3 == 0],
           on=['lm_name', 'CR9114_mut_num', 'CR6261_mut_num'] + list(lm_input_mut_order),
           suffixes=("_CR6261", "_CR9114"))
    .sort_values('CR9114_mut_num')
)
# Keep only genotypes carrying all three of I57S, K82I, S83F
tmp_data = merge_on_cdr3.loc[merge_on_cdr3[["I57S", "K82I", "S83F"]].sum(axis=1) == 3]

sns.scatterplot(
    data=merge_on_cdr3,
    x="kd_mean_chimera_H9_CR6261", y="kd_mean_chimera_H9_CR9114",
    color='grey',
    legend=False, alpha=1, s=15, linewidth=0, ax=axes
)


sns.scatterplot(
    data=tmp_data,
    x="kd_mean_chimera_H9_CR6261", y="kd_mean_chimera_H9_CR9114",
    hue=tmp_data['CR9114_mut_num'] + 1 + tmp_data["A65T"],
    palette='plasma', legend=False, alpha=1, s=15, linewidth=0, ax=axes
)


r_val_triplet = pearsonr(tmp_data["kd_mean_chimera_H9_CR6261"], tmp_data["kd_mean_chimera_H9_CR9114"])
r_val_all_data = pearsonr(merge_on_cdr3["kd_mean_chimera_H9_CR6261"], merge_on_cdr3["kd_mean_chimera_H9_CR9114"])

print(f"Pearson's r containing triplet: {r_val_triplet.statistic:.4f}")
print(f"Pearson's r all data: {r_val_all_data.statistic:.4f}")


for collection in axes.collections:
  collection.set_rasterized(True)


axes.axline((9, 9), slope=1, c='k', zorder=-1)   # y = x
axes.axhline(y=7, color='k', linestyle='--')     # detection limit
axes.axvline(x=7, color='k', linestyle='--')
axes.set_xticks([7, 8, 9, 10])
axes.set_yticks([7, 8, 9, 10])
axes.set_xticklabels([r'$\leq$7', '8', '9', '10'])
axes.set_yticklabels([r'$\leq$7', '8', '9', '10'])
axes.set_xlabel(r"$-\log K_D$ H9 (CR6261 HCDR3)", fontsize=fontsize, labelpad=xlabelpad)
axes.set_ylabel(r"$-\log K_D$ H9 (CR9114 HCDR3)", fontsize=fontsize, labelpad=ylabelpad)
style_ax(axes)


axes.spines['right'].set_visible(False)
axes.spines['top'].set_visible(False)

# Colorbar for number of CR9114 SNVs
norm = plt.Normalize(tmp_data.CR9114_mut_num.min()+1, tmp_data.CR9114_mut_num.max()+2)
sm = plt.cm.ScalarMappable(cmap="plasma", norm=norm)
fig.colorbar(sm, ax=axes, location='right', fraction=0.05, pad=0.04, shrink=0.5,
             label='# CR9114 SNVs', ticks=[3,4,5,6,7,8, 9,10])



axes.set_box_aspect(1)
plt.tight_layout()
plt.savefig('h9_hcdr3_comparison.pdf', transparent=True, bbox_inches='tight')
plt.show()


# --- Figure 2: boxplot ---
fontsize=12
fig, ax = plt.subplots(figsize=(scale * 1.5, scale * 1.2), dpi=300)

# CR9114 wild-type CDR3 data
cr9114_wt = mdc_for_plot.loc[
    (mdc_for_plot.reliable_data_H9 == 1) &
    (mdc_for_plot.CDR3 == 0) &
    (mdc_for_plot.CDR3_chimera == 0)
]

grouped_measurements = []
all_h9_muts = [['K82I'],
 ['S83F'],
 ['I57S'],
 ['K82I', 'S83F'],
 ['I57S','K82I'],
 ['I57S','S83F' ],
 ['I57S','K82I', 'S83F' ]]

cmap = cm.plasma
norm_h9 = mcolors.Normalize(vmin=7, vmax=cr9114_wt.kd_mean_chimera_H9.max())

# For each SNV combination, collect measurements; censored values are set to 7
for m in all_h9_muts:
    not_m = [x for x in ['I57S', 'K82I', 'S83F'] if x not in m]
    has_mut_mask = (cr9114_wt[m].mean(axis=1) == 1) & (cr9114_wt[not_m].sum(axis=1) == 0)
    measures  = cr9114_wt.loc[has_mut_mask & (cr9114_wt.low_Kd_H9 == 0), 'kd_mean_chimera_H9'].dropna().tolist()
    censored  = [7] * cr9114_wt.loc[has_mut_mask & (cr9114_wt.low_Kd_H9 == 1)].shape[0]
    grouped_measurements.append(measures + censored)

# Genotypes with none of the three SNVs
no_muts_df = cr9114_wt.loc[cr9114_wt[['K82I', 'S83F', 'I57S']].sum(axis=1) == 0]
no_muts    = [7] * no_muts_df['low_Kd_H9'].eq(1).sum() + no_muts_df.loc[no_muts_df.low_Kd_H9 == 0, 'kd_mean_chimera_H9'].tolist()

# Groups: 0 SNVs, 1 SNV (three single-SNV groups pooled), then each pair and the triplet
grouped_measurements_single_mod = [no_muts, np.concatenate(grouped_measurements[:3])] + grouped_measurements[3:]

bp = ax.boxplot(
    x=grouped_measurements_single_mod,
    tick_labels=['0 SNVs', '1 SNV'] + ["-".join(x) for x in all_h9_muts[3:]],
    patch_artist=True,
    flierprops=flierprops, boxprops=boxprops, whiskerprops=whiskerprops, medianprops=medianprops,
)

# Color each box by its median
box_colors = [
    cmap(norm_h9(np.nanmedian(x))) if len(x) > 0 else "lightgrey"
    for x in grouped_measurements_single_mod
]
for patch, flier, color in zip(bp['boxes'], bp['fliers'], box_colors):
    patch.set_facecolor(color)
    flier.set_markerfacecolor(color)
    flier.set_markeredgecolor('k')

ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right', rotation_mode='anchor')
ax.spines[['top', 'right']].set_visible(False)
style_ax(ax)
ax.set_yticks([7, 8, 9, 10])
ax.set_yticklabels([r'$\leq$7', '8', '9', '10'])
ax.set_ylabel(r"$-\log K_D$ (H9)", fontsize=fontsize,labelpad=ylabelpad)
ax.set_xlabel(r"I57S-K82I-S83F genotype", fontsize=fontsize)
ax.set_title(r"I57S–K82I–S83F drives H9 binding on the CR9114 HCDR3", fontsize=fontsize, weight='bold')


plt.savefig('h9_nonchimera_triplet_boxplot.pdf', transparent=True, bbox_inches='tight')
plt.show()

################################################################################

# --- Figure 3: H1 vs H9 scatter, colored by which of the I57S / K82I / S83F combination is present ---
fig, ax_scatters = plt.subplots(nrows=1,
                                ncols=2,
                                figsize=( scale * 2,scale * 1.1),
                                dpi=300)

# Actual plasma colorings - later changed
plasma_colorings=['#0c0887', '#7d03a8', '#cb4679','#f89441', '#f0f921']
distinct_colorings=['#a6cee3','#1f78b4','#b2df8a','#33a02c','#fb9a99']


# Map triplet_status -> color
plasma_colorings_dct = { -1:distinct_colorings[0],
                        0:distinct_colorings[2],
                        1:distinct_colorings[3],
                        2:distinct_colorings[1],
                        3:distinct_colorings[4]}



pairs_to_check = [ ['K82I', 'S83F'],
 ['I57S', 'K82I'],
 ['I57S', 'S83F'],
 ['I57S', 'K82I', 'S83F']]

mdc_for_scatter = merged_data_clean.copy()
mdc_for_scatter['triplet_status']=-1   # -1 = fewer than two of the SNVs
point_size=20

# Label each genotype with the (last matching) combination it carries
pairs_to_check_dct = {-1:r'$\leq 1$ SNV'}
for i, pair in enumerate(pairs_to_check):
    mdc_for_scatter.loc[mdc_for_scatter[pair].mean(axis=1)==1, 'triplet_status']=i
    pairs_to_check_dct[i]="-".join(pair)

# CR9114 wild-type CDR3 (top panel) and CR6261 wild-type CDR3 (bottom panel), reliable for both H1 and H9
cr9114_wt_h1h9 = mdc_for_scatter.loc[
    (mdc_for_scatter.reliable_data_H9 == 1) &(mdc_for_scatter.reliable_data_H1 == 1) &
    (mdc_for_scatter.CDR3 == 0) &
    (mdc_for_scatter.CDR3_chimera == 0)
]

cr6261_wt_h1h9 = mdc_for_scatter.loc[
    (mdc_for_scatter.reliable_data_H9 == 1) &(mdc_for_scatter.reliable_data_H1 == 1) &
    (mdc_for_scatter.CDR3 == 1)
    & (mdc_for_scatter.CR6261_mut_num == 0)
]


sns.scatterplot(
    data=cr9114_wt_h1h9,
    x="kd_mean_chimera_H1", y="kd_mean_chimera_H9", hue='triplet_status',
    palette=plasma_colorings_dct, legend=True, alpha=1, s=point_size, linewidth=0, ax=ax_scatters[0]

)

sns.scatterplot(
    data=cr6261_wt_h1h9,
    x="kd_mean_chimera_H1", y="kd_mean_chimera_H9", hue='triplet_status',
    palette=plasma_colorings_dct, legend=False, alpha=1, s=point_size, linewidth=0, ax=ax_scatters[1]

)
ax_scatters[0].collections[0].set_rasterized(True)
ax_scatters[1].collections[0].set_rasterized(True)


# Replace numeric legend labels with SNV combination names
handles, labels = ax_scatters[0].get_legend_handles_labels()
ax_scatters[0].legend(
    handles,
    [pairs_to_check_dct[int(i)] for i in labels],
    loc='upper left',
    fontsize=fontsize-4,
    frameon=True,
    markerscale=1.5,
    alignment="left",
    title="Genotype\n (I57S-K82I-S83F)",
    title_fontproperties={"weight": "bold", "size": fontsize - 4},
    framealpha=1
)

for axes in ax_scatters:
    axes.axhline(y=7, color='k', linestyle='--')
    axes.axvline(x=7, color='k', linestyle='--')
    axes.set_xticks([7, 8, 9, 10])
    axes.set_yticks([7, 8, 9, 10])
    axes.set_xticklabels([r'$\leq$7', '8', '9', '10'])
    axes.set_yticklabels([r'$\leq$7', '8', '9', '10'])
    axes.set_xlabel(r"$-\log K_D$ (H1)", fontsize=fontsize, labelpad=xlabelpad)
    axes.set_ylabel(r"$-\log K_D$ (H9)", fontsize=fontsize, labelpad=ylabelpad)
    style_ax(axes)

    axes.spines['right'].set_visible(False)
    axes.spines['top'].set_visible(False)
    axes.set_box_aspect(1)


ax_scatters[0].set_title("CR9114 HCDR3 + CR9114 SNVs" , loc='left', fontweight="bold", fontsize=fontsize-2)
ax_scatters[1].set_title("CR6261 HCDR3 + CR9114 SNVs", loc='left', fontweight="bold", fontsize=fontsize-2)


plt.tight_layout()
plt.savefig('h1_vs_h9_nonchimera_triplet_scatter_SI.pdf', transparent=True, bbox_inches='tight')
plt.show()



################################################################################

# --- Figure: boxplots vs. number of CR6261-unique SNVs, with/without the I57S-K82I-S83F triplet ---
fig, ax_box_compare = plt.subplots(
    nrows=1,
    ncols=2,
    figsize=(scale * 3.0, scale * 1.1),
    dpi=300,
    sharey=True,
)

# Make sure no automatic layout engine overrides wspace
try:
    fig.set_layout_engine("none")      # matplotlib >= 3.6
except AttributeError:
    pass

# --- Data prep ---
mdc_for_boxplot = merged_data_clean.loc[
    merged_data_clean.reliable_data_H9
].copy()

mdc_for_boxplot["has_triplet"] = (
    mdc_for_boxplot[["I57S", "K82I", "S83F"]].sum(axis=1) == 3
)
mdc_for_boxplot.loc[
    mdc_for_boxplot.low_Kd_H9, "kd_mean_chimera_H9"
] = 7  # censored values set to 7

mdc_for_boxplot = mdc_for_boxplot.loc[
    mdc_for_boxplot.CR6261_mut_num < 6
]

# Explicitly map False/True to the colors used in the boxplots
color_pal = {
    False: plasma_colorings[3],  # triplet absent
    True: plasma_colorings[0],   # triplet present
}

flierprops_triplet = {"markersize": 3, "alpha": 0.2, "rasterized": True}

# --- Plot one panel per HCDR3 ---
for ax, cdr3_value, title in zip(
    ax_box_compare,
    [0, 1],
    ["CR9114 HCDR3", "CR6261 HCDR3"],
):
    plot_data = mdc_for_boxplot.loc[mdc_for_boxplot.CDR3 == cdr3_value]

    sns.boxplot(
        data=plot_data,
        x="CR6261_mut_num",
        y="kd_mean_chimera_H9",
        hue="has_triplet",
        hue_order=[False, True],
        palette=color_pal,
        flierprops=flierprops_triplet,
        ax=ax,
        legend=False,
    )

    ax.set_title(title, loc="left", fontweight="bold", fontsize=fontsize)
    ax.axhline(y=7, color="k", linestyle="--", zorder=0)
    ax.set_yticks([7, 8, 9, 10])
    ax.set_yticklabels([r"$\leq$7", "8", "9", "10"])
    ax.set_xlabel("# CR6261-unique SNVs", fontsize=fontsize, labelpad=1)
    style_ax(ax)

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    # Match outlier colors to their corresponding boxes
    for container in ax.containers:
        for box in container:
            facecolor = box.box.get_facecolor()
            box.fliers.set_markerfacecolor(facecolor)
            box.fliers.set_markeredgecolor(facecolor)

# Y-axis label only on the left panel
ax_box_compare[0].set_ylabel(
    r"$-\log K_D$ (H9)", fontsize=fontsize, labelpad=ylabelpad
)
ax_box_compare[1].set_ylabel("")

# --- Legend: anchored to the right panel, outside its right edge, at the top ---
legend_handles = [
    Patch(facecolor=color_pal[False], label="N"),
    Patch(facecolor=color_pal[True], label="Y"),
]

legend = ax_box_compare[1].legend(
    title="Contains all of\nI57S–K82I–S83F",
    handles=legend_handles,
    loc="upper left",
    bbox_to_anchor=(1.03, 1.0),     # axes coordinates; x > 1 is outside the axes
    borderaxespad=0,
    frameon=False,
    fontsize=fontsize - 1,
    title_fontsize=fontsize - 1,
    alignment="left",
)
legend.get_title().set_ha("left")

# --- Spacing between the two panels ---
fig.subplots_adjust(wspace=0.2)     # raise for more white space

plt.savefig(
    "triplet_vs_hcdr3_snv_boxplot.pdf",
    transparent=True,
    bbox_inches="tight",            # expands the saved area to include the legend
)
plt.show()