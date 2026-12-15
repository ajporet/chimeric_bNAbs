#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 14 16:36:37 2026

@author: Alexandra
"""

import argparse
import numpy as np
import pandas as pd
import csv
import sys
import os
import itertools
import pickle as pkl
import seaborn as sns
import scipy.stats



import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.widgets import CheckButtons
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.ticker import FixedLocator, FixedFormatter
import matplotlib.colors as mcolors
import matplotlib as mpl

import sklearn
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts') 
from common_chimera_variables import *
from chimera_plotting_functions import *
from data_setup_plots import *


mpl.rcParams['svg.fonttype'] = 'none'
mpl.rc('font', family='Arial') 
mpl.rcParams['pdf.fonttype'] = 42   # TrueType; keep text as text
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['text.usetex'] = False

rng = np.random.default_rng(seed=34177345)
plt.style.use('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera.mplstyle')


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "axes.unicode_minus": True,
    "text.usetex": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
})



##########################################################################################
##########################################################################################
##########################################################################################

raw_ant_data = {}

filt_data_loc = "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/process_sequencing_fit_Kds/filter_variant_data"

for example_antigen in antigens:
    print(f"Opening data for {example_antigen}", flush=True)
    tm_ant_file =   clean_up_raw_data(f"{filt_data_loc}/{example_antigen}_cleaned_data_oct_25.tsv", 
                                                        chimera_mut_names, 
                                                        mutli_allele_sites, 
                                                        lm_input_mut_order)
    raw_ant_data[example_antigen]  = tm_ant_file
    
    
    
    
merging_cols = [x for x in raw_ant_data['H3'].columns if ('sigma' not in x) 
                & ('pi' not in x) 
                & ('kd' not in x) 
                & ('good_data' not in x) 
                & ('low_Kd' not in x)]


merged_data = raw_ant_data['H3'].merge(raw_ant_data['H1'], suffixes=('_H3', '_H1'), on=merging_cols)
h9_data_tmp  = raw_ant_data['H9'].rename(columns={x:x+"_H9" for x in raw_ant_data['H9'].columns if (x not in merging_cols) & ('nu'  not in x) & ('mu' not in x)})
merged_data_clean = merged_data.merge(h9_data_tmp, on=merging_cols)

merged_data_clean['reliable_data_H1'] = (merged_data_clean['good_data_H1']==1) | (merged_data_clean['low_Kd_H1']==1)
merged_data_clean['reliable_data_H9'] = (merged_data_clean['good_data_H9']==1) | (merged_data_clean['low_Kd_H9']==1)
merged_data_clean['reliable_data_H3'] = (merged_data_clean['good_data_H3']==1) | (merged_data_clean['low_Kd_H3']==1)

########################################################################################
########################################################################################
########################################################################################

## Add jitter to the nonbinding datapoints in order to visualize them better on a graph
jitter_m = .05 
merged_data_clean.loc[merged_data_clean.low_Kd_H1==1,'kd_mean_chimera_H1']=7 + rng.normal(0, jitter_m, sum(merged_data_clean.low_Kd_H1==1)) 
merged_data_clean.loc[merged_data_clean.low_Kd_H9==1,'kd_mean_chimera_H9']=7 + rng.normal(0, jitter_m, sum(merged_data_clean.low_Kd_H9==1)) 
merged_data_clean.loc[merged_data_clean.low_Kd_H3==1,'kd_mean_chimera_H3']=6.5 + rng.normal(0, jitter_m, sum(merged_data_clean.low_Kd_H3==1)) 

merged_data_clean.loc[:, 'CR9114_mut_num'] = (
    merged_data_clean[CR9114_muts].sum(axis=1)
)

merged_data_clean.loc[:, 'CR6261_mut_num'] = (
    merged_data_clean[CR6261_muts].sum(axis=1)
)

merged_data_clean.loc[:, 'mut_num'] = (
    merged_data_clean[lm_input_mut_order].sum(axis=1)
)

merged_data_clean.loc[:, 'mut_chimera'] = (
    (merged_data_clean.loc[:, 'CR6261_mut_num'] > 0)
    & (merged_data_clean.loc[:, 'CR9114_mut_num'] > 0)
)

merged_data_clean.loc[:, 'CDR3_chimera'] = (
    (
        (merged_data_clean.loc[:, 'CDR3'] == 0)
        & (merged_data_clean.loc[:, 'CR6261_mut_num'] > 0)
    ) |
    (
        (merged_data_clean.loc[:, 'CDR3'] == 1)
        & (merged_data_clean.loc[:, 'CR9114_mut_num'] > 0)
    )
) 

merged_data_clean.to_csv(f"chimera_annotated_data.tsv",sep="\t", index=False)

########################################################################################
########################################################################################
########################################################################################

# ─── Style ────────────────────────────────────────────────────────────────────
sns.set_style("white")
sns.set_context("paper")

PT_SIZE  = 8
LABEL_FS = 16
TITLE_FS = 16
TICK_FS  = 16
R2_FS=12
labelpad_size=1
point_color = 'k'

X_COL = "kd_mean_chimera_H1"
Y_COL = "kd_mean_chimera_H9"

XTICKS  = np.arange(7, 11, 1)
YTICKS  = np.arange(7, 12, 1)
XLABELS = [r"$\leq 7$"] + [f"{x:.1f}" for x in XTICKS[1:]]
YLABELS = [r"$\leq 7$"] + [f"{y:.1f}" for y in YTICKS[1:]]

# ─── Layout ─────────────────────
plotting_combos = {"H1":['kappa','lambda'],
                   "H9":['mu','nu'], 
                   "H3":['pi','sigma']}


wspace = 0.35  # a bit more horizontal space

# Make a grey colormap where the lightest color is more visible
base = plt.get_cmap("Greys")
colors = base(np.linspace(0.30, 1.0, 256))
greys_darker = mcolors.ListedColormap(colors)



fig, axs = plt.subplots(nrows=1,
                        ncols=3, 
                        figsize=(3*3, 3),
                        subplot_kw=dict(box_aspect=1))  # taller and slightly narrower




# ticks
for ii, (antigen, [rep1, rep2]) in enumerate(plotting_combos.items()):
    lowkd_col = "low_Kd_" + antigen
    good_datacol = "good_data_" + antigen
    data = merged_data_clean.loc[(merged_data_clean[lowkd_col]==0) & (merged_data_clean[good_datacol]==1)]
    
    # sns.scatterplot(data=data, 
    #                 x="log10Kd_8_" + rep1,
    #                 y="log10Kd_8_" + rep2,
    #                 ax=axs[ii],
    #                 alpha=.2,
    #                 s=PT_SIZE,
    #                 color=point_color,
    #                 linewidth=0,
    #                 rasterized=True)
    
    
    sns.histplot(data=data, 
                    x="log10Kd_8_" + rep1,
                    y="log10Kd_8_" + rep2,
                    ax=axs[ii],
                    rasterized=True,
                    cmap=greys_darker)
    
    #r2 = r2_score(data["log10Kd_8_" + rep1], data["log10Kd_8_" + rep2])
    r2=   scipy.stats.pearsonr(data["log10Kd_8_" + rep1], data["log10Kd_8_" + rep2]).statistic
    print(antigen + rf'$r$ : {r2:.2f}')

    axs[ii].text(0.05, 1.00, rf'$r$ : {r2:.2f}', fontsize=LABEL_FS,
            transform=axs[ii].transAxes, 
            verticalalignment='top', 
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))

    
    axs[ii].axline(xy1=(8,8), slope=1, c='k', zorder=2)
    
    
    if ii==2:
        axs[ii].set_xlim(6.5,9.5)
        axs[ii].set_ylim(6.5, 9.5)
        
        xticks = np.arange(7, 10, 1)
        yticks = np.arange(7, 10, 1)

    elif ii==0:
        axs[ii].set_xlim(7,10.5)
        axs[ii].set_ylim(7, 10.5)
        
        xticks = np.arange(7, 11, 1)
        yticks = np.arange(7, 11, 1)

    else:
        axs[ii].set_xlim(7,11)
        axs[ii].set_ylim(7, 11)
        
        xticks = np.arange(7, 11.5, 1)
        yticks = np.arange(7, 11.5, 1)


        
    axs[ii].set_xticks(xticks)
    axs[ii].set_yticks(yticks)

    axs[ii].set_xticklabels(
        [f"{x:.0f}" for x in xticks],
        fontsize=TICK_FS
    )

    axs[ii].set_yticklabels(
        [f"{y:.0f}" for y in yticks],
        fontsize=TICK_FS
    )


    # labels
    #axs[ii].set_title(antigen + " replicate correlation", fontsize=TITLE_FS, pad=10, loc="left", x=-.15, fontweight="bold")

    axs[ii].set_xlabel(r"$-\log K_D$ rep. 1"  ,  fontsize=LABEL_FS,labelpad=labelpad_size)
    axs[ii].set_ylabel(""  ,  fontsize=LABEL_FS,labelpad=labelpad_size)



    # cleaner axes
    axs[ii].spines["top"].set_visible(False)
    axs[ii].spines["right"].set_visible(False)
    axs[ii].spines["left"].set_visible(True)
    axs[ii].spines["bottom"].set_visible(True)
    
        
    axs[ii].tick_params(
    axis="both",
    which="major",
    bottom=True, top=False,   # or True if you want top ticks
    left=True,  right=False,  # or True if you want right ticks
    length=4,
    width=1
)
    
axs[0].set_ylabel(r"$-\log K_D$ rep. 2", fontsize=LABEL_FS,labelpad=labelpad_size)

    
    
for ax in axs:
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(width=1.5, length=4)



plt.tight_layout()
# plt.savefig("correlation_graphs/replicate_corr_graph.svg", format="svg")
plt.savefig("correlation_graphs/replicate_corr_graph.pdf", format="pdf", bbox_inches="tight")

        
########################################################################################
########################################################################################
########################################################################################



AP_CR6261_data= pd.read_csv("AP_CR6261_evo_data_translated.csv")
AP_CR6261_data['lm_name'] = AP_CR6261_data[lm_input_mut_order].astype(str).agg(''.join, axis=1)
AP_CR6261_data['CDR3']=1

AP_CR9114_data= pd.read_csv("AP_CR9114_evo_data_translated.csv")
AP_CR9114_data['lm_name'] = AP_CR9114_data[lm_input_mut_order].astype(str).agg(''.join, axis=1)
AP_CR9114_data['CDR3']=0

join_angela_data = pd.concat([AP_CR9114_data,AP_CR6261_data])
AP_data_merged = merged_data_clean.merge(join_angela_data, on=['lm_name', 'CDR3'], suffixes=('_chimera', '_AP'))

# Order of antigen-specific KD columns
to_plot_chimera = ['kd_mean_chimera_H1', 'kd_mean_chimera_H9', 'kd_mean_chimera_H3']
to_plot_ap      = ['h1_mean',           'h9_mean',           'h3_mean']
cdr3_lst        = ['CR9114', 'CR6261']   # CDR3==0 → CR9114, CDR3==1 → CR6261

# First, determine which (cdr3, antigen) combos are non-empty, in desired order
panels = []  # list of (j, i, ant, tmp_data)
for j in [0, 1]:           # CDR3==0 (CR9114) first, then 1 (CR6261)
    for i in range(3):     # H1, H9, H3 in this order
        ant = to_plot_chimera[i].split("_")[-1]
        tmp_data = AP_data_merged.loc[
            (AP_data_merged.CDR3 == j)
            & (AP_data_merged[f"low_Kd_{ant}"] == 0)
            & (AP_data_merged[f"good_data_{ant}"] == 1)
        ]
        
        tmp_data = tmp_data.loc[(~tmp_data[to_plot_ap[i]].isna()) & (~tmp_data[to_plot_chimera[i]].isna())]

        if tmp_data[to_plot_ap[i]].notna().sum() > 0:
            panels.append((j, i, ant, tmp_data))



scale = 3
fig, axes = plt.subplots(
    1, 2,
    figsize=(2*scale, scale*1),
    subplot_kw=dict(box_aspect=1)
)

TITLE_FS = 16
LABEL_FS = 16
POINT_SIZE = 20


# choose colors for each antibody
colors = {
    1: 'grey'  ,
    'CR6261': 'grey',
    0: 'black'  ,
    'CR9114':'black',
}

to_plot_chimera = ['kd_mean_chimera_H1', 'kd_mean_chimera_H9', 'kd_mean_chimera_H3']
to_plot_ap      = ['h1_mean',           'h9_mean',           'h3_mean']
cdr3_lst        = ['CR9114', 'CR6261']   # CDR3==0 → CR9114, CDR3==1 → CR6261


sns.scatterplot(
    data=panels[0][3],
    x='h1_mean',
    y='kd_mean_chimera_H1',
    s=POINT_SIZE,
    alpha=1,
    ax=axes[0],
    color='k',   # color for CR9114
    linewidth=0,
    rasterized=True,
    zorder=2
)


sns.scatterplot(
    data=panels[1][3],
    x='h3_mean',
    y='kd_mean_chimera_H3',
    s=POINT_SIZE,
    alpha=1,
    ax=axes[0],
    color='#9C3D90',   # color for CR9114
    linewidth=0,
    rasterized=True,
    zorder=2
)

r2_measure_h1 = scipy.stats.pearsonr(
    panels[0][3]['h1_mean'],
    panels[0][3]['kd_mean_chimera_H1']
)[0]
r2_measure_h3 = scipy.stats.pearsonr(
    panels[1][3]['h3_mean'],
    panels[1][3]['kd_mean_chimera_H3']
)[0]
axes[0].legend([f"H1 $r$ : {r2_measure_h1:.2f}",f"H3 $r$ : {r2_measure_h3:.2f}"], 
               frameon=False,
               fontsize=R2_FS,
               loc="upper left",
               alignment='left',
               markerscale=1.5,
               handletextpad=0.1,
               handlelength=1, borderpad=0.05,
               )



# axes[0].text(
#     0.05, 0.95, f"H1 $R$:={r2_measure_h1:.2f}\n$$H3 $R$:{r2_measure_h3:.2f}",
#     transform=axes[0].transAxes, va="top", fontsize=R2_FS
# )

sns.scatterplot(
    data=panels[2][3],
    x='h1_mean',
    y='kd_mean_chimera_H1',
    s=POINT_SIZE,
    alpha=1,
    ax=axes[1],
    color='k',  
    linewidth=0,
    rasterized=True,
    zorder=2
)

sns.scatterplot(
    data=panels[3][3],
    x='h9_mean',
    y='kd_mean_chimera_H9',
    s=POINT_SIZE,
    alpha=1,
    ax=axes[1],
    color='#9C3D90',   # color for CR9114
    linewidth=0,
    rasterized=True,
    zorder=2
)


r2_measure_h1_6261 = scipy.stats.pearsonr(
    panels[2][3]['h1_mean'],
    panels[2][3]['kd_mean_chimera_H1']
)[0]
r2_measure_h9 = scipy.stats.pearsonr(
    panels[3][3]['h9_mean'],
    panels[3][3]['kd_mean_chimera_H9']
)[0]



axes[1].legend([f"H1 $r$ : {r2_measure_h1_6261:.2f}",f"H9 $r$ : {r2_measure_h9:.2f}"],
               frameon=False,
               fontsize=R2_FS,
               loc="upper left",
               alignment='left',
               markerscale=1.5,
               handletextpad=0.1,
               handlelength=1, borderpad=0.05,

               )

axes[1].axline((8,8),slope=1, linewidth=1, color='k', zorder=-1000)
axes[0].axline((8,8),slope=1, linewidth=1, color='k', zorder=-1000)

axes[0].set_xlim([6.5, 10])
axes[0].set_ylim([6.5, 10])

axes[1].set_xlim([7, 10.5])
axes[1].set_ylim([7, 10.5])

for ax in axes:
    ax.set_xlabel(r"$-\log$$K_D$ (2021)", fontsize=LABEL_FS,labelpad=labelpad_size)
    ax.set_ylabel("$-\log$$K_D$ (2026)", fontsize=LABEL_FS,labelpad=labelpad_size)
    ax.tick_params(axis='both', which='major', labelsize=LABEL_FS)
    ax.set_xticks([7, 8, 9, 10])
    ax.set_yticks([7, 8, 9, 10])

    # cleaner axes
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)

    ax.tick_params(
        axis="both",
        which="major",
        bottom=True, top=False,
        left=True, right=False,
        length=4,
        width=1
    )

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(width=1.5, length=4)

plt.tight_layout()
#plt.subplots_adjust(wspace=wspace)
plt.savefig("correlation_graphs/Phillps_corr_graph.pdf", dpi=300, bbox_inches="tight")


# plt.savefig("correlation_graphs/Phillps_corr_graph.svg", format="svg")
# plt.savefig("correlation_graphs/Phillps_corr_graph.pdf", format="pdf", bbox_inches="tight")

########################################################################################
########################################################################################
########################################################################################
# Combined 5-panel figure: replicate correlations (3) + 2021 vs 2026 comparison (2)

os.makedirs("correlation_graphs", exist_ok=True)

# Look up comparison panels by (CDR3, antigen) instead of by position in the list
panel_lookup = {(j, ant): d for (j, i, ant, d) in panels}

# Axis limits/ticks for the replicate panels, keyed by antigen
rep_axis_settings = {
    "H1": dict(lim=(7, 10.5),  ticks=np.arange(7, 11, 1)),
    "H9": dict(lim=(7, 11),    ticks=np.arange(7, 12, 1)),
    "H3": dict(lim=(6.5, 9.5), ticks=np.arange(7, 10, 1)),
}

def style_axis(ax):
    """Shared clean-axis styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(axis="both", which="major",
                   bottom=True, top=False, left=True, right=False,
                   length=4, width=1.5)

def comparison_panel(ax, series, xlim, ticks):
    """
    series: list of (data, x_col, y_col, antigen_label, color)
    Draws 2021 vs 2026 scatter, y=x line, and R values in the legend.
    """
    for data, x_col, y_col, label, color in series:
        r = scipy.stats.pearsonr(data[x_col], data[y_col])[0]
        sns.scatterplot(data=data, x=x_col, y=y_col,
                        s=POINT_SIZE, alpha=1, color=color,
                        linewidth=0, rasterized=True, zorder=2,
                        label=f"{label} $r$: {r:.2f}" + f", $n$={data.shape[0]}", ax=ax)

    ax.axline((8, 8), slope=1, linewidth=1, color='k', zorder=-1000)
    ax.legend(frameon=False, fontsize=R2_FS, loc="upper left",
              alignment='left', markerscale=1.5, handletextpad=0.05,
              handlelength=1, borderpad=0.05, borderaxespad=0,labelspacing=.05
              )

    ax.set_xlim(xlim)
    ax.set_ylim(xlim)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel(r"$-\log K_D$ (2021)", fontsize=LABEL_FS, labelpad=labelpad_size)
    ax.set_ylabel(r"$-\log K_D$ (2026)", fontsize=LABEL_FS, labelpad=labelpad_size)
    ax.tick_params(axis='both', which='major', labelsize=LABEL_FS)

# ─── Layout: 3 replicate panels | spacer | 2 comparison panels ────────────────
fig5 = plt.figure(figsize=(5 * 3 + 1, 3))
gs = fig5.add_gridspec(1, 6, width_ratios=[1, 1, 1, 0.3, 1, 1])

rep_axes = [fig5.add_subplot(gs[0, k]) for k in (0, 1, 2)]
cmp_axes = [fig5.add_subplot(gs[0, k]) for k in (4, 5)]
for ax in rep_axes + cmp_axes:
    ax.set_box_aspect(1)

# ─── Panels 1-3: replicate correlations ───────────────────────────────────────
for ax, (antigen, (rep1, rep2)) in zip(rep_axes, plotting_combos.items()):
    xcol = "log10Kd_8_" + rep1
    ycol = "log10Kd_8_" + rep2

    data = merged_data_clean.loc[
        (merged_data_clean[f"low_Kd_{antigen}"] == 0)
        & (merged_data_clean[f"good_data_{antigen}"] == 1)
    ].dropna(subset=[xcol, ycol])
    
    print(f"{antigen} n= {data.shape[0]}")

    sns.histplot(data=data, x=xcol, y=ycol, ax=ax,
                 rasterized=True, cmap=greys_darker)

    r = scipy.stats.pearsonr(data[xcol], data[ycol])[0]
    ax.text(0.05, 1.00, rf'r: {r:.2f}' + f"\n"+f"$n$={data.shape[0]}", fontsize=R2_FS,
            transform=ax.transAxes, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))

    ax.axline(xy1=(8, 8), slope=1, c='k', zorder=2)

    s = rep_axis_settings[antigen]
    ax.set_xlim(s["lim"])
    ax.set_ylim(s["lim"])
    ax.set_xticks(s["ticks"])
    ax.set_yticks(s["ticks"])
    ax.set_xticklabels([f"{t:.0f}" for t in s["ticks"]], fontsize=TICK_FS)
    ax.set_yticklabels([f"{t:.0f}" for t in s["ticks"]], fontsize=TICK_FS)

    ax.set_xlabel(r"$-\log K_D$ rep. 1", fontsize=LABEL_FS, labelpad=labelpad_size)
    ax.set_ylabel("", fontsize=LABEL_FS, labelpad=labelpad_size)

    style_axis(ax)

rep_axes[0].set_ylabel(r"$-\log K_D$ rep. 2", fontsize=LABEL_FS, labelpad=labelpad_size)

# ─── Panel 4: CR9114 background (H1, H3) ──────────────────────────────────────
comparison_panel(
    cmp_axes[0],
    series=[
        (panel_lookup[(0, "H1")], "h1_mean", "kd_mean_chimera_H1", "H1", "k"),
        (panel_lookup[(0, "H3")], "h3_mean", "kd_mean_chimera_H3", "H3", "#9C3D90"),
    ],
    xlim=(6.5, 10),
    ticks=[7, 8, 9, 10],
)

# ─── Panel 5: CR6261 background (H1, H9) ──────────────────────────────────────
comparison_panel(
    cmp_axes[1],
    series=[
        (panel_lookup[(1, "H1")], "h1_mean", "kd_mean_chimera_H1", "H1", "k"),
        (panel_lookup[(1, "H9")], "h9_mean", "kd_mean_chimera_H9", "H9", "#9C3D90"),
    ],
    xlim=(7, 11),
    ticks=[7, 8, 9, 10, 11],
)

for ax in cmp_axes:
    style_axis(ax)


fig5.tight_layout()
fig5.savefig("correlation_graphs/combined_5panel_corr_graph.svg",
             bbox_inches="tight")

