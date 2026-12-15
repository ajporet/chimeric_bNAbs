#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 13 11:40:19 2026

@author: Alexandra
"""


import sys
import itertools
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts')
plt.style.use('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera.mplstyle')

# These provide lm_input_mut_order, CR9114_muts, CR6261_muts, new_chimera_figure, etc.
from common_chimera_variables import *
from chimera_plotting_functions import *

np.random.seed(464729)  # seed for the plotting noise added below

################################################################################################
# Global figure style (fonts, spines, ticks)
################################################################################################

# Fallback sizes (pt) -- only used if S isn't already defined by common_chimera_variables.
# Adjust to your journal's requirements.
if "S" not in globals():
    S = {"font": 10, "tick": 10, "spine": 0.8, "tick_len": 3, "tick_w": 0.8}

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

################################################################################################
# Load data
################################################################################################

merged_data_clean = pd.read_csv(f"/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera_annotated_data.tsv", 
                                sep="\t", 
                                dtype={"geno": str, 'lm_name':str}).sample(frac=1, random_state=83030).reset_index(drop=True)

# Add jitter to points below the Kd detection limit (plotting only).
# NOTE: this script only uses binders (low_Kd == 0), so this block does not affect
# any output here. It is kept (with the seed above) for consistency with the other
# figure scripts.
std_dev=.1
mask_H1 = merged_data_clean.low_Kd_H1 == 1
mask_H9 = merged_data_clean.low_Kd_H9 == 1
mask_H3 = merged_data_clean.low_Kd_H3 == 1

merged_data_clean.loc[mask_H1, 'kd_mean_chimera_H1'] = 6.5 + np.random.normal(loc=0, scale=std_dev, size=mask_H1.sum())
merged_data_clean.loc[mask_H9, 'kd_mean_chimera_H9'] = 6.5 + np.random.normal(loc=0, scale=std_dev, size=mask_H9.sum())
merged_data_clean.loc[mask_H3, 'kd_mean_chimera_H3'] = 6.5  # no noise for H3

# Subsets by antigen (reliable data only) and CDR3 identity (0 = CR9114, 1 = CR6261)
cdr3_cr6261_h1=merged_data_clean.loc[(merged_data_clean.reliable_data_H1==1) & (merged_data_clean.CDR3==1)]
cdr3_cr9114_h1=merged_data_clean.loc[(merged_data_clean.reliable_data_H1==1) & (merged_data_clean.CDR3==0)]

cdr3_cr6261_h9=merged_data_clean.loc[(merged_data_clean.reliable_data_H9==1) & (merged_data_clean.CDR3==1)]
cdr3_cr9114_h9=merged_data_clean.loc[(merged_data_clean.reliable_data_H9==1) & (merged_data_clean.CDR3==0)]

################################################################################################
# Helper functions
################################################################################################

def get_delta_kds_by_mut(df, mut_set,kd_col='kd_mean_chimera_H9', bind_col='low_Kd_H9'):
    # Only binders are used (low_Kd == 0), so pairs involving non-binders are excluded
    df_clean = df.loc[df[bind_col] == 0].copy()

    # map mutation name -> index in lm_name
    mut_pos = {m: i for i, m in enumerate(lm_input_mut_order)}

    # set index for quick lookup by lm_name
    df_indexed = df_clean.set_index('lm_name', drop=False)

    records = []

    for m in mut_set:
        if m not in mut_pos:
            raise ValueError(f"Mutation {m} not found in lm_input_mut_order")
        pos = mut_pos[m]

        # all lm_names that have this mutation present (1)
        have_mut_names = df_clean.loc[df_clean[m] == 1, 'lm_name'].tolist()

        for name in have_mut_names:
            # construct the corresponding lm_name with this mutation set to 0
            name_list = list(name)
            name_list[pos] = '0'
            nomut_name = ''.join(name_list)

            # if that "no-mutation" partner exists, record the pair
            if nomut_name in df_indexed.index:
                kd_with = float(df_indexed.loc[name, kd_col])
                kd_without = float(df_indexed.loc[nomut_name, kd_col])
                delta = kd_with - kd_without

                records.append({
                    'mutation': m,
                    'lm_with_mut': name,
                    'lm_without_mut': nomut_name,
                    'delta_kd': delta,
                    'kd_with_mut': kd_with,
                    'kd_without_mut': kd_without
                })

    return pd.DataFrame.from_records(records)


def get_Nmut_pair(df, combo_size, mut_set):
    """
    For each combination of `combo_size` mutations in `mut_set`, find
    genotype pairs (geno_with, geno_without) that differ only at those
    positions (1 -> 0 in the 'geno' string).

    """
    mut_to_pos = {mut: i for i, mut in enumerate(lm_input_mut_order)}

    # map geno string -> first index
    geno_to_idx = {}
    for idx, g in zip(df.index, df['lm_name'].values):
        if g not in geno_to_idx:
            geno_to_idx[g] = idx
    geno_set = set(geno_to_idx.keys())

    geno_chars = np.array([list(g) for g in df['lm_name'].values], dtype='U1')

    # precompute mutation indicator arrays
    mut_arrays = {m: df[m].values for m in mut_set if m in df.columns}

    idx_no  = []
    idx_yes = []

    for combo in itertools.combinations(mut_set, combo_size):
        muts = list(combo)

        # rows where ALL muts in combo are present (1)
        with_mask = sum(mut_arrays[m] for m in muts) == combo_size

        pos_list = [mut_to_pos[m] for m in muts]

        has_chars = geno_chars[with_mask].copy()
        has_chars[:, pos_list] = '0'
        zeroed_genos = [''.join(row) for row in has_chars]
        has_genos    = df['lm_name'].values[with_mask]

        for ym, nm in zip(has_genos, zeroed_genos):
            if (ym in geno_set) and (nm in geno_set):
                idx_yes.append(geno_to_idx[ym])
                idx_no.append(geno_to_idx[nm])

    return [idx_no, idx_yes]


def fraction_gain_binding(df, mut_set, n_range=range(1, 7), bind_col='low_Kd_H9'):
    """
    For each N in n_range, compute the fraction of *non-binding* genotypes
    that become *binding* when you add N non-native mutations.

    """
    frac_by_N = {}
    se_by_N = {}

    for N in n_range:
        idx_no, idx_yes = get_Nmut_pair(df, N, mut_set)

        if len(idx_no) == 0:
            frac_by_N[N] = np.nan
            se_by_N[N] = np.nan
            continue

        without_vals = df.loc[idx_no, bind_col].values.astype(int)
        with_vals    = df.loc[idx_yes, bind_col].values.astype(int)

        # Convert to 1 = binds, 0 = no binding
        without_bind = 1 - without_vals
        with_bind    = 1 - with_vals

        # only consider pairs where the starting genotype does NOT bind
        mask_nonbinding_start = (without_bind == 0)
        if not np.any(mask_nonbinding_start):
            frac_by_N[N] = np.nan
            se_by_N[N] = np.nan
            continue

        # among those, count how many become binding after adding N muts
        gains = (with_bind[mask_nonbinding_start] == 1)
        p_cal  = gains.sum() / mask_nonbinding_start.sum()
        frac_by_N[N] = p_cal
        
        standard_error = np.sqrt(p_cal*(1-p_cal)/mask_nonbinding_start.sum())
        se_by_N[N] = standard_error

    return frac_by_N, se_by_N


def strip_zero_fmt(v, _pos=None):
    """Tick formatter: 0.5 -> '.5', -0.5 -> '−.5', 1.0 -> '1', 0 -> '0'."""
    s = f"{v:g}"
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "−" + s[2:]
    else:
        s = s.replace("-", "−")
    return s


def add_group_bracket(ax, x0, x1, label, drop_pt=17, tick_pt=3.5, pad_pt=2.5, lw=0.8):
    """
    Draw a bracket (ends pointing up) with a centered caption *below* the x-axis.
    x0/x1 are in data units; distances are in points, so spacing is consistent
    regardless of figure size. Call AFTER fig.tight_layout() so the axes size is final.
    """
    fig = ax.figure
    h_in = ax.get_position().height * fig.get_size_inches()[1]
    pt = 1.0 / (72.0 * h_in)                      # axes-fraction per point
    y_top = -drop_pt * pt                         # where the bracket ends begin
    y_bot = y_top - tick_pt * pt                  # horizontal bar of the bracket
    trans = ax.get_xaxis_transform()              # x = data, y = axes fraction

    ax.plot([x0, x0, x1, x1], [y_top, y_bot, y_bot, y_top],
            transform=trans, color='k', lw=lw, clip_on=False,
            solid_capstyle='butt', solid_joinstyle='miter')
    ax.text((x0 + x1) / 2, y_bot - pad_pt * pt, label, transform=trans,
            ha='center', va='top', fontsize=S["font"], clip_on=False)

################################################################################################
# Delta -log Kd per mutation (Figure 2e barplots)
################################################################################################

data_6261_h1 = get_delta_kds_by_mut(cdr3_cr6261_h1, 
                                lm_input_mut_order,
                                kd_col='kd_mean_chimera_H1', 
                                bind_col='low_Kd_H1',
                                )
data_9114_h1 = get_delta_kds_by_mut(cdr3_cr9114_h1, 
                                lm_input_mut_order,
                                kd_col='kd_mean_chimera_H1', 
                                bind_col='low_Kd_H1',
                                )
data_6261_h9 = get_delta_kds_by_mut(cdr3_cr6261_h9, 
                                lm_input_mut_order,
                                kd_col='kd_mean_chimera_H9', 
                                bind_col='low_Kd_H9',
                                )
data_9114_h9 = get_delta_kds_by_mut(cdr3_cr9114_h9, 
                                lm_input_mut_order,
                                kd_col='kd_mean_chimera_H9', 
                                bind_col='low_Kd_H9',
                                )

data_9114_h1['antigen'] = 'H1'
data_6261_h1['antigen'] = 'H1'

data_9114_h1['CDR3'] = 0
data_6261_h1['CDR3'] = 1

data_9114_h9['antigen'] = 'H9'
data_6261_h9['antigen'] = 'H9'

data_9114_h9['CDR3'] = 0
data_6261_h9['CDR3'] = 1

all_data_h1 = pd.concat([data_9114_h1, data_6261_h1])
all_data_h9 = pd.concat([data_9114_h9, data_6261_h9])

# x-axis order: 8 CR9114 muts | 2 shared muts (S83F, A65T) | 6 CR6261 muts
muts_ordered = ['F30S', 'S35N', 'S36N', 'I57S', 'T64S', 'N66A', 'K82I', 'S85N'] + ['S83F', 'A65T'] + ['T29P', 'S35R', 'N66K', 'K82D', 'S85G', 'A87V']

# Group boundaries on the categorical x-axis (bar centres are at 0..15)
DIVIDERS = [7.5, 9.5]
GROUPS = [("CR9114",   0,  7),    # (caption, first idx, last idx)
          ("parallel", 8,  9),
          ("CR6261",  10, 15)]
BRACKET_INSET = 0.35              # shrink brackets slightly inside the group edges

# Color palette for CDR3 (0 = CR9114, 1 = CR6261)
custom_color_pal = {1: '#ff7f00', 0: '#4EABE9'}
# Darker shades of the same hues for the n= text (the pastel bar colors are hard to read as text)
text_color_pal = {1: '#ff7f00', 0: '#1f78b4'}
SHOW_CDR3_LEGEND = True           # small legend above the top panel


def add_n_labels(ax, df, order, colors, fontsize=None):
    """
    Write 'n=<count>' under each x tick label, one line per CDR3 background
    (CR9114 on top, CR6261 below), colored by CDR3. n = number of matched
    genotype pairs (with / without the mutation) that went into that bar.
    Returns the offset (in points below the axis) of the bottom of the n= block,
    so brackets/captions can be placed beneath it.
    """
    fontsize = fontsize or (S["tick"] - 1)
    counts = df.groupby(['mutation', 'CDR3']).size()
    line_h = fontsize * 1.25
    # start just below the tick labels: tick length + pad + tick-label height + small gap
    y0 = S["tick_len"] + 2 + S["tick"] * 1.2 + 2

    for i, mut in enumerate(order):
        for row, cdr3 in enumerate([0, 1]):
            n = int(counts.get((mut, cdr3), 0))
            ax.annotate(f"n={n}",
                        xy=(i, 0), xycoords=('data', 'axes fraction'),
                        xytext=(0, -(y0 + row * line_h)), textcoords='offset points',
                        ha='center', va='top', fontsize=fontsize,
                        color=colors[cdr3], annotation_clip=False)
    return y0 + 2 * line_h


bar_kwargs = {
    "x": "mutation",
    "y": "delta_kd",
    "hue": "CDR3",
    "legend": False,
    "order": muts_ordered,
    "errorbar": "se",
    "palette": custom_color_pal,
    "capsize": 0,
    "err_kws": {"linewidth": 0.8, "color": "k"},
}

fig, axs = new_chimera_figure(ncols=1, nrows=2, height_ratio=5, scale_block=3.5)

sns.barplot(data=all_data_h1, ax=axs[0], **bar_kwargs)   # top: H1
sns.barplot(data=all_data_h9, ax=axs[1], **bar_kwargs)   # bottom: H9

HA_labels = ["H1", "H9"]
all_data_by_panel = [all_data_h1, all_data_h9]
ytick_sets = [[0, 0.5], [0, 1]]   # per-panel y ticks (as in the mockup); edit if data change

n_block_bottom = 0
for i, axtmp in enumerate(axs):
    # Zero line (drawn behind the bars)
    axtmp.axhline(y=0, linestyle='-', color='k', zorder=0, linewidth=2)

    # Dashed lines separating CR9114 muts | shared muts | CR6261 muts
    for xd in DIVIDERS:
        axtmp.axvline(x=xd, color='k', linewidth=0.8, linestyle=(0, (3, 2)), zorder=0)

    # Axes appearance
    sns.despine(ax=axtmp)

    # Bold panel label inside the axes (top-left)
    axtmp.text(0.005, 1.0, HA_labels[i], transform=axtmp.transAxes,
               ha='left', va='top', fontsize=S["font"] + 4, fontweight='bold')

    # Labels and ticks
    axtmp.set_xlabel("")
    axtmp.set_ylabel(rf"$\Delta$−log $\mathit{{K}}_{{\mathrm{{D}}}}$ ({HA_labels[i]})")
    axtmp.set_yticks(ytick_sets[i])
    axtmp.yaxis.set_major_formatter(FuncFormatter(strip_zero_fmt))
    axtmp.tick_params(axis='x', pad=2)
    axtmp.set_xlim(-0.5, len(muts_ordered) - 0.5)

    # n= (number of pairs per bar), colored by CDR3
    n_block_bottom = add_n_labels(axtmp, all_data_by_panel[i], muts_ordered, text_color_pal)

fig.align_ylabels(axs)

# Optional CDR3 colour legend above the top panel
if SHOW_CDR3_LEGEND:
    handles = [Patch(facecolor=custom_color_pal[0], label="CR9114 HCDR3"),
               Patch(facecolor=custom_color_pal[1], label="CR6261 HCDR3")]
    axs[0].legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                  ncol=2, frameon=False, handlelength=1.2, handleheight=0.9,
                  columnspacing=1.2, borderaxespad=0.2)

# h_pad leaves room for the n= lines between the top panel and the bottom panel
fig.tight_layout(h_pad=2.0)

# Bracket captions under the bottom panel, pushed down below the n= block
for name, first, last in GROUPS:
    add_group_bracket(axs[1], first - 0.5 + BRACKET_INSET, last + 0.5 - BRACKET_INSET, name,
                      drop_pt=n_block_bottom + 3)

plt.savefig('dke_barplots_figure_2e.pdf', transparent=True, bbox_inches='tight', format='pdf')
plt.show()
################################################################################################
# Probability of regaining H9 binding after adding N mutations (Figure 2d line plot)
################################################################################################

# Non-native mutations: CR9114 CDR3 backbone + CR6261 muts, and vice versa
frac_regain_binding_9114, se_regain_binding_9114 = fraction_gain_binding(
    df=cdr3_cr9114_h9,
    mut_set=CR6261_muts,
    n_range=range(1, 7),
    bind_col='low_Kd_H9'
)
frac_regain_binding_6261, se_regain_binding_6261 = fraction_gain_binding(
    df=cdr3_cr6261_h9,
    mut_set=CR9114_muts,
    n_range=range(1, 7),
    bind_col='low_Kd_H9'
)

# Native mutations: each CDR3 backbone with its own antibody's muts
frac_regain_binding_9114_native, se_regain_binding_9114_native = fraction_gain_binding(
    df=cdr3_cr9114_h9,
    mut_set=CR9114_muts,
    n_range=range(1, 7),
    bind_col='low_Kd_H9'
)
frac_regain_binding_6261_native, se_regain_binding_6261_native = fraction_gain_binding(
    df=cdr3_cr6261_h9,
    mut_set=CR6261_muts,
    n_range=range(1, 7),
    bind_col='low_Kd_H9'
)

xvals = np.arange(1,7)

yval_6261 = [frac_regain_binding_6261[x] for x in xvals]
se_6261 = [se_regain_binding_6261[x] for x in xvals]

yval_9114 = [frac_regain_binding_9114[x] for x in xvals]
se_9114 = [se_regain_binding_9114[x] for x in xvals]

yval_6261_native = [frac_regain_binding_6261_native[x] for x in xvals]
se_6261_native = [se_regain_binding_6261_native[x] for x in xvals]

yval_9114_native = [frac_regain_binding_9114_native[x] for x in xvals]
se_9114_native = [se_regain_binding_9114_native[x] for x in xvals]

# Colors: blue = CR9114 SNVs added, orange = CR6261 SNVs added
# Line style: solid = CR9114 CDR3 backbone, dashed = CR6261 CDR3 backbone
BLUE, ORANGE = '#1f78b4', '#ff7f00'
plot_linewidth = 1.2
DODGE = 0.07   # tiny x-offset so overlapping error bars stay readable

series = [
    # (y, se, color, linestyle, x-offset)
    (yval_9114_native, se_9114_native, BLUE,   '-',  -1.5 * DODGE),  # 9114 CDR3 + 9114 SNVs
    (yval_9114,        se_9114,        ORANGE, '-',  -0.5 * DODGE),  # 9114 CDR3 + 6261 SNVs
    (yval_6261_native, se_6261_native, ORANGE, '--',  0.5 * DODGE),  # 6261 CDR3 + 6261 SNVs
    (yval_6261,        se_6261,        BLUE,   '--',  1.5 * DODGE),  # 6261 CDR3 + 9114 SNVs
]

fig, ax2 = new_chimera_figure(ncols=1, nrows=1, height_ratio=1, scale_block=1.3)

for y, se, color, ls, dx in series:
    ax2.errorbar(xvals + dx, y, yerr=se, color=color, linestyle=ls, linewidth=plot_linewidth,
                 marker='o', markersize=3.5, capsize=2, capthick=0.8, elinewidth=0.8,
                 clip_on=False)

sns.despine(ax=ax2)
ax2.set_xticks(xvals)
ax2.set_xlim(0.5, 6.5)
ax2.set_ylim(-0.05, 1.05)
ax2.set_yticks([0, 0.5, 1])
ax2.yaxis.set_major_formatter(FuncFormatter(strip_zero_fmt))
ax2.set_xlabel('Number of SNVs added')
ax2.set_ylabel('P(gain H9 affinity)')
ax2.set_box_aspect(1)  # square plot area

# Two compact legends: color = which SNVs were added, line style = CDR3 backbone
leg_kw = dict(frameon=False, loc='upper left', handlelength=2.0, borderaxespad=0,
              alignment='left', labelspacing=0.3)
leg_snv = ax2.legend(
    handles=[Line2D([], [], color=BLUE,   lw=plot_linewidth, marker='o', ms=3.5, label='CR9114 SNVs'),
             Line2D([], [], color=ORANGE, lw=plot_linewidth, marker='o', ms=3.5, label='CR6261 SNVs')],
    title='SNV origin', bbox_to_anchor=(1.05, 1.0), **leg_kw)
ax2.add_artist(leg_snv)
ax2.legend(
    handles=[Line2D([], [], color='k', lw=plot_linewidth, ls='-',  label='CR9114'),
             Line2D([], [], color='k', lw=plot_linewidth, ls='--', label='CR6261')],
    title='CDR3 identity', bbox_to_anchor=(1.05, 0.55), **leg_kw)

fig.tight_layout()
plt.savefig('regain_h9_aff_figure_2d.pdf', transparent=True, bbox_inches='tight', format='pdf')
plt.show()

################################################################################################
# Binding fractions for chimeric vs non-chimeric variants (printed to console)
################################################################################################

def split_by_chimera(df):
    """Split a dataframe into (CDR3-chimeric, non-chimeric) variants."""
    chimeras = df.loc[df["CDR3_chimera"] == 1].copy()
    nonchimeras = df.loc[df["CDR3_chimera"] == 0].copy()
    return chimeras, nonchimeras


cdr3_cr6261_chimeras_h1, cdr3_cr6261_nonchimeras_h1 = split_by_chimera(cdr3_cr6261_h1)
cdr3_cr6261_chimeras_h9, cdr3_cr6261_nonchimeras_h9 = split_by_chimera(cdr3_cr6261_h9)

cdr3_cr9114_chimeras_h1, cdr3_cr9114_nonchimeras_h1 = split_by_chimera(cdr3_cr9114_h1)
cdr3_cr9114_chimeras_h9, cdr3_cr9114_nonchimeras_h9 = split_by_chimera(cdr3_cr9114_h9)


def binding_fraction(df, low_kd_column):
    """
    Calculate the fraction of variants that bind.

    Assumes low_Kd columns are coded as:
        1 = does not bind
        0 = binds
    """
    if len(df) == 0:
        return float("nan")

    return 1 - df[low_kd_column].sum() / len(df)


def print_binding_stats(df_h1, df_h9, antibody, variant_type):
    h1_binding_fraction = binding_fraction(df_h1, "low_Kd_H1")
    h9_binding_fraction = binding_fraction(df_h9, "low_Kd_H9")

    print(f"H1 {antibody} {variant_type}: {h1_binding_fraction:.3f} (n = {len(df_h1)})")
    print(f"H9 {antibody} {variant_type}: {h9_binding_fraction:.3f} (n = {len(df_h9)})")


# CR6261
print_binding_stats(df_h1=cdr3_cr6261_chimeras_h1, df_h9=cdr3_cr6261_chimeras_h9,
                    antibody="CR6261", variant_type="chimeric")
print_binding_stats(df_h1=cdr3_cr6261_nonchimeras_h1, df_h9=cdr3_cr6261_nonchimeras_h9,
                    antibody="CR6261", variant_type="non-chimeric")

# CR9114
print_binding_stats(df_h1=cdr3_cr9114_chimeras_h1, df_h9=cdr3_cr9114_chimeras_h9,
                    antibody="CR9114", variant_type="chimeric")
print_binding_stats(df_h1=cdr3_cr9114_nonchimeras_h1, df_h9=cdr3_cr9114_nonchimeras_h9,
                    antibody="CR9114", variant_type="non-chimeric")