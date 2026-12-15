#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 30 16:32:28 2026

@author: Alexandra
"""

################################################
# Imports
################################################
import sys

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from Bio.SeqUtils.ProtParam import ProteinAnalysis

sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts')
plt.style.use('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera.mplstyle')

# Set after the style file so nothing overrides it
mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['pdf.fonttype'] = 42   # TrueType; keep text as text
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['svg.fonttype'] = 'none'
mpl.rcParams['text.usetex'] = False

OUT_DIR = '/Users/Alexandra/Desktop/Github/chimeric_bNAbs/analyze_cocrystal_structure/'


################################################
# Sequences and mutation lists (needed to map mutations to residue indices)
################################################
CR9114_somatic_variable = "QVQLVQSGAEVKKPGSSVKVSCKASGGTSNNYAISWVRQAPGQGLEWMGGISPIFGSTAYAQKFQGRVTISADIFSNTAYMELNSLTSEDTAVYFCARHGNYYYYSGMDVWGQGTTVTVSS"
CR6261_somatic_variable = "QVQLVQSGAEVKKPGSSVKVSCKASGGPFRSYAISWVRQAPGQGLEWMGGIIPIFGTTKYAPKFQGRVTITADDFAGTVYMELSSLRSEDTAVYYCAKHMGYQVRETMDVWGQGTTVTVSS"

CR9114_germline_variable = "QVQLVQSGAEVKKPGSSVKVSCKASGGTFSSYAISWVRQAPGQGLEWMGGIIPIFGTANYAQKFQGRVTITADKSTSTAYMELSSLRSEDTAVYYCARHGNYYYYYGMDVWGQGTTVTVSS"
CR6261_germline_variable = "QVQLVQSGAEVKKPGSSVKVSCKASGGTFSSYAISWVRQAPGQGLEWMGGIIPIFGTANYAQKFQGRVTITADKSTSTAYMELSSLRSEDTAVYYCAKHMGYQLRETMDVWGQGTTVTVSS"

# Order of mutations in the library
CR9114_muts_ordered = ["F30S", "S35N", "S36N", "I57S", "T64S", "A65T", "N66A", "K82I", "S83F", "S85N"]
CR6261_muts_ordered = ["T29P", "S35R", "A65T", "N66K", "K82D", "S83F", "S85G", "A87V"]


def map_mutations_to_indices(somatic_variable, germline_variable, muts_ordered):
    """Map ordered library mutations to their sequence positions by comparing somatic and germline sequences.
    Returns {position: [lib_mutation, germline_allele, evolved_allele]}."""
    mut_idx_dct = {}
    lib_counter = 0

    for idx, (evolved_allele, germ_allele) in enumerate(zip(somatic_variable, germline_variable)):
        if lib_counter == len(muts_ordered):
            break
        if evolved_allele == germ_allele:
            continue

        lib_ondeck = muts_ordered[lib_counter]
        if (evolved_allele in lib_ondeck[-1]) and (germ_allele in lib_ondeck[0]):
            mut_idx_dct[idx] = [lib_ondeck, germ_allele, evolved_allele]
            lib_counter += 1

    return mut_idx_dct


CR9114_mut_idx_dct = map_mutations_to_indices(CR9114_somatic_variable, CR9114_germline_variable, CR9114_muts_ordered)
CR6261_mut_idx_dct = map_mutations_to_indices(CR6261_somatic_variable, CR6261_germline_variable, CR6261_muts_ordered)

# mutation name -> residue index
CR9114_mut_idx_dct_inv = {y[0]: x for x, y in CR9114_mut_idx_dct.items()}
CR6261_mut_idx_dct_inv = {y[0]: x for x, y in CR6261_mut_idx_dct.items()}


################################################
# Load model betas (wide table, one column per model)
################################################
all_model_betas = pd.read_csv("/Users/Alexandra/Desktop/Github/chimeric_bNAbs/run_tobit_model/all_model_betas.csv")

models = ['H1_CR9114', 'H9_CR9114', 'H9_CR6261', 'H1_CR6261', 'H3_CR9114']

dfs = []
for x in models:
    tmp_df = all_model_betas.loc[all_model_betas.antigen == x, ['beta_val', 'beta_SNV']]
    tmp_df = tmp_df.rename(columns={'beta_val': f'beta_val_{x}'})
    dfs.append(tmp_df)

# Inner merge keeps only SNV terms present in all five models (H3 is dropped from the plots later)
beta_dfs = dfs[0]
for i in range(1, 5):
    beta_dfs = beta_dfs.merge(dfs[i], on=['beta_SNV'])

beta_dfs['order'] = beta_dfs.beta_SNV.str.count("_") + 1
beta_dfs.loc[beta_dfs.beta_SNV == 'intercept', 'order'] = 0


################################################
# Antibody atom coordinates (every residue)
################################################
with open('all_antibody_res_and_germline_ref_pos.txt', 'r') as f:
    ab_res_lines = f.readlines()

antibody_loops_df = pd.DataFrame(
    [x.replace("\n", "").split("/") for x in ab_res_lines[1:]],
    columns=["obj_name", "chain", "atom_name", "residue", "res_idx", 'atom_number', 'CA_x', 'CA_y', 'CA_z'])
antibody_loops_df.loc[antibody_loops_df.obj_name == 'heavy_ref', 'obj_name'] = '4FQI'
antibody_loops_df['obj_name'] = antibody_loops_df['obj_name'].str.replace('heavy_', '')
antibody_loops_df[['CA_x', 'CA_y', 'CA_z']] = antibody_loops_df[['CA_x', 'CA_y', 'CA_z']].astype(float)


################################################
# Minimum distances between residues
################################################
COORD_COLS = ["CA_x", "CA_y", "CA_z"]


def residue_coords(df):
    """Return a list of (n_atoms x 3) coordinate arrays, one per residue, in sorted residue order."""
    residues = np.sort(df.res_idx.astype(int).unique())
    coords = [df.loc[df.res_idx == str(r), COORD_COLS].to_numpy() for r in residues]
    return coords


def min_dist_between_sets(a, b):
    """Minimum Euclidean distance between two sets of 3D points (NaN if either is empty)."""
    if a.size == 0 or b.size == 0:
        return np.nan
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2).min()


def pairwise_min_dist(coords_a, coords_b, symmetric):
    """Matrix of minimum distances between residues. If symmetric, fills the upper triangle and mirrors it."""
    mat = np.zeros((len(coords_a), len(coords_b)))
    for i, a in enumerate(coords_a):
        for j, b in enumerate(coords_b):
            if symmetric and j <= i:
                continue
            mat[i, j] = min_dist_between_sets(a, b)
    if symmetric:
        mat = mat + np.triu(mat, 1).T
    return mat


cr9114_coords = residue_coords(antibody_loops_df.loc[antibody_loops_df.obj_name == "4FQI"])
cr6261_coords = residue_coords(antibody_loops_df.loc[antibody_loops_df.obj_name == "3GBM"])

min_dist_between_aa_cr9114 = pairwise_min_dist(cr9114_coords, cr9114_coords, symmetric=True)
min_dist_between_aa_cr6261 = pairwise_min_dist(cr6261_coords, cr6261_coords, symmetric=True)
min_dist_between_alt_cdr3 = pairwise_min_dist(cr9114_coords, cr6261_coords, symmetric=False)


def get_closeness(mutstr):
    """Distance between the two residues of a mutation pair and the pair's origin type
    (9114_9114, 6261_6261, 9114_6261, 6261_9114, or parallel for S83F / A65T)."""
    mut1, mut2 = mutstr.split("_")

    if mut1 in ("S83F", "A65T") or mut2 in ("S83F", "A65T"):
        return [np.nan, 'parallel']

    cr9114_mut1 = mut1 in CR9114_mut_idx_dct_inv
    cr9114_mut2 = mut2 in CR9114_mut_idx_dct_inv
    cr6261_mut1 = mut1 in CR6261_mut_idx_dct_inv
    cr6261_mut2 = mut2 in CR6261_mut_idx_dct_inv

    if cr9114_mut1 and cr6261_mut2:
        return [min_dist_between_alt_cdr3[CR9114_mut_idx_dct_inv[mut1], CR6261_mut_idx_dct_inv[mut2]], '9114_6261']
    if cr9114_mut2 and cr6261_mut1:
        return [min_dist_between_alt_cdr3[CR9114_mut_idx_dct_inv[mut2], CR6261_mut_idx_dct_inv[mut1]], '6261_9114']
    if cr9114_mut1 and cr9114_mut2:
        return [min_dist_between_aa_cr9114[CR9114_mut_idx_dct_inv[mut1], CR9114_mut_idx_dct_inv[mut2]], '9114_9114']
    if cr6261_mut1 and cr6261_mut2:
        return [min_dist_between_aa_cr6261[CR6261_mut_idx_dct_inv[mut1], CR6261_mut_idx_dct_inv[mut2]], '6261_6261']
    return [np.nan, 'other']


################################################
# Combine structural features and second-order betas
################################################
beta_cols = ['beta_val_H9_CR9114', 'beta_val_H9_CR6261', 'beta_val_H1_CR6261', 'beta_val_H1_CR9114']  # H3 excluded
beta_order2 = beta_dfs.loc[beta_dfs.order == 2]

combined_dfs = []
for model_col in beta_cols:
    mutant_df = beta_order2[['beta_SNV', model_col]].rename(
        columns={'beta_SNV': "mutation_pair", model_col: "fit_coef"})

    # Average Kyte-Doolittle hydrophobicity of the two substituted amino acids (4th character of each name)
    muts = mutant_df["mutation_pair"].str.split("_", expand=True)
    hydro_1 = muts[0].str[3].apply(lambda aa: ProteinAnalysis(aa).gravy())
    hydro_2 = muts[1].str[3].apply(lambda aa: ProteinAnalysis(aa).gravy())
    mutant_df["av_hydrophobicity"] = (hydro_1 + hydro_2) / 2

    # Distance between the two residues / combination type
    mutant_df[["extrapolation_distance", "combination_type"]] = [
        get_closeness(pair) for pair in mutant_df["mutation_pair"]]

    mutant_df["model"] = model_col
    combined_dfs.append(mutant_df)

all_data = pd.concat(combined_dfs, ignore_index=True)

# 0 = chimeric / non-native pair, 1 = pair native to CR9114 in a CR9114 model, 2 = same for CR6261
all_data['mut_combo_type'] = 0
all_data.loc[(all_data.combination_type == '6261_6261') & all_data.model.str.contains("CR6261"), 'mut_combo_type'] = 2
all_data.loc[(all_data.combination_type == '9114_9114') & all_data.model.str.contains("CR9114"), 'mut_combo_type'] = 1
all_data['fit_coef_abs'] = all_data['fit_coef'].abs()

# Draw non-native points first so native pairs sit on top
all_data = all_data.sort_values('mut_combo_type', kind='stable').reset_index(drop=True)


################################################
# Shared plot style
################################################
FONTSIZE = 12
LW = 1.5
PANEL = 3            # inches per panel (Figures 1 and 2)
POINT_SIZE = 20

COMBO_COLORS = {0: "#33a02c", 1: "#0C89FF", 2: "#ff7f00"}
COMBO_LABELS = {0: "non-native pair", 1: "CR9114-native pair", 2: "CR6261-native pair"}

MODEL_MARKERS = {'beta_val_H9_CR9114': 'o',
                 'beta_val_H9_CR6261': 's',
                 'beta_val_H1_CR9114': '^',
                 'beta_val_H1_CR6261': 'D'}
MODEL_LABELS = {'beta_val_H9_CR9114': 'H9 CR9114',
                'beta_val_H9_CR6261': 'H9 CR6261',
                'beta_val_H1_CR9114': 'H1 CR9114',
                'beta_val_H1_CR6261': 'H1 CR6261'}

BETA_LABEL = r"β ($−\log K_D$)"
BETA_LABEL_ABS = r"|β| ($−\log K_D$)"
DIST_LABEL = "minimum amino acid distance (Å)"
XLIM = (0, 20)
YLIM = (-2.1, 1.25)
XTICKS = np.arange(0, 21, 5)
YTICKS = np.arange(-2, 2, 1)


def style_ax(ax, fontsize=FONTSIZE):
    """Common spine and tick styling."""
    for spine in ax.spines.values():
        spine.set_linewidth(LW)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='both', which='major', width=LW, length=4, labelsize=fontsize)


def draw_scatter(ax, data, ycol, s=POINT_SIZE, edgecolor="white", linewidth=.75, **hue_kwargs):
    """Scatter with a fixed marker per model; extra kwargs set the hue."""
    sns.scatterplot(
        data=data, x="extrapolation_distance", y=ycol,
        style="model", style_order=list(MODEL_MARKERS), markers=MODEL_MARKERS,
        s=s, edgecolor=edgecolor, linewidth=linewidth, legend=False, ax=ax,
        **hue_kwargs)


################################################
# Figure 1: beta vs. distance, with marginal KDE on the right
################################################
fig, (ax_scatter, ax_kde) = plt.subplots(
    1, 2, figsize=(PANEL * 7 / 6, PANEL), sharey=True,
    gridspec_kw=dict(width_ratios=(6, 1), wspace=0.05))
fig.subplots_adjust(left=0.22, right=0.98, bottom=0.2, top=0.97)

draw_scatter(ax_scatter, all_data, "fit_coef",
             hue="mut_combo_type", palette=COMBO_COLORS,
             edgecolor="k", linewidth=0.3,
             )
ax_scatter.axhline(y=0, color='grey', lw=1, zorder=0)
ax_scatter.set_xlabel(DIST_LABEL, fontsize=FONTSIZE)
ax_scatter.set_ylabel(BETA_LABEL, fontsize=FONTSIZE)
ax_scatter.set_xlim(XLIM)
ax_scatter.set_ylim(YLIM)
ax_scatter.set_xticks(XTICKS)
ax_scatter.set_yticks(YTICKS)
style_ax(ax_scatter)

sns.kdeplot(
    data=all_data, y="fit_coef", hue="mut_combo_type", palette=COMBO_COLORS,
    common_norm=False, linewidth=2, bw_adjust=.5, legend=False, ax=ax_kde)
ax_kde.set_xlabel("")
ax_kde.set_ylabel("")
ax_kde.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)
sns.despine(ax=ax_kde, left=True, bottom=True)

fig.savefig(OUT_DIR + '2nd_order_epistasis.pdf', transparent=True, bbox_inches='tight')
plt.show()


################################################
# Figure 2: inset, |beta| vs. distance (axis labels omitted; added when composing the figure)
################################################
fig, ax = plt.subplots(figsize=(PANEL, PANEL))
fig.subplots_adjust(left=0.15, right=0.97, bottom=0.15, top=0.97)

draw_scatter(ax, all_data, "fit_coef_abs",
             hue="mut_combo_type", palette=COMBO_COLORS,
             edgecolor="k", linewidth=0.3,
             )
ax.axhline(y=0, color='grey', lw=1, zorder=0)
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_xlim(XLIM)
ax.set_ylim(0, 2.2)
ax.set_xticks(XTICKS)
ax.set_yticks(np.arange(0, 3, 1))
style_ax(ax)
ax.set_xlabel(DIST_LABEL, fontsize=FONTSIZE)
ax.set_ylabel(BETA_LABEL_ABS, fontsize=FONTSIZE)


fig.savefig(OUT_DIR + '2nd_order_epistasis_inset.pdf', transparent=True, bbox_inches='tight')
plt.show()


################################################
# Figure 3: beta vs. distance by pair type, colored by average hydrophobicity
# (sized like the original: 15 x 5 in, ~5 in per panel)
################################################
pair_type_groups = [["6261_9114", "9114_6261"], ["6261_6261"], ["9114_9114"]]
pair_type_titles = ["chimeric SNV pairs (CR9114+CR6261 SNV combination", "CR6261-native SNV pairs", "CR9114-native SNV pairs"]

FIG3_PANEL = 5
FIG3_FONTSIZE = 14

hydro_cmap = plt.cm.Spectral
hydro_norm = plt.Normalize(vmin=all_data["av_hydrophobicity"].min(),
                           vmax=all_data["av_hydrophobicity"].max())

fig, axes = plt.subplots(1, 3, figsize=(FIG3_PANEL * 3, FIG3_PANEL), constrained_layout=True)

for ax, group, title in zip(axes, pair_type_groups, pair_type_titles):
    # ax.axvspan(2, 3.9, color="grey", alpha=0.3, zorder=0)
    # ax.axvspan(4.1, 8, color="grey", alpha=0.3, zorder=0)
    ax.axhline(y=0, color='grey', alpha=1, zorder=0, lw=2)

    # Original look: smaller points with black edges
    draw_scatter(ax, all_data.loc[all_data["combination_type"].isin(group)], "fit_coef",
                 s=60, edgecolor="k", linewidth=0.5,
                 hue="av_hydrophobicity", palette=hydro_cmap, hue_norm=hydro_norm)

    ax.set_title(title, fontsize=FIG3_FONTSIZE)
    ax.set_xlabel(DIST_LABEL, fontsize=FIG3_FONTSIZE)
    ax.set_ylabel(BETA_LABEL, fontsize=FIG3_FONTSIZE)
    ax.set_xlim(XLIM)
    ax.set_ylim(YLIM)
    ax.set_xticks(XTICKS)
    ax.set_yticks(YTICKS)
    style_ax(ax, fontsize=FIG3_FONTSIZE)

sm = plt.cm.ScalarMappable(norm=hydro_norm, cmap=hydro_cmap)
cbar = fig.colorbar(sm, ax=axes, location="right", shrink=0.8, pad=0.02)
cbar.set_label("average Kyte–Doolittle hydrophobicity", fontsize=FIG3_FONTSIZE)
cbar.ax.tick_params(width=LW, length=4, labelsize=FIG3_FONTSIZE)
cbar.outline.set_linewidth(LW)

fig.savefig(OUT_DIR + '2nd_order_epistasis_hydrophobicity.pdf', transparent=True, bbox_inches='tight')
plt.show()


################################################
# Separate legend (pair type colors + model markers), shared by all figures
################################################
handles = [Line2D([], [], marker='o', linestyle='none', markersize=8,
                  markerfacecolor=COMBO_COLORS[k], markeredgecolor='white', label=COMBO_LABELS[k])
           for k in COMBO_COLORS]
handles += [Line2D([], [], marker=MODEL_MARKERS[k], linestyle='none', markersize=8,
                   markerfacecolor='grey', markeredgecolor='white', label=MODEL_LABELS[k])
            for k in MODEL_MARKERS]

fig_leg = plt.figure(figsize=(2, 2.5))
fig_leg.legend(handles=handles, loc='center', frameon=False, fontsize=FONTSIZE - 2,
               handletextpad=0.4, labelspacing=0.6)
fig_leg.savefig(OUT_DIR + '2nd_order_epistasis_legend.pdf', transparent=True, bbox_inches='tight')
