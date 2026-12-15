#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug  4 10:10:30 2026

@author: Alexandra
"""

import sys
import itertools
import pickle as pkl

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts')
from common_chimera_variables import *   # provides lm_input_mut_order, CR9114_muts, CR6261_muts

################################################################################################
# Plotting parameters
################################################################################################

mpl.rcParams['svg.fonttype'] = 'none'   # keep text as text in SVGs
mpl.rc('font', family='Arial')
mpl.rcParams['pdf.fonttype'] = 42       # TrueType; keep text as text in PDFs
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['text.usetex'] = False

all_model_betas = pd.read_csv("/Users/Alexandra/Desktop/Github/chimeric_bNAbs/run_tobit_model/all_model_betas.csv")
SNV_cutoff = 6   # number of simulation steps to plot
scale = 3
fontsize = 10
xvals_bar = np.arange(1, SNV_cutoff + 1)

# Stacking order of mutations in the bar plots
muts_ordered_by_ori = [
    "F30S", "S35N", "S36N", "I57S", "T64S", "N66A", "K82I", "S85N",
    "S83F", "A65T", "T29P", "S35R", "N66K", "K82D", "S85G", "A87V",
]
reordered_muts = [int(np.where(lm_input_mut_order == mut)[0][0]) for mut in muts_ordered_by_ori]

# Mutation colors
cr6261_colors = sns.color_palette("autumn", 6)
cr9114_colors = sns.color_palette("mako", 8)
mut_cols = {'S83F': '#bdbdbd', 'A65T': '#636363'}
for i, c in enumerate(CR9114_muts):
    mut_cols[c] = cr9114_colors[i]
for i, c in enumerate(CR6261_muts):
    mut_cols[c] = cr6261_colors[i]
mut_cols['WHITE'] = 'w'   # used for "downhill path" (index 16)

# Mutation names, with an extra 'WHITE' entry (index 16) marking steps from the first downhill move onward
# NOTE: indices must match lm_input_mut_order exactly, since simulation output is indexed by it
lm_input_mut_order_with_uphill = np.array([
    'T29P', 'F30S', 'S35N', 'S35R', 'S36N', 'I57S', 'T64S', 'A65T',
    'N66K', 'N66A', 'K82I', 'K82D', 'S83F', 'S85N', 'S85G', 'A87V', 'WHITE'
])

# Model pairs to plot together (top panel = second entry, bottom panel = first entry)
two_plots = [['H1_CR6261', 'H1_CR9114'], ['H9_CR6261', 'H9_CR9114']]


################################################################################################
# Open model and extract
################################################################################################

# {antigen_antibody model: {beta_SNV: beta_val}}
coef_dct = {}
for model in all_model_betas.antigen.unique():
    tmp_df = all_model_betas.loc[all_model_betas.antigen == model]
    coef_dct[model] = dict(zip(tmp_df['beta_SNV'], tmp_df['beta_val']))


def get_predicted_kd(model, geno_str, max_order):
    """Predict Kd for a genotype by summing model coefficients up to max_order interactions."""
    genos_within = [str(lm_input_mut_order[i]) for i in range(16) if int(geno_str[i]) == 1]
    kd = model['intercept']
    for ii in range(1, len(genos_within) + 1):
        if ii > max_order:
            return kd
        kd += sum(model["_".join(x)] for x in itertools.combinations(genos_within, ii))
    return kd


# Enumerate all valid genotypes (dual sites can be "01", "10" or "00", never "11")
dual_sites = ['35', '66', '82', '85']
counter = 0
itertools_bool_maker = []

for m in lm_input_mut_order:
    if counter == 1:
        counter = 0
        continue
    if any(x in m for x in dual_sites):
        itertools_bool_maker.append(["01", "10", "00"])
        counter += 1
    else:
        itertools_bool_maker.append(["0", "1"])

str_coef_lst = ["".join(x) for x in itertools.product(*itertools_bool_maker)]

# Predicted Kd for every genotype, per model
pred_coefs_per_model = {}
for m in ['H1_CR9114', 'H9_CR9114', 'H1_CR6261', 'H9_CR6261']:
    pred_coefs_per_model[m] = {x: get_predicted_kd(coef_dct[m], x, 5) for x in str_coef_lst}

# Load saved Markov simulation trajectories (uncomment one selection-strength setting)
## Moderate
# simulation_type = 'moderate'
# with open('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/figure_4/evosim_results_1000_1.pkl', 'rb') as file:
#     [model_trial_all] = pkl.load(file)
## Weak
# simulation_type = 'weak'
# with open('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/figure_4/evosim_results_20_0.5.pkl', 'rb') as file:
#     [model_trial_all] = pkl.load(file)
## Strong
simulation_type = 'strong'
with open('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/figure_4/evosim_results_100000_100000.pkl', 'rb') as file:
    [model_trial_all] = pkl.load(file)

################################################################################################
# Now process the model results
################################################################################################

count_muts_across_modelsim = {}
for model in model_trial_all.keys():
    print(f"Running model {model}")

    tmp_mat = model_trial_all[model][0]   # trials x steps matrix of mutation indices (NaN after a dead end)
    model_affs = pred_coefs_per_model[model]
    n_steps = tmp_mat.shape[1]
    nan_mask = np.isnan(tmp_mat)          # True where a trajectory has hit a dead end

    # Predicted value of the genotype after each step (trials x steps)
    aff_per_step = []
    for jk in range(1, n_steps + 1):
        step_genos = []
        for muts in tmp_mat[:, :jk]:
            geno = ["0"] * 16
            for i in muts[~np.isnan(muts)]:   # skip NaN (dead-end) entries
                geno[int(i)] = "1"
            step_genos.append("".join(geno))
        aff_per_step.append([model_affs[x] for x in step_genos])
    aff_per_step_np = np.asarray(aff_per_step).T

    # Whether each step increased the predicted value relative to the previous step
    # (first step is compared to the all-zero genotype); shape = steps x trials
    # NOTE: range(7) assumes exactly 8 steps
    uphill_path_np = np.asarray(
        [aff_per_step_np[:, 0] > model_affs['0000000000000000']] +
        [aff_per_step_np[:, i+1] > aff_per_step_np[:, i] for i in range(7)]
    )

    # Dead-end (NaN) steps are downhill moves: mark them as such
    uphill_path_np = uphill_path_np & ~nan_mask.T


    # Only the last entry (uphill_path_np) is used below, via [-1]
    count_muts_across_modelsim[model] = [uphill_path_np]


################################################################################################
# Now plot
################################################################################################
title_mapper = {"CR9114": "CR9114", "CR6261": "CR6261"}
for models_to_plot in two_plots:
    fig2, (ax2, ax) = plt.subplots(2, 1,
                                   figsize=(scale, 1.5 * scale),
                                   dpi=300,
                                   sharex=True)

    for i, m in enumerate(models_to_plot):
        tmp_mat = model_trial_all[m][0].copy()
        bottom = np.zeros(SNV_cutoff)
        tmp_ax = [ax, ax2][i]

        # Keep only trajectories that are uphill at every step so far;
        # from the first downhill step onward, entries are set to 16 ("downhill path")
        uphill_paths = count_muts_across_modelsim[m][-1]
        always_uphill = np.cumsum(uphill_paths, axis=0).T / np.arange(1, 9)[np.newaxis, :] == 1
        tmp_mat[~always_uphill] = 16

        # Fraction of trajectories with each mutation at each step
        bar_data = np.vstack([
            np.mean(tmp_mat == mut_idx, axis=0)[:SNV_cutoff]
            for mut_idx in range(len(lm_input_mut_order_with_uphill))
        ])

        # Stacked bars
        for mut_idx in reordered_muts:
            mname = lm_input_mut_order_with_uphill[mut_idx]
            mut_frac = bar_data[mut_idx]
            tmp_ax.bar(xvals_bar, mut_frac, 0.75, label=mname, color=mut_cols[mname],
                       bottom=bottom, linewidth=0.5, edgecolor="k")
            bottom += mut_frac

        tmp_ax.set_ylabel("Relative likelihood of SNV", fontsize=fontsize)
        tmp_ax.set_ylim(0, 1)
        tmp_ax.set_title(title_mapper[m.split("_")[-1]] + " CDR3", loc='left', fontweight="bold", fontsize=fontsize)

    ax.set_xlabel("Step", fontsize=fontsize)

    # Axis formatting
    for ax_tmp in [ax2, ax]:
        ax_tmp.set_xlim([0.5, SNV_cutoff + 0.5])
        ax_tmp.set_xticks(np.arange(1, SNV_cutoff + 1))
        ax_tmp.tick_params(width=1.5, length=4)
        ax_tmp.tick_params(axis='both', which='major', labelsize=fontsize)
        for spine in ax_tmp.spines.values():
            spine.set_linewidth(1.5)

    fig2.tight_layout()
    # Filename names both models in the figure (e.g. H1_CR6261_H1_CR9114_moderate_simulation.pdf)
    plt.savefig(f'figure_panels/{"_".join(models_to_plot)}_{simulation_type}_simulation.pdf', transparent=True)


################################################################################################
# Make similar plots for K82I and K82D
################################################################################################
seperate_out_9114_h9 = ["K82D", "K82I"]
k82_indices = {x: np.argwhere(lm_input_mut_order_with_uphill == x)[0][0] for x in seperate_out_9114_h9}
# m = "H9_CR9114"
# m = "H9_CR6261"
for m in ["H9_CR9114","H9_CR6261"]:
    fig2, (ax2, ax) = plt.subplots(2, 1,
                                   figsize=(scale, 1.5 * scale),
                                   dpi=300,
                                   sharex=True)
    
    for i, k82 in enumerate(seperate_out_9114_h9):
    
        tmp_mat = model_trial_all[m][0].copy()
    
        bottom = np.zeros(SNV_cutoff)
        tmp_ax = [ax, ax2][i]
    
        # Mark non-uphill trajectories as "downhill path" (16), as above
        uphill_paths = count_muts_across_modelsim[m][-1]
        always_uphill = np.cumsum(uphill_paths, axis=0).T / np.arange(1, 9)[np.newaxis, :] == 1
        tmp_mat[~always_uphill] = 16
    
        # Filter for trajectories containing this K82 mutation within the plotted steps
        # (done after the downhill relabeling, so K82 appearing only after a downhill step is not counted)
        has_k82 = tmp_mat[:, :SNV_cutoff] == k82_indices[k82]
        mask_k82 = has_k82.sum(axis=1) > 0
    
        tmp_mat = tmp_mat[mask_k82, :]
    
        # Fraction of K82-containing trajectories with each mutation at each step
        bar_data = np.vstack([
            np.mean(tmp_mat == mut_idx, axis=0)[:SNV_cutoff]
            for mut_idx in range(len(lm_input_mut_order_with_uphill))
        ])
    
        # Stacked bars
        for mut_idx in reordered_muts:
            mname = lm_input_mut_order_with_uphill[mut_idx]
            mut_frac = bar_data[mut_idx]
            tmp_ax.bar(xvals_bar, mut_frac, 0.75, label=mname, color=mut_cols[mname],
                       bottom=bottom, linewidth=0.5, edgecolor="k")
            bottom += mut_frac
    
        tmp_ax.set_ylabel("Relative likelihood of SNV", fontsize=fontsize)
        tmp_ax.set_ylim(0, 1)
        tmp_ax.set_title(f"{k82}: {np.mean(mask_k82)*100:.1f}% of simulations", loc='left', fontweight="bold", fontsize=fontsize)
    
    ax.set_xlabel("Step", fontsize=fontsize)
    
    # Axis formatting
    for ax_tmp in [ax2, ax]:
        ax_tmp.set_xlim([0.5, SNV_cutoff + 0.5])
        ax_tmp.set_xticks(np.arange(1, SNV_cutoff + 1))
        ax_tmp.tick_params(width=1.5, length=4)
        ax_tmp.tick_params(axis='both', which='major', labelsize=fontsize)
        for spine in ax_tmp.spines.values():
            spine.set_linewidth(1.5)
    
    fig2.tight_layout()
    plt.savefig(f'figure_panels/k82_{simulation_type}_{m}_graph.pdf', transparent=True)
    

################################################################################################
# Make a separate legend
################################################################################################

fig_leg, ax_leg = plt.subplots(figsize=(1, 2), dpi=500)
ax_leg.axis('off')

labels_for_legend = np.append(lm_input_mut_order_with_uphill[0:16], ["downhill path"])

handles = [
    Patch(
        facecolor=mut_cols[lm_input_mut_order_with_uphill[mut_idx]],
        edgecolor='k', linewidth=0.5,
        label=labels_for_legend[mut_idx]
    )
    for mut_idx in reordered_muts + [16]
]

ax_leg.legend(
    handles=handles,
    loc='center',
    fontsize=6, ncol=1, frameon=False,
    handlelength=1, labelspacing=0.1, handletextpad=0.3
)

fig_leg.tight_layout()
plt.savefig('figure_panels/legend_figure_4.pdf', transparent=True)


################################################################################################
# Color palette previews (display only; not saved)
################################################################################################

for name, colors in [('CR6261', cr6261_colors), ('CR9114', cr9114_colors)]:
    fig, axes = plt.subplots(1, len(colors), figsize=(len(colors) * 0.9, 0.9), dpi=300)
    for ax, color in zip(axes, colors):
        ax.set_facecolor(color)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)