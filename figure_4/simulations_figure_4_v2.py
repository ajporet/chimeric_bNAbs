#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 11:48:47 2026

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

sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts')
from common_chimera_variables import *


# Plot saving settings
mpl.rcParams['svg.fonttype'] = 'none'
mpl.rc('font', family='Arial')
mpl.rcParams['pdf.fonttype'] = 42   # TrueType; keep text as text
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['text.usetex'] = False


# Load Tobit model coefficients and build a {antigen: {beta_SNV: beta_val}} lookup
all_model_betas = pd.read_csv("/Users/Alexandra/Desktop/Github/chimeric_bNAbs/run_tobit_model/all_model_betas.csv")

coef_dct = {}
for model in all_model_betas.antigen.unique():
    tmp_df = all_model_betas.loc[all_model_betas.antigen == model]
    coef_dct[model] = dict(zip(tmp_df['beta_SNV'], tmp_df['beta_val']))


def get_predicted_kd(model, geno_str, max_order):
    """Predict Kd for a genotype by summing model coefficients up to max_order interactions."""
    genos_within = [str(lm_input_mut_order[i]) for i in range(0, 16) if (int(geno_str[i]) == 1)]
    kd = model['intercept']
    for ii in range(1, len(genos_within) + 1):
        if ii > max_order:
            return(kd)
        mut_combos = list(itertools.combinations(genos_within, ii))
        kd += sum([model["_".join(x)] for x in mut_combos])
    return(kd)


################################################################################################################

# Sites with two alternative mutations (mutually exclusive) and their positions in the genotype string
dual_sites = ['35', '66', '82', '85']
dup_pos = [(2, 3), (8, 9), (10, 11), (13, 14)]
rng = np.random.default_rng(83738011)
lm_input_mut_order_str = [str(x) for x in lm_input_mut_order]

# Enumerate all valid genotypes (dual sites can be "01", "10" or "00", never "11")
counter = 0
itertools_bool_maker = []

for m in lm_input_mut_order:
    if counter == 1:
        counter = 0
        continue
    if any([x in m for x in dual_sites]):
        itertools_bool_maker.append(["01", "10", "00"])
        counter += 1
    else:
        itertools_bool_maker.append(["0", "1"])
str_coef_lst = ["".join(x) for x in list(itertools.product(*itertools_bool_maker))]

# Predicted Kd for every genotype, per antibody/antigen model
pred_coefs_per_model = {}
models_no_H3 = ['H1_CR9114', 'H9_CR9114', 'H1_CR6261', 'H9_CR6261']
for m in models_no_H3:
    predicted_coefs = {x: get_predicted_kd(coef_dct[m], x, 5) for x in str_coef_lst}
    pred_coefs_per_model[m] = predicted_coefs


def fixation_prob(delta, N):
    """
    Numerically stable form of (1 - exp(-delta)) / (1 - exp(-N * delta)).
    Avoids inf/inf = NaN when |N * delta| is large, and handles delta == 0.
    """
    if delta == 0:
        return 1 / N
    if delta < 0:
        return np.exp((N - 1) * delta) * (-np.expm1(delta)) / (-np.expm1(N * delta))
    return (-np.expm1(-delta)) / (-np.expm1(-N * delta))


def run_markov_sim(seq, pheno_dct, gamma, N, steps):
    """Simulate a mutational trajectory; returns the mutation order, final genotype string,
    and whether a dead end was hit. If no beneficial mutation is available, the
    trajectory (and genotype string) is NaN from that step onward."""
    mut_seq = seq
    output_muts = []
    for i in range(0, steps):
        proba_change = []

        for j, mut in enumerate(lm_input_mut_order_str):
            tmp_mut_seq = mut_seq[0:j] + "1" + mut_seq[j+1:]
            check_degen = sum([
                int(tmp_mut_seq[item[0]]) + int(tmp_mut_seq[item[1]]) == 2
                for item in dup_pos])

            # Already mutated, or would create an invalid double mutation at a dual site
            if mut_seq[j] == "1" or check_degen > 0:
                proba_change.append(0)
            else:
                delta = gamma*((-1)*pheno_dct[mut_seq]-(-1)*pheno_dct[tmp_mut_seq])
                proba_change.append(fixation_prob(delta, N))

        proba_change = np.asarray(proba_change, dtype=float)
        # Dead end: no uphill paths and no mutation can fix. Pad the rest of the trajectory with NaN and stop.
        if proba_change.sum() == 0:
            output_muts.extend([np.nan] * (steps - len(output_muts)))
            return(output_muts, np.nan, True)

        proba_change_norm = proba_change/proba_change.sum()

        new_mut = rng.multinomial(n=1, pvals=proba_change_norm).argmax()
        output_muts.append(int(new_mut))
        mut_seq = mut_seq[0:new_mut] + "1" + mut_seq[new_mut+1:]

    joined_str = "".join("1" if i in output_muts else "0" for i in range(len(seq)))
    return(output_muts, joined_str, False)



# From Angela's paper: 
# We chose three parameter values to span a range of selection strengths
#  (see Figure 5—figure supplement 1): moderate, with 𝑁=1000 and 𝛾=1; 
# weak, with 𝑁=20 and 𝛾=0.5; and strong, with 𝑁→∞ and 𝛾→∞ such that 𝑝step 
# reduces to a step function (one if Δ>0and 0 otherwise). 


# # Simulation parameters
# # Strong selection
N = 100000
gamma = 100000

# Moderate selection
# N = 1000
# gamma = 1

# Weak selection
# N = 20
# gamma = .5

steps = 8
n_trials = 10**6
fglob = 18  # global font size

model_trial_all = {}


for model_name in models_no_H3:
    print(f"\nRunning {model_name} trials")
    store_trial_runs = []
    store_trial_final_genos = []
    n_dead_end_trials = 0
    for i in range(n_trials):
        if i % (n_trials/10) == 0:
            print(f"Running trial {i}")
        mut_order, str_name, dead_end = run_markov_sim('0000000000000000', pred_coefs_per_model[model_name], gamma, N, steps)
        store_trial_runs.append(mut_order)
        store_trial_final_genos.append(str_name)
        n_dead_end_trials += dead_end

    print(f"{model_name}: {n_dead_end_trials} / {n_trials} trials hit a dead end")

    store_trial_runs_np = np.asarray(store_trial_runs)
    model_trial_all[model_name] = [store_trial_runs_np, store_trial_final_genos]


    
    
    ############################################################
    # UNCOMMENT TO PLOT THINGS - these graphs are not used in the supplement or main text
    # These are more for sanity checking if the simulations look correct
    ############################################################

    # # Mutation colors
    # cr6261_colors = sns.color_palette("autumn", 6)
    # cr9114_colors = sns.color_palette("winter", 8)
    # mut_cols = {'S83F': '#bdbdbd', 'A65T': '#636363'}
    # for i, c in enumerate(CR9114_muts):
    #     mut_cols[c] = cr9114_colors[i]
    # for i, c in enumerate(CR6261_muts):
    #     mut_cols[c] = cr6261_colors[i]


    # # Plotting order: CR9114 muts, CR6261 muts, then the remaining two
    # muts_ordered_by_ori = [
    #     "F30S", "S35N", "S36N", "I57S", "T64S", "N66A", "K82I", "S85N",
    #     "T29P", "S35R", "N66K", "K82D", "S85G", "A87V",
    #     "S83F", "A65T",
    # ]

    # reordered_muts = [
    #     int(np.where(lm_input_mut_order == mut)[0][0])
    #     for mut in muts_ordered_by_ori
    # ]

    # for kmut in ["K82D", "K82I"]:
    #     kmut_idx = int(np.where(lm_input_mut_order == kmut)[0][0])
    #     kmut_devs = np.asarray([x for x in store_trial_runs if kmut_idx in x])

    #     n_steps = kmut_devs.shape[1]
    #     xvals = np.arange(1, n_steps + 1)
    #     width = 0.75

    #     # Fraction of trajectories with each mutation at each exact step
    #     bar_data = np.vstack([
    #         np.mean(kmut_devs == mut_idx, axis=0)
    #         for mut_idx in range(len(lm_input_mut_order))
    #     ])

    #     # Fraction of trajectories that have accumulated each mutation by each step
    #     mut_accum = np.zeros((len(lm_input_mut_order), n_steps))

    #     for jk in range(1, n_steps + 1):
    #         values, counts = np.unique(kmut_devs[:, :jk], return_counts=True)
    #         count_dct = dict(zip(values.astype(int), counts))

    #         for mut_idx in range(len(lm_input_mut_order)):
    #             mut_accum[mut_idx, jk - 1] = count_dct.get(mut_idx, 0) / kmut_devs.shape[0]

    #     fig, (ax2, ax) = plt.subplots(
    #         2,
    #         1,
    #         sharex=True,
    #         gridspec_kw={"height_ratios": [1, 3]},
    #         figsize=(7.5, 6),
    #     )

    #     # -------------------------
    #     # Top cumulative line plot
    #     # -------------------------
    #     for mut_idx in reordered_muts:
    #         mname = lm_input_mut_order_str[mut_idx]

    #         if ("82" in mname) or ("83" in mname) or ("57" in mname):
    #             linestyle = "--"
    #             linewidth = 3
    #         else:
    #             linestyle = "-"
    #             linewidth = 2

    #         ax2.plot(
    #             xvals,
    #             mut_accum[mut_idx],
    #             label=mname,
    #             color=mut_cols[mname],
    #             linestyle=linestyle,
    #             linewidth=linewidth,
    #         )

    #     ax2.set_ylabel("Cumulative\nfraction", fontsize=fglob)
    #     ax2.set_ylim(0, np.nanmax(mut_accum[reordered_muts]) * 1.08)
    #     ax2.set_title(
    #         f"{model_name.replace('_', ' ')} {kmut} trajectories \n"
    #         f"{kmut_devs.shape[0]} / {n_trials} trials", fontsize=fglob
    #     )

    #     # -------------------------
    #     # Bottom stacked bar plot
    #     # -------------------------
    #     bottom = np.zeros(n_steps)

    #     for mut_idx in reordered_muts:
    #         mname = lm_input_mut_order_str[mut_idx]
    #         mut_frac = bar_data[mut_idx]

    #         if "82" in mname:
    #             hatch = "/"
    #         elif "57" in mname or "83" in mname:
    #             hatch = "*"
    #         else:
    #             hatch = None

    #         ax.bar(
    #             xvals,
    #             mut_frac,
    #             width,
    #             label=mname,
    #             color=mut_cols[mname],
    #             bottom=bottom,
    #             hatch=hatch,
    #             linewidth=1,
    #             edgecolor="k",
    #         )

    #         bottom += mut_frac

    #     # Outline each mutation group (CR9114, CR6261, other)
    #     cr9114_totals = bar_data[reordered_muts[:8]].sum(axis=0)
    #     cr6261_totals = bar_data[reordered_muts[8:14]].sum(axis=0)
    #     para_totals = bar_data[reordered_muts[14:]].sum(axis=0)

    #     outline_specs = [
    #         (cr9114_totals, np.zeros(n_steps)),
    #         (cr6261_totals, cr9114_totals),
    #         (para_totals, cr9114_totals + cr6261_totals),
    #     ]

    #     for heights, outline_bottom in outline_specs:
    #         ax.bar(
    #             xvals,
    #             heights,
    #             width,
    #             bottom=outline_bottom,
    #             facecolor="none",
    #             edgecolor="k",
    #             linewidth=3,
    #         )

    #     ax.set_xlabel("Step", fontsize=fglob)
    #     ax.set_ylabel("Relative likelihood of SNV", fontsize=fglob)
    #     ax.set_xticks(xvals)
    #     ax.set_ylim(0, 1)

    #     for ax_tmp in [ax, ax2]:
    #         for spine in ax_tmp.spines.values():
    #             spine.set_linewidth(1.5)
    #         ax_tmp.tick_params(width=1.5, length=4)
    #         ax_tmp.tick_params(axis='both', which='major', labelsize=fglob)

    #     handles, labels = ax.get_legend_handles_labels()
    #     fig.legend(
    #         handles,
    #         labels,
    #         loc="center left",
    #         bbox_to_anchor=(0.88, 0.5),
    #         frameon=False,
    #     )

    #     fig.tight_layout(rect=[0, 0, 0.85, 1])


    #     # Save figures -- these are not used in the supplement 
    #     plt.savefig(
    #         f"evosim_{kmut}_{model_name}_{N}_{gamma}.pdf",
    #         dpi=300,
    #         bbox_inches="tight",
    #         format='pdf'
    #     )
    #     plt.show()


# Save all simulation results
with open(f"evosim_results_{N}_{gamma}.pkl", "wb") as file:
    pkl.dump([model_trial_all], file)