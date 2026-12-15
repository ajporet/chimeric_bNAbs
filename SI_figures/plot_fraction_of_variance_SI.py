#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Load statistical_epistasis_conversions.pkl and plot the fraction of variance
by interaction order for three subsets of coefficients:
  1) native    : only the model antibody's own mutations
  2) other     : only the other antibody's mutations
  3) full      : all coefficients (full library)
"""

import sys
import pickle as pkl
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts')
from common_chimera_variables import *   # provides CR6261_muts, CR9114_muts

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
mpl.rcParams['svg.fonttype'] = 'none'
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['text.usetex'] = False
mpl.rc('font', family='Arial')
fontsize = 14

PKL_PATH = "statistical_epistasis_conversions_CR6261.pkl"
MAX_ORDER = 5
m_names = ["H1_CR9114", "H9_CR9114", "H1_CR6261", "H9_CR6261"]
shared_muts = ["S83F", "A65T"]

# Mutations in neither antibody's list are "shared" (not specific to either antibody).
# True  -> shared mutations are allowed in the native and other subsets
# False -> strict: coefficients may contain ONLY mutations from that antibody's list
INCLUDE_SHARED = True

# ---------------------------------------------------------------------
# Load pre-computed coefficients: {beta_name: {model_name: beta_value}}
# ---------------------------------------------------------------------
with open(PKL_PATH, "rb") as f:
    beta_coefs_all = pkl.load(f)

own_set = {"CR9114": set(CR9114_muts + shared_muts) , "CR6261": set(CR6261_muts + shared_muts)}


def get_sets(model):
    ab = "CR9114" if "CR9114" in model else "CR6261"
    other_ab = "CR6261" if ab == "CR9114" else "CR9114"
    return own_set[ab], own_set[other_ab]


def keep_coefficient(model, name, subset):
    """Decide whether a coefficient is included in a given subset."""
    if subset == "full":
        return True

    muts = name.split("_")
    own, other = get_sets(model)

    if subset == "native":
        if INCLUDE_SHARED:
            return all(m not in other for m in muts)   # own + shared
        return all(m in own for m in muts)             # own only

    if subset == "other":
        if INCLUDE_SHARED:
            return all(m not in own for m in muts)     # other + shared
        return all(m in other for m in muts)           # other only

    raise ValueError(subset)


def frac_variance_by_order(model, subset):
    var = np.zeros(MAX_ORDER)
    for name, vals in beta_coefs_all.items():
        if name == "intercept":
            continue
        if not keep_coefficient(model, name, subset):
            continue
        order = name.count("_") + 1          # order 1 = single mutation effects
        if order <= MAX_ORDER:
            var[order - 1] += vals[model] ** 2
    total = var.sum()
    return var / total if total > 0 else var


subsets = {
    "native": "native mutations",
    "other":  "other species's mutations",
    "full":   "full library",
}

frac_var = {s: {m: frac_variance_by_order(m, s) for m in m_names} for s in subsets}

# ---------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------
colors = {"H1_CR9114": "#1f77b4", "H9_CR9114": "#aec7e8",
          "H1_CR6261": "#ff7f00", "H9_CR6261": '#fdbf6f'}





orders = np.arange(1, MAX_ORDER + 1)
bar_w = 0.2
offsets = (np.arange(len(m_names)) - (len(m_names) - 1) / 2) * bar_w

fig, axes = plt.subplots(1, 3, figsize=(17/1.25, 4.5/1.25), sharey=True)

for ax, (subset, title) in zip(axes, subsets.items()):
    for off, model in zip(offsets, m_names):
        ax.bar(orders + off, frac_var[subset][model], width=bar_w,
               color=colors[model], label=model.replace("_", " "))
    ax.set_title(title, fontsize=fontsize)
    ax.set_xlabel("interaction order", fontsize=fontsize)
    ax.set_xticks(orders)
    ax.tick_params(labelsize=fontsize - 2)
    ax.spines[['top', 'right']].set_visible(False)

axes[0].set_ylabel("fraction of total variance", fontsize=fontsize)
axes[-1].legend(frameon=False, fontsize=fontsize - 2)
plt.tight_layout()
# plt.savefig("fraction_variance_by_order_SI.pdf", bbox_inches="tight")
# plt.show()

# # Quick printout
# for subset, title in subsets.items():
#     print(f"\n{title}")
#     for model in m_names:
#         print(f"  {model}: {np.round(frac_var[subset][model], 3)}")