#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun  2 00:46:37 2026

@author: Alexandra
"""

import sys
import itertools

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.colors as colors
import matplotlib.pyplot as plt

sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts') 
plt.style.use('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera.mplstyle')

from common_chimera_variables import *
from chimera_plotting_functions import *

# Turn off any automatic layout the style file may enable (set after the style is loaded)
mpl.rcParams['figure.autolayout'] = False
mpl.rcParams['figure.constrained_layout.use'] = False

##################################################################################
# Predicted H9 affinities from the Tobit model coefficients
##################################################################################

# Load Tobit model coefficients and build a {antigen: {beta_SNV: beta_val}} lookup
all_model_betas = pd.read_csv("/Users/Alexandra/Desktop/Github/chimeric_bNAbs/run_tobit_model/all_model_betas.csv")

coef_dct = {}
for model in all_model_betas.antigen.unique():
    tmp_df = all_model_betas.loc[all_model_betas.antigen==model]
    coef_dct[model] = dict(zip(tmp_df['beta_SNV'], tmp_df['beta_val']))

def get_predicted_kd(model, geno_str, max_order):
    """Predict Kd by summing model coefficients up to max_order interactions.
    geno_str is either a 16-character genotype string or a list of mutation names."""
    kd = model['intercept']
    if ("0" not in geno_str) and ("1" not in geno_str) :
        genos_within = geno_str
    else:
        genos_within = [str(lm_input_mut_order[i]) for i in range(0, 16) if (int(geno_str[i])==1)]

    for ii in range(1, len(genos_within)+1):
        if ii>max_order:
            return(kd)
        mut_combos = list(itertools.combinations(genos_within, ii))
        kd += sum([model["_".join(x)] for x in mut_combos])
    return(kd)

# The seven non-empty combinations of the three SNVs
all_h9_muts = [['K82I'],
 ['S83F'],
 ['I57S'],
 ['K82I', 'S83F'],
 ['I57S', 'K82I'],
 ['I57S', 'S83F'],
 ['I57S', 'K82I', 'S83F']]

# Predicted H9 affinity for each combination (plus germline = intercept), per CDR3
cr6261_h9_affinities = {}
cr9114_h9_affinities = {}
for m in all_h9_muts:
    cr9114_h9_affinities["\n".join(m)]=get_predicted_kd(coef_dct['H9_CR9114'],m, 5)
cr9114_h9_affinities['germ.'] = coef_dct['H9_CR9114']['intercept']

for m in all_h9_muts:
    cr6261_h9_affinities["\n".join(m)]=get_predicted_kd(coef_dct['H9_CR6261'],m, 5)
cr6261_h9_affinities['germ.'] = coef_dct['H9_CR6261']['intercept']

cr9114_h9_values = list(cr9114_h9_affinities.values())
cr6261_h9_values = list(cr6261_h9_affinities.values())

# Shared color scale across both panels
all_h9_vals = cr9114_h9_values + cr6261_h9_values

##################################################################################
# Plot: circles colored by predicted affinity (left = CR9114 CDR3, right = CR6261 CDR3)
##################################################################################

# Circle radius
r = 0.35

# Define circle centers (germline on top, then singles, pairs, triplet)
centers = [
    (0, 3),          # Top single circle
    (-.8, 2), (0, 2), (.8, 2),
    (-.8, 1), (0, 1), (.8, 1),
    (0, 0)
]

# Labels must match the dictionary keys above
circle_labels = ['germ.','K82I', 'S83F', 'I57S', 'K82I\nS83F', 'I57S\nK82I', 'I57S\nS83F', 'I57S\nK82I\nS83F']

# Each circle as a set of mutations (germline = empty set), used to find stepwise neighbors
node_sets = [frozenset() if lab == 'germ.' else frozenset(lab.split('\n')) for lab in circle_labels]


def draw_uphill_edges(axi, affinities):
    """Draw a line between two circles if the second adds exactly one mutation
    to the first AND has a higher -log Kd (an uphill step)."""
    for i, set_a in enumerate(node_sets):
        for j, set_b in enumerate(node_sets):
            if set_a < set_b and len(set_b) == len(set_a) + 1:   # one-mutation step only
                val_a = affinities[circle_labels[i]]
                val_b = affinities[circle_labels[j]]
                if val_b > val_a:                                # uphill only
                    p_a = np.array(centers[i], dtype=float)
                    p_b = np.array(centers[j], dtype=float)
                    direction = (p_b - p_a) / np.linalg.norm(p_b - p_a)
                    start = p_a + r * direction                  # start/end at circle edges
                    end = p_b - r * direction
                    axi.plot([start[0], end[0]], [start[1], end[1]],
                             color='k', linewidth=1.5, zorder=0.5, clip_on=False)


# Explicit margins: leave room on the right for the colorbar
fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(6,3))
fig.subplots_adjust(left=0.02, right=0.86, wspace=0.05)

cmap = cm.plasma
norm_h9 = colors.Normalize(vmin=min(all_h9_vals), vmax=max(all_h9_vals))


# Draw circles for CR9114 CDR3 (left panel)
for i in range(0, len(centers)):
    x,y = centers[i]
    color_lab = circle_labels[i]
    if (color_lab not in cr9114_h9_affinities.keys()) or (np.isnan(cr9114_h9_affinities[color_lab])):
        col_h9 = 'grey'
    else:
        col_h9 = cmap(norm_h9(cr9114_h9_affinities[color_lab]))

    circle_h9 = plt.Circle((x, y), r, facecolor=col_h9, edgecolor='k', clip_on=False)

    ax[0].add_patch(circle_h9)

    # White text on dark circles, black text on light circles
    if cr9114_h9_affinities[color_lab]>9:
        textcolor = 'k'
    else: 
        textcolor = 'white'

    ax[0].text(x, y, color_lab.replace("_","\n"),
         horizontalalignment='center',
         verticalalignment='center', fontsize=8, c=textcolor)

# Draw circles for CR6261 CDR3 (right panel)
for i in range(0, len(centers)):
    x,y = centers[i]
    color_lab = circle_labels[i]
    if (color_lab not in cr6261_h9_affinities.keys()) or (np.isnan(cr6261_h9_affinities[color_lab])):
        col_h9 = 'grey'
    else:
        col_h9 = cmap(norm_h9(cr6261_h9_affinities[color_lab]))

    circle_h9 = plt.Circle((x, y), r, facecolor=col_h9, edgecolor='k', clip_on=False)

    ax[1].add_patch(circle_h9)

    if cr6261_h9_affinities[color_lab]>8:
        textcolor = 'k'
    else: 
        textcolor = 'white'

    ax[1].text(x, y, color_lab.replace("_","\n"),
         horizontalalignment='center',
         verticalalignment='center', fontsize=8, c=textcolor)

# Draw uphill stepwise paths between circles in each panel
draw_uphill_edges(ax[0], cr9114_h9_affinities)
draw_uphill_edges(ax[1], cr6261_h9_affinities)

# Shared colorbar for both panels, placed explicitly to the right of the panels
sm = cm.ScalarMappable(cmap=cmap, norm=norm_h9)
sm.set_array([])  # needed for older matplotlib versions

cax = fig.add_axes([0.89, 0.2, 0.02, 0.6])   # [left, bottom, width, height] in figure fraction
cbar = fig.colorbar(sm, cax=cax)
cbar.set_label(r'$-\log K_D$ H9')

# Formatting
for axi in ax:
    axi.set_aspect('equal')
    axi.set_xlim(-1.5, 1.5)
    axi.set_ylim(-0.6, 3.6)
    axi.axis('off')

plt.savefig('h9_evo_circle_plots_SI.pdf', transparent=True)
plt.show()