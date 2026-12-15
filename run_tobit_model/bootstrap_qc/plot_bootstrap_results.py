#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 13 23:22:00 2026

@author: Alexandra
"""
# Note: again remade for SI because the original code was quite messy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D

if "S" not in globals():
    S = {"font": 14, "tick": 14, "spine": 0.8, "tick_len": 6, "tick_w": 1.5}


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


kd_floor = {'nu':7, 'kappa':7, 'mu':7, 'lambda':7, 'sigma':6.5, 'pi':6.5}   # detection thresholds from your filtering script
antigen_of = {'nu':'H9', 'mu':'H9', 'kappa':'H1', 'lambda':'H1', 'sigma':'H3', 'pi':'H3'}
replicates = ['kappa', 'lambda','nu', 'mu',  'sigma', 'pi']   # row order: grouped by antigen

d = pd.read_csv("parametric_bootstrap_kd.tsv", sep="\t", dtype={"geno": str})
TITLE_fontsize=20
LABEL_fontsize=16
POINTSIZE=5
ALPHAVAL = .5
# keep variants with enough converged refits
d = d[d.n_converged >= 30].copy()
d["bias"] = d.log10Kd_boot_mean - d.log10Kd_fit

def running_median(x, y, nbins=20):
    edges = np.linspace(x.min(), x.max(), nbins + 1)
    idx = np.digitize(x, edges) - 1
    xs = [x[idx == k].mean() for k in range(nbins) if (idx == k).sum() > 20]
    ys = [np.median(y[idx == k]) for k in range(nbins) if (idx == k).sum() > 20]
    return xs, ys

fig, axs = plt.subplots( 2,len(replicates), figsize=( 4 * len(replicates),8))

for r, rep in enumerate(replicates):
    dr = d[d.replicate == rep]
    if len(dr) == 0:
        print(f"Skipping {rep} - no rows")
        continue
    title = f"replicate {rep} ({antigen_of[rep]})"

    # 1. bootstrap SD vs fitted value
    ax = axs[ 0,r]
    hb = ax.scatter(dr.log10Kd_fit, dr.log10Kd_boot_sd, color='k',  rasterized=True, s=POINTSIZE, alpha=ALPHAVAL)
    # ax.plot(*running_median(dr.log10Kd_fit.values, dr.log10Kd_boot_sd.values),
    #         "r-", lw=2, label="running median")
    ax.axvline(kd_floor[rep], color="k", ls="--", lw=1, label="detection threshold")
    ax.set_title(title, loc="left", fontsize=LABEL_fontsize, fontweight='bold')
    ax.set_ylabel(r"SD of $-\log_{10} K_D$")
    ax.axhline(0, color="r", lw=1.5)

    # 2. bias: do the refits recover the value they were simulated from?
    ax = axs[1,r]
    hb = ax.scatter(dr.log10Kd_fit, dr.bias, color="k", rasterized=True, s=POINTSIZE, alpha=ALPHAVAL)
    ax.axhline(0, color="r", lw=1.5)
    ax.axvline(kd_floor[rep], color="k", ls="--", lw=1)
    ax.set_title(title, loc="left", fontsize=LABEL_fontsize, fontweight='bold')
    ax.set_ylabel("bias (mean - fitted $-\log_{10} K_D$)", fontsize=LABEL_fontsize)
    
    ax.text(0.97, 0.97, f"n = {len(dr):,}", transform=ax.transAxes,
            ha='right', va='top', fontsize=LABEL_fontsize,
            bbox=dict(facecolor='white', edgecolor='none', alpha=1, pad=1.5))

# x labels on the bottom row only
for ax in axs[-1]:
    ax.set_xlabel(r"fitted $-\log_{10} K_D$", fontsize=LABEL_fontsize)

fig.suptitle("parametric bootstrap metrics across replicates", fontsize=TITLE_fontsize+4, y=0.995)

# one shared legend centered below the panels
legend_handles = [Line2D([0], [0], color='k', ls='--', lw=1,
                         label="Dashed lines: selected 'low affinity' detection cutoff")]
fig.legend(handles=legend_handles, loc='lower center', ncol=1,
           frameon=False, fontsize=LABEL_fontsize, bbox_to_anchor=(0.5, 0.0))

# reserve a strip at the top (suptitle) and the bottom (legend), in inches
fig_h = fig.get_size_inches()[1]
plt.tight_layout(rect=[0, 0.5 / fig_h, 1, 1 - 0.05 / fig_h])

plt.savefig("bootstrap_sd_vs_fit_all_replicates.pdf", bbox_inches="tight")
plt.show()