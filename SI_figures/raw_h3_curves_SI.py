#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Raw Tite-Seq titration curves for non-canonical H3 binders.

Non-canonical binders = CR9114-HCDR3 variants with measurable H3 binding that
lack at least one of I57S, K82I, S83F. Each panel shows the mean log
fluorescence per antigen concentration (points) and the fitted Hill curve
(line) for both H3 replicates (sigma, pi). Panel titles list the mutations
present in that variant.

Optionally, canonical H3 binders (non-chimeric, with I57S/K82I/S83F) are
plotted as controls.
"""

import math
import sys
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
BASE_DIR = "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts"
STYLE_FILE = f"{BASE_DIR}/chimera.mplstyle"
DATA_FILE = f"{BASE_DIR}/chimera_annotated_data.tsv"
OUT_FILE = "noncanonical_H3_binders_raw_curves_SI.pdf"

sys.path.append(BASE_DIR)
from common_chimera_variables import lm_input_mut_order  # list of mutation names

CANONICAL_MUTS = ["I57S", "K82I", "S83F"]
REPLICATES = {"sigma": "#a6cee3", "pi": "#1f78b4"}  # replicate -> line color
FIT_TAG = "8"  # suffix used in the fit-parameter column names (A_8_*, etc.)

INCLUDE_CONTROLS = True
N_CONTROLS = 5
CONTROL_SEED = 38595

N_COLS = 6
PANEL_SIZE = (3, 3)  # inches per panel
Y_LIM = (2.1, 3.5)
LEGEND_FS = 7
TITLE_FS = 7
LABEL_FS = 12
TICK_FS = 8
TITLE_WRAP = 38  # characters per title line


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def hill_curve(neg_log_kd, A, B, log_conc):
    """Hill curve on raw fluorescence: A * c / (c + Kd) + B.

    neg_log_kd is -log10(Kd) (positive, e.g. 8); log_conc is log10(c / M).
    """
    conc = 10.0 ** log_conc
    kd = 10.0 ** (-neg_log_kd)
    return A * conc / (conc + kd) + B


def get_conc_columns(columns, replicate):
    """Return (sorted log10 concentrations, matching mean_PE column names) for a replicate."""
    cols = [c for c in columns if c.startswith("mean_PE_") and c.endswith(f"_{replicate}")]
    concs = np.array([-float(c.split("_")[2]) for c in cols])
    order = np.argsort(concs)
    return concs[order], [cols[i] for i in order]


def mutation_label(row):
    """Comma-separated list of mutations present in this variant, e.g. 'I57S, S83F'."""
    present = [m for m in lm_input_mut_order if m in row.index and row[m] == 1]
    label = ", ".join(present) if present else "germline"
    return textwrap.fill(label, width=TITLE_WRAP)


def plot_variant(ax, row, title, title_color="black"):
    """Plot raw log-fluorescence points and Hill fits for both replicates."""
    all_concs = []
    for rep, color in REPLICATES.items():
        concs, cols = get_conc_columns(row.index, rep)
        all_concs.extend(concs)

        fluor = row[cols].astype(float).values
        ax.scatter(concs, fluor, color=color, s=14, zorder=3)

        neg_log_kd = row.get(f"log10Kd_{FIT_TAG}_{rep}", np.nan)
        A = row.get(f"A_{FIT_TAG}_{rep}", np.nan)
        B = row.get(f"B_{FIT_TAG}_{rep}", np.nan)

        if np.isfinite([neg_log_kd, A, B]).all() and len(concs) > 0:
            x = np.linspace(concs.min() - 0.25, concs.max() + 0.25, 100)
            ax.plot(x, np.log10(hill_curve(neg_log_kd, A, B, x)), color=color,
                    label=f"{rep}: {neg_log_kd:.2f}")
        else:
            ax.plot([], [], color=color, label=f"{rep}: no fit")

    ax.legend(
        title=r"avg. $-\log_{10}K_D$ = " + f"{row['kd_mean_chimera_H3']:.2f}",
        loc="upper left", frameon=False, alignment="left",
        fontsize=LEGEND_FS, title_fontsize=LEGEND_FS,
    )
    ax.set_title(title, fontsize=TITLE_FS, color=title_color)
    ax.set_ylim(*Y_LIM)

    ticks = sorted(set(all_concs))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=TICK_FS)
    ax.tick_params(axis="y", labelsize=TICK_FS)


# --------------------------------------------------------------------------- #
# Load and select data
# --------------------------------------------------------------------------- #
plt.style.use(STYLE_FILE)

data = pd.read_csv(DATA_FILE, sep="\t", dtype={"geno": str, "lm_name": str})
cr9114 = data.loc[data["CDR3"] == 0]  # CR9114 HCDR3 background

binds_h3 = cr9114["low_Kd_H3"] == 0
canonical_count = cr9114[CANONICAL_MUTS].sum(axis=1)

noncanonical = (
    cr9114.loc[binds_h3 & (canonical_count < len(CANONICAL_MUTS))]
    .sort_values("kd_mean_chimera_H3", ascending=False)
    .reset_index(drop=True)
)
print(f"{len(noncanonical)} non-canonical H3 binders found")

controls = pd.DataFrame()
if INCLUDE_CONTROLS:
    nonchimeric_binders = cr9114.loc[binds_h3 & 
                                     (cr9114["CR6261_mut_num"] == 0) 
                                     & (cr9114["kd_mean_chimera_H3"]<7.2)]
    controls = nonchimeric_binders.sample(
        n=min(N_CONTROLS, len(nonchimeric_binders)), random_state=CONTROL_SEED
    ).reset_index(drop=True)

# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
n_panels = len(noncanonical) + len(controls)
n_rows = math.ceil(n_panels / N_COLS)

fig, axes = plt.subplots(
    nrows=n_rows, ncols=N_COLS, dpi=300,
    figsize=(PANEL_SIZE[0] * N_COLS, PANEL_SIZE[1] * n_rows),
    squeeze=False,
)
axes_flat = axes.flatten()

panel = 0
for _, row in noncanonical.iterrows():
    if row.I57S==0:
        plot_variant(axes_flat[panel], row, mutation_label(row), title_color="#FF0000")
    else:
        plot_variant(axes_flat[panel], row, mutation_label(row), title_color="#ff7f00")
    panel += 1

for _, row in controls.iterrows():
    plot_variant(axes_flat[panel], row, "control: " + mutation_label(row),
                 title_color="#000000")
    panel += 1

# Hide unused axes
for ax in axes_flat[panel:]:
    ax.set_visible(False)

# Shared axis labels
fig.supxlabel("\nlog H3 concentration (M)", fontsize=LABEL_FS)
fig.supylabel("log fluor. (AU)\n", fontsize=LABEL_FS)
fig.suptitle('raw $-\log K_D$ (H3) curve fits for novel chimeric antibodies\n',fontsize=LABEL_FS+6)
fig.tight_layout()
fig.savefig(OUT_FILE, bbox_inches="tight")
plt.show()