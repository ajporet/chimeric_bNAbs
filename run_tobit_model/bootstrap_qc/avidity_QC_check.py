#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 13:13:37 2026

@author: Alexandra
"""

#!/usr/bin/env python3
"""Refit Tite-Seq curves with a Hill coefficient N (avidity) and plot the distribution of N."""
import numpy as np
import pandas as pd
import scipy.optimize
import matplotlib.pyplot as plt
from common_chimera_variables import lm_input_mut_order      # names of the 16 SNV columns
import sys, textwrap
from matplotlib.ticker import MaxNLocator

rng = np.random.default_rng(282930)

# ------------------------------------------------------------------ settings
INPUT = "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera_annotated_data.tsv"


N_SAMP = 1000                                   # variants refit per replicate
replicates = ["kappa", "lambda", "nu", "mu", "sigma", "pi"]
antigen_of = {"kappa": "H1", "lambda": "H1", "nu": "H9", "mu": "H9", "sigma": "H3", "pi": "H3"}

# bounds, same as the original fit, plus the new N
#         log10Kd   A     B     N
LOWER = [-13,       0.1,  0.1,  0.1]
UPPER = [-6,        1e6,  1e5,  6]
P0    = [-9,        1e4,  1e2,  1]


# ------------------------------------------------------------------ model
def hill_log(x, log10Kd, A, B, N):
    """log10 fluorescence = log10( A * [Ab]^N / ([Ab]^N + Kd^N) + B ), with x = log10[Ab]."""
    return np.log10(A * 10 ** (N * x) / (10 ** (N * x) + 10 ** (N * log10Kd)) + B)


def fit_hill(x, y, sd):
    popt, _ = scipy.optimize.curve_fit(hill_log, x, y, p0=P0, sigma=sd, absolute_sigma=True,
                                       bounds=(LOWER, UPPER), maxfev=400000)
    r2 = 1 - np.sum((hill_log(x, *popt) - y) ** 2) / np.sum((y - y.mean()) ** 2)
    return popt, r2


# ------------------------------------------------------------------ fit
df_all = pd.read_csv(INPUT, sep="\t", dtype={"geno": str})
rows = []

for rep in replicates:
    df_pass = df_all.loc[(df_all[f"reliable_data_{antigen_of[rep]}"] == True) & 
                         (df_all[f"low_Kd_{antigen_of[rep]}"] == False)
                         ]
    df = df_pass.sample(n=min(N_SAMP, len(df_pass)), random_state=1)

    # concentration columns are named by -log10[Ab]
    mean_cols = sorted([c for c in df.columns if c.startswith("mean_PE_") and c.endswith(f"_{rep}")],
                       key=lambda c: float(c.split("_")[2]))
    concs = np.array([float(c.split("_")[2]) for c in mean_cols])
    std_cols = [f"std_PE_{c:g}_{rep}" if f"std_PE_{c:g}_{rep}" in df.columns
                else f"std_PE_{c:.1f}_{rep}" for c in concs]
    means, stds = df[mean_cols].to_numpy(), df[std_cols].to_numpy()
    x = -concs                                  # log10[Ab]
    print(f"{rep}: fitting {len(df)} variants")

    for i in range(len(df)):
        if np.isnan(means[i]).any() or np.isnan(stds[i]).any():
            continue
        try:
            (kd, A, B, N), r2 = fit_hill(x, means[i], stds[i])
        except RuntimeError:                    # curve_fit did not converge
            continue
        rows.append(dict(geno=df["geno"].iloc[i], replicate=rep, antigen=antigen_of[rep],
                         neg_log10Kd=-kd, A=A, B=B, N=N, r2=r2))

res = pd.DataFrame(rows)
res.to_csv("hill_N_fits_QC.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ plot
fig, axs = plt.subplots(1, len(replicates), figsize=(4.4 * len(replicates), 4.2), sharex=True)
bins = np.linspace(LOWER[3], UPPER[3], 40)

for ax, rep in zip(axs, replicates):
    n_vals = res.loc[res.replicate == rep, "N"]
    ax.hist(n_vals, bins=bins, color="0.4")
    ax.axvline(1, color="r", lw=1.5)                         # N = 1: no avidity / simple binding
    ax.axvline(n_vals.median(), color="k", ls="--", lw=1)    # median fitted N

    ax.set_title(f"{rep} ({antigen_of[rep]})", loc="left", fontweight="bold")
    ax.set_xlabel("Hill coefficient N")
    ax.text(0.97, 0.97, f"n = {len(n_vals)}\nmedian = {n_vals.median():.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9)
    ax.spines[["top", "right"]].set_visible(True)
axs[0].set_ylabel("variants")

fig.suptitle("Testing for avidity: distribution of fitted Hill coefficients (N) per replicate",ha="left", fontweight='bold', fontsize=16)
fig.tight_layout()
fig.savefig("hill_N_distribution_SI.pdf", bbox_inches="tight")
plt.show()



################################################################################

# ------------------------------------------------------------------ Langmuir (N=1) vs Hill (free N): 3 examples per replicate
# ------------------------------------------------------------------ Langmuir (N=1) vs Hill (free N): 3 examples per replicate
sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts')
reps = ["kappa", "lambda", "nu", "mu", "sigma", "pi"]        # columns, grouped by antigen
N_EX = 3                                                     # examples (rows) per replicate
HEADROOM = 0.2                                               # extra axis height above the data (fraction of data range)

# font sizes by role
FS_LABEL  = 13    # axis labels
FS_TICK   = 13    # tick labels
FS_TITLE  = 13    # mutation list
FS_REP    = 18    # replicate name (top row)
FS_LEGEND = 13    # fit legends

def langmuir_log(x, log10Kd, A, B):
    return hill_log(x, log10Kd, A, B, 1)                     # N fixed at 1

def r2(f, par, x, y):
    return 1 - np.sum((f(x, *par) - y) ** 2) / np.sum((y - y.mean()) ** 2)

def mut_title(row):
    """Comma-separated list of the SNVs a variant carries (wrapped to fit the panel)."""
    muts = [str(m) for m in lm_input_mut_order if row[str(m)] == 1]
    return textwrap.fill(", ".join(muts) if muts else "germline", width=34)

fig, axs = plt.subplots(N_EX, len(reps), figsize=(4.4 * len(reps), 4.2 * N_EX), sharey="col")

for c_i, rep in enumerate(reps):
    # concentration / mean / std columns for this replicate
    mean_cols = sorted([c for c in df_all.columns if c.startswith("mean_PE_") and c.endswith(f"_{rep}")],
                       key=lambda c: float(c.split("_")[2]))
    concs = np.array([float(c.split("_")[2]) for c in mean_cols])
    std_cols = [f"std_PE_{c:g}_{rep}" if f"std_PE_{c:g}_{rep}" in df_all.columns
                else f"std_PE_{c:.1f}_{rep}" for c in concs]
    x = -concs                                               # log10[Ab]
    x_grid = np.linspace(x.min(), x.max(), 200)

    # pick 3 random fitted variants for this replicate (seeded, so reproducible)
    r = res.loc[res.replicate == rep].reset_index(drop=True)
    picks = [r.iloc[i] for i in np.random.default_rng(22).choice(len(r), size=N_EX, replace=False)]
    # alternative: variants spanning the fitted-N distribution
    # r = r.sort_values("N").reset_index(drop=True)
    # picks = [r.iloc[int(q * (len(r) - 1))] for q in (0.10, 0.50, 0.90)]

    for r_i, p in enumerate(picks):
        ax = axs[r_i, c_i]
        row = df_all.loc[df_all.geno == p.geno].iloc[0]
        y, sd = row[mean_cols].to_numpy(float), row[std_cols].to_numpy(float)

        # Hill fit (free N): reuse the stored parameters
        hill_par = (-p.neg_log10Kd, p.A, p.B, p.N)
        # Langmuir fit (N = 1), same bounds / start values / weighting
        try:
            lang_par, _ = scipy.optimize.curve_fit(langmuir_log, x, y, p0=P0[:3], sigma=sd,
                                                   absolute_sigma=True, bounds=(LOWER[:3], UPPER[:3]),
                                                   maxfev=400000)
        except RuntimeError:
            lang_par = None

        ax.errorbar(x, y, yerr=sd, fmt="o", color="k", ms=4, capsize=2)
        if lang_par is not None:
            ax.plot(x_grid, langmuir_log(x_grid, *lang_par), color="tab:blue", lw=1.8,
                    label=f"N=1, -log $K_D$={-lang_par[0]:.2f}, "
                          f"R²={r2(langmuir_log, lang_par, x, y):.2f}")
        ax.plot(x_grid, hill_log(x_grid, *hill_par), color="tab:red", lw=1.8, ls="--",
                label=f"N={p.N:.2f}, -log $K_D$={p.neg_log10Kd:.2f}, "
                      f"R²={r2(hill_log, hill_par, x, y):.2f}")

        # title: mutation list (replicate name above it on the top row)
        ax.set_title(mut_title(row), fontsize=FS_TITLE, pad=4, fontweight="bold")
        if r_i == 0:
            ax.text(0, 1.28, f"{rep} ({antigen_of[rep]})", transform=ax.transAxes, fontsize=FS_REP,
                    fontweight="bold", ha="left", va="bottom")

        ax.legend(frameon=False, fontsize=FS_LEGEND, loc="upper left",
                  handlelength=1, labelspacing=0.1)

        # spines + ticks
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_linewidth(1.2)
        ax.tick_params(axis="both", which="major", direction="out", length=5, width=1.2,
                       labelsize=FS_TICK, bottom=True, left=True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

        if r_i == N_EX - 1:
            ax.set_xlabel(r"$log[HA] (M)", fontsize=FS_LABEL)
        if c_i == 0:
            ax.set_ylabel("log fluorescence (A.U.)", fontsize=FS_LABEL)

# ---- extend the y axes upward so the legends sit inside the graph, clear of the curves
for c_i in range(len(reps)):
    lo, hi = axs[0, c_i].get_ylim()                          # sharey="col": one limit for the whole column
    axs[0, c_i].set_ylim(lo, hi + HEADROOM * (hi - lo))      # applies to all rows in this column

fig.suptitle("Langmuir (N = 1) vs. Hill (free N) fits, three random variants per replicate", fontsize=16,ha="left", fontweight='bold')

fig.tight_layout(rect=[0, 0, 1, 0.96])





fig.savefig("langmuir_vs_hill_examples_all_replicates_SI.pdf", bbox_inches="tight")
plt.show()

# ------------------------------------------------------------------ combined figure: A (distribution of N) + B (example fits)
sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts')

reps = replicates                      # kappa, lambda, nu, mu, sigma, pi (grouped by antigen)
N_EX = 3                               # example rows per replicate
HEADROOM = 0.2                         # extra axis height above the data in B (fraction of data range)
GAP = 0.60                             # whitespace between A and B (outer hspace; raise for more)

# font sizes by role
FS_LABEL  = 14    # axis labels
FS_TICK   = 14    # tick labels
FS_TITLE  = 18    #  replicate titles in A
FS_REP    = 18    # replicate name (top row of B)
FS_LEGEND = 14    # fit legends mutation list /
FS_LETTER = 40    # panel letters
FS_HEAD   = 30    # panel headings

def langmuir_log(x, log10Kd, A, B):
    return hill_log(x, log10Kd, A, B, 1)                     # N fixed at 1

def r2(f, par, x, y):
    return 1 - np.sum((f(x, *par) - y) ** 2) / np.sum((y - y.mean()) ** 2)

def mut_title(row):
    """Comma-separated list of the SNVs a variant carries (wrapped to fit the panel)."""
    muts = [str(m) for m in lm_input_mut_order if row[str(m)] == 1]
    return textwrap.fill(", ".join(muts) if muts else "germline", width=34)

def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(1.2)
    ax.tick_params(axis="both", which="major", direction="out", length=5, width=1.2,
                   labelsize=FS_TICK, bottom=True, left=True)

def header(ax, letter, title, y_pts):
    """Bold panel letter and heading, y_pts points above the top-left corner of ax."""
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-70, y_pts),
                textcoords="offset points", fontsize=FS_LETTER, fontweight="bold",
                ha="left", va="bottom", annotation_clip=False)
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, y_pts),
                textcoords="offset points", fontsize=FS_HEAD, fontweight="bold",
                ha="left", va="bottom", annotation_clip=False)

# ---- layout: two blocks stacked, with whitespace between them
row_h = 4
fig = plt.figure(figsize=(4.4 * len(reps), row_h * (1 + N_EX) + 4))
outer = fig.add_gridspec(2, 1, height_ratios=[1, N_EX * 1.05], hspace=GAP,
                         left=0.06, right=0.99, top=0.94, bottom=0.04)
gs_A = outer[0].subgridspec(1, len(reps), wspace=0.30)
gs_B = outer[1].subgridspec(N_EX, len(reps), hspace=0.45, wspace=0.30)

# ================================================================== A: distribution of fitted N
axs_A = []
bins = np.linspace(LOWER[3], UPPER[3], 40)
for c_i, rep in enumerate(reps):
    ax = fig.add_subplot(gs_A[0, c_i], sharex=axs_A[0] if axs_A else None)
    axs_A.append(ax)

    n_vals = res.loc[res.replicate == rep, "N"]
    ax.hist(n_vals, bins=bins, color="0.4")
    ax.axvline(1, color="r", lw=1.5)                         # N = 1: no avidity / simple binding
    ax.axvline(n_vals.median(), color="k", ls="--", lw=1)    # median fitted N

    ax.set_title(f"{rep} ({antigen_of[rep]})", loc="left", fontweight="bold", fontsize=FS_TITLE)
    ax.set_xlabel("Hill coefficient N", fontsize=FS_LABEL)
    ax.text(0.97, 0.97, f"n = {len(n_vals)}\nmedian = {n_vals.median():.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=FS_LEGEND - 1)
    style(ax)
axs_A[0].set_ylabel("variants", fontsize=FS_LABEL)
header(axs_A[0], "A", "Distribution of fitted Hill coefficients (N) per replicate", y_pts=38)

# ================================================================== B: Langmuir (N=1) vs Hill (free N) examples
axs_B = np.empty((N_EX, len(reps)), dtype=object)
for c_i, rep in enumerate(reps):
    # concentration / mean / std columns for this replicate
    mean_cols = sorted([c for c in df_all.columns if c.startswith("mean_PE_") and c.endswith(f"_{rep}")],
                       key=lambda c: float(c.split("_")[2]))
    concs = np.array([float(c.split("_")[2]) for c in mean_cols])
    std_cols = [f"std_PE_{c:g}_{rep}" if f"std_PE_{c:g}_{rep}" in df_all.columns
                else f"std_PE_{c:.1f}_{rep}" for c in concs]
    x = -concs                                               # log10[Ab]
    x_grid = np.linspace(x.min(), x.max(), 200)

    # pick 3 random fitted variants for this replicate (seeded, so reproducible)
    r = res.loc[res.replicate == rep].reset_index(drop=True)
    picks = [r.iloc[i] for i in np.random.default_rng(22).choice(len(r), size=N_EX, replace=False)]

    for r_i, p in enumerate(picks):
        ax = fig.add_subplot(gs_B[r_i, c_i], sharey=axs_B[0, c_i] if r_i else None)   # share y within a column
        axs_B[r_i, c_i] = ax
        row = df_all.loc[df_all.geno == p.geno].iloc[0]
        y, sd = row[mean_cols].to_numpy(float), row[std_cols].to_numpy(float)

        # Hill fit (free N): reuse the stored parameters
        hill_par = (-p.neg_log10Kd, p.A, p.B, p.N)
        # Langmuir fit (N = 1), same bounds / start values / weighting
        try:
            lang_par, _ = scipy.optimize.curve_fit(langmuir_log, x, y, p0=P0[:3], sigma=sd,
                                                   absolute_sigma=True, bounds=(LOWER[:3], UPPER[:3]),
                                                   maxfev=400000)
        except RuntimeError:
            lang_par = None

        ax.errorbar(x, y, yerr=sd, fmt="o", color="k", ms=4, capsize=2)
        if lang_par is not None:
            ax.plot(x_grid, langmuir_log(x_grid, *lang_par), color="tab:blue", lw=1.8,
                    label=f"N=1, -log $K_D$={-lang_par[0]:.2f}, "
                          f"R²={r2(langmuir_log, lang_par, x, y):.2f}")
        ax.plot(x_grid, hill_log(x_grid, *hill_par), color="tab:red", lw=1.8, ls="--",
                label=f"N={p.N:.2f}, -log $K_D$={p.neg_log10Kd:.2f}, "
                      f"R²={r2(hill_log, hill_par, x, y):.2f}")

        # title: mutation list (replicate name above it on the top row)
        ax.set_title(mut_title(row), fontsize=FS_LEGEND, pad=4, fontweight="bold")
        if r_i == 0:
            ax.text(0, 1.28, f"{rep} ({antigen_of[rep]})", transform=ax.transAxes, fontsize=FS_REP,
                    fontweight="bold", ha="left", va="bottom")

        ax.legend(frameon=False, fontsize=FS_LEGEND, loc="upper left",
                  handlelength=1, labelspacing=0.1)

        style(ax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

        if r_i == N_EX - 1:
            ax.set_xlabel(r"$\log_{10}$ [HA] (M)", fontsize=FS_LABEL)
        if c_i == 0:
            ax.set_ylabel("log fluorescence (A.U.)", fontsize=FS_LABEL)

# ---- extend the y axes upward so the legends sit inside the graph, clear of the curves
for c_i in range(len(reps)):
    lo, hi = axs_B[0, c_i].get_ylim()                        # y is shared within the column
    axs_B[0, c_i].set_ylim(lo, hi + HEADROOM * (hi - lo))

header(axs_B[0, 0], "B", "Langmuir (N = 1) vs. Hill (free N) fits, three random variants per antigen (same sequence across replicates)",
       y_pts=95)

fig.savefig("avidity_check_combined_SI.pdf", bbox_inches="tight")
plt.show()