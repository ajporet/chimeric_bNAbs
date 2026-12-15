#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Converts fitted mutation-model coefficients (0/1 basis) into statistical
epistasis coefficients (-1 1 basis), for the full chimera set and for
CR9114- and CR6261-specific subsets.

Created on Tue Jul  7 16:49:15 2026
@author: Alexandra
"""

from __future__ import annotations

import itertools
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Hard-coded inputs / outputs
# ----------------------------------------------------------------------------
SCRIPTS_DIR = Path("/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts")
ANNOTATED_TSV = SCRIPTS_DIR / "chimera_annotated_data.tsv"
MODEL_BETAS_CSV = Path(
    "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/run_tobit_model/all_model_betas.csv"
)
REFERENCE_STAT_TXT = Path("/Users/Alexandra/Downloads/H1_5order_stat.txt")
OUTPUT_DIR = Path(".")  # the original script wrote to the working directory

LOAD_ANNOTATED_DATA = True    # loaded and cleaned as before; not used by the conversion
LOAD_REFERENCE_STAT = True    # optional comparison file; skipped if it doesn't exist
VERIFY = True                 # check that the coefficients reproduce every predicted Kd
SAVE_DIAGNOSTIC_PLOTS = True
SHOW_PLOTS = False

# ----------------------------------------------------------------------------
# Model definition
# ----------------------------------------------------------------------------
# Each tuple is one sequence position. Two-entry tuples are positions with two
# alternative mutations.
POSITION_GROUPS = (
    ("T29P",), ("F30S",), ("S35N", "S35R"), ("S36N",), ("I57S",), ("T64S",),
    ("A65T",), ("N66K", "N66A"), ("K82I", "K82D"), ("S83F",),
    ("S85N", "S85G"), ("A87V",),
)
# The model's 16 mutation indicators, in the order the fitted terms use.
MODEL_MUTATIONS = tuple(m for group in POSITION_GROUPS for m in group)
MUTATION_INDEX = {m: i for i, m in enumerate(MODEL_MUTATIONS)}
N_BITS = len(MODEL_MUTATIONS)

# Mutations that arose independently in both antibodies: native to both.
PARALLEL_MUTATIONS = frozenset({"S83F", "A65T"})

MODEL_NAMES = ("H1_CR9114", "H9_CR9114", "H1_CR6261", "H9_CR6261")
MAX_ORDER = 5
FONTSIZE = 14
MODEL_COLORS = {
    "H1_CR9114": "#1f77b4", "H9_CR9114": "#aec7e8",
    "H1_CR6261": "#ff7f00", "H9_CR6261": "#fdbf6f",
}
SUBSET_TITLES = {
    "full": "full library",
    "CR9114": "data with only CR9114 SNVs",
    "CR6261": "data with only CR6261 SNVs",
}


def configure_plotting() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": FONTSIZE,
        "axes.linewidth": 0.8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,   # TrueType; keep text as text
        "ps.fonttype": 42,
        "text.usetex": False,
    })


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_native_mutations() -> tuple[set[str], set[str]]:
    """
    Mutations kept for each antibody's subset, taken from the hard-coded lists
    in common_chimera_variables. Parallel mutations (S83F, A65T) are added to
    both. Returns (cr6261, cr9114).
    """
    sys.path.append(str(SCRIPTS_DIR))
    from common_chimera_variables import CR6261_muts, CR9114_muts

    cr6261 = {str(m) for m in CR6261_muts} | PARALLEL_MUTATIONS
    cr9114 = {str(m) for m in CR9114_muts} | PARALLEL_MUTATIONS
    return cr6261, cr9114


def load_annotated_data(path: Path) -> pd.DataFrame:
    """Load, shuffle (fixed seed), filter, and clip the annotated chimera data."""
    data = pd.read_csv(
        path, sep="\t", dtype={"geno": str, "lm_name": str}
    ).sample(frac=1, random_state=83030).reset_index(drop=True)

    data = data.loc[data["reliable_data_H1"] & data["reliable_data_H9"]].copy()
    data.loc[data["low_Kd_H1"] == 1, "kd_mean_chimera_H1"] = 7
    data.loc[data["low_Kd_H9"] == 1, "kd_mean_chimera_H9"] = 7
    return data


def load_model_terms(path: Path, model_names) -> dict[str, dict[str, float]]:
    """Return {model: {term_name: coefficient}} from the Tobit model output."""
    betas = pd.read_csv(path, usecols=["antigen", "beta_SNV", "beta_val"])
    terms = {
        model: dict(zip(group["beta_SNV"], group["beta_val"]))
        for model, group in betas.groupby("antigen", sort=False)
    }
    missing = [m for m in model_names if m not in terms]
    if missing:
        raise KeyError(f"Models missing from {path}: {missing}")
    return {m: terms[m] for m in model_names}


def load_reference_variance(path: Path, max_order: int) -> pd.Series | None:
    """Sum of squared coefficients by order from the external reference file."""
    if not path.exists():
        print(f"Reference file not found, skipping: {path}")
        return None
    ref = pd.read_csv(path, sep="\t", skiprows=4, header=None)
    order = ref[0].astype(str).str.count(",") + 1
    return (
        (ref[1] ** 2).groupby(order).sum()
        .reindex(range(1, max_order + 1), fill_value=0.0)
        .rename_axis("order")
        .rename("reference_variance")
    )


# ----------------------------------------------------------------------------
# Predictions for every genotype (via a 16-bit "zeta transform")
# ----------------------------------------------------------------------------
def _term_to_flat_index(term: str) -> tuple[int, int]:
    """Map 'A_B_C' to (index into the 2**16 genotype cube, order)."""
    if term == "intercept":
        return 0, 0
    parts = term.split("_")
    flat = 0
    for mutation in parts:
        try:
            bit = MUTATION_INDEX[mutation]
        except KeyError:
            raise KeyError(f"Unknown mutation {mutation!r} in term {term!r}") from None
        flat |= 1 << (N_BITS - 1 - bit)
    return flat, len(parts)


def _flat_index_to_term(flat: int) -> str:
    parts = [MODEL_MUTATIONS[b] for b in range(N_BITS) if (flat >> (N_BITS - 1 - b)) & 1]
    return "_".join(parts) or "intercept"


def _expected_term_mask(max_order: int) -> np.ndarray:
    """Boolean mask over the 2**16 subsets: terms the model must contain."""
    ids = np.arange(1 << N_BITS)
    bits = (ids[:, None] >> np.arange(N_BITS - 1, -1, -1)) & 1
    ok = bits.sum(axis=1) <= max_order
    for group in POSITION_GROUPS:
        if len(group) == 2:  # the two alternatives never co-occur
            a, b = (MUTATION_INDEX[m] for m in group)
            ok &= ~((bits[:, a] == 1) & (bits[:, b] == 1))
    return ok


def build_prediction_cube(model_terms, model_names, max_order: int) -> np.ndarray:
    """
    Predicted value for every 16-bit genotype and model.

    The prediction for genotype g is the sum of all model terms whose mutations
    are a subset of g. Placing each term at its subset index and taking a
    cumulative sum along every bit axis gives all predictions at once.

    Returns an array of shape (2,)*16 + (n_models,).
    """
    n_genotypes = 1 << N_BITS
    expected = _expected_term_mask(max_order)
    cube = np.zeros((n_genotypes, len(model_names)))

    for k, model in enumerate(model_names):
        filled = np.zeros(n_genotypes, dtype=bool)
        for term, value in model_terms[model].items():
            flat, order = _term_to_flat_index(term)
            if order > max_order:
                continue
            cube[flat, k] = value
            filled[flat] = True

        missing = np.flatnonzero(expected & ~filled)
        if missing.size:
            examples = [_flat_index_to_term(i) for i in missing[:5]]
            raise KeyError(
                f"{model}: {missing.size} required terms missing, e.g. {examples}"
            )

    cube = cube.reshape((2,) * N_BITS + (len(model_names),))
    for axis in range(N_BITS):
        cube = np.cumsum(cube, axis=axis)
    return cube


# ----------------------------------------------------------------------------
# Position layouts ("options") for the full set and subsets
# ----------------------------------------------------------------------------
# options[p][s] is the tuple of mutations present when position p is in state s.
# State 0 is always wild type: ().
def make_options(keep: set[str] | None = None) -> list[list[tuple[str, ...]]]:
    """
    Build the position layout using only the mutations in `keep` (all of them
    if keep is None). Positions with no kept mutation are dropped.
    """
    options = []
    for group in POSITION_GROUPS:
        alleles = [m for m in group if keep is None or m in keep]
        if alleles:
            options.append([()] + [(m,) for m in alleles])
    return options


def reduce_to_positions(cube: np.ndarray, options) -> np.ndarray:
    """
    Pull predictions for every genotype in the product of `options` out of the
    16-bit cube. Result shape: (n_states_pos0, ..., n_states_posN, n_models).
    """
    n_pos = len(options)
    index = []
    for mutation in MODEL_MUTATIONS:
        lookup = np.zeros((1,) * n_pos, dtype=int)  # default: bit always 0
        for p, opts in enumerate(options):
            if any(mutation in o for o in opts):
                shape = [1] * n_pos
                shape[p] = len(opts)
                lookup = np.array([int(mutation in o) for o in opts]).reshape(shape)
                break
        index.append(lookup)
    return cube[tuple(index)]


# ----------------------------------------------------------------------------
# Contrast-basis conversion
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Coefficients:
    names: list[str]
    mutations: list[tuple[str, ...]]
    states: np.ndarray        # (n_coef, n_positions) state index per position
    orders: np.ndarray        # (n_coef,)
    values: np.ndarray        # (n_coef, n_models)
    model_names: tuple[str, ...]

    def column(self, model: str) -> np.ndarray:
        return self.values[:, self.model_names.index(model)]

    def to_dict(self) -> dict[str, dict[str, float]]:
        """{coefficient_name: {model: value}} (the original pickle format)."""
        return {
            name: dict(zip(self.model_names, row))
            for name, row in zip(self.names, self.values.tolist())
        }


def _contrast_matrix(n: int) -> np.ndarray:
    """
    Per-position transform from genotype states to coefficient states.
    Row 0 (wild-type coefficient) averages over states. Row s>0 is
    value(state s) - value(wild type).
    """
    t = np.zeros((n, n))
    t[0, :] = 1.0 / n
    for s in range(1, n):
        t[s, 0] = -1.0
        t[s, s] = 1.0
    return t


def to_contrast_basis(predictions, options, model_names, max_order) -> Coefficients:
    """
    The full transform is a Kronecker product of per-position matrices, so we
    apply one small matrix per axis instead of building the huge matrix.
    This is recomputed from scratch for each subset, because the basis depends
    on the genotype space.
    """
    n_states = [len(o) for o in options]
    coefs = predictions
    for axis, n in enumerate(n_states):
        coefs = np.moveaxis(
            np.tensordot(_contrast_matrix(n), coefs, axes=([1], [axis])), 0, axis
        )

    orders = (np.indices(n_states) > 0).sum(axis=0)
    keep = np.argwhere(orders <= max_order)      # lexicographic = sorted strings
    selector = tuple(keep.T)

    mutations = [
        tuple(m for p, s in enumerate(row) if s for m in options[p][s])
        for row in keep.tolist()
    ]
    return Coefficients(
        names=["_".join(t) or "intercept" for t in mutations],
        mutations=mutations,
        states=keep,
        orders=orders[selector],
        values=coefs[selector],
        model_names=tuple(model_names),
    )


# ----------------------------------------------------------------------------
# Verification: do the converted coefficients reproduce the predicted Kd?
# ----------------------------------------------------------------------------
def _reconstruct_predictions(coefs: Coefficients, n_states) -> np.ndarray:
    """
    Invert the contrast transform using only the stored coefficients.

    The stored coefficients stop at max_order, so everything above it is
    treated as zero. A mismatch therefore also flags any information lost by
    that cutoff. Per position, with c0 = mean over states and c_s = y_s - y_0:
        y_0 = c0 - sum_{s>0} c_s / n,    y_s = c_s + y_0
    """
    grid = np.zeros(tuple(n_states) + (len(coefs.model_names),))
    grid[tuple(coefs.states.T)] = coefs.values

    for axis, n in enumerate(n_states):
        c = np.moveaxis(grid, axis, 0)
        y0 = c[0] - c[1:].sum(axis=0) / n
        y = c + y0
        y[0] = y0
        grid = np.moveaxis(y, 0, axis)
    return grid


def _direct_predictions(options, model_terms, model_names, max_order) -> np.ndarray:
    """
    Predicted Kd of every genotype in the layout, computed straight from the
    original 0/1-basis model terms (same logic as the original
    get_predicted_kd). Genotypes are visited in a fixed order.
    """
    n_states = [len(o) for o in options]
    out = np.empty(tuple(n_states) + (len(model_names),))

    for state in itertools.product(*(range(n) for n in n_states)):
        present = sorted(
            (m for p, s in enumerate(state) for m in options[p][s]),
            key=MUTATION_INDEX.__getitem__,
        )
        term_names = ["intercept"] + [
            "_".join(combo)
            for order in range(1, min(len(present), max_order) + 1)
            for combo in itertools.combinations(present, order)
        ]
        for k, model in enumerate(model_names):
            terms = model_terms[model]
            out[state + (k,)] = sum(terms[t] for t in term_names)
    return out


def _assert_all_close(label, description, got, expected, options, model_names,
                      rtol=1e-8, atol=1e-9) -> float:
    """Raise with the worst offender if any value differs; return max |diff|."""
    error = np.abs(got - expected)
    bad = error > atol + rtol * np.abs(expected)
    if bad.any():
        worst = np.unravel_index(np.argmax(np.where(bad, error, 0.0)), error.shape)
        state, k = worst[:-1], worst[-1]
        mutations = [m for p, s in enumerate(state) for m in options[p][s]]
        raise AssertionError(
            f"{label}: {description} fails for {bad.sum():,} of {bad.size:,} values. "
            f"Worst: model {model_names[k]}, genotype {mutations or 'WT'}, "
            f"expected {expected[worst]:.10g}, got {got[worst]:.10g} "
            f"(|diff|={error[worst]:.3g})"
        )
    return float(error.max())


def verify(label, options, predictions, coefs, model_terms, max_order) -> None:
    """
    Check, for EVERY genotype in the layout and every model, that the Kd
    rebuilt from the converted coefficients matches
      1) `predictions`, the genotype-level values that were converted, and
      2) a direct sum of the original 0/1-basis model terms.
    Fully deterministic; no sampling.
    """
    n_states = [len(o) for o in options]
    model_names = coefs.model_names

    reconstructed = _reconstruct_predictions(coefs, n_states)
    diff_converted = _assert_all_close(
        label, "coefficients vs. converted predictions",
        reconstructed, predictions, options, model_names,
    )

    direct = _direct_predictions(options, model_terms, model_names, max_order)
    diff_direct = _assert_all_close(
        label, "coefficients vs. original model terms",
        reconstructed, direct, options, model_names,
    )

    print(
        f"  verified {label}: Kd rebuilt from coefficients matches for all "
        f"{int(np.prod(n_states)):,} genotypes x {len(model_names)} models "
        f"(max |diff| {diff_converted:.2e} vs. converted predictions, "
        f"{diff_direct:.2e} vs. original model terms)"
    )


# ----------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------
def contains_any(coefs: Coefficients, mutation_set: set[str]) -> np.ndarray:
    return np.fromiter(
        (any(m in mutation_set for m in t) for t in coefs.mutations),
        dtype=bool,
        count=len(coefs.mutations),
    )


def variance_fractions(coefs, cr6261, cr9114, max_order,
                       exclude_non_native: bool = True) -> pd.DataFrame:
    """
    Squared coefficient mass at each order.

    `cr6261` and `cr9114` are the full mutation sets for each antibody,
    including parallel mutations (native to both).

    If exclude_non_native is True, a CR9114 model ignores coefficients
    containing any mutation in cr6261 but not cr9114, and a CR6261 model
    ignores coefficients containing any mutation in cr9114 but not cr6261.
    Parallel mutations are never excluded. Use this for the full set only;
    in the subsets every coefficient is kept.
    """
    non_native_for_9114 = contains_any(coefs, cr6261 - cr9114)
    non_native_for_6261 = contains_any(coefs, cr9114 - cr6261)

    rows = []
    for k, model in enumerate(coefs.model_names):
        use = coefs.orders >= 1
        if exclude_non_native:
            use &= ~(non_native_for_9114 if "CR9114" in model else non_native_for_6261)

        variance = np.bincount(
            coefs.orders[use],
            weights=coefs.values[use, k] ** 2,
            minlength=max_order + 1,
        )[1:max_order + 1]
        total = variance.sum()
        if total == 0:
            print(f"  WARNING: no variance for {model}; nothing to plot")
        fractions = variance / total if total > 0 else np.zeros_like(variance)
        rows.extend(
            {"model": model, "order": order, "variance": v, "fraction": f}
            for order, (v, f) in enumerate(zip(variance, fractions), start=1)
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_variance_fractions(
    fractions: dict[str, pd.DataFrame],
    path: Path,
    model_names=MODEL_NAMES,
    max_order: int = MAX_ORDER,
    subset_titles: dict[str, str] = SUBSET_TITLES,
    colors: dict[str, str] = MODEL_COLORS,
    print_summary: bool = True,
) -> plt.Figure:
    """
    Grouped bar chart of the fraction of variance at each interaction order,
    with one panel per subset.

    `fractions` maps subset label -> DataFrame with columns
    ['model', 'order', 'fraction'], as returned by variance_fractions().
    """
    orders = np.arange(1, max_order + 1)
    bar_w = 0.2
    offsets = (np.arange(len(model_names)) - (len(model_names) - 1) / 2) * bar_w

    fig, axes = plt.subplots(
        1, len(subset_titles), figsize=(17 / 1.25, 4.5 / 1.25), sharey=True
    )
    axes = np.atleast_1d(axes)

    for ax, (subset, title) in zip(axes, subset_titles.items()):
        table = (
            fractions[subset]
            .pivot(index="order", columns="model", values="fraction")
            .reindex(orders)
        )
        for offset, model in zip(offsets, model_names):
            ax.bar(
                orders + offset, table[model].to_numpy(), width=bar_w,
                color=colors[model], label=model.replace("_", " "),
            )
        ax.set_title(title, fontsize=FONTSIZE)
        ax.set_xlabel("interaction order", fontsize=FONTSIZE)
        ax.set_xticks(orders)
        ax.tick_params(labelsize=FONTSIZE - 2)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("fraction of total variance", fontsize=FONTSIZE)
    axes[-1].legend(frameon=False, fontsize=FONTSIZE - 2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")

    if print_summary:
        for subset, title in subset_titles.items():
            table = fractions[subset].pivot(
                index="order", columns="model", values="fraction"
            )
            print(f"\n{title}")
            for model in model_names:
                print(f"  {model}: {np.round(table[model].to_numpy(), 3)}")

    return fig


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> dict:
    start = time.perf_counter()
    configure_plotting()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    merged_data_clean = (
        load_annotated_data(ANNOTATED_TSV) if LOAD_ANNOTATED_DATA else None
    )

    # Mutations kept in each subset (hard-coded lists + parallel mutations).
    cr6261, cr9114 = load_native_mutations()
    print(f"CR9114 subset ({len(cr9114)}): {sorted(cr9114)}")
    print(f"CR6261 subset ({len(cr6261)}): {sorted(cr6261)}")
    print(f"Parallel (in both): {sorted(cr6261 & cr9114)}")

    model_terms = load_model_terms(MODEL_BETAS_CSV, MODEL_NAMES)
    cube = build_prediction_cube(model_terms, MODEL_NAMES, MAX_ORDER)

    layouts = {
        "full": make_options(),
        "CR9114": make_options(cr9114),
        "CR6261": make_options(cr6261),
    }

    coefficients, fractions = {}, {}
    for label, options in layouts.items():
        predictions = reduce_to_positions(cube, options)
        coefs = to_contrast_basis(predictions, options, MODEL_NAMES, MAX_ORDER)
        coefficients[label] = coefs
        # Only the full set mixes CR9114 and CR6261 mutations, so only it needs
        # the non-native filter.
        fractions[label] = variance_fractions(
            coefs, cr6261, cr9114, MAX_ORDER,
            exclude_non_native=(label == "full"),
        )
        print(
            f"{label}: {len(options)} positions, "
            f"{np.prod(predictions.shape[:-1]):,} genotypes, "
            f"{len(coefs.names):,} coefficients"
        )
        if VERIFY:
            verify(label, options, predictions, coefs, model_terms, MAX_ORDER)

    # Pickles: the "full" file keeps the original format {name: {model: value}}.
    pickle_names = {
        "full": "statistical_epistasis_conversions.pkl",
        "CR9114": "statistical_epistasis_conversions_CR9114.pkl",
        "CR6261": "statistical_epistasis_conversions_CR6261.pkl",
    }
    for label, filename in pickle_names.items():
        with open(OUTPUT_DIR / filename, "wb") as file:
            pickle.dump(coefficients[label].to_dict(), file)

    pd.concat(
        [df.assign(subset=label) for label, df in fractions.items()]
    ).to_csv(OUTPUT_DIR / "variance_fractions.csv", index=False)

    reference = (
        load_reference_variance(REFERENCE_STAT_TXT, MAX_ORDER)
        if LOAD_REFERENCE_STAT else None
    )
    if reference is not None:
        reference.to_csv(OUTPUT_DIR / "reference_variance.csv")
        print("Reference variance by order:\n", reference.to_string())

    if SAVE_DIAGNOSTIC_PLOTS:
        plot_variance_fractions(
            fractions, OUTPUT_DIR / "fraction_variance_by_order_SI.pdf"
        )

    print(f"Done in {time.perf_counter() - start:.1f}s")

    if SHOW_PLOTS:
        plt.show()

    return {
        "merged_data_clean": merged_data_clean,
        "coefficients": coefficients,
        "variance_fractions": fractions,
        "reference_variance": reference,
    }


if __name__ == "__main__":
    results = main()