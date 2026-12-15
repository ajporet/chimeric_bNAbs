#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 13:20:35 2026

@author: Alexandra
"""

import sys

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts')
from common_chimera_variables import *   # provides lm_input_mut_order, CR9114_muts, CR6261_muts

# Plot saving settings
mpl.rcParams['svg.fonttype'] = 'none'
mpl.rc('font', family='Arial')
mpl.rcParams['pdf.fonttype'] = 42   # TrueType; keep text as text
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['text.usetex'] = False


#################################### Get data from pymol scripts ####################################
ab_coor_file = "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/analyze_cocrystal_structure/all_epitope_atom_coordinates_2026.txt"
ha_coor_file  = "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/analyze_cocrystal_structure/all_ha_atom_coordinates_2026.txt"

# HA atom coordinates (one "/"-separated row per atom; first line is a header)
with open(ha_coor_file, 'r') as f:
    both_align = f.readlines()
ha_ep_df = pd.DataFrame([x.replace("\n","").split("/") for x in both_align[1:]],
                             columns=["obj_name", "chain","atom_name", "residue", "res_idx",'atom_number','CA_x','CA_y','CA_z', 'bfactor'])
ha_ep_df.loc[ha_ep_df.obj_name=='ha_mol_ref','obj_name'] = 'ha_mol_4FQI'   # reference HA is the 4FQI HA
ha_ep_df= ha_ep_df.drop_duplicates()

ha_ep_df["res_idx"] = ha_ep_df["res_idx"].astype(int)
ha_ep_df[["CA_x", "CA_y", "CA_z", "bfactor"]] = (
    ha_ep_df[["CA_x", "CA_y", "CA_z", "bfactor"]].astype(float)
)

# Antibody atom coordinates (same format)
with open(ab_coor_file, 'r') as f:
    both_align = f.readlines()
ab_ep_df = pd.DataFrame([x.replace("\n","").split("/") for x in both_align[1:]],
                             columns=["obj_name", "chain","atom_name", "residue", "res_idx",'atom_number','CA_x','CA_y','CA_z', 'bfactor'],
                             )
ab_ep_df.loc[ab_ep_df.obj_name=='heavy_ref','obj_name'] = 'heavy_4FQI'   # reference heavy chain is the 4FQI heavy chain
ab_ep_df= ab_ep_df.drop_duplicates()

ab_ep_df["res_idx"] = ab_ep_df["res_idx"].astype(int)
ab_ep_df[["CA_x", "CA_y", "CA_z", "bfactor"]] = (
    ab_ep_df[["CA_x", "CA_y", "CA_z", "bfactor"]].astype(float)
)

#################################### Get tobit model ####################################

all_model_betas = pd.read_csv("/Users/Alexandra/Desktop/Github/chimeric_bNAbs/run_tobit_model/all_model_betas.csv")
all_model_betas['order']  = all_model_betas.beta_SNV.str.count("_")+1   # interaction order (1 = single SNV)

coef_dct = {}
for model in all_model_betas.antigen.unique():
    tmp_df = all_model_betas.loc[all_model_betas.antigen==model]
    coef_dct[model] = dict(zip(tmp_df['beta_SNV'], tmp_df['beta_val']))

################################ Now aggregate all metrics into a table ###################################

# Mutation name -> residue index in the structure files
mutation_to_raw_pos = {
    "T29P": 28, "F30S": 29,
    "S35R": 30, "S35N": 30,
    "S36N": 31,
    "I57S": 52,
    "T64S": 57,
    "A65T": 58,
    "N66K": 59, "N66A": 59,
    "K82D": 74, "K82I": 74,
    "S83F": 75,
    "S85G": 77, "S85N": 77,
    "A87V": 79,
}

# Heavy-chain atoms from the CR9114 (4FQI) and CR6261 (3GBM) structures
ab_locas_metadata = ab_ep_df.copy()

compare_h5 = ab_locas_metadata.loc[
    ab_locas_metadata["obj_name"].isin(["heavy_4FQI", "heavy_3GBM"]) & (ab_locas_metadata.chain=='H')
].copy().drop_duplicates()


def min_dist_to_set(point, others):
    """Return minimum Euclidean distance from a single 3D point to a set of 3D points."""
    point = np.asarray(point, dtype=float)    # shape (3,)
    diffs = others - point                    # shape (N_ant, 3)
    dists = np.linalg.norm(diffs, axis=1)     # shape (N_ant,)
    return dists.min()

def max_dist_to_set(point, others):
    """Return maximum Euclidean distance from a single 3D point to a set of 3D points."""
    point = np.asarray(point, dtype=float)    # shape (3,)
    diffs = others - point                    # shape (N_ant, 3)
    dists = np.linalg.norm(diffs, axis=1)     # shape (N_ant,)
    return dists.max()


def get_ac_delta(beta_snv, atom_spec= "CA"):
    """Structural difference at an SNV's residue between the CR9114 and CR6261 structures.
    atom_spec='all': max distance between any atom pair; otherwise: distance between the named atoms (e.g. CA)."""
    if type(beta_snv)==int:
        snv_idx= beta_snv
    elif type(beta_snv)==str:
        snv_idx=mutation_to_raw_pos[beta_snv]
    else:
        return('error')

    if atom_spec=='all':
        coords_1 = compare_h5.loc[
            (compare_h5["res_idx"] == snv_idx)
            & (compare_h5["obj_name"] == "heavy_4FQI"),
            ["CA_x", "CA_y", "CA_z"],
        ].to_numpy()

        coords_2 = compare_h5.loc[
            (compare_h5["res_idx"] == snv_idx)
            & (compare_h5["obj_name"] == "heavy_3GBM") ,
            ["CA_x", "CA_y", "CA_z"],
        ].to_numpy()
        return max(max_dist_to_set(coord, coords_2) for coord in coords_1)

    else:
        coords_1 = compare_h5.loc[
            (compare_h5["res_idx"] == snv_idx)
            & (compare_h5["obj_name"] == "heavy_4FQI")
            & (compare_h5.atom_name==atom_spec),
            ["CA_x", "CA_y", "CA_z"],
        ].to_numpy()

        coords_2 = compare_h5.loc[
            (compare_h5["res_idx"] == snv_idx)
            & (compare_h5["obj_name"] == "heavy_3GBM")
            & (compare_h5.atom_name==atom_spec),
            ["CA_x", "CA_y", "CA_z"],
        ].to_numpy()
        return(np.linalg.norm(np.abs(coords_1 - coords_2) ))


def get_min_distance_to_cdr3(beta_snv, cdr3_ori):
    """Minimum distance from an SNV's residue to the CDR3 (residues 97-110) of the model's CDR3 origin."""
    if "_" in beta_snv:
        lst_snv = beta_snv.split("_")
    else:
        lst_snv = [beta_snv]

    if "CR9114" in cdr3_ori:
        cdr3_species = "heavy_4FQI"
    elif "CR6261" in cdr3_ori:
        cdr3_species = "heavy_3GBM"
    else:
        return('error')

    cdr3_coords =  compare_h5.loc[
        ((compare_h5["res_idx"]<=110) & (compare_h5["res_idx"]>=97))
        & (compare_h5["obj_name"] == cdr3_species),
        ["CA_x", "CA_y", "CA_z"]]

    for snv_i in lst_snv:

        # Use the structure the SNV came from; S83F and A65T use the CDR3's own structure
        if snv_i in CR9114_muts:
            ref_struct1 = "heavy_4FQI"
        elif snv_i in CR6261_muts:
            ref_struct1 = "heavy_3GBM"
        elif ("S83F" in snv_i) | ("A65T" in snv_i) :
            ref_struct1 = cdr3_species
        else:
            return("error")

        snv_idx = mutation_to_raw_pos[snv_i]

        coords_2 = compare_h5.loc[
            (compare_h5["res_idx"] == snv_idx)
            & (compare_h5["obj_name"] == ref_struct1),
            ["CA_x", "CA_y", "CA_z"],
        ].to_numpy()

    if coords_2.size == 0 or cdr3_coords.size == 0:
        return np.nan

    return min(min_dist_to_set(coord, cdr3_coords) for coord in coords_2)


def get_min_distance_to_HA(beta_snv, cdr3_ori, ab_df, HA_df):
    """Minimum distance from each SNV's residue to the HA bound by the model's CDR3 origin.
    Returns a single value for one SNV, or a list for several."""
    if "_" in beta_snv:
        lst_snv = beta_snv.split("_")
    else:
        lst_snv = [beta_snv]

    if "CR9114" in cdr3_ori:
        cdr3_species = "heavy_4FQI"
        ha_species = "ha_mol_4FQI"

    elif "CR6261" in cdr3_ori:
        cdr3_species = "heavy_3GBM"
        ha_species = "ha_mol_3GBM"

    else:
        return('error')

    ha_coords =  HA_df.loc[(HA_df["obj_name"] == ha_species),
        ["CA_x", "CA_y", "CA_z"]]

    final_distances = []
    for snv_i in lst_snv:

        if snv_i in CR9114_muts:
            ref_struct1 = "heavy_4FQI"
        elif snv_i in CR6261_muts:
            ref_struct1 = "heavy_3GBM"
        elif ("S83F" in snv_i) | ("A65T" in snv_i) :
            ref_struct1 = cdr3_species
        else:
            return("error")

        snv_idx = mutation_to_raw_pos[snv_i]

        coords_2 = ab_df.loc[
            (ab_df["res_idx"] == snv_idx)
            & (ab_df["obj_name"] == ref_struct1),
            ["CA_x", "CA_y", "CA_z"],
        ].to_numpy()

        if coords_2.size == 0 or ha_coords.size == 0:
            final_distances.append( np.nan)
        else:
            min_dist = min(min_dist_to_set(coord, ha_coords) for coord in coords_2)
            final_distances.append(min_dist)

    if len(final_distances)==1:
        return(final_distances[0])
    else:
        return(final_distances)


def native_mut(snv, model):
    """0 = native to CR9114 model, 1 = native to CR6261 model, 2 = from the other antibody (chimeric)."""
    if ("CR9114" in model) and (snv in CR9114_muts + ["S83F", "A65T"]):
        return(0)
    if ("CR6261" in model) and (snv in CR6261_muts + ["S83F", "A65T"]):
        return(1)
    else:
        return(2)

# One row per single-SNV coefficient, annotated with structural metrics
first_order_terms = all_model_betas.loc[(all_model_betas["order"] == 1) & (all_model_betas.beta_SNV !='intercept')].copy()
first_order_terms['ca_diff'] = first_order_terms.apply(lambda x:get_ac_delta( x.beta_SNV, atom_spec= "CA"), axis=1)
first_order_terms['max_diff'] = first_order_terms.apply(lambda x:get_ac_delta( x.beta_SNV, atom_spec= 'all'), axis=1)
first_order_terms['CDR3'] = first_order_terms.antigen.str.contains("CR6261")   # True = CR6261 CDR3, False = CR9114 CDR3
first_order_terms['HA'] = first_order_terms.antigen.apply(lambda x: x.split("_")[0])
first_order_terms['dist_to_CDR3'] = first_order_terms.apply(lambda x:get_min_distance_to_cdr3( x.beta_SNV, x.antigen), axis=1)
first_order_terms['mut_ori'] = first_order_terms.apply(lambda x:native_mut( x.beta_SNV, x.antigen), axis=1)
first_order_terms['chimera'] = first_order_terms.mut_ori==2

first_order_terms['min_dist_to_ha']  =first_order_terms.apply(lambda x:get_min_distance_to_HA( x.beta_SNV, x.antigen,compare_h5 ,ha_ep_df), axis=1)

# Readable labels for the legend (False -> 'native', True -> 'chimeric')
first_order_terms['SNV origin'] = np.where(first_order_terms.chimera, 'chimeric', 'native')
origin_palette = {'native': '#377eb8', 'chimeric': '#e41a1c'}   # blue = native, red = chimeric


####################################################################################
# Shared layout for the two beta-vs-distance figures
# (one function builds both, so page size, axes position and limits are identical;
#  legends are saved as separate PDFs)
####################################################################################

# Make sure no automatic layout (e.g. from chimera.mplstyle or an earlier cell) fights the fixed margins
mpl.rcParams['figure.autolayout'] = False
mpl.rcParams['figure.constrained_layout.use'] = False

# Same data and same axis limits for both figures
plot_df = first_order_terms.loc[first_order_terms.antigen!="H3_CR9114"]

def padded_limits(series, pad=0.05):
    lo, hi = series.min(), series.max()
    return lo - pad*(hi-lo), hi + pad*(hi-lo)

xlim_cdr3 = padded_limits(plot_df['dist_to_CDR3'])
xlim_ha = padded_limits(plot_df['min_dist_to_ha'])
ylim_beta = padded_limits(plot_df['beta_val'])

fontsize = 8
labelpadding = 1
fig_size = (3.2, 3.4)    # same page size for both PDFs
axes_margins = dict(left=0.20, right=0.96, top=0.97, bottom=0.13, hspace=0.5)   # fixed axes position


def make_beta_distance_figure(hue_col, palette, hue_order, savename, legend_savename,
                              legend_figsize=(1.6, 2.2), legend_ncol=1, legend_fontsize=6):
    """Top panel: beta vs distance to CDR3. Bottom panel: beta vs distance to HA.
    Only the hue (point coloring) changes between calls. The legend is saved separately."""
    fig, axes = plt.subplots(2, 1, figsize=fig_size, dpi=300)
    fig.subplots_adjust(**axes_margins)

    panels = [
        (axes[0], 'dist_to_CDR3',    "distance to nearest HCDR3 atom (Å)", xlim_cdr3),
        (axes[1], 'min_dist_to_ha',  "distance to nearest HA atom (Å)",   xlim_ha),
    ]
    for ax, xcol, xlabel, xlim in panels:
        ax.axhline(y=0, c='k', zorder=-10)
        sns.scatterplot(data=plot_df,
                        x=xcol,
                        y='beta_val',
                        hue=hue_col,
                        hue_order=hue_order,
                        palette=palette,
                        style='antigen',
                        ax=ax,
                        linewidth=.3,
                        edgecolor='k',
                        s=30,
                        legend=(ax is axes[0]))   # legend contents are taken from the top panel only
        ax.set_xlabel(xlabel, fontsize=fontsize, labelpad=labelpadding)
        ax.set_ylabel(r"$\beta$ (-logKd)", fontsize=fontsize, labelpad=labelpadding)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim_beta)

        # Spine/tick styling
        plt.setp(ax.spines.values(), linewidth=1)
        ax.tick_params(which="both", width=1, labelsize=fontsize)

    # Pull the legend entries out of the plot (blank handles are seaborn's group headings)
    leg = axes[0].get_legend()
    handles = list(getattr(leg, 'legend_handles', None) or leg.legendHandles)   # attribute name depends on matplotlib version
    labels = [t.get_text() for t in leg.get_texts()]
    leg.remove()

    # Main figure: fixed page size, no bbox_inches='tight' (that would crop each PDF differently)
    fig.savefig(savename, transparent=True)

    # Separate legend figure
    fig_leg = plt.figure(figsize=legend_figsize, dpi=300)
    fig_leg.legend(handles, labels, loc='center', frameon=False,
                   fontsize=legend_fontsize, ncol=legend_ncol)
    fig_leg.savefig(legend_savename, transparent=True, bbox_inches='tight')   # tight is fine here; it's its own file
    return fig, fig_leg


# Figure 2: colored by chimeric vs. native SNV
fig2, fig2_leg = make_beta_distance_figure(
    hue_col='SNV origin',
    palette=origin_palette,
    hue_order=['native', 'chimeric'],
    savename='beta_vs_distance_chimeric_vs_native_SI.pdf',
    legend_savename='legend_beta_vs_distance_chimeric_vs_native_SI.pdf',
    legend_figsize=(1.6, 1.6),
)

# Figure 3: colored by individual SNV (two legend columns because of the 16 SNVs)
fig3, fig3_leg = make_beta_distance_figure(
    hue_col='beta_SNV',
    palette='Spectral',
    hue_order=list(lm_input_mut_order),
    savename='beta_vs_distance_by_snv_SI.pdf',
    legend_savename='legend_beta_vs_distance_by_snv_SI.pdf',
    legend_figsize=(2.6, 3.0),
    legend_ncol=2,
    legend_fontsize=5,
)

plt.show()

####################################################################################
# Pair CR9114-CDR3 and CR6261-CDR3 coefficients for the same SNV and HA
####################################################################################

cr9114_terms = first_order_terms.loc[first_order_terms.CDR3==0]
cr6261_terms = first_order_terms.loc[first_order_terms.CDR3==1]

merged_df = pd.merge(
    cr9114_terms,
    cr6261_terms,
    on=['beta_SNV','HA'],
    how="inner",
    suffixes=("_cr9114", "_cr6261"),
)