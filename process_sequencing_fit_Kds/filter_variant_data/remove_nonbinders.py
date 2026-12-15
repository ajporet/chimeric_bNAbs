#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 14 13:52:46 2026

@author: Alexandra
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import scipy.optimize
from compute_pcov_funcs import *

from matplotlib.lines import Line2D   # add to your imports


plt.style.use('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera.mplstyle')

# Get a preset shuffle of data
np.random.seed(414726242)
replicates = ['nu', 'kappa', 'mu', 'lambda', 'sigma', 'pi']
shuffle_per_replicate = {}
for r in range(0,6):
    rep = replicates[r]
    shuffle_np = np.arange(41472)
    np.random.shuffle(shuffle_np)
    shuffle_per_replicate[rep] = shuffle_np

# reorder for plotting - in the past tho this was the order used 
# during randomization so I wanted to keep that steady

sns.set_palette("Set2")


####################################################################################################
############################### Read in raw fluorescence bin data ##################################
####################################################################################################

# Original cluster subfolders
#h1_h3_dir = "/n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/processed_reads/H1H3_Omicron_output"
#h9_dir = "/n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/processed_reads/H9_Omicron_output"

# Local subfolders
h1_h3_dir = "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/process_sequencing_fit_Kds/H1H3_processed_reads"
h9_dir = "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/process_sequencing_fit_Kds/H9_processed_reads"

fluor_data_h9  = pd.read_csv(f"{h9_dir}/fluorescence.tsv",sep="\t")
fluor_data_h9 = fluor_data_h9.loc[~(fluor_data_h9.concentration=="F")]
fluor_data_h1_h3  = pd.read_csv(f"{h1_h3_dir}/fluorescence.tsv",sep="\t")

fluor_data_h9['conc_num'] = fluor_data_h9.concentration.apply(lambda x: float(x.replace("_",".")))
fluor_data_h1_h3['conc_num'] = fluor_data_h1_h3.concentration.apply(lambda x: float(x.replace("_",".")))

highest_mean_b1 = {}
lowest_mean_b1 = {}
mean_b1_diff = {}
b1_concs = {}

for rep in replicates:
    if rep in fluor_data_h1_h3.replicate.to_list():
        mean_cols = fluor_data_h1_h3.loc[fluor_data_h1_h3.replicate==rep]
    elif rep in fluor_data_h9.replicate.to_list():
        mean_cols = fluor_data_h9.loc[fluor_data_h9.replicate==rep]
        
    mean_cols = mean_cols.loc[mean_cols.bin==1]
    highest_mean_b1[rep] = mean_cols.mean_log10_PEs.max()
    lowest_mean_b1[rep] = mean_cols.mean_log10_PEs.min()

for rep in replicates:
    mean_b1_diff[rep] = 10**highest_mean_b1[rep]-10**lowest_mean_b1[rep]

b1_mean_pe = {}
for rep in replicates:
    if rep in fluor_data_h1_h3.replicate.to_list():
        mean_cols = fluor_data_h1_h3.loc[fluor_data_h1_h3.replicate==rep]
    elif rep in fluor_data_h9.replicate.to_list():
        mean_cols = fluor_data_h9.loc[fluor_data_h9.replicate==rep]
    mean_cols = mean_cols.loc[mean_cols.bin==1]
    
    conc_nums = mean_cols.conc_num.to_numpy()
    sort_conc_nums = np.argsort(conc_nums)
    b1_mean_pe[rep] = [conc_nums[sort_conc_nums],
                       mean_cols.mean_log10_PEs.to_numpy()[sort_conc_nums],
                       mean_cols.std_log10_PEs.to_numpy()[sort_conc_nums]]
        


####################################################################################################
################################## Load in KD fits ##################################################
####################################################################################################



kd_fits_with_cov = {}

for rep in replicates:
    tmp_df = pd.read_csv(f"Kds_chimera_with_pcov/Kds_chimera_with_pcov_{rep}.tsv", sep="\t",dtype = {0:str})
    kd_fits_with_cov[rep] = tmp_df
    
    
conc_per_rep = {}
conc_cols_rep = {}
for rep in replicates:
    tmp_df = kd_fits_with_cov[rep]
    conc_c = [x for x in tmp_df if "mean_PE" in x]
    conc_cols_rep[rep] = list(conc_c)
    conc_per_rep[rep] = [float(x.replace("mean_PE_","")) for x in conc_c]

################################################################################
# Manually make a rough cutoff for A value based on the bimodality of the "A"
# value histogram 
################################################################################


f, ax = plt.subplots(nrows=2, ncols=3,dpi=200,figsize=(12,8))
axes = ax.flatten()

rep_ax_order = {'nu':3, 'kappa':1, 'mu':0, 'lambda':4, 'sigma':2, 'pi':5}


bimodality_slash = {'nu':10**2.8, 
                    'kappa':10**2.7, 
                    'sigma':10**2.8, 
                    'mu':10**3.2, 
                    'lambda':10**2.7, 
                    'pi':10**2.8}

bimodality_slash_max = {'nu':10**5, 
                    'kappa':10**5, 
                    'sigma':10**3.8, 
                    'mu':10**5, 
                    'lambda':10**5, 
                    'pi':10**3.8}


for i in range(0,6):
    rep = replicates[i]
    tmp_df =  kd_fits_with_cov[rep]
    max_val = 10**tmp_df[conc_cols_rep[rep]].max(axis=1)
    min_val = 10**tmp_df[conc_cols_rep[rep]].min(axis=1)

    ax = axes[rep_ax_order[rep]]
    #sns.histplot(max_val-min_val, ax=ax,log_scale=(True,False))
    sns.histplot(tmp_df.A_8, 
                 ax=ax,log_scale=(True,False),
                 bins=60,
                 element='step',
                 color='black',
                 alpha=.3)

    ax.axvline(x=bimodality_slash[rep],c='r')
    ax.axvline(x=bimodality_slash_max[rep],c='r')

    ax.set_xticks([10**2,10**3,10**4])
    ax.set_xlim([10**1.5,10**4.5])
    ax.set_title(f"replicate {rep}")
    ax.set_xlabel("A value")
    
from matplotlib.lines import Line2D   # add to your imports
from matplotlib.patches import Patch

plt.suptitle("A value distributions per replicate")

legend_handles = [
    Patch(facecolor='black', edgecolor='black', alpha=.3,
          label="Distribution of fit $A$ values"),
    Line2D([0], [0], color='r', lw=1.5,
           label="$A$ filter cutoffs (lower and [H3] upper)"),
]

# One shared legend centered below the panels
f.legend(handles=legend_handles,
         loc='lower center',
         ncol=2,
         frameon=False,
         bbox_to_anchor=(0.5, 0.0))

plt.tight_layout(rect=[0, 0.05, 1, 1])   # leave a strip at the bottom for the legend
plt.savefig("filtering_figures/A_histogram_graphs.pdf", format="pdf",
            bbox_inches="tight")
########################################################################################
#### Show a graph of fluorescence cutves colored by filtering stats  ###################
########################################################################################

f, axi = plt.subplots(nrows=2, ncols=3,dpi=190,figsize=(12,8))
axes = axi.flatten()
replicates = ['nu', 'kappa','sigma','mu','lambda','pi']
for jj in range(0,6):
    ax = axes[jj]
    rep = replicates[jj]
    tmp_df = kd_fits_with_cov[rep].iloc[shuffle_per_replicate[rep]].reset_index()# random_state for reproducibility

    conc_cols = [x for x in tmp_df.columns if "mean_PE_" in x]
    concs = np.asarray([float(x.replace("mean_PE_", "")) for x in conc_cols])
    
    conc_sort = np.argsort(concs)
    concs = concs[conc_sort]
    conc_cols= np.asarray(conc_cols)[conc_sort]

    idx = np.arange(200)

    for i in idx:
        A = tmp_df.loc[i, 'A_8']
        B = tmp_df.loc[i, 'B_8']
        Kd = tmp_df.loc[i, 'log10Kd_8']

        model_conc = np.logspace(np.min(-1 * concs), np.max(-1 * concs), num=100)
        model_res = sigmoid(np.log10(model_conc), -1 * Kd, A, B)

        #ax.scatter(10 ** (-1 * concs), tmp_df.loc[i, conc_cols],s=2, c='k', label=f"Idx {i}")
        if (tmp_df.loc[i,'A_8']<bimodality_slash[rep]) | (tmp_df.loc[i,'A_8']>bimodality_slash_max[rep]):
            # ax.plot(model_conc, model_res, linestyle='-',c='b',alpha=.5)
            # ax.scatter(10 ** (-1 * concs), tmp_df.loc[i, conc_cols],s=2, c='b')
            ax.plot(10 ** (-1 * concs), tmp_df.loc[i, conc_cols],'-o',c='r',alpha=.2, markersize=2)


        else:
            # ax.plot(model_conc, model_res, linestyle='-',c='r',alpha=.5)
            # ax.scatter(10 ** (-1 * concs), tmp_df.loc[i, conc_cols],s=2, c='r')
            ax.plot(10 ** (-1 * concs), tmp_df.loc[i, conc_cols], '-o',c='b',alpha=.2,markersize=2)

            continue


        ax.set_xscale('log')
        ax.set_title(f'replicate {rep}')
        ax.set_xlabel('concentration')
        ax.set_ylabel('log fluor. (AU)')
        ax.set_ylim([2,4.5])

    b1_means = b1_mean_pe[rep]
    err_col = 'orange'
    ax.errorbar(10**(-1*b1_means[0]), b1_means[1], yerr = b1_means[2],linewidth=3, c=err_col,elinewidth=3)
    ax.scatter(10**(-1*b1_means[0]), b1_means[1], s=10, c=err_col,alpha=.3)


plt.suptitle("Hill curves, colored by 'A' filtering status")

# Legend handles (opaque versions of the plotted styles)
legend_handles = [
    Line2D([0], [0], color='b', marker='o', markersize=4, lw=1.5,
           label="Passes A filter"),
    Line2D([0], [0], color='r', marker='o', markersize=4, lw=1.5,
           label="Fails A filter"),
    Line2D([0], [0], color=err_col, marker='o', markersize=4, lw=3,
           label="Bin 1 mean $\\pm$ SD"),
]

# One shared legend centered below the panels
f.legend(handles=legend_handles,
         loc='lower center',
         ncol=3,
         frameon=False,
         bbox_to_anchor=(0.5, 0.0))

plt.tight_layout(rect=[0, 0.06, 1, 1])   # leave a strip at the bottom for the legend
plt.savefig("filtering_figures/hill_raw_data_colored_by_filter.pdf", format="pdf",
            bbox_inches="tight")


########################################################################################
# Mark those datapoints with a low A value as "A_filt"
# Additionally find points with a passing A value but a KD below the detection threshold
# Create a Kd_filt column to filter out both of these types of points
########################################################################################

bootstap_KD_cutoff = {'nu':7, 
                    'kappa':7, 
                    'sigma':6.5, 
                    'mu':7, 
                    'lambda':7, 
                    'pi':6.5}


for rep in replicates:
    kd_fits_with_cov[rep]['A_filt'] = kd_fits_with_cov[rep]['A_8']>bimodality_slash[rep]
    kd_fits_with_cov[rep]['A_filt_max'] = kd_fits_with_cov[rep]['A_8']<bimodality_slash_max[rep]
    kd_fits_with_cov[rep]['A_filt_both'] = kd_fits_with_cov[rep]['A_filt'] & kd_fits_with_cov[rep]['A_filt_max']
    kd_fits_with_cov[rep]['Kd_filt'] = kd_fits_with_cov[rep]['log10Kd_8']>bootstap_KD_cutoff[rep]

########################################################################################
# Now plot the distribution of A values of variants that pass filtering 
# in one replicate but not the other. 
########################################################################################
antigen_reps = {"H9":['nu','mu'],
 "H1":['kappa','lambda'],
 "H3":['sigma','pi']}

f, ax = plt.subplots(nrows=2, ncols=3, dpi=190, figsize=(12,8))

count = 0

for antigen, pair in antigen_reps.items():
    rep1 = pair[0]
    rep2 = pair[1]
    
    if sum(kd_fits_with_cov[rep1].geno == kd_fits_with_cov[rep2].geno) < kd_fits_with_cov[rep2].shape[0]:
        print("ERROR")
        
    tmp_kd_df_rep1 = kd_fits_with_cov[rep1].loc[kd_fits_with_cov[rep1].A_filt_both==True].merge(kd_fits_with_cov[rep2][['geno', 'A_filt_both']], on='geno', how='left')
    tmp_kd_df_rep2 = kd_fits_with_cov[rep2].loc[kd_fits_with_cov[rep2].A_filt_both==True].merge(kd_fits_with_cov[rep1][['geno', 'A_filt_both']], on='geno', how='left')

    sns.histplot(tmp_kd_df_rep1, 
                 x="A_8", 
                 hue='A_filt_both_y', 
                 ax=ax[0, count], 
                 bins=40, 
                 element="step",
                 log_scale=(True, False),
                 )
    sns.histplot(tmp_kd_df_rep2, 
                 x="A_8", 
                 hue='A_filt_both_y', 
                 ax=ax[1, count], 
                 bins=40, 
                 element="step",
                 log_scale=(True, False),
                 )

    number_A_pass_r1 =sum(kd_fits_with_cov[rep1]['A_filt_both']==1)
    number_A_pass_r2 =sum(kd_fits_with_cov[rep2]['A_filt_both']==1)
   
    
    ax[0, count].set_title(f"replicate {rep1}: {number_A_pass_r1} filter passing samples")
    ax[1, count].set_title(f"replicate {rep2}: {number_A_pass_r2} filter passing samples")

    for a in range(0, 2):
        ax[a, count].set_xlabel("A value (A.U.)")
        #ax[a, count].legend_.set_title(r"$\log_{10} K_D$")   # wrong
        ax[a, count].legend_.set_title("Passes $A$ filter\nin paired replicate")
        ax[a, count].legend_.set_frame_on(False)
        for t, lab in zip(ax[a, count].legend_.get_texts(), ["yes", "no"]):
            t.set_text(lab)



    count += 1

plt.suptitle('Distribution of A values per replicate, colored by "A" filter status')
plt.tight_layout()
plt.savefig("filtering_figures/check_filter_rep_consistency.pdf", format="pdf")


################################################################################################
# Show how I got my KD threshold
################################################################################################

f, ax = plt.subplots(nrows=2, ncols=3, dpi=190, figsize=(12,8))

count = 0

for antigen, pair in antigen_reps.items():
    rep1 = pair[0]
    rep2 = pair[1]
    
    if sum(kd_fits_with_cov[rep1].geno == kd_fits_with_cov[rep2].geno) < kd_fits_with_cov[rep2].shape[0]:
        print("ERROR")
    sns.histplot(kd_fits_with_cov[rep1], 
                 x="log10Kd_8", 
                 hue='A_filt_both', 
                 ax=ax[0, count], 
                 bins=40, 
                 element="step",
                 log_scale=(False, False),
                 )
    sns.histplot(kd_fits_with_cov[rep2], 
                 x="log10Kd_8", 
                 hue='A_filt_both', 
                 ax=ax[1, count], 
                 bins=40, 
                 element="step",
                 log_scale=(False, False),
                 )
    
    line1 = ax[0, count].axvline(bootstap_KD_cutoff[rep1], c='r',
                                 label=rf"$-\log_{{10}} K_D$"+ "\n" + rf"cutoff: {bootstap_KD_cutoff[rep1]}")
    line2 = ax[1, count].axvline(bootstap_KD_cutoff[rep2], c='r',
                                 label=rf"$-\log_{{10}} K_D$" + "\n" + rf"cutoff: {bootstap_KD_cutoff[rep2]}")
    line_to_add = [line1, line2]

    for ii in range(0, 2):
        axa = ax[ii, count]                      # FIXED: row ii, current column
        old_leg = axa.get_legend()
        # legend_handles needs matplotlib >= 3.7; legendHandles is the older name
        handles = list(getattr(old_leg, "legend_handles", None) or old_leg.legendHandles)
        leg_labels = [t.get_text() for t in old_leg.get_texts()]

        handles.append(line_to_add[ii])                  # the axvline artist itself
        leg_labels.append(line_to_add[ii].get_label())   # its label=
        axa.legend(handles, leg_labels, title="Passes A filter",
                    alignment='left',frameon=False) #loc='upper left',

    ticks = np.arange(4, 11, 0.5)
    labels = [f"{t:.1f}" if i % 2 == 0 else "" for i, t in enumerate(ticks)]

    ax[0, count].set_title(f"replicate {rep1}" )
    ax[1, count].set_title(f"replicate {rep2}" )
    # if antigen=="H3":
    #     ax[0, count].set_yscale('log')
    #     ax[1, count].set_yscale('log')



    for a in range(0, 2):
        #ax[a, count].set_xlabel("A value (A.U.)")
        ax[a, count].set_xlabel(r"$-\log_{10} K_D$")         # fix
        #ax[a, count].legend_.set_title("Passes A filter ")
        ax[a, count].legend_.set_title("passes A filter")    # fix


        ax[a, count].set_xticks(ticks)
        ax[a, count].set_xticklabels(labels)
    count += 1
    
f.suptitle(rf'Distribution of $-\log_{{10}} K_D$ values per replicate, colored by "A" filter status')


plt.tight_layout()
plt.savefig("filtering_figures/KD_detection_threshold.pdf", format="pdf")


########################################################################################
# Save a new tsv that has a column that contains a binary regarding filtering  #########
########################################################################################


processed_cleaned_data = {}

def tag(df, rep):
    """Append _rep to every column except geno (and those already ending in _rep)."""
    return df.rename(columns={c: f"{c}_{rep}" for c in df.columns
                              if c != "geno" and not c.endswith(f"_{rep}")})
# Note: code was remade close to publication to add concentration 8 mu column back into the H9 tsv

for antigen, pair in antigen_reps.items():
    rep1 = pair[0]
    rep2 = pair[1]
    
    # A_filt = (kd_fits_with_cov[rep1].A_filt_both==0) | (kd_fits_with_cov[rep2].A_filt_both==0) 
    
    # r2_filt = (kd_fits_with_cov[rep1].r2_8>.8) & (kd_fits_with_cov[rep2].r2_8>.8)
    
    # kd_filt = (kd_fits_with_cov[rep1].Kd_filt==0) | (kd_fits_with_cov[rep2].Kd_filt==0) 
    
    
    kd_fits_with_cov[rep1]['poor_fit'] = (kd_fits_with_cov[rep1].r2_8<.8) 
    kd_fits_with_cov[rep1]['low_kd'] = (kd_fits_with_cov[rep1].A_filt_both==0) | (kd_fits_with_cov[rep1].Kd_filt==0)

    kd_fits_with_cov[rep2]['poor_fit'] = (kd_fits_with_cov[rep2].r2_8<.8) 
    kd_fits_with_cov[rep2]['low_kd'] = (kd_fits_with_cov[rep2].A_filt_both==0)  | (kd_fits_with_cov[rep2].Kd_filt==0)

    kd_fits_with_cov[rep1][f'filter_pass_{rep1}'] = (kd_fits_with_cov[rep1][f'low_kd']==0) & (kd_fits_with_cov[rep1][f'poor_fit']==0)
    kd_fits_with_cov[rep2][f'filter_pass_{rep2}'] = (kd_fits_with_cov[rep2][f'low_kd']==0) & (kd_fits_with_cov[rep2][f'poor_fit']==0)

    #merged_data = pd.merge(kd_fits_with_cov[rep1], kd_fits_with_cov[rep2], how='inner', on='geno',  suffixes=('_' + rep1, '_' + rep2))
    
    
    merged_data = pd.merge(tag(kd_fits_with_cov[rep1], rep1),
                       tag(kd_fits_with_cov[rep2], rep2),
                       how='inner', on='geno')


    merged_data['kd_mean_chimera'] = (merged_data[f"log10Kd_8_{rep1}"] + merged_data[f"log10Kd_8_{rep2}"])/2
    merged_data['good_data'] = merged_data[f'filter_pass_{rep1}'] & merged_data[f'filter_pass_{rep2}']
    merged_data['low_Kd'] = merged_data[f'low_kd_{rep1}'] | merged_data[f'low_kd_{rep2}']

    processed_cleaned_data[antigen]=merged_data
    
    merged_data.to_csv(f"{antigen}_cleaned_data_oct_25.tsv",sep="\t", index=False)
    
    
########################################################################################
# Print filtering stats - thanks to chat for the formatting help #########
########################################################################################


# for antigen, pair in antigen_reps.items():
#     rep1 = pair[0]
#     rep2 = pair[1]

#     A_filt   = (kd_fits_with_cov[rep1].A_filt_both == 0)  | (kd_fits_with_cov[rep2].A_filt_both == 0)
#     r2_filt  = (kd_fits_with_cov[rep1].r2_8 > .8)         & (kd_fits_with_cov[rep2].r2_8 > .8)
#     kd_filt  = (kd_fits_with_cov[rep1].Kd_filt == 0)      | (kd_fits_with_cov[rep2].Kd_filt == 0)

#     # Exclusive filter categories 
#     A_only       = A_filt
#     kd_only      = kd_filt  & ~A_filt              # kd filtered, not already caught by A
#     r2_only      = ~r2_filt & ~A_filt & ~kd_filt   # r2 filtered, not already caught by A or kd

#     total        = len(A_filt)
#     n_pass       = sum(~A_filt & r2_filt & ~kd_filt)

#     print(f"\n{'='*45}")
#     print(f"  Antigen: {antigen}   ({rep1}  x  {rep2})")
#     print(f"{'='*45}")
#     print(f"  Total variants          : {total:>7,}")
#     print(f"  --- Filtered (exclusive categories) ---")
#     print(f"  A filter (nonbinders)                : {sum(A_only):>7,}  ({100*sum(A_only)/total:.1f}%)")
#     print(f"  Kd filter (not nonbinders)       : {sum(kd_only):>7,}  ({100*sum(kd_only)/total:.1f}%)")
#     print(f"  r² filter (not nonbinder or Kd finter)   : {sum(r2_only):>7,}  ({100*sum(r2_only)/total:.1f}%)")
#     print(f"  --- Passing all filters ---")
#     print(f"  Passing                 : {n_pass:>7,}  ({100*n_pass/total:.1f}%)")


def get_replicate_masks(rep):
    """Return filter-failure and r²-pass masks for one replicate."""
    df = kd_fits_with_cov[rep]

    A_fail = df["A_filt_both"].eq(0).fillna(False)
    Kd_fail = df["Kd_filt"].eq(0).fillna(False)
    r2_pass = df["r2_8"].gt(0.8).fillna(False)

    return A_fail, Kd_fail, r2_pass


def print_filter_stats(label, A_fail, Kd_fail, r2_pass):
    """Print exclusive filter counts and return stats for the LaTeX table."""
    total = len(A_fail)

    # Assign each variant to the first filter it fails.
    A_only = A_fail
    Kd_only = ~A_fail & Kd_fail
    r2_only = ~A_fail & ~Kd_fail & ~r2_pass
    passing = ~A_fail & ~Kd_fail & r2_pass

    stats = {"label": label, "total": total}

    for key, mask in {
        "A": A_only,
        "Kd": Kd_only,
        "r2": r2_only,
        "passing": passing,
    }.items():
        count = int(mask.sum())
        pct = 100 * count / total if total else 0
        stats[key] = (count, pct)

    def report(name, key):
        count, pct = stats[key]
        print(f"  {name:<38}: {count:>7,}  ({pct:>5.1f}%)")

    print(f"\n  {label}")
    print(f"  Total variants          : {total:>7,}")
    print("  --- Filtered (exclusive categories) ---")
    report("A filter (nonbinders)", "A")
    report("Kd filter (not already A-filtered)", "Kd")
    report("r² filter (not already A- or Kd-filtered)", "r2")
    print("  --- Passing all filters ---")
    report("Passing", "passing")

    return stats


def print_agreement(name, status1, status2):
    """Print replicate agreement and the full pass/fail breakdown."""
    total = len(status1)

    both_pass = status1 & status2
    both_fail = ~status1 & ~status2
    discordant = status1.ne(status2)
    agree = status1.eq(status2)

    def count_pct(mask):
        count = int(mask.sum())
        pct = 100 * count / total if total else 0
        return count, pct

    result = {
        "criterion": name,
        "total": total,
        "agreement": count_pct(agree),
        "both_pass": count_pct(both_pass),
        "both_fail": count_pct(both_fail),
        "discordant": count_pct(discordant),
    }

    print(f"  {name}")
    print(
        f"    Agreement : {result['agreement'][0]:>7,}/{total:,} "
        f"({result['agreement'][1]:.1f}%)"
    )
    print(
        f"    Both pass : {result['both_pass'][0]:>7,} "
        f"({result['both_pass'][1]:.1f}%)"
    )
    print(
        f"    Both fail : {result['both_fail'][0]:>7,} "
        f"({result['both_fail'][1]:.1f}%)"
    )
    print(
        f"    Discordant: {result['discordant'][0]:>7,} "
        f"({result['discordant'][1]:.1f}%)"
    )

    return result


def latex_escape(text):
    """Escape common special characters for LaTeX text."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(text))


def latex_number(number):
    """Format an integer with LaTeX-safe thousands separators."""
    return f"{number:,}".replace(",", r"{,}")


def latex_count_pct(count_pct):
    """Format a (count, percentage) pair as count (percentage)."""
    count, pct = count_pct
    pct_str = f"{pct:.1f}".replace(".", "{.}")
    return f"{latex_number(count)} ({pct_str}\\%)"


def latex_agreement(agreement, total):
    """Format agreement as count/total (percentage)."""
    count, pct = agreement
    pct_str = f"{pct:.1f}".replace(".", "{.}")
    return (
        f"{latex_number(count)}/{latex_number(total)} "
        f"({pct_str}\\%)"
    )


def make_filtering_latex_table(rows):
    """Create a LaTeX table containing per-replicate filtering results."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Variant filtering results by antigen and replicate. Filter categories are exclusive.}",
        r"\label{tab:variant-filtering}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Antigen & Replicate & Total variants & Removed: no detectable binding & Removed: below $K_d$ threshold & Removed: $r^2$ filter & Filter passing \\",
        r"\midrule",
    ]

    for row in rows:
        lines.append(
            f"{latex_escape(row['antigen'])} & "
            f"{latex_escape(row['label'])} & "
            f"{latex_number(row['total'])} & "
            f"{latex_count_pct(row['A'])} & "
            f"{latex_count_pct(row['Kd'])} & "
            f"{latex_count_pct(row['r2'])} & "
            f"{latex_count_pct(row['passing'])} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def make_agreement_latex_table(rows):
    """Create a LaTeX agreement table with antigen blocks separated by lines."""

    # Map console-friendly metric names to LaTeX labels.
    # Includes both plain-text and math-formatted versions for compatibility.

    latex_metric_labels = {
        "Detectable binding amplitude": r"Detectable binding ($A$)",
        "Kd threshold": r"$K_D > K_{D,\mathrm{threshold}}$",
        "R-squared cutoff": r"$R^2 > 0.8$",
        "Overall pass/fail": r"Overall pass/fail",
    }

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Agreement between replicate filter calls. Counts are reported with percentages of all variants.}",
        r"\label{tab:replicate-agreement}",
        r"\begin{tabular}{lllrrrr}",
        r"\toprule",
        r"Antigen & Replicate pair & Metric & Agreement & Both pass & Both fail & Discordant \\",
        r"\midrule",
    ]

    for antigen_index, row in enumerate(rows):
        antigen = latex_escape(row["antigen"])
        pair = (
            f"{latex_escape(row['rep1'])} "
            r"$\times$ "
            f"{latex_escape(row['rep2'])}"
        )

        for metric_index, metric in enumerate(row["agreements"]):
            # Show antigen and replicate pair only on the first row
            # of each antigen block.
            antigen_cell = antigen if metric_index == 0 else ""
            pair_cell = pair if metric_index == 0 else ""

            metric_name = metric["criterion"]
            metric_label = latex_metric_labels.get(
                metric_name,
                latex_escape(metric_name),
            )

            total = metric["total"]

            lines.append(
                f"{antigen_cell} & {pair_cell} & "
                f"{metric_label} & "
                f"{latex_agreement(metric['agreement'], total)} & "
                f"{latex_count_pct(metric['both_pass'])} & "
                f"{latex_count_pct(metric['both_fail'])} & "
                f"{latex_count_pct(metric['discordant'])} \\\\"
            )

        # Add a horizontal line between antigen blocks, but not after the last.
        if antigen_index < len(rows) - 1:
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)

filter_table_rows = []
agreement_table_rows = []

for antigen, pair in antigen_reps.items():
    rep1, rep2 = pair

    A1, Kd1, r2pass1 = get_replicate_masks(rep1)
    A2, Kd2, r2pass2 = get_replicate_masks(rep2)

    # Ensure both replicates refer to the same variants in the same order.
    if not A1.index.equals(A2.index):
        raise ValueError(
            f"{antigen}: replicate indices differ for {rep1} and {rep2}"
        )

    # A variant passes overall if it passes all three criteria.
    pass1 = ~A1 & ~Kd1 & r2pass1
    pass2 = ~A2 & ~Kd2 & r2pass2

    print(f"\n{'=' * 65}")
    print(f"  Antigen: {antigen}   ({rep1}  x  {rep2})")
    print(f"{'=' * 65}")

    # Per-replicate filtering stats.
    stats1 = print_filter_stats(rep1, A1, Kd1, r2pass1)
    stats2 = print_filter_stats(rep2, A2, Kd2, r2pass2)

    filter_table_rows.append({"antigen": antigen, **stats1})
    filter_table_rows.append({"antigen": antigen, **stats2})

    # Compare pass/fail status between replicates for each metric.
    print("\n  --- Replicate agreement ---")


    both_bind = (~A1) & (~A2)
    both_kd_ok = both_bind & (~Kd1) & (~Kd2)

    agreements = [
        print_agreement("Detectable binding amplitude", ~A1, ~A2),
        print_agreement("Kd threshold", (~Kd1)[both_bind], (~Kd2)[both_bind]),
        print_agreement("R-squared cutoff", r2pass1[both_kd_ok], r2pass2[both_kd_ok]),
        print_agreement("Overall pass/fail", pass1, pass2),
    ]





    agreement_table_rows.append({
        "antigen": antigen,
        "rep1": rep1,
        "rep2": rep2,
        "agreements": agreements,
    })


# Print the LaTeX tables after processing all antigens.
print("\n\n%" + "=" * 65)
print("%LATEX TABLE: PER-REPLICATE FILTERING STATS")
print("%" + "=" * 65)
print(make_filtering_latex_table(filter_table_rows))

print("\n\n%" + "=" * 65)
print("%LATEX TABLE: REPLICATE AGREEMENT")
print("%" + "=" * 65)
print(make_agreement_latex_table(agreement_table_rows))
