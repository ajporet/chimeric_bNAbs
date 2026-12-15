#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 14 13:16:41 2026

@author: Alexandra
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import scipy.optimize
from compute_pcov_funcs import *

replicates = ['nu', 'kappa', 'mu', 'lambda', 'sigma', 'pi']
    
#outdir='/n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/kd_inference/Kd_inference_gridstart'
outdir='/Users/Alexandra/Desktop/Github/chimeric_bNAbs/process_sequencing_fit_Kds/Kd_inference_gridstart'

kd_fits = {}
cdr3_desig = {0:"CR9114",1:"CR6261"}
conc_per_rep = {}
conc_cols_rep = {}

for rep in replicates:
    # Locally there isn't a replicate subfolder, but on the cluster there originally was 
    #tmp_df = pd.read_csv(f"{outdir}/{rep}/Kds_chimera_{rep}.tsv", sep="\t",dtype = {0:str})
    tmp_df = pd.read_csv(f"{outdir}/Kds_chimera_{rep}.tsv", sep="\t",dtype = {0:str})
    tmp_df['CDR3'] =  tmp_df['geno'].str.slice(-1).apply(lambda x: cdr3_desig[int(x)])
    kd_fits[rep] = tmp_df
    
    conc_c = [x for x in tmp_df if "mean_PE" in x]
    conc_cols_rep[rep] = list(conc_c)
    conc_per_rep[rep] = [float(x.replace("mean_PE_","")) for x in conc_c]
    
    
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


########################################################################################
####################### Collect stats about min and max PE #############################
# These aren't actually used in this script but I kept them here 
# anyways because idk
########################################################################################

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
    
########################################################################################
####################### Get Levenberg-Marquardt Jacobian elements  #####################
########################################################################################

kd_fits_with_covariance = {}
jacob_var = np.asarray(["Kd","A","B"])

for r in range(0,6):
    rep = replicates[r]
    pi_df =kd_fits[rep]
    print(f"Replicate {rep}")
    pi_pcov = {}
    for i in range(0, pi_df.shape[0]):
        if i% 10000==0:
            print(f"Running: {i}")
        pi_pcov[i] = compute_pcov_manual(tmp_df = pi_df, idx = i)

    for j in range(0,9):
        idx_1 = j % 3
        idx_2 = int(j / 3)

        col_label = f"{jacob_var[idx_1]}_{jacob_var[idx_2]}_sigma"

        seg_pcov = {key:np.sqrt(np.abs(v[idx_2,idx_1])) for key, v in pi_pcov.items()}

        series_to_merge = pd.Series(seg_pcov, name=col_label)
        pi_df = pd.merge(pi_df, series_to_merge.to_frame(), left_index=True, right_index=True, how='left')
        
    pi_df.to_csv(f"Kds_chimera_with_pcov/Kds_chimera_with_pcov_{rep}.tsv", sep="\t",index=False)
        

