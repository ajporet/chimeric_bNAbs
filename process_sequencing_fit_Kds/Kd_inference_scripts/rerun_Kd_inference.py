#!/usr/bin/env python3

import pandas as pd
import numpy as np
import scipy.optimize
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import argparse
import sys

sys.path.insert(0, "/n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/processed_reads/redo_Kd_inference/redo_KD_with_gridstart")

from config_variables import *
from rerun_Kd_scripts import *


def main():

    parser = argparse.ArgumentParser(description="""
    
    Rerun Kd inference for CHIMERA TiteSeq. 
    Takes in file paths to sample_info.tsv, 
    count_table.tsv, and fluorescence.tsv""")
    
    parser.add_argument('-samp_info', type=str, required=True, help='Sample info file path')
    parser.add_argument('-count_table', type=str, required=True, help='Count table file path')
    parser.add_argument('-fluor_data', type=str, required=True, help='Fluorescence table file path')
    parser.add_argument('-out_dir', type=str, required=True, help='Output directory for results')
    parser.add_argument('-replicate', type=str, required=True, help='Replicate name')

    args = parser.parse_args()
    
    output_dir = args.out_dir
    os.makedirs(output_dir, exist_ok=True)


    ##########################################
    # Adapted from rule compute_Kds:
    ##########################################

    print("Parsed input fine")
    
    # Read in all needed files - used to be specified in snakemakes
    sample_info = pd.read_csv(f"{args.samp_info}",sep="\t")
    df = pd.read_csv(f"{args.count_table}",sep="\t",dtype = {0:str})
    good_CDR3 = df["geno"].apply(lambda x: len(set(x[-8:]))==1)
    df = df.loc[good_CDR3]

    fluor = pd.read_csv(f"{args.fluor_data}",sep="\t")
    fluor = fluor[fluor.concentration != "F"]
    sample_info = sample_info.loc[sample_info.concentration != "F"]
    # Remove samples with the F demarkation, which are FITC sorts 
    # that may be errantly marked as "0" concentrations in our code
    
    replicate = args.replicate
    if replicate=='nu':
        sample_info = sample_info.loc[sample_info.concentration != "8"]
        fluor = fluor.loc[fluor.concentration != "8"]
        
        
    # Now isolate a specific replicate
    fluor = fluor.loc[fluor.replicate==replicate]
    sample_info = sample_info.loc[sample_info.replicate==replicate]
    good_cols = [x for x in df.columns if ((replicate in x ) | ("geno" in x))]
    df = df.loc[:,good_cols]

    construct = sample_info.construct.unique()[0]
    #replicate = sample_info.replicate.unique()[0]
    
    
    kd_result_file =f'{output_dir}/Kds_{construct}_{replicate}.tsv' # Define the output files
    
    # Compute Kds for the full dataset
    print("Begin KD inference process")
    
    
    result_df =  pd.DataFrame()
    result_df["geno"] = df.geno.to_list()
    
    for p0_kd in [-4,-8,-11]:
        
        Kds, As, Bs, errs, covs, mean_log10_PE, std_log10_PE, concs = compute_Kds(
            sample_info, fluor, df, construct, replicate, p0_kd)
        
        
        col_p0 = int(-1*p0_kd)
        
        result_df[f"log10Kd_{col_p0}"] = Kds
        result_df[f"A_{col_p0}"] = As
        result_df[f"B_{col_p0}"] = Bs
        result_df[f"r2_{col_p0}"] = errs
        result_df[f"sigma_{col_p0}"] = covs
        
        print(f"Finished KD {col_p0}.")

    result_df[[f"mean_PE_{c}" for c in concs]]=mean_log10_PE
    result_df[[f"std_PE_{c}" for c in concs]]=std_log10_PE

    # save the Kds values
    print(f"Saving Kd results to {kd_result_file}")

    result_df.to_csv(
        kd_result_file,
        sep="\t", index=False)

if __name__ == '__main__':
    main()
