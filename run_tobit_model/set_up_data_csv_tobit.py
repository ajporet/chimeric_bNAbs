#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 26 11:28:22 2026

@author: Alexandra
"""


import matplotlib.cm as cm
import matplotlib.colors as colors


import argparse
import numpy as np
import pandas as pd
import csv
import sys
import os
import itertools
import pickle as pkl
import seaborn as sns
import matplotlib.pyplot as plt

sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts') 
from common_chimera_variables import *


merged_data_clean = pd.read_csv(f"/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera_annotated_data.tsv", 
                                sep="\t", 
                                dtype={"geno": str}).sample(frac=1, random_state=83030).reset_index(drop=True)


mut_to_site = {x:f"site{i+1}" for i, x in enumerate(lm_input_mut_order)}
site_names = [f"site{i+1}" for i in range(0, len(lm_input_mut_order))]
cdr3_label = {0:'CR9114', 1:'CR6261'}
lm_input_lst = [str(x) for x in lm_input_mut_order]

GM_map = {1:"M",0:"G", True:"M", False:"G"}
ant_low_kd = {'H1':7, 'H9':7,'H3':6.5}

csvs_lst = []
for cdr3 in range(0,2):
    for antigen in ['H1','H9', 'H3']:
        if (antigen=="H3") & (cdr3==1):
            continue
        ant_reliable_col = f"reliable_data_{antigen}"
        measure_col = f"kd_mean_chimera_{antigen}"
        low_Kd_col = f"low_Kd_{antigen}"
        
        tmp_df = merged_data_clean.loc[(merged_data_clean.CDR3==cdr3) & (merged_data_clean[ant_reliable_col]==1)]
        
        
        csv_df_tmp = tmp_df[['geno', measure_col, low_Kd_col] + lm_input_lst]

        col_rename_dct = mut_to_site | {'geno':'variant_id',  measure_col:'inferred_Kd', low_Kd_col:'low_Kd'}
        csv_df_renamed = csv_df_tmp.rename(columns=col_rename_dct)
        csv_df_renamed[site_names] = csv_df_renamed[site_names].replace(GM_map)

        csv_df_renamed['antigen_CDR3'] = antigen + "_" + cdr3_label[cdr3]
        
        csv_df_renamed['low_Kd'] = csv_df_renamed['low_Kd'].astype(int)*-1
        
        csv_df_renamed.loc[csv_df_renamed['low_Kd']==-1, 'inferred_Kd'] = ant_low_kd[antigen]
           
        csvs_lst.append(csv_df_renamed)
        
final_tobit_input = pd.concat(csvs_lst)
# final_tobit_input.to_csv(f"/Users/Alexandra/Desktop/Github/chimeric_bNAbs/run_tobit_model/tobit_input_chimera.tsv",
#                          sep="\t",
#                          index=False)


#csv_for_data.geno

#merged_data_clean.geno -- variant
