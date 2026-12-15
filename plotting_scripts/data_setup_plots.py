#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 15 15:22:50 2025

@author: Alexandra
"""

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
from matplotlib.lines import Line2D

from common_chimera_variables import *

def clean_up_raw_data(df_loc, chimera_mut_names, mutli_allele_sites, lm_input_mut_order):
    open_data = pd.read_csv(df_loc , sep="\t",dtype = {0:str})
    open_data['CDR3']=open_data.geno.apply(lambda x: x[-1])
    open_data['geno_CDR3mod'] = open_data.geno.apply(lambda x: x[0:12]) + open_data.CDR3.astype(str)

    open_data[chimera_mut_names] =   pd.DataFrame(open_data['geno_CDR3mod'].apply(lambda x: [int(y) for y in list(x)]).to_list(), columns = chimera_mut_names)

    for x in range(0,len(mutli_allele_sites)):
        site = mutli_allele_sites[x]
        split_site = site.split("\n")
        for i in range(1,3):
            open_data[split_site[i-1]] = open_data[site]==i
            open_data[split_site[i-1]] = open_data[split_site[i-1]].astype(int)

        open_data = open_data.drop(site, axis=1) 
    open_data['lm_name'] = open_data[lm_input_mut_order].astype(str).agg(''.join, axis=1)
    return(open_data)



def open_simulation_results(final_model_names):
    simulation_results = {}
    for i in range(0,len(final_model_names)):
        filename = final_model_names[i]
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                data = pkl.load(f)
                simulation_results[final_model_names[i].split("/")[-1]] = xfold_simres(data['r2_test'],
                                                                        data['r2_train'], 
                                                                        data['coeffs'], 
                                                                        data['coeff_names'])
    
    
    final_model_names_split = [x.split("/")[-1] for x in final_model_names]
    final_orders = {x:int(x.split("o")[1][0]) for x in final_model_names_split}
    final_lambda = {x:int(x.split("p")[1][0:2]) for x in final_model_names_split}
    test_train_res_lst = []
    coefs_df = {}
    coefs_dct = {}
    
    for title,res in simulation_results.items():
        
        print(f"Collecting results for model {title}")
    
        cdr3 = title.split("f-1_")[1][0:6]
        order = final_orders[title]
        plambda = final_lambda[title]
        antigen = title.split("_")[0]
        test_train_res_lst.append([title.split("_")[0],
                                   final_orders[title],
                                   cdr3,
                                   plambda,
                                   res.r2_train,
                                   res.r2_test])
    
        
        tmp_df = pd.DataFrame({'coef_val':res.coeffs,
                               'coef_name': ["_".join(x) for x in res.coeffs_names]})
        tmp_df['Order']=order
        tmp_df['CDR3']=cdr3
        tmp_df['Penalization']=plambda
        tmp_df['mixed_coef'] = tmp_df.coef_name.apply(check_mixed_mut)
        tmp_df['num_CR9114'] = tmp_df.coef_name.apply(lambda x: get_num_muts(x,'CR9114'))
        tmp_df['num_CR6261'] = tmp_df.coef_name.apply(lambda x: get_num_muts(x,'CR6261'))
        tmp_df['num_both'] = tmp_df.coef_name.apply(lambda x: get_num_muts(x,'both'))
        tmp_df['coef_sign'] = tmp_df.coef_val>0
        tmp_df['coef_abs'] = np.abs(tmp_df.coef_val)
        tmp_df['coef_order'] = tmp_df.coef_name.str.count("_")+1
        
                                                                
        #tmp_df['new_sorted_coef_name'] = tmp_df.coef_name.apply(lambda x: "_".join(sorted(x.split("_"))))
        
        coefs_df[antigen + "_" + cdr3] = tmp_df
        
        coefs_dct[antigen + "_" + cdr3] = dict(zip(tmp_df['coef_name'], tmp_df['coef_val']))
    
    r2_res_df = pd.DataFrame(test_train_res_lst, columns=['Antigen','Order', 'CDR3', 'Penalization','r2_train','r2_test'])
        
    return(r2_res_df, coefs_dct, coefs_df)


class xfold_simres:
    def __init__(self, r2_test, r2_train, coeffs, coeffs_names):
        self.r2_test = r2_test
        self.r2_train = r2_train
        self.coeffs = coeffs
        self.coeffs_names = coeffs_names
        
        
def get_coef_res(data_dct,max_order, penalization_params):
    output_pd_list = []
    cdr3s = ["CR9114","CR6261"]

    for order in range(1,max_order):
        for CDR3 in cdr3s:
            for penalization in penalization_params:
                for fold_i in range(0,5):
                    sim_item = data_dct[order][CDR3][penalization][fold_i]
                    if sim_item is None:
                        continue
                    tmp_df = pd.DataFrame({'coef_val':sim_item.coeffs,
                                           'coef_name': ["_".join(x) for x in sim_item.coeffs_names]})
                    tmp_df['Order']=order
                    tmp_df['CDR3']=CDR3
                    tmp_df['Penalization']=penalization
                    tmp_df['Fold']=fold_i
                    output_pd_list.append(tmp_df)
                    
                    
    df = pd.concat(output_pd_list)
    return(df)
                                           
           
                    
                    
def get_train_test_res(data_dct, max_order, penalization_params, truncate_neg_r2=-1):
    cdr3s = ["CR9114","CR6261"]

    output_pd_list = []
    for order in range(1,max_order):
        for CDR3 in cdr3s:
            for penalization in penalization_params:
                for fold_i in range(0,5):
                    sim_item = data_dct[order][CDR3][penalization][fold_i]
                    if sim_item is None:
                        continue
                    output_pd_list.append([order,
                                           CDR3,
                                           penalization,
                                           fold_i,
                                           sim_item.r2_train, 
                                           sim_item.r2_test])
                    
    df = pd.DataFrame(output_pd_list, columns=['Order', 'CDR3', 'Penalization','Fold','r2_train','r2_test'])
    
    if truncate_neg_r2>=0:
        df.loc[df['r2_train']<truncate_neg_r2,'r2_train']=0
        df.loc[df['r2_test']<truncate_neg_r2,'r2_test']=0
    return(df)
                    

def check_mixed_mut(coef_name):
    if 'intercept' in coef_name:
        return(0)
    origins = [mut_origin[y] for y in coef_name.split("_")]
    if ("CR9114" in origins) and ("CR6261" in origins):
        return(1)
    else:
        return(0)
    
def get_num_muts(coef_name, mut):
    if 'intercept' in coef_name:
        return(0)
    return( sum([mut_origin[y]==mut for y in coef_name.split("_")]))







