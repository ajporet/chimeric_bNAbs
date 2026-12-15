#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 15 16:04:29 2025

@author: Alexandra
"""

import argparse
import numpy as np
import pandas as pd

import pickle as pkl


replicates = ['nu', 'kappa', 'mu', 'lambda', 'sigma', 'pi']
antigens = ['H1','H9','H3']
antigen_reps = {"H9":['nu','mu'],
 "H1":['kappa','lambda'],
 "H3":['sigma','pi']}

bootstap_KD_cutoff_ant = {'H9':7, 
                      'H1':7, 
                      'H3':6.5}

chimera_code_mn = [ "T29P", "F30S", "S35N\nS35R", "S36N", "I57S", "T64S", "A65T", 
                   "N66A\nN66K", "K82I\nK82D", "S83F", "S85N\nS85G", "A87V"]
chimera_mut_names = chimera_code_mn[0:12] + ["CDR3"]

mutli_allele_sites = [x for x in chimera_mut_names if "\n" in x]
chimera_exp_mn = [y for x in chimera_mut_names for y in x.split("\n")]

lm_input_mut_order = np.array(['T29P', 'F30S', 'S35N', 'S35R', 'S36N', 'I57S', 'T64S', 'A65T',
       'N66K', 'N66A', 'K82I', 'K82D', 'S83F', 'S85N', 'S85G', 'A87V'])

shared_muts = ["A65T", "S83F"]
CR9114_muts = ["F30S", "S35N", "S36N", "I57S", "T64S", "N66A", "K82I", "S85N"] 
CR6261_muts = ["T29P", "S35R", "N66K", "K82D", "S85G", "A87V"] 

mut_origin  = {}
for x in shared_muts:
    mut_origin[x]='both' 
for x in CR9114_muts:
    mut_origin[x]='CR9114' 
for x in CR6261_muts:
    mut_origin[x]='CR6261' 
