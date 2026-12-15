import pandas as pd
import numpy as np
import scipy.optimize
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import sys

sys.path.insert(0, "/n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/processed_reads/redo_Kd_inference/redo_KD_with_gridstart")

from config_variables import *


def sigmoid(c, Kd, A, B):
    return np.log10(A * (10**c/((10**c)+(10**Kd))) + B)


def extractKd(concentrations, bins_mean, bins_std, bounds_B_min, bounds_B_max, bounds_A_min, bounds_A_max, p0_kd):
    """
        Arguments: concentrations and exponential mean bin numbers (bin number: 1, 2, 3, 4)
        Return: -log10(Kd), and the r^2
    """
    if np.mean(np.asarray(concentrations)>0)==1:
        concentrations = -1*concentrations
        
    popt, pcov = scipy.optimize.curve_fit(sigmoid, concentrations,
                                          bins_mean,
                                          p0=[p0_kd, 
                                              (bounds_A_min+bounds_A_max)/2, 
                                              (bounds_B_min+bounds_B_max)/2],
                                          
                                          sigma=bins_std, absolute_sigma=True,
                                          
                                          bounds=[(bounds_log10Kd_min,
                                                   bounds_A_min,
                                                   bounds_B_min),
                                                  (bounds_log10Kd_max,
                                                   bounds_A_max,
                                                   bounds_B_max)],
                                          maxfev=400000)
    #Kds, As, Bs, errs, covs, mean_log10_PE, std_log10_PE, concs
    return(-1*popt[0], popt[1], popt[2], 1 - np.sum((sigmoid(concentrations, *popt) - bins_mean)**2)/np.sum((bins_mean - bins_mean.mean())**2), np.sqrt(np.diag(pcov))[0])



def compute_Kds(sample_info, fluor, df, construct, replicate, p0_kd):
    
    bounds_B_min = 10**(fluor["mean_log10_PEs"].min())*.5
    bounds_B_max = 10**(fluor["mean_log10_PEs"].max())*1.5
    bounds_A_max = bounds_B_max-bounds_B_min
    bounds_A_min= 10
    
    print((bounds_B_min, bounds_B_max, bounds_A_min,bounds_A_max))
                                                  
    sample_info = sample_info.loc[sample_info.replicate==replicate,:]
    sample_info = sample_info[~sample_info.concentration_float.isna()].copy()
    nb_bins = sample_info.bin.nunique()
    nb_concs = sample_info.concentration.nunique()
    concentrations = sample_info.concentration_float.unique()
    
    nb_genos = len(df)
    probas = np.zeros((nb_bins, nb_genos, nb_concs))
    counts = np.zeros((nb_bins, nb_genos, nb_concs))
    cells = np.zeros((nb_bins, nb_concs))
    meanfluor, stdfluor = np.zeros((2, nb_bins, nb_concs))
    
    for bb, gate in enumerate(range(1, nb_bins+1)):
        for cc, conc in enumerate(sample_info.concentration.unique()):
            
            
            counts[bb, :, cc] = df[f"{replicate}_{conc}_{gate}"]
            cells[bb, cc] = sample_info[(sample_info.concentration == conc)
                                        & (sample_info.bin == gate)]["cell count"].iloc[0]
            meanfluor[bb, cc] = fluor[(fluor.concentration == conc)
                                      & (fluor.bin == gate)]["mean_log10_PEs"].iloc[0]
            stdfluor[bb, cc] = fluor[(fluor.concentration == conc)
                                     & (fluor.bin == gate)]["std_log10_PEs"].iloc[0]

    probas = counts / (counts.sum(axis=1)[:, None, :]) * cells[:, None, :]
    probas = probas / probas.sum(axis=0)[None, :, :]
    mean_log10_fluor = (probas * meanfluor[:, None, :]).sum(axis=0)
    std_log10_fluor = np.sqrt((stdfluor[:, None, :]**2 * probas**2
                               + meanfluor[:, None, :]**2 * probas**2 / (1e-22 + counts)).sum(axis=0))

        
    # fit of Kd
    Kds, A, B, err, cov = np.zeros((5, nb_genos))
    for s in range(nb_genos):
        notnanindex = [ii for ii in range(nb_concs)
                       if not np.isnan(mean_log10_fluor[s, ii] + std_log10_fluor[s, ii])]
        if len(notnanindex) < 4:
            Kds[s], A[s], B[s], err[s], cov[s] = [np.nan]*5
        # not enough reads
        
        if np.sum(counts.sum(axis=0) > min_number_counts) < 4:
            Kds[s], A[s], B[s], err[s], cov[s] = [np.nan]*5
        else:
            Kds[s], A[s], B[s], err[s], cov[s] = extractKd(concentrations[notnanindex],
                                                           mean_log10_fluor[s,
                                                                            notnanindex],
                                                           std_log10_fluor[s, notnanindex],
                                                          bounds_B_min, 
                                                          bounds_B_max,
                                                          bounds_A_min,
                                                          bounds_A_max,
                                                          p0_kd)

    return Kds, A, B, err, cov, mean_log10_fluor, std_log10_fluor, concentrations

