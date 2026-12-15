import pandas as pd
import numpy as np
import scipy.optimize
import os
import sys
import random

bounds_log10Kd_min= -13
bounds_log10Kd_max= -6
bounds_A_min= .1
bounds_A_max= 1000000
bounds_B_min= .1
bounds_B_max= 100000
min_number_counts= 50

def simulate_fluor_err(conc, m_meanlog_fluor, s_meanlog_fluor, number_erreps):
    num_samps = m_meanlog_fluor.shape[0]
    Kds, A, B, err, cov = np.zeros((5, num_samps, number_erreps))

    for j in range(0,number_erreps):
        for i in range(0,num_samps):
            fluors = m_meanlog_fluor[i,:]
            stds = s_meanlog_fluor[i,:]
            
            if sum(np.isnan(fluors)) + sum(np.isnan(stds))>1:
                Kds[i,j], A[i,j], B[i,j], err[i,j], cov[i,j] = (np.nan,)*5
            else:
                mean_fluor_w_error=np.random.normal(loc=fluors, scale=stds, size=stds.shape)
                Kds[i,j], A[i,j], B[i,j], err[i,j], cov[i,j] = extractKd(conc, mean_fluor_w_error, stds)
    return(Kds, A, B, err, cov)

def extractKd(concentrations, bins_mean, bins_std):
    """
        Arguments: concentrations and exponential mean bin numbers (bin number: 1, 2, 3, 4)
        Return: -log10(Kd), and the r^2
    """
    popt, pcov = scipy.optimize.curve_fit(sigmoid, -1*concentrations,
                                          bins_mean,
                                          p0=[(-9), 10**(4), 10**(2)],
                                          sigma=bins_std, absolute_sigma=True,
                                          bounds=[(bounds_log10Kd_min,
                                                   bounds_A_min,
                                                   bounds_B_min),
                                                  (bounds_log10Kd_max,
                                                   bounds_A_max,
                                                   bounds_B_max)],
                                          maxfev=400000)
    #Kds, As, Bs, errs, covs, mean_log10_PE, std_log10_PE, concs
    return(-1*popt[0], popt[1], popt[2], 1 - np.sum((sigmoid(-1*concentrations, *popt) - bins_mean)**2)/np.sum((bins_mean - bins_mean.mean())**2), np.sqrt(np.diag(pcov))[0])

def sigmoid(c, Kd, A, B):
    return np.log10(A * (10**c/((10**c)+(10**Kd))) + B)

def linear_dist(c, A, B):
    return np.log10(A * c + B)

def simulate_null_model(conc, m_meanlog_fluor, s_meanlog_fluor, number_erreps, bin_data_loc):
    num_samps = m_meanlog_fluor.shape[0]
    Kds, A, B, err, cov = np.zeros((5, num_samps, number_erreps))

    for j in range(0,number_erreps):
        for i in range(0,num_samps):
            fluors = m_meanlog_fluor[i,:]
            stds = s_meanlog_fluor[i,:]
            
            if sum(np.isnan(fluors)) + sum(np.isnan(stds))>1:
                Kds[i,j], A[i,j], B[i,j], err[i,j], cov[i,j] = (np.nan,)*5
            else:
                mean_fluor_w_error=np.random.normal(loc=fluors, scale=stds, size=stds.shape)
                Kds[i,j], A[i,j], B[i,j], err[i,j], cov[i,j] = extractKd(conc, mean_fluor_w_error, stds)
    return(Kds, A, B, err, cov)
