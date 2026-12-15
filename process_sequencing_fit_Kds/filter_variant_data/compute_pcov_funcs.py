import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import scipy.optimize

def sigmoid(c, Kd, A, B):
    return np.log10(A * (10**c/((10**c)+(10**Kd))) + B)


def compute_pcov_manual(
    idx: int,
    tmp_df,
    kd_col: str = "log10Kd_8",
    A_col: str = "A_8",
    B_col: str = "B_8"):

    # Identify mean and std columns + parse concentration tokens
    conc_cols = [c for c in tmp_df.columns if c.startswith("mean_PE_")]
    if not conc_cols:
        raise ValueError("No columns found with prefix 'mean_PE_'.")
    std_cols = [c.replace("mean_PE_", "std_PE_") for c in conc_cols]

    # Ensure all std columns exist
    missing_std = [c for c in std_cols if c not in tmp_df.columns]
    if missing_std:
        raise ValueError(f"Missing expected std columns: {missing_std}")

    # Parse concentration values from column suffixes
    try:
        concs = np.asarray([float(c.replace("mean_PE_", "")) for c in conc_cols], dtype=float)
    except Exception as e:
        raise ValueError(f"Could not parse concentrations from mean_PE_ columns: {e}")

    # Gather row data
    row = tmp_df.iloc[idx]
    bins_mean = row[conc_cols].to_numpy(dtype=float)
    bins_std = row[std_cols].to_numpy(dtype=float)

    # Inputs in log10 space (following your sign convention)
    c = (-1.0 * concs).astype(float)   # log10 concentrations
    y = bins_mean.astype(float)        # not used directly in covariance, but kept for clarity
    sigma = bins_std.astype(float)     # SDs in log10 space

    # Parameter estimates
    Kd_hat = -1.0 * float(row[kd_col])  # your sign convention
    A_hat = float(row[A_col])
    B_hat = float(row[B_col])

    # Precompute helpers
    ten_c = 10.0 ** c
    k = 10.0 ** Kd_hat
    q = ten_c / (ten_c + k)
    g = A_hat * q + B_hat

    # Analytic Jacobian in log10 space (N x 3) for params [log10Kd, A, B]
    J = np.empty((len(c), 3), dtype=float)
    # d f / d Kd
    J[:, 0] = - (A_hat * ten_c * k) / ((ten_c + k) ** 2 * g)
    # d f / d A
    J[:, 1] = (q / g) / np.log(10.0)
    # d f / d B
    J[:, 2] = (1.0 / g) / np.log(10.0)
    
    

    # Weights and covariance (absolute_sigma=True => no extra scale)
    W = np.diag(1.0 / (sigma ** 2))

    # Invert the Fisher information
    JT_W = J.T @ W
    fisher = JT_W @ J
    try:
        pcov_manual = np.linalg.inv(fisher)
    except np.linalg.LinAlgError:
        pcov_manual = np.linalg.pinv(fisher)

    return pcov_manual

def compute_pcov_manual_simp(c,A_hat,B_hat,Kd_hat_tmp, sigma):
    # Parameter estimates
    Kd_hat = -1.0 * float(Kd_hat_tmp)  # your sign convention

    # Precompute helpers
    ten_c = 10.0 ** c
    k = 10.0 ** Kd_hat
    q = ten_c / (ten_c + k)
    g = A_hat * q + B_hat

    # Analytic Jacobian in log10 space (N x 3) for params [log10Kd, A, B]
    J = np.empty((len(c), 3), dtype=float)
    # d f / d Kd
    J[:, 0] = - (A_hat * ten_c * k) / ((ten_c + k) ** 2 * g)
    # d f / d A
    J[:, 1] = (q / g) / np.log(10.0)
    # d f / d B
    J[:, 2] = (1.0 / g) / np.log(10.0)
    
    # Weights and covariance (absolute_sigma=True => no extra scale)
    W = np.diag(1.0 / (sigma ** 2))

    # Invert the Fisher information
    JT_W = J.T @ W
    fisher = JT_W @ J
    try:
        pcov_manual = np.linalg.inv(fisher)
    except np.linalg.LinAlgError:
        pcov_manual = np.linalg.pinv(fisher)

    return pcov_manual


def plot_points(tmp_df, idx=-1, linecol=-1):
    if idx < 0:
        idx = range(tmp_df.shape[0])
    elif isinstance(idx, (int, np.integer)):
        idx = [idx]

    conc_cols = [x for x in tmp_df.columns if "mean_PE_" in x]
    concs = np.asarray([float(x.replace("mean_PE_", "")) for x in conc_cols])
    fig = plt.Figure(figsize=(6, 6))
    ax = fig.add_subplot(111)

    for i in idx:
        A = tmp_df.loc[i, 'A_8']
        B = tmp_df.loc[i, 'B_8']
        Kd = tmp_df.loc[i, 'log10Kd_8']

        model_conc = np.logspace(np.min(-1 * concs), np.max(-1 * concs), num=100)
        model_res = sigmoid(np.log10(model_conc), -1 * Kd, A, B)

        if linecol==-1:
            ax.scatter(10 ** (-1 * concs), tmp_df.loc[i, conc_cols], label=f"Idx {i}")
            ax.plot(model_conc, model_res, linestyle='-')
        else:
            ax.scatter(10 ** (-1 * concs), tmp_df.loc[i, conc_cols],s=2, c='k', label=f"Idx {i}")
            ax.plot(model_conc, model_res, linestyle='-',c='k',alpha=.5)

        if len(idx)==1:
            print(f"Row {i}: log10Kd_8={tmp_df.loc[i,'log10Kd_8']}, "
                  f"r2_8={tmp_df.loc[i,'r2_8']}, sigma_8={tmp_df.loc[i,'sigma_8']}")

    ax.set_xscale('log')
    ax.set_xlabel("Concentration (M)")
    ax.set_ylabel("Fluor (AU)")
    legend = ax.legend() # Create the legend
    legend.remove()     # Remove the legend
    ax.set_title("Binding curves")

    return fig, ax
