#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 13 23:02:32 2026

@author: Alexandra
"""

#!/usr/bin/env python3
import numpy as np
import pandas as pd
from simulation_funcs import extractKd, sigmoid   # your existing functions
rng = np.random.default_rng(282930)


# Note: remade for SI because the original code was quite messy
N_BOOT = 50
N_SAMP = 2000

replicates = ["kappa","lambda","sigma","pi","mu","nu"]
input_path = "/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera_annotated_data.tsv"
df_all = pd.read_csv(input_path, sep="\t", dtype={"geno": str})
res_holder = []


for rep in replicates:
    df_filt = df_all.loc[df_all[f"A_filt_both_{rep}"]==1]
    df = df_filt.sample(n=min(N_SAMP,df_filt.shape[0]) )
    
    # --- find this replicate's mean/std columns (the numbers are -log10 [Ab]) ---
    mean_cols = sorted([c for c in df.columns if c.startswith("mean_PE_") and c.endswith(f"_{rep}")],
                       key=lambda c: float(c.split("_")[2]))
    concs = np.array([float(c.split("_")[2]) for c in mean_cols])
    std_cols = [f"std_PE_{c:g}_{rep}" if f"std_PE_{c:g}_{rep}" in df.columns
                else f"std_PE_{c:.1f}_{rep}" for c in concs]
    print(f"{rep}: using concentrations {concs}")
    
    means = df[mean_cols].to_numpy()
    stds = df[std_cols].to_numpy()
    
    # fitted parameters for each variant (the fit the bootstrap is centered on)
    kd_hat = df[f"log10Kd_8_{rep}"].to_numpy()      # -log10 Kd
    A_hat  = df[f"A_8_{rep}"].to_numpy()
    B_hat  = df[f"B_8_{rep}"].to_numpy()
    
    out = np.full((len(df), N_BOOT, 3), np.nan)     # refit -log10Kd, A, B
    
    for i in range(len(df)):
        if i%25==0:
            print(f"running sample {i}")
        
        
        if np.isnan(means[i]).any() or np.isnan(stds[i]).any() or np.isnan(kd_hat[i]):
            continue
    
        # 1. fitted curve for this variant (same convention as extractKd: x = -conc, Kd param = -(-log10Kd))
        curve = sigmoid(-concs, -kd_hat[i], A_hat[i], B_hat[i])
    
        # 2. simulate N_BOOT datasets around the fitted curve
        sims = curve + rng.normal(0, stds[i], size=(N_BOOT, len(concs)))
    
        # 3. refit each simulated dataset
        for b in range(N_BOOT):
            try:
                kd_b, A_b, B_b, _, _ = extractKd(concs, sims[b], stds[i])
                out[i, b] = (kd_b, A_b, B_b)
            except RuntimeError:                      # curve_fit failed to converge
                pass

    # --- summarize ---
    res = pd.DataFrame({"geno": df["geno"],
                        "log10Kd_fit": kd_hat,
                        "log10Kd_boot_mean": np.nanmean(out[:, :, 0], axis=1),
                        "log10Kd_boot_sd":   np.nanstd(out[:, :, 0], axis=1),
                        "log10Kd_boot_lo":   np.nanpercentile(out[:, :, 0], 2.5, axis=1),
                        "log10Kd_boot_hi":   np.nanpercentile(out[:, :, 0], 97.5, axis=1),
                        "n_converged":       np.isfinite(out[:, :, 0]).sum(axis=1)})
    res['replicate']=rep
    res_holder.append(res)
    
final_res = pd.concat(res_holder)
final_res.to_csv(f"parametric_bootstrap_kd.tsv", sep="\t", index=False)

# optional: keep all draws
# np.save(f"{rep}_boot_draws.npy", out)