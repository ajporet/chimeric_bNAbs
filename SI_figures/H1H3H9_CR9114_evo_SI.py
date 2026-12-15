#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 20 14:56:59 2026

@author: Alexandra
"""


from mpl_toolkits.mplot3d import Axes3D        
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd
import seaborn as sns
import sys
import matplotlib as mpl



sys.path.append('/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts') 
from common_chimera_variables import *


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "axes.unicode_minus": True,
    "text.usetex": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
})



merged_data_clean = pd.read_csv(f"/Users/Alexandra/Desktop/Github/chimeric_bNAbs/plotting_scripts/chimera_annotated_data.tsv", 
                                sep="\t", 
                                dtype={"geno": str, 'lm_name':str}).sample(frac=1, random_state=83030).reset_index(drop=True)

# Sets the seed for reproducibility for added plotting noise
np.random.seed(464729)  
std_dev=.1
# Add noise for plotting
merged_data_clean.loc[merged_data_clean.low_Kd_H1, 'kd_mean_chimera_H1'] = 6.5+np.random.normal(loc=0, scale=std_dev, size=merged_data_clean.low_Kd_H1.sum())
merged_data_clean.loc[merged_data_clean.low_Kd_H9, 'kd_mean_chimera_H9'] =6.5+np.random.normal(loc=0, scale=std_dev, size=merged_data_clean.low_Kd_H9.sum())
merged_data_clean.loc[merged_data_clean.low_Kd_H3, 'kd_mean_chimera_H3'] = 6.5#+np.random.normal(loc=0, scale=std_dev, size=merged_data_clean.low_Kd_H3.sum())


merged_data_clean.loc[(merged_data_clean.low_Kd_H9==1) & (merged_data_clean.mut_num==0),'kd_mean_chimera_H9']=6.5 # for plotting to remove the scatter for germline 
# or somatic points with no affinoty so they're comparable visually
merged_data_clean.loc[(merged_data_clean.low_Kd_H9==1) & (merged_data_clean.geno=='10200012212100000000'),'kd_mean_chimera_H9']=6.5 # for plotting to remove the scatter for germline 
# or somatic points with no affinoty so they're comparable visually

HA_nonchimera=  merged_data_clean.loc[(merged_data_clean.CDR3_chimera==0) & (merged_data_clean.CDR3==0) &
                                      (merged_data_clean.reliable_data_H3==1) & (merged_data_clean.reliable_data_H9==1) & (merged_data_clean.reliable_data_H1==1)]

HA_nonchimera_CR6261=  merged_data_clean.loc[(merged_data_clean.CDR3_chimera==0) & (merged_data_clean.CDR3==1) &
                                       (merged_data_clean.reliable_data_H9==1) & (merged_data_clean.reliable_data_H1==1)]

HA_nonchimera_nonoise = HA_nonchimera.copy()
HA_nonchimera_nonoise.loc[HA_nonchimera_nonoise.low_Kd_H1, 'kd_mean_chimera_H1'] = 7 #6.5+np.random.normal(loc=0, scale=std_dev, size=merged_data_clean.low_Kd_H1.sum())
HA_nonchimera_nonoise.loc[HA_nonchimera_nonoise.low_Kd_H9, 'kd_mean_chimera_H9'] = 7#6.5+np.random.normal(loc=0, scale=std_dev, size=merged_data_clean.low_Kd_H9.sum())
HA_nonchimera_nonoise.loc[HA_nonchimera_nonoise.low_Kd_H3, 'kd_mean_chimera_H3'] = 6.5#+np.random.normal(loc=0, scale=std_dev, size=merged_data_clean.low_Kd_H3.sum())


# ---------------------------------------------------------------------
# Global matplotlib settings
# ---------------------------------------------------------------------
plt.rcParams["axes.grid"] = False
plt.rcParams["font.sans-serif"] = "Arial"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.linewidth"] = 0.5
plt.rcParams["grid.color"] = "white"

cmap = plt.cm.plasma

# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
x = HA_nonchimera["kd_mean_chimera_H1"]
y = HA_nonchimera["kd_mean_chimera_H9"]
z = HA_nonchimera["kd_mean_chimera_H3"]
color_vals = HA_nonchimera["mut_num"]

# ---------------------------------------------------------------------
# Figure and 3D axis
# ---------------------------------------------------------------------
fig = plt.figure(figsize=(4, 4))  # was (4, 4)
ax = fig.add_subplot(111, projection="3d")
ax.set_box_aspect((1, 1, 1.1))    # (x, y, z) proportions; increase last for more vertical space

# ---------------------------------------------------------------------
# Axis tick locations and labels
# ---------------------------------------------------------------------
x_locator = FixedLocator([7, 8, 9, 10])
y_locator = FixedLocator([7, 8, 9, 10])
z_locator = FixedLocator([6.5, 7.5, 8.5, 9.5])


ax.xaxis.set_major_locator(x_locator)
ax.yaxis.set_major_locator(y_locator)
ax.zaxis.set_major_locator(z_locator)

ax.set_xticklabels(["≤ 7", "8", "9", "10"])
ax.set_yticklabels(["≤ 7", "8", "9", "10"])
ax.set_zticklabels(["≤ 6.5", "7.5", "8.5", "9.5"])

# # Pane colors (white background)
ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))

# ---------------------------------------------------------------------
# Scatter plot
# ---------------------------------------------------------------------
ax.scatter(
    x,
    y,
    z,
    c=color_vals,
    cmap=cmap,
    s=5,
    alpha=1,
    zorder=-10000,
)

# Plot somatic variant
somatic_variant = HA_nonchimera_nonoise.loc[HA_nonchimera_nonoise.mut_num==10]
som_x = somatic_variant["kd_mean_chimera_H1"]
som_y = somatic_variant["kd_mean_chimera_H9"]
som_z = somatic_variant["kd_mean_chimera_H3"]
ax.scatter(som_x,som_y,som_z,s=80,c='yellow', marker='*',edgecolor='black',linewidths=.7,alpha=1,zorder=999999)


# Germline variant coordinates (use a single row)
germ_variant = HA_nonchimera_nonoise.loc[HA_nonchimera_nonoise.mut_num == 0].iloc[0]
germ_x = germ_variant["kd_mean_chimera_H1"]
germ_y = 6.5
germ_z = germ_variant["kd_mean_chimera_H3"]  # same z as cloud, if you want
ax.plot([germ_x], [germ_y], [germ_z], marker='*', markersize=9, alpha=1, c='#130888',zorder=999999, markeredgecolor='white', markeredgewidth=.7)


# View angle
ax.view_init(elev=30, azim=210)

# Tick params
ax.xaxis.set_tick_params(labelsize=7, pad=-3, length=2.5)
ax.yaxis.set_tick_params(labelsize=7, pad=-3, length=2.5)
ax.zaxis.set_tick_params(labelsize=7, pad=-3, length=2.5)

# Axis limits
ax.set_xlim([6, 10.5])
ax.set_ylim([6, 10.5])
ax.set_zlim([6.5, 9.5])

# Axis labels
ax.set_xlabel("H1 -logKd", fontsize=8, labelpad=-8)
ax.set_ylabel("H9 -logKd", fontsize=8, labelpad=-8)
ax.set_zlabel("H3 -logKd", fontsize=8, labelpad=-8, rotation=180)


# ---------------------------------------------------------------------
# Colorbar
# ---------------------------------------------------------------------
# Use the scatter itself as the mappable
sm = plt.cm.ScalarMappable(
    cmap=plt.cm.plasma,
    norm=plt.Normalize(vmin=0, vmax=12),
)
sm.set_array([])  # or: sm.set_array(color_vals)

# Attach colorbar to the existing Axes `ax`
cbar = fig.colorbar(
    sm,
    ax=ax,
    fraction=0.025,
    pad=-0.001,
    orientation="vertical",
    aspect=20,
    ticks=[0, 4, 8, 12],
)

cbar.set_label(label="# somatic mutations", size=8)
cbar.ax.tick_params(labelsize=7)
plt.savefig('scatter_nonchimera_pleiotropy_SI.pdf', transparent=True,bbox_inches='tight', format='pdf')

# ---------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------
# plt.savefig(
#     "20210104_pleiotropyscatter.png",
#     transparent=True,
#     dpi=600,
#     bbox_inches="tight",
# )
#####################################################################################
#####################################################################################
#####################################################################################
flierprops = dict(marker="o", markersize=2)

to_plot = ["kd_mean_chimera_H1", "kd_mean_chimera_H9", "kd_mean_chimera_H3"]

to_plot_threshold = [7,7,6.5]

fig, axes = plt.subplots(
    nrows=4, ncols=1,
    #figsize=(1.8, 4.5),
    figsize=(1.5*1.3, 4.5*1.3),
    sharex=True,
    dpi=300
)

# If you only need 3 plots, ignore the 4th axis or remove it later
for idx in range(len(to_plot)):
    ax = axes[idx]
    sns.boxplot(
        x="mut_num",
        y=to_plot[idx],
        data=HA_nonchimera_nonoise,
        palette="plasma",
        saturation=1,
        flierprops=flierprops,
        ax=ax,
        width=0.7,
    )
    
    ax.set_ylabel(f"$-\log K_D ${to_plot[idx].split("_")[-1]}", fontsize=6, labelpad=-1)

    # Y locator / labels
    max_val = HA_nonchimera_nonoise[to_plot[idx]].max()
    y_numerical_labels = np.arange(to_plot_threshold[idx], np.ceil(max_val))
    y_locator = FixedLocator(y_numerical_labels)
    ax.yaxis.set_major_locator(y_locator)
    ax.set_yticklabels([f"≤ {y_numerical_labels[0]}"]+ [str(x) for x in y_numerical_labels[1:]])
    ax.set_ylim(min(y_numerical_labels)-.3, np.ceil(max_val))
    ax.axhline(y=to_plot_threshold[idx], linestyle="dashed", linewidth=.3, color="black")
    
    #####
    # ax.yaxis.set_label_position('right')   # move label to right
    # ax.yaxis.tick_right()                  # move ticks to right too



    for container in ax.containers:
        for box in container:
            current_colour = box.box.get_facecolor()
            box.fliers.set_markerfacecolor(current_colour)
            box.fliers.set_markeredgecolor(current_colour)

# Read in Angelas data 

AP_CR6261_data= pd.read_csv("/Users/Alexandra/Desktop/Github/chimeric_bNAbs/process_sequencing_fit_Kds/replicate_correlation_graphs/AP_CR6261_evo_data_translated.csv")
AP_CR6261_data['lm_name'] = AP_CR6261_data[lm_input_mut_order].astype(str).agg(''.join, axis=1)
AP_CR6261_data['CDR3']=1

AP_CR9114_data= pd.read_csv("/Users/Alexandra/Desktop/Github/chimeric_bNAbs/process_sequencing_fit_Kds/replicate_correlation_graphs/AP_CR9114_evo_data_translated.csv")
AP_CR9114_data['lm_name'] = AP_CR9114_data[lm_input_mut_order].astype(str).agg(''.join, axis=1)
AP_CR9114_data['CDR3']=0

join_angela_data = pd.concat([AP_CR9114_data,AP_CR6261_data])
AP_data_merged = HA_nonchimera_nonoise.merge(join_angela_data, on=['lm_name', 'CDR3'], suffixes=('_chimera', '_AP'))


idx=3
ax = axes[idx]
sns.boxplot(
    x="mut_num",
    y='fluB_mean',
    data=AP_data_merged.loc[AP_data_merged.CDR3==0],
    palette="plasma",
    saturation=1,
    flierprops=flierprops,
    ax=ax,
    width=0.7,
)

ax.set_ylabel(f"$-\log K_D$ fluB*", fontsize=6, labelpad=-1)


# Y locator / labels
max_val = AP_data_merged['fluB_mean'].max()
y_numerical_labels = np.arange(6, np.ceil(max_val))
y_locator = FixedLocator(y_numerical_labels)
ax.yaxis.set_major_locator(y_locator)
ax.set_yticklabels([f"≤ {y_numerical_labels[0]}"]+ [str(x) for x in y_numerical_labels[1:]])
ax.set_ylim(min(y_numerical_labels)-.3, np.ceil(max_val))
ax.axhline(y=6, linestyle="dashed", linewidth=0.5, color="black")

# #####
# ax.yaxis.set_label_position('right')   # move label to right
# ax.yaxis.tick_right()                  # move ticks to right too

for container in ax.containers:
    for box in container:
        current_colour = box.box.get_facecolor()
        box.fliers.set_markerfacecolor(current_colour)
        box.fliers.set_markeredgecolor(current_colour)

for ax in axes:
    
    ax.set_xlabel("", fontsize=8)
    #ax.set_ylabel("", fontsize=8, labelpad=0)

    # X ticks
    ax.set_xticklabels([str(x) if x % 2 == 0 else "" for x in np.arange(0, 11, 1)])
    ax.tick_params(
        axis="x",
        which="both",
        bottom=True,
        top=False,
        labelbottom=True,
        labelsize=6,
        length=2,
        pad=0.3,

    )

    # Y ticks
    ax.tick_params(
        axis="y",
        labelsize=6,
        pad=0.5,
        length=2

    )


axes[3].set_xlabel("# SNVs", fontsize=6)

fig.tight_layout()
plt.savefig('boxplot_pleiotropy_SI.pdf', transparent=True,bbox_inches='tight', format='pdf')
plt.show()

    
    
    
#####################################################################################
#####################################################################################
#####################################################################################
antigens = ["H1","H9","H3"]

heatmap_of_binders = np.zeros((10, 4))
all_CR9114_muts = ["S83F","A65T"]+CR9114_muts
for i in range(0,3):
    binders = HA_nonchimera.loc[HA_nonchimera[f"low_Kd_{antigens[i]}"]==0]
    for j, mut in enumerate(all_CR9114_muts):
        
        heatmap_of_binders[j,i] = np.mean(binders[str(mut)]==1)


ap_supp_data = pd.read_csv("/Users/Alexandra/Desktop/Github/chimeric_bNAbs/ax_to_the_head/20210427_HA_unadj_fil_merg.csv",
                                dtype={"variant": str})

ap_term_to_mut ={'1':'30','2':'35','3':'36','4':'57','5':'64','6':'65','7':'66','8':'79','9':'82','10':'83','11':'84','12':'85','13':'92','14':'95','15':'103','16':'113'}
ap_term_to_mut_inv = {v:k for k,v in ap_term_to_mut.items()}
idx_to_chimera_name = {x:"pos"+ap_term_to_mut_inv[x[1:3]] for x in all_CR9114_muts}

binds_fluB_angela = ap_supp_data.loc[ap_supp_data.fluB_mean>6]


for j, mut in enumerate(all_CR9114_muts):
    heatmap_of_binders[j,3] = np.mean(binds_fluB_angela[idx_to_chimera_name[mut]]==1)


# Now grab the same data for CR6261
heatmap_of_6261binders = np.zeros((8, 2))
all_CR6261_muts = ["S83F","A65T"]+CR6261_muts
for i in range(0,2):
    binders = HA_nonchimera_CR6261.loc[HA_nonchimera_CR6261[f"low_Kd_{antigens[i]}"]==0]
    for j, mut in enumerate(all_CR6261_muts):
        heatmap_of_6261binders[j,i] = np.mean(binders[str(mut)]==1)

################
# ---- Manual layout: every cell is CELL_W x CELL_H inches in both heat maps ----
CELL_W, CELL_H = 0.40, 0.40          # tweak these to resize BOTH heat maps

n_cols_top, n_rows_top = heatmap_of_binders.shape        # 10 mutations, 4 antigens
n_cols_bot, n_rows_bot = heatmap_of_6261binders.shape    # 8 mutations, 2 antigens

LEFT, RIGHT = 0.8, 1.0               # margins for y labels / colorbar label (in)
BOTTOM, TOP = 0.8, 0.2               # margins for rotated x labels (in)
GAP = 0.8                            # space between heat maps for the top x labels (in)
CBAR_PAD, CBAR_W = 0.15, 0.15        # colorbar offset and width (in)

top_w, top_h = n_cols_top * CELL_W, n_rows_top * CELL_H
bot_w, bot_h = n_cols_bot * CELL_W, n_rows_bot * CELL_H

fig_w = LEFT + top_w + CBAR_PAD + CBAR_W + RIGHT
fig_h = BOTTOM + bot_h + GAP + top_h + TOP
fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)

def add_axes_in(left, bottom, width, height):
    """Add an axes using inches measured from the figure's bottom-left corner."""
    return fig.add_axes([left / fig_w, bottom / fig_h, width / fig_w, height / fig_h])

bot_bottom = BOTTOM
top_bottom = BOTTOM + bot_h + GAP

ax_top = add_axes_in(LEFT, top_bottom, top_w, top_h)
ax_cbar = add_axes_in(LEFT + top_w + CBAR_PAD, top_bottom, CBAR_W, top_h)
ax_bot = add_axes_in(LEFT, bot_bottom, bot_w, bot_h)
axes_2 = [ax_top, ax_bot]

color_pal = 'Purples'
global_vmin = .4

hm_data = sns.heatmap(heatmap_of_binders.T,
            vmin=global_vmin,
            vmax=1,
            ax=ax_top,
            cbar_ax=ax_cbar,
            yticklabels=antigens + ["fluB*"],
            xticklabels=all_CR9114_muts,
            cmap=color_pal,
            cbar_kws=dict(ticks=[.5, .75, 1], label="P(SNV | variant binds)"),
            annot_kws={"size": 20},
            
            )

cbar = ax_top.collections[0].colorbar
cbar.outline.set_visible(True)
cbar.outline.set_edgecolor("black")
cbar.outline.set_linewidth(1)

ax_top.tick_params(axis='x', rotation=45)
ax_top.tick_params(axis='y', rotation=0)

for _, spine in hm_data.spines.items():
    spine.set_visible(True)
    spine.set_color("black")
    spine.set_linewidth(1)


hm_data = sns.heatmap(heatmap_of_6261binders.T,
            vmin=global_vmin,
            vmax=1,
            ax=ax_bot,
            yticklabels=antigens[0:2],
            xticklabels=all_CR6261_muts,
            cmap=color_pal,
            annot_kws={"size": 20},
            cbar=False)

ax_bot.tick_params(axis='x', rotation=45)
ax_bot.tick_params(axis='y', rotation=0)

for _, spine in hm_data.spines.items():
    spine.set_visible(True)
    spine.set_color("black")
    spine.set_linewidth(1)
    
LABEL_SIZE = 14     # x/y tick labels
CBAR_SIZE = 14      # colorbar label and tick numbers

# Top heat map (put this after the top sns.heatmap call)
ax_top.tick_params(axis='x', rotation=45, labelsize=LABEL_SIZE)
ax_top.tick_params(axis='y', rotation=0, labelsize=LABEL_SIZE)

cbar = ax_top.collections[0].colorbar
cbar.set_label("P(SNV | variant binds)", fontsize=CBAR_SIZE)
cbar.ax.tick_params(labelsize=CBAR_SIZE)
cbar.outline.set_visible(True)
cbar.outline.set_edgecolor("black")
cbar.outline.set_linewidth(1)

# Bottom heat map (put this after the bottom sns.heatmap call)
ax_bot.tick_params(axis='x', rotation=45, labelsize=LABEL_SIZE)
ax_bot.tick_params(axis='y', rotation=0, labelsize=LABEL_SIZE)

plt.savefig('heatmap_nonchimera_both_abs_SI.pdf', transparent=True,bbox_inches='tight', format='pdf')
plt.show()
