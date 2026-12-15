#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 17:53:30 2026

@author: Alexandra
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

THRESH_LOW = 1.0   # replace with your actual thresh_low
THRESH_HIGH = 5.0 # replace with your actual thresh_high
OUTPUT = f"distance_scalebar_{THRESH_LOW}.pdf"

# These are the exact color stops in get_magma_color()
colors = [
    (0.1, 0.1, 0.1),
    (0.2, 0.2, 0.2),
    (0.5, 0.5, 0.5),
    (0.8, 0.8, 0.8),
    (0.9, 0.9, 0.9),
]

cmap = LinearSegmentedColormap.from_list("custom_distance", colors)
norm = Normalize(vmin=THRESH_LOW, vmax=THRESH_HIGH)

fig, ax = plt.subplots(figsize=(1.4, 4))
fig.subplots_adjust(left=0.25, right=0.65, top=0.95, bottom=0.08)

mappable = ScalarMappable(norm=norm, cmap=cmap)
mappable.set_array([])

cbar = fig.colorbar(mappable, cax=ax, orientation="vertical")
cbar.ax.tick_params(labelsize=12)  # Font size of tick labels

cbar.set_label("minimum distance from ab to HA (Å)", fontsize=12)
cbar.set_ticks(np.arange(THRESH_LOW, THRESH_HIGH+1))

fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
plt.show()

print(f"Saved {OUTPUT}")