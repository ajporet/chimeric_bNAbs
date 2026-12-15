import matplotlib.pyplot as plt

BLOCK_WIDTH = 3      # inches
HEIGHT_RATIO = 1   # width / height

mod_fontsize = 8

def new_chimera_figure(ncols=1, nrows=1, height_ratio=HEIGHT_RATIO,scale_block=1, **subplots_kwargs):
    # total width in "blocks"
    width = BLOCK_WIDTH * ncols * scale_block
    
    # base height for a 1-row layout
    base_height = BLOCK_WIDTH / height_ratio * scale_block
    
    # scale height by number of rows (more rows → taller figure)
    height = base_height * nrows
    
    fig, ax = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(width, height),
        dpi=300,
        **subplots_kwargs
    )
    return fig, ax