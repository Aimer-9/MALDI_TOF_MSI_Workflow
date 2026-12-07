"""Render common-scale ion maps in native raster coordinates."""


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw_maps(path, datasets, arrays, label, masks, unit):
    pooled = np.concatenate([arr[mask] for arr,mask in zip(arrays,masks) if np.any(mask)])
    maximum = np.percentile(pooled, 99) if len(pooled) else 0
    fig, panels = plt.subplots((len(datasets)+4)//5, 5, figsize=(14, 5.8), squeeze=False,
                               constrained_layout=True)
    for ax, acquisition, data, mask in zip(panels.flat, datasets, arrays, masks):
        x, y = acquisition.x, acquisition.y
        grid = np.full((y.max()-y.min()+1, x.max()-x.min()+1), np.nan)
        grid[y[mask]-y.min(), x[mask]-x.min()] = data[mask]
        image = ax.imshow(grid, origin="upper", cmap="magma", vmin=0, vmax=max(maximum,1e-15))
        ax.set_title("-".join(acquisition.id.split("-")[-2:]))
        ax.set_axis_off()
    for ax in list(panels.flat)[len(datasets):]:
        ax.set_axis_off()
    fig.colorbar(image, ax=list(panels.flat), label=unit, shrink=.8)
    fig.suptitle(label)
    fig.savefig(path, dpi=145)
    plt.close(fig)
