"""Compare native and vertically reflected coronal views of the retained atlas levels."""

import argparse
import json
from .mouse_atlas_screen import hemisphere_array, screen_hemisphere
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from msi_workflow.spatial.atlas.mouse_atlas_screen import COLORS, REGIONS, read_nrrd, simplify_atlas


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("screen_or_output",type=Path)
    parser.add_argument("output",type=Path,nargs="?")
    args = parser.parse_args(argv)
    template = read_nrrd(args.atlas / "average_template_100.nrrd")
    annotation = read_nrrd(args.atlas / "annotation_100.nrrd")
    levels=(52,87)
    if args.output is None:
        args.output=args.screen_or_output
    else:
        screen=args.screen_or_output
        config=json.loads((screen/"summary.json").read_text())
        shown=[int(r["allen_ap_um"]//100) for r in config.get("shown",[])][:2]
        if shown:
            levels=tuple((shown*2)[:2])
        annotation=hemisphere_array(annotation,screen_hemisphere(screen))
    labels = simplify_atlas(annotation, args.atlas / "structures.json")

    fig, axes = plt.subplots(2, 2, figsize=(8, 6), layout="constrained")
    fig.suptitle("Allen CCFv3 coronal candidates")
    for row, ap in zip(axes,levels):
        vmax = np.percentile(template[ap][annotation[ap] > 0], 98)
        for ax, step, direction in zip(row, (1, -1), ("Dorsal up", "Ventral up · orientation fitted to MSI")):
            ax.imshow(template[ap, ::step, :], cmap="gray", vmin=0, vmax=vmax)
            regions = labels[ap, ::step, :]
            for region_id, color in enumerate(COLORS[2:], start=2):
                mask = regions == region_id
                if mask.any():
                    ax.contour(mask, levels=[0.5], colors=[color], linewidths=1)
            ax.set_title(f"CCF AP {ap / 10:.1f} mm · {direction}", fontsize=10)
            ax.set_xlabel("Left–right atlas axis")
            ax.set_ylabel("Dorsal–ventral atlas axis")
            ax.set_xticks([])
            ax.set_yticks([])
    handles = [
        Line2D([], [], color=color, label=region)
        for color, region in zip(COLORS[2:], REGIONS[2:])
    ]
    fig.legend(handles=handles, ncols=4, loc="outside lower center", frameon=False)
    fig.savefig(args.output, dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    main()
