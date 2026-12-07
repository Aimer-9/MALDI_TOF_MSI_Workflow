"""Transfer affine and non-rigid atlas projections to the original 1_0000 slide photo."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
from scipy.ndimage import map_coordinates, zoom

from msi_workflow.spatial.photo import (
    IMAGE_PATCH, SEARCH_PIXELS, coarse_offset, local_matches, normalized_match,
    refine_affine, texture, transfer_points, vertex,
)

from msi_workflow.spatial.atlas.mouse_atlas_screen import COLORS, REGIONS, load_masks, read_nrrd, simplify_atlas, slug
from msi_workflow.tables import write_table
from msi_workflow.spatial.region_optical import open_overview, raster_to_image


def plot_slide(photo,slices,polygons,points,stencils,caption):
    fig,ax=plt.subplots(figsize=(16.5,6.3),layout="constrained")
    ax.imshow(photo)
    for i,sl in enumerate(slices):
        xy=points[i]
        poly=polygons[i]
        if stencils is not None:
            region=stencils[i]
            labeled=region>=2
            ax.scatter(*xy[labeled].T,c=np.array(COLORS)[region[labeled]],s=2.1,lw=0,alpha=.68,
                       rasterized=True)
        ax.plot(*np.vstack((poly,poly[0])).T,lw=.55,color="white",alpha=.8)
        label_x=poly[:,0].mean()
        label_y=poly[:,1].min()-22
        ax.text(label_x,label_y,slug(sl.id),ha="center",va="bottom",color="white",fontsize=9,
                bbox=dict(facecolor="#121917",alpha=.73,edgecolor="none",pad=2))
    ax.set_xlim(0,photo.shape[1]-1)
    ax.set_ylim(photo.shape[0]-1,0)
    ax.set_axis_off()
    fig.suptitle(caption,fontsize=15)
    if stencils is not None:
        fig.legend(handles=[Line2D([],[],color=COLORS[i],lw=0,marker="s",label=REGIONS[i])
                            for i in range(2,len(REGIONS))],ncols=4,loc="outside lower center",
                   frameon=False)
    return fig


def sampled_atlas(labels,warp,sl,method):
    with np.load(warp) as data:
        ap=int(data["atlas_ap_index"])
        lx=sl.x-int(data["target_x_origin"])
        ly=sl.y-int(data["target_y_origin"])
        coord=data[f"atlas_xy_{method}"][ly,lx]
        if not np.all(data["target_outline"][ly,lx]):
            raise ValueError(f"{sl.id}: the warp field misses original MSI pixels")
        dorsal=coord[:,1]
        lateral=coord[:,0]
        return map_coordinates(labels[ap],(dorsal,lateral),order=0).astype(np.uint8)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("atlas","roi_masks","warp_fields","raw","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args(argv)
    slices=load_masks(args.roi_masks)
    source,source_scale=open_overview(args.raw/"1_0002.jpg")
    target,_=open_overview(args.raw/"1_0000.jpg")
    src_texture=texture(source)
    target_texture=texture(target)
    # Both photographs show the same glass slide, with the fiducials in
    # opposing corners. Resize the acquisition preview, then rotate it 180°.
    scaled=zoom(src_texture,np.array(target_texture.shape)/src_texture.shape,
                order=1,prefilter=False)[::-1,::-1]
    rough=coarse_offset(scaled,target_texture)
    matches=local_matches(scaled,target_texture,rough)
    fit,center,estimates,errors=refine_affine(matches)
    points,polygons,coverage=[],[],[]
    match_array=np.array(matches)
    for sl in slices:
        photo,xy,outline,*_=raster_to_image(sl,args.raw)
        if photo!="1_0002.jpg":
            raise ValueError(f"{sl.id}: unexpected acquisition photo {photo}")
        plotted,boundary=(transfer_points(values,source_scale,source.shape[:2],target.shape[:2],fit,center)
                          for values in (xy,outline))
        if not np.all((plotted>=0)&(plotted<np.array(target.shape[1::-1]))):
            raise ValueError(f"{sl.id}: mapped pixels outside 1_0000.jpg")
        margin=18
        box=np.all((estimates>=boundary.min(0)-margin)&(estimates<=boundary.max(0)+margin),axis=1)
        held=box&match_array[:,5].astype(bool)
        if held.sum()<3 or np.max(errors[held])>2.5:
            raise ValueError(f"{sl.id}: insufficient held-out image agreement near section")
        coverage.append((sl.id,len(plotted),int(held.sum()),float(np.percentile(errors[held],95))))
        points.append(plotted)
        polygons.append(boundary)
    labels=simplify_atlas(read_nrrd(args.atlas/"annotation_100.nrrd"),args.atlas/"structures.json")
    variants=sorted(args.warp_fields.glob("ap_*"))
    if len(variants)!=2:
        raise ValueError("Expected the two retained candidate registrations")
    args.out.mkdir(parents=True,exist_ok=False)
    write_table(args.out/"registration_checks.tsv",
                ("acquisition","displayed_msi_pixels","held_out_photo_patches_near_slice","p95_error_preview_px"),coverage)
    write_table(args.out/"matched_photo_patches.tsv",
                ("source_rotated_x","source_rotated_y","matched_target_x","matched_target_y","correlation",
                 "heldout","transformed_x","transformed_y","error_preview_px"),
                [(*pair,*est,error) for pair,est,error in zip(matches,estimates,errors)])
    with PdfPages(args.out/"whole_slide_brain_regions.pdf") as pdf:
        fig=plot_slide(target,slices,polygons,points,None,"1_0000.jpg · acquisition map in original photo orientation")
        fig.savefig(args.out/"whole_slide_acquisition_map.png",dpi=185)
        pdf.savefig(fig)
        plt.close(fig)
        for variant in variants:
            ap=int(variant.name.split("_")[1])
            for method in ("affine","selected"):
                stencils=[sampled_atlas(labels,variant/f"{sl.id}.npz",sl,method) for sl in slices]
                caption=f"1_0000.jpg · candidate AP {ap/1000:.1f} mm · "
                caption+="affine" if method=="affine" else "QC-selected in-plane registration"
                fig=plot_slide(target,slices,polygons,points,stencils,caption)
                if method=="selected":
                    fig.savefig(args.out/f"whole_slide_regions_ap{ap}.png",dpi=185)
                pdf.savefig(fig)
                plt.close(fig)
    payload={
        "base_photo":"1_0000.jpg","acquisition_photo":"1_0002.jpg","display_photo_original_orientation":True,
        "photo_preview_shape":list(target.shape[:2]),"initial_rotation_deg":180,
        "coarse_shift_preview_px":rough.tolist(),"affine_matrix_centered":fit.tolist(),
        "affine_source_center":center.tolist(),
        "sections":len(slices),"total_msi_pixels":sum(len(p) for p in points),
        "matched_photo_patches":len(matches),"heldout_photo_patches":int(match_array[:,5].sum()),
        "heldout_p95_preview_px":float(np.percentile(errors[match_array[:,5].astype(bool)],95)),
        "warp_source":"affine and QC-selected fields from the two retained 2D atlas candidates",
        "anatomical_labels":"candidate atlas projections",
    }
    (args.out/"summary.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2),flush=True)


if __name__=="__main__":
    main()
