"""Affine and thin-plate-spline registration of MSI outlines to candidate atlas slices."""
import argparse
from .mouse_atlas_screen import hemisphere_array, screen_hemisphere
from dataclasses import dataclass
import json
from pathlib import Path

import contourpy
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree

from msi_workflow.spatial.atlas.mouse_atlas_screen import (
    COLORS, REGIONS, load_masks, read_nrrd, simplify_atlas, slug,
)
from msi_workflow.tables import read_table as table, write_table
from msi_workflow.spatial.region_optical import open_overview, raster_to_image


STEP_UM = 100
ANGLES = np.linspace(0, 2*np.pi, 96, endpoint=False)
FOLDS = np.arange(len(ANGLES)) // 8 % 4
ROTATIONS = np.arange(-12,13,3)
SMOOTHING = (.030, .003)
MAX_SHIFT = 8.
MIN_JACOBIAN, MAX_JACOBIAN = .35, 3.


@dataclass
class Outline:
    points: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    tree: cKDTree


@dataclass
class Trial:
    method: str
    rotation: int
    smoothing: float
    cv_mae: float
    cv_p95: float
    dice: float
    min_jacobian: float
    max_jacobian: float
    max_shift: float
    mapped: np.ndarray
    passed: bool


def extract_outline(mask):
    generator=contourpy.contour_generator(z=np.pad(mask,1).astype(float),line_type="Separate")
    lines=generator.lines(.5)
    if not lines:
        raise ValueError("No contour at the foreground boundary")
    points=max(lines,key=len)-1
    y,x=np.where(mask)
    center=np.array([np.mean(x),np.mean(y)])
    scale=np.ptp(points,axis=0)/2
    if np.any(scale<1):
        raise ValueError("Degenerate slice contour")
    # Subsample longer segments as well as marching-square vertices, so the
    # held-contour distances are not dominated by the spacing of vertices.
    start,end=points[:-1],points[1:]
    locations=np.linspace(0,1,5,endpoint=False)
    dense=(start[:,None]+locations[None,:,None]*(end-start)[:,None]).reshape(-1,2)
    return Outline(points,center,scale,cKDTree(dense))


def radial_points(outline, angles):
    # Cast rays in an aspect-normalized frame. Ray intersections retain
    # rounded lobes and treat multiple crossings as an outer-contour cue.
    xy=(outline.points-outline.center)/outline.scale
    start=xy[:-1]
    edge=xy[1:]-start
    result=[]
    for theta in angles:
        ray=np.array([np.cos(theta),np.sin(theta)])
        denom=ray[0]*edge[:,1]-ray[1]*edge[:,0]
        weight=np.divide(start[:,0]*ray[1]-start[:,1]*ray[0],denom,
                         out=np.full(len(edge),np.inf),where=abs(denom)>1e-12)
        dist=np.divide(start[:,0]*edge[:,1]-start[:,1]*edge[:,0],denom,
                       out=np.full(len(edge),np.nan),where=abs(denom)>1e-12)
        keep=(weight>=0)&(weight<=1)&(dist>0)&np.isfinite(dist)
        if not np.any(keep):
            raise ValueError("An outline ray missed the foreground boundary")
        result.append(outline.center+outline.scale*(ray*np.max(dist[keep])))
    return np.array(result)


def atlas_candidates(source, atlas_screen):
    options={}
    for row in table(atlas_screen/"coronal_level_scores.tsv"):
        if row["within_screen_tolerance"]!="True":
            continue
        ap=int(row["allen_ap_index"])
        orientation=row["vertical_orientation"]
        if (ap,orientation) in options:
            continue
        plane=source[ap] if orientation=="native_dv" else source[ap,::-1,:]
        mask=binary_fill_holes(plane>0)
        outline=extract_outline(mask)
        anchor=np.array([radial_points(outline,ANGLES+np.deg2rad(a)) for a in ROTATIONS])
        options[ap,orientation]=(mask,outline,anchor)
    if not options:
        raise ValueError("The previous outline screen did not retain any candidates")
    return options


def apply_affine(points, matrix):
    return points@matrix[:2]+matrix[2]


def fit_affine(source, atlas_anchors, train, tree):
    candidates=[]
    for angle,aligned in zip(ROTATIONS,atlas_anchors):
        matrix=np.linalg.lstsq(np.c_[source[train],np.ones(train.sum())],aligned[train],rcond=None)[0]
        axes=matrix[:2]
        singular=np.linalg.svd(axes,compute_uv=False)
        if np.linalg.det(axes)<=0 or singular.min()<.60 or singular.max()>1.65:
            continue
        prediction=apply_affine(source[train],matrix)
        # Prefer a small rotation when there is little evidence for a larger one.
        error=tree.query(prediction)[0].mean()+abs(angle)*.004
        candidates.append((error,angle,matrix,aligned))
    if not candidates:
        raise ValueError("No orientation-preserving affine fit under the scale bounds")
    _,angle,matrix,tied=min(candidates,key=lambda row:row[0])
    return matrix,tied,int(angle)


def spline_fit(points, atlas, affine, training, center, smoothing):
    normalized=(points[training]-center)/100
    residual=atlas[training]-apply_affine(points[training],affine)
    return RBFInterpolator(normalized,residual,smoothing=smoothing,kernel="thin_plate_spline",degree=1)


def sample_image(image, mapped):
    x=np.rint(mapped[...,0]).astype(int)
    y=np.rint(mapped[...,1]).astype(int)
    valid=(y>=0)&(x>=0)&(y<image.shape[0])&(x<image.shape[1])
    out=np.zeros(x.shape,dtype=image.dtype)
    out[valid]=image[y[valid],x[valid]]
    return out


def area_change(field, affine, mask):
    # Compute the target-to-atlas Jacobian relative to the fitted affine.
    dx_dy,dx_dx=np.gradient(field[:,:,0])
    dy_dy,dy_dx=np.gradient(field[:,:,1])
    determinant=(dx_dx*dy_dy-dx_dy*dy_dx)/np.linalg.det(affine[:2])
    return float(np.min(determinant[mask])),float(np.max(determinant[mask]))


def dice(left,right):
    return 2*float(np.sum(left&right))/float(left.sum()+right.sum())


def all_trials(mask,src,src_anchors,atlas_mask,atlas,atlas_anchors,eligible=None):
    if eligible is None:
        eligible=np.ones(len(src_anchors),dtype=bool)
    cv=[[] for _ in range(1+len(SMOOTHING))]
    for i in np.unique(FOLDS):
        validation=(FOLDS==i)&eligible
        if not validation.any():
            continue
        fit=(FOLDS!=i)&eligible
        affine,matched,_=fit_affine(src_anchors,atlas_anchors,fit,atlas.tree)
        held=src_anchors[validation]
        transformed=apply_affine(held,affine)
        cv[0].extend(atlas.tree.query(transformed)[0])
        for j,reg in enumerate(SMOOTHING,start=1):
            spline=spline_fit(src_anchors,matched,affine,fit,src.center,reg)
            predicted=transformed+spline((held-src.center)/100)
            cv[j].extend(atlas.tree.query(predicted)[0])
    iy,ix=np.indices(mask.shape)
    locations=np.column_stack((ix.ravel(),iy.ravel()))
    fit=eligible
    affine,matched,rotation=fit_affine(src_anchors,atlas_anchors,fit,atlas.tree)
    linear=apply_affine(locations,affine).reshape(*mask.shape,2)
    trials=[]
    for j,method in enumerate(("affine","tps_strong","tps_moderate")):
        if j==0:
            warped=linear
            low=high=1.
            shift=0.
            reg=0.
        else:
            reg=SMOOTHING[j-1]
            spline=spline_fit(src_anchors,matched,affine,fit,src.center,reg)
            warped=linear+spline((locations-src.center)/100).reshape(*mask.shape,2)
            shift=float(np.max(np.linalg.norm(warped[mask]-linear[mask],axis=1)))
            low,high=area_change(warped,affine,mask)
        valid=low>=MIN_JACOBIAN and high<=MAX_JACOBIAN and shift<=MAX_SHIFT
        trials.append(Trial(method,rotation,reg,float(np.mean(cv[j])),float(np.percentile(cv[j],95)),
                            dice(mask,sample_image(atlas_mask,warped)),low,high,shift,warped,valid))
    baseline=trials[0]
    improving=[row for row in trials[1:] if row.passed
               and row.cv_mae <= baseline.cv_mae-max(.05,.10*baseline.cv_mae)
               and row.cv_p95 <= 1.05*baseline.cv_p95]
    if not improving:
        return trials,baseline
    best=min(r.cv_mae for r in improving)
    return trials,next(row for row in improving if row.cv_mae<=best+.05)


def fit_candidates(slices, candidates):
    indexed={}
    trial_rows=[]
    for s in slices:
        source=extract_outline(s.mask)
        rays=radial_points(source,ANGLES)
        for (ap,orient),(target,outline,atlas_anchors) in candidates.items():
            trials,chosen=all_trials(s.mask,source,rays,target,outline,atlas_anchors)
            indexed[s.id,ap,orient]=(trials[0],chosen)
            trial_rows.extend((s.id,ap*STEP_UM,orient,row.method,row.rotation,row.smoothing,
                               row.cv_mae*STEP_UM,row.cv_p95*STEP_UM,row.dice,row.min_jacobian,
                               row.max_jacobian,row.max_shift*STEP_UM,row.passed,row is chosen)
                              for row in trials)
        print(f"Fit candidate atlas planes for {slug(s.id)}",flush=True)
    return indexed,trial_rows


def candidate_summary(indexed,slices,candidates,out):
    records=[]
    for ap,orient in candidates:
        fits=[indexed[s.id,ap,orient] for s in slices]
        original=np.array([a.cv_mae for a,_ in fits])*STEP_UM
        corrected=np.array([b.cv_mae for _,b in fits])*STEP_UM
        outline_dice=np.array([a.dice for a,_ in fits])
        final_dice=np.array([b.dice for _,b in fits])
        records.append((ap,orient,float(np.mean(original)),float(np.mean(corrected)),
                        float(np.median(outline_dice)),float(np.median(final_dice)),
                        sum(b.method!="affine" for _,b in fits)))
    records.sort(key=lambda row:row[3])
    write_table(out,("allen_ap_index","vertical_orientation","affine_mean_held_boundary_error_um",
                     "selected_mean_held_boundary_error_um","affine_median_outline_dice","selected_median_outline_dice",
                     "sections_using_nonrigid"),records)
    return records


def which_to_show(records):
    best=records[0]
    distinct=next((r for r in records if abs(r[0]-best[0])>=15),None)
    shown=[best]+([distinct] if distinct else [])
    return shown


def panel_on_photo(ax,s,trial,regions,pts,image,polygon,scale):
    xy=pts*scale
    outline=polygon*scale
    low=np.maximum(np.floor(outline.min(0)-20).astype(int),0)
    high=np.minimum(np.ceil(outline.max(0)+20).astype(int),[image.shape[1],image.shape[0]])
    x0,y0=low
    x1,y1=high
    ax.imshow(image[y0:y1,x0:x1],extent=(x0,x1,y1,y0))
    ax.plot(*np.vstack((outline,outline[0])).T,color="white",lw=.55,alpha=.8)
    projected=sample_image(regions,trial.mapped)[s.grid_y,s.grid_x]
    keep=projected>=2
    ax.scatter(*xy[keep].T,c=np.array(COLORS)[projected[keep]],s=3.5,lw=0,alpha=.64,rasterized=True)
    ax.set_xlim(x0,x1)
    ax.set_ylim(y1,y0)
    ax.axis("off")


def plot_overlays(path,preview,slices,labels,indexed,records,raw):
    cache={}
    handles=[Line2D([],[],marker="s",color=COLORS[i],label=REGIONS[i],lw=0)
             for i in range(2,len(REGIONS))]
    with PdfPages(path) as pdf:
        for serial,s in enumerate(slices):
            image,points,polygon,*_=raster_to_image(s,raw)
            if image not in cache:
                cache[image]=open_overview(raw/image)
            data,scale=cache[image]
            fig,axs=plt.subplots(len(records),3,figsize=(12,3.1*len(records)),
                                 layout="constrained",squeeze=False)
            for row,(ap,orient,*_) in enumerate(records):
                affine,selected=indexed[s.id,ap,orient]
                region=labels[ap] if orient=="native_dv" else labels[ap,::-1,:]
                for ax,trial in zip(axs[row],(affine,selected)):
                    panel_on_photo(ax,s,trial,region,points,data,polygon,scale)
                    ax.set_title(f"AP {ap/10:.1f} mm · {orient.replace('_',' ')}\n"
                                 f"{trial.method.replace('_',' ')} · held error {trial.cv_mae*STEP_UM:.0f} µm",
                                 fontsize=10)
                ax=axs[row,2]
                delta=np.linalg.norm(selected.mapped-affine.mapped,axis=2)*STEP_UM
                heat=ax.imshow(np.ma.masked_where(~s.mask,delta),cmap="viridis",vmin=0,vmax=MAX_SHIFT*STEP_UM)
                field=np.where(s.mask[:,:,None],selected.mapped,np.nan)
                for dim in (0,1):
                    levels=np.arange(np.nanmin(field[:,:,dim])+4,np.nanmax(field[:,:,dim]),8)
                    if len(levels):
                        ax.contour(field[:,:,dim],levels=levels,linewidths=.55,colors="white",alpha=.72)
                ax.axis("off")
                ax.set_title("Warped atlas grid and displacement",fontsize=9)
                fig.colorbar(heat,ax=ax,label="Displacement (µm)",shrink=.7)
            fig.suptitle(f"{slug(s.id)} · contour-registered atlas alternatives with provisional regions")
            fig.legend(handles=handles,ncols=len(handles),loc="outside lower center",frameon=False)
            pdf.savefig(fig)
            if serial==0:
                fig.savefig(preview,dpi=150)
            plt.close(fig)


def save_candidate_fields(out,slices,chosen,indexed,native_height):
    """Save inverse maps for the displayed alternatives in native atlas coordinates."""
    out.mkdir()
    for ap,orient,*_ in chosen:
        group=out/f"ap_{ap*STEP_UM}_{orient}"
        group.mkdir()
        for s in slices:
            affine,selected=indexed[s.id,ap,orient]
            maps=[trial.mapped.astype(np.float32) for trial in (affine,selected)]
            if orient=="reversed_dv":
                for mapped in maps:
                    mapped[...,1]=native_height-1-mapped[...,1]
            np.savez_compressed(
                group/f"{s.id}.npz",
                target_x_origin=int(s.x.min()),target_y_origin=int(s.y.min()),
                raster_step_um=STEP_UM,atlas_ap_index=ap,atlas_xy_affine=maps[0],
                atlas_xy_selected=maps[1],target_outline=s.mask,method=selected.method,
            )


def score_figure(records,output):
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for orient in sorted({row[1] for row in records}):
        rows=sorted([r for r in records if r[1]==orient])
        for ax,columns,metric in zip(axes,((2,3),(4,5)),
                                     ("Held boundary error (µm)","Full outline Dice")):
            for i,linestyle in zip(columns,("--","-")):
                title=("Affine" if linestyle=="--" else "Selected")
                ax.plot([r[0]/10 for r in rows],[r[i] for r in rows],
                        marker="o",ms=3,ls=linestyle,label=f"{title} · {orient.replace('_',' ')}")
            ax.set_xlabel("Allen CCF AP (mm from anterior template origin)")
            ax.set_ylabel(metric)
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(output,dpi=170)
    plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("atlas","outline_screen","masks","raw","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args(argv)
    annotation=hemisphere_array(read_nrrd(args.atlas/"annotation_100.nrrd"),screen_hemisphere(args.outline_screen))
    labels=simplify_atlas(annotation,args.atlas/"structures.json")
    options=atlas_candidates(annotation,args.outline_screen)
    slices=load_masks(args.masks)
    indexed,trials=fit_candidates(slices,options)
    args.out.mkdir(parents=True,exist_ok=False)
    write_table(args.out/"warp_trials.tsv",
                ("acquisition","allen_ap_um","vertical_orientation","method","initial_angle_deg","spline_smoothing",
                 "held_boundary_mean_error_um","held_boundary_p95_error_um","outline_dice",
                 "min_relative_jacobian","max_relative_jacobian","max_nonrigid_displacement_um","passed_warp_limits","selected"),
                trials)
    records=candidate_summary(indexed,slices,options,args.out/"candidate_warp_summary.tsv")
    shown=which_to_show(records)
    save_candidate_fields(args.out/"warp_fields",slices,shown,indexed,annotation.shape[1])
    plot_overlays(args.out/"nonrigid_atlas_overlays.pdf",args.out/"nonrigid_atlas_preview.png",
                  slices,labels,indexed,shown,args.raw)
    score_figure(records,args.out/"registration_scores.png")
    summary={
        "candidate_planes":len(options),"acquisitions":len(slices),
        "scope":"2D contour registration; no internal landmark constraints",
        "warp_checks":{"max_displacement_um":MAX_SHIFT*STEP_UM,"relative_jacobian_bounds":[MIN_JACOBIAN,MAX_JACOBIAN],
                       "spatial_boundary_folds":len(np.unique(FOLDS))},
        "shown":[dict(allen_ap_um=i*STEP_UM,vertical_orientation=o,affine_boundary_error_um=a,
                      selected_boundary_error_um=b,affine_dice=c,selected_dice=d,nonrigid_sections=n)
                 for i,o,a,b,c,d,n in shown],
    }
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
