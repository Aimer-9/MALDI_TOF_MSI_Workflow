"""Compare flat and oblique CCF sections with angle selection on training slices."""
import argparse
from .mouse_atlas_screen import hemisphere_array, screen_hemisphere
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_fill_holes, map_coordinates
from scipy.spatial.transform import Rotation

from msi_workflow.spatial.atlas.mouse_atlas_screen import COLORS, REGIONS, fit_mask, load_masks, read_nrrd, simplify_atlas, slug, bounds
from msi_workflow.spatial.atlas.nonrigid_atlas import ANGLES, ROTATIONS, all_trials, extract_outline, panel_on_photo, radial_points
from msi_workflow.tables import read_table as table, write_table
from msi_workflow.spatial.region_optical import open_overview, raster_to_image


STEP_UM = 100
NEAR_TIE_UM = 5


@dataclass(frozen=True)
class Pose:
    ap: int
    orient: str
    dv: int
    ml: int

    @property
    def flat(self):
        return self.dv==self.ml==0


def plane_coordinates(shape,pose):
    """Return native AP,DV,ML coordinates for a rotated section about its center."""
    y,x=np.indices(shape[1:],dtype=float)
    center=np.array([pose.ap,(shape[1]-1)/2,(shape[2]-1)/2])
    local=np.stack((np.zeros_like(y),y-center[1],x-center[2]),axis=-1)
    matrix=Rotation.from_euler("yz",(pose.dv,pose.ml),degrees=True).as_matrix()
    points=local@matrix.T+center
    if pose.orient=="reversed_dv":
        points=points[::-1]
    return points


def read_bands(screen):
    selected=sorted({int(row["allen_ap_index"]) for row in table(screen/"coronal_level_scores.tsv")
                     if row["within_screen_tolerance"]=="True"})
    groups=[]
    for value in selected:
        if not groups or value-groups[-1][-1]>10:
            groups.append([])
        groups[-1].append(value)
    if len(groups)!=2:
        raise ValueError("Expected two candidate AP bands from the preceding screen")
    return [range(rows[0],rows[-1]+1) for rows in groups]


def make_screen(volume,slices,train,bands,angles):
    prescribed=[]
    for band,levels in enumerate(bands,start=1):
        for ap,orient,dv,ml in product(levels,("native_dv","reversed_dv"),angles,angles):
            pose=Pose(ap,orient,dv,ml)
            points=plane_coordinates(volume.shape,pose)
            anatomy=map_coordinates(volume,points.transpose(2,0,1),order=1)>0.5
            mask=binary_fill_holes(anatomy)
            if np.count_nonzero(mask)<300:
                continue
            box=bounds(mask)
            training=[fit_mask(slices[i].mask,mask,box,"native_dv") for i in train]
            if any(x is None for x in training):
                continue
            prescribed.append((band,pose,float(np.median([x[0] for x in training])),mask))
    return prescribed


def trial_score(record):
    return float(np.mean([row.cv_mae for row in record]))*STEP_UM


def select_on_training(prescribed,slices,training):
    outlines=[extract_outline(sl.mask) for sl in slices]
    rays=[radial_points(outline,ANGLES) for outline in outlines]
    best={}
    trials=[]
    rejected=[]
    for band,flat in product((1,2),(True,False)):
        group=sorted((r for r in prescribed if r[0]==band and r[1].flat==flat),
                     key=lambda r:-r[2])
        # Compare every feasible flat plane and the best 12 training-outline
        # passes for tilted planes. Held-out acquisitions enter only after selection.
        if not flat:
            group=group[:12]
        fitted=[]
        for _,pose,quick,mask in group:
            target=extract_outline(mask)
            anchors=np.array([radial_points(target,ANGLES+np.deg2rad(t)) for t in ROTATIONS])
            try:
                fits={i:all_trials(slices[i].mask,outlines[i],rays[i],mask,target,anchors)[1]
                      for i in training}
            except ValueError as error:
                rejected.append((band,pose.ap,pose.orient,pose.dv,pose.ml,str(error)))
                continue
            error=trial_score(fits.values())
            trials.append((band,pose.ap*STEP_UM,pose.orient,pose.dv,pose.ml,quick,error))
            fitted.append((pose,mask,target,anchors,fits,error))
        if not fitted:
            raise ValueError(f"No successful fits in band {band}, flat={flat}")
        minimum=min(row[-1] for row in fitted)
        selected=min((row for row in fitted if row[-1]<=minimum+NEAR_TIE_UM),
                     key=lambda row:(np.hypot(row[0].dv,row[0].ml),row[-1]))
        best[band,flat]=selected
        print(f"Band {band}, {('flat' if flat else 'oblique')}: {selected[0]} from training",flush=True)
    return best,trials,rejected,outlines,rays


def add_holdout(best,slices,outlines,rays,holdout):
    results={}
    guardrail={}
    for (band,flat),(pose,mask,target,anchors,fits,_) in best.items():
        for i in holdout:
            _,fits[i]=all_trials(slices[i].mask,outlines[i],rays[i],mask,target,anchors)
        results[band,flat]=pose,fits
    for band in (1,2):
        _,flat=results[band,True]
        _,tilted=results[band,False]
        improvement=[float(STEP_UM*(flat[i].cv_mae-tilted[i].cv_mae)) for i in holdout]
        minimum=[max(5., .10*STEP_UM*flat[i].cv_mae) for i in holdout]
        acceptable=all(actual>=threshold for actual,threshold in zip(improvement,minimum))
        guardrail[band]=dict(tilt_supported=acceptable,
                             holdout_improvement_um=improvement,
                             required_improvement_um=minimum)
    return results,guardrail


def save_fields(out,results,slices,shape):
    out.mkdir()
    for (band,flat),(pose,fits) in results.items():
        folder=out/f"band_{band}_{'flat' if flat else 'oblique'}"
        folder.mkdir()
        plane=plane_coordinates(shape,pose)
        for i,trial in fits.items():
            s=slices[i]
            # The atlas labels are categorical, but the deformation is
            # continuous. Preserve continuous native CCF voxel coordinates.
            x,y=trial.mapped.transpose(2,0,1)
            ccf=np.stack([map_coordinates(plane[:,:,ax],(y,x),order=1,mode="nearest")
                          for ax in range(3)],axis=-1)
            valid=(s.mask&(x>=0)&(x<=shape[2]-1)&(y>=0)&(y<=shape[1]-1)
                   &np.all((ccf>=0)&(ccf<=np.array(shape)-1),axis=-1))
            np.savez_compressed(folder/f"{s.id}.npz",atlas_ap_dv_ml=ccf.astype(np.float32),
                                target_valid=valid,target_x_origin=int(s.x.min()),
                                target_y_origin=int(s.y.min()),raster_step_um=STEP_UM)


def score_plot(path,slices,results,holdout):
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained",sharey=True)
    x=np.arange(len(slices))
    for band,ax in enumerate(axes,start=1):
        for flat,color in ((True,"#37637a"),(False,"#a8643c")):
            pose,fits=results[band,flat]
            ax.plot(x,[fits[i].cv_mae*STEP_UM for i in x], "o-",color=color,
                    label=f"{'Flat' if flat else 'Tilt'} · AP {pose.ap/10:.1f} mm")
        for i in holdout:
            ax.axvspan(i-.38,i+.38,color="#e8d7ab",alpha=.45,zorder=-1)
        ax.set_title(f"CCF candidate band {band}")
        ax.set_xticks(x,[slug(s.id) for s in slices],rotation=50)
        ax.set_ylabel("Withheld boundary error (µm)")
        ax.legend(frameon=False)
    fig.suptitle("Flat and tilted atlas planes · shaded acquisitions held out from pose selection")
    fig.savefig(path,dpi=165)
    plt.close(fig)


def overlay(path,preview,slices,holdout,results,labels,raw):
    cache={}
    legend=[Line2D([],[],marker="s",color=COLORS[i],label=REGIONS[i],lw=0)
            for i in range(2,len(REGIONS))]
    with PdfPages(path) as pdf:
        for sequence,i in enumerate(holdout):
            s=slices[i]
            image,pts,polygon,*_=raster_to_image(s,raw)
            if image not in cache:
                cache[image]=open_overview(raw/image)
            data,scale=cache[image]
            fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
            for row,band in enumerate((1,2)):
                for col,flat in enumerate((True,False)):
                    pose,fits=results[band,flat]
                    fit=fits[i]
                    coords=plane_coordinates(labels.shape,pose)
                    regions=map_coordinates(labels,coords.transpose(2,0,1),order=0)
                    panel_on_photo(axes[row,col],s,fit,regions,pts,data,polygon,scale)
                    axes[row,col].set_title(
                        f"Band {band} · {'flat' if flat else 'tilted'} AP {pose.ap/10:.1f} mm\n"
                        f"Angles {pose.dv}°, {pose.ml}° · held contour error {fit.cv_mae*STEP_UM:.0f} µm")
            fig.suptitle(f"{slug(s.id)} · provisional 3D atlas projections")
            fig.legend(handles=legend,ncols=len(legend),loc="outside lower center",frameon=False)
            pdf.savefig(fig)
            if sequence==0:
                fig.savefig(preview,dpi=145)
            plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("atlas","screen","manifest","masks","raw","out"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--angle-limit",type=int,choices=(12,18),default=12,
                        help="Largest absolute angle tested in each direction, in degrees")
    args=parser.parse_args(argv)
    angles=range(-args.angle_limit,args.angle_limit+1,6)
    annotation=hemisphere_array(read_nrrd(args.atlas/"annotation_100.nrrd"),screen_hemisphere(args.screen))
    labels=simplify_atlas(annotation,args.atlas/"structures.json")
    slices=load_masks(args.masks)
    splits={row["acquisition_id"]:row["split"] for row in table(args.manifest)}
    train=[i for i,sl in enumerate(slices) if splits[sl.id]=="training"]
    holdout=[i for i,sl in enumerate(slices) if splits[sl.id]=="holdout"]
    if len(holdout)<2 or len(train)+len(holdout)!=len(slices):
        raise ValueError("Require training and held-out assignments for every slice")
    structure_mask=(annotation>0).astype(np.float32)
    flat=plane_coordinates(annotation.shape,Pose(55,"native_dv",0,0))
    if not np.array_equal(map_coordinates(annotation,flat.transpose(2,0,1),order=0),annotation[55]):
        raise ValueError("Zero tilt does not reproduce the coronal atlas plane")
    bands=read_bands(args.screen)
    prescribed=make_screen(structure_mask,slices,train,bands,angles)
    best,trials,rejected,outlines,rays=select_on_training(prescribed,slices,train)
    results,gate=add_holdout(best,slices,outlines,rays,holdout)
    args.out.mkdir(parents=True,exist_ok=False)
    write_table(args.out/"training_candidates.tsv",
                ("band","center_allen_ap_um","orientation","tilt_about_dv_deg","tilt_about_ml_deg",
                 "training_median_outline_dice","training_mean_held_error_um"),trials)
    write_table(args.out/"screen_rejections.tsv",("band","ap_index","orientation","dv_deg","ml_deg","reason"),rejected)
    write_table(args.out/"pose_metrics.tsv",
                ("band","pose","center_allen_ap_um","orientation","tilt_about_dv_deg","tilt_about_ml_deg",
                 "acquisition","split","in_plane_method","held_outline_mean_error_um","outline_dice"),
                [(band,"flat" if f else "oblique",pose.ap*STEP_UM,pose.orient,pose.dv,pose.ml,slices[i].id,
                  splits[slices[i].id],t.method,STEP_UM*t.cv_mae,t.dice)
                 for (band,f),(pose,fit) in results.items() for i,t in sorted(fit.items())])
    save_fields(args.out/"warp_fields",results,slices,annotation.shape)
    score_plot(args.out/"pose_comparison.png",slices,results,holdout)
    overlay(args.out/"heldout_atlas_overlays.pdf",args.out/"heldout_atlas_preview.png",
            slices,holdout,results,labels,args.raw)
    payload={
        "training_acquisitions":[slices[i].id for i in train],
        "held_out_from_new_pose_selection":[slices[i].id for i in holdout],
        "prior_screen_used_all_acquisitions":True,
        "scope":"shared-pose outline sensitivity analysis, provisional anatomical projections",
        "feasible_coarse_poses":len(prescribed),
        "angles_tested_deg":list(angles),
        "summary":[dict(band=band,pose="flat" if f else "oblique",allen_ap_um=pose.ap*STEP_UM,
                        orientation=pose.orient,tilt_about_dv_deg=pose.dv,tilt_about_ml_deg=pose.ml,
                        training_mean_error_um=trial_score([fits[i] for i in train]),
                        holdout_mean_error_um=trial_score([fits[i] for i in holdout]))
                   for (band,f),(pose,fits) in results.items()],
        "holdout_tilt_criterion":gate,
    }
    (args.out/"summary.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2),flush=True)


if __name__=="__main__":
    main()
