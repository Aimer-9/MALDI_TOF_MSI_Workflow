"""Screen Allen mouse atlas coronal levels using MSI acquisition footprints."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
from scipy.ndimage import binary_fill_holes

from msi_workflow.tables import write_table
from msi_workflow.spatial.region_optical import open_overview, raster_to_image


MOUSE_ATLAS_STEP_UM = 100
TOP_DICE_TOLERANCE = .02
MIN_STRETCH, MAX_STRETCH = .8, 1.25
REGIONS = ("outside atlas", "other atlas tissue", "hippocampal region", "striatum", "thalamus", "ventricles")
COLORS = ("#888888", "#c4c4c4", "#46a054", "#de852d", "#a452a2", "#46a3c8")


def read_nrrd(path):
    with path.open("rb") as handle:
        if not handle.readline().startswith(b"NRRD"):
            raise ValueError(f"{path}: not an Allen NRRD")
        field = {}
        for line in iter(handle.readline,b""):
            if not line.strip():
                break
            if b": " in line and not line.startswith(b"#"):
                key,value=line.decode("ascii").strip().split(": ",1)
                field[key]=value
        types={"unsigned int":"<u4", "unsigned short":"<u2"}
        if (field.get("encoding")!="gzip" or field.get("endian")!="little"
                or tuple(map(int,field["sizes"].split()))!=(132,80,114)
                or field.get("space directions")!="(100,0,0) (0,100,0) (0,0,100)"):
            raise ValueError(f"{path}: expected the official 100 um mouse CCF volume")
        dtype=types[field["type"]]
        data=np.frombuffer(gzip.decompress(handle.read()),dtype=dtype)
    # NRRD stores its first axis fastest. Allen's raw CCF arrays are ordered
    # anterior-posterior, dorsal-ventral, then medial-lateral.
    return data.reshape((132,80,114),order="F")


def simplify_atlas(annotation, structure_path):
    ontology=json.loads(structure_path.read_text())["msg"][0]
    descendants={}
    def gather(node):
        ids={node["id"]}
        for child in node.get("children",[]):
            ids.update(gather(child))
        descendants[node["acronym"]]=ids
        return ids
    gather(ontology)
    mapping=(("HIP",),("STR",),("TH",),("VL","V3","V4","AQ"))
    out=np.where(annotation>0,1,0).astype("uint8")
    for i,group in enumerate(mapping,start=2):
        ids=set().union(*(descendants[label] for label in group if label in descendants))
        if not ids:
            raise ValueError(f"Missing atlas ontology terms for {group}")
        out[np.isin(annotation,list(ids))]=i
    return out


def load_masks(path):
    result=[]
    for name in sorted(path.glob("*.tsv")):
        with name.open(newline="") as handle:
            rows=list(csv.DictReader(handle,delimiter="\t"))
        x,y=(np.array([int(row[key]) for row in rows]) for key in ("x","y"))
        regions=np.array([row["roi"] for row in rows])
        grid_x,grid_y=x-x.min(),y-y.min()
        mask=np.zeros((grid_y.max()+1,grid_x.max()+1),bool)
        mask[grid_y,grid_x]=True
        if len(rows)!=mask.sum():
            raise ValueError(f"{name}: duplicate acquired coordinates")
        result.append(SimpleNamespace(id=name.stem, x=x, y=y, grid_x=grid_x,grid_y=grid_y,
                                      mask=binary_fill_holes(mask), domains=regions))
    if not result:
        raise ValueError("No metabolic domain masks found")
    return result


def bounds(mask):
    y,x=np.where(mask)
    return np.array([y.min(),x.min()]),np.array([y.max(),x.max()])


def fit_mask(target, atlas, source_bounds, orientation):
    """Match bounding boxes on the common ~100 um grid and score silhouettes."""
    start,end=source_bounds
    to_start,to_end=bounds(target)
    source_size=end-start
    if np.any(source_size<1):
        return None
    stretch=(to_end-to_start)/source_size
    if np.any((stretch<MIN_STRETCH) | (stretch>MAX_STRETCH)):
        return None
    iy,ix=np.indices(target.shape)
    sy=start[0]+(iy-to_start[0])/stretch[0]
    if orientation=="reversed_dv":
        sy=start[0]+end[0]-sy
    sx=start[1]+(ix-to_start[1])/stretch[1]
    # The output is indexed at the original raster coordinates. A site
    # outside the reference volume remains outside rather than being clipped.
    sy,sx=np.rint(sy).astype(int),np.rint(sx).astype(int)
    valid=(sy>=0)&(sx>=0)&(sy<atlas.shape[0])&(sx<atlas.shape[1])
    mapped=np.zeros(target.shape,bool)
    mapped[valid]=atlas[sy[valid],sx[valid]]
    dice=2*float(np.sum(mapped&target))/(mapped.sum()+target.sum())
    return dice,sy,sx,valid,stretch


def project(array, fit):
    _,sy,sx,valid,_=fit
    result=np.zeros(sy.shape,array.dtype)
    result[valid]=array[sy[valid],sx[valid]]
    return result


def slug(acq):
    return "-".join(acq.split("-")[-2:])


def hemisphere_array(array,mode):
    if mode in {"both","auto"}:
        return array
    out=array.copy()
    middle=out.shape[-1]//2
    if mode=="left":
        out[...,middle:]=0
    elif mode=="right":
        out[...,:middle]=0
    else:
        raise ValueError(f"Invalid atlas hemisphere: {mode}")
    return out


def hemisphere_arguments(parser):
    parser.add_argument("--hemisphere",choices=("both","left","right","auto"),default="both")
    parser.add_argument("--laterality-source",help="Verified physical section or fiducial laterality")


def reviewed_hemisphere(args):
    mode=args.hemisphere
    if mode in {"left","right"} and not args.laterality_source:
        raise ValueError("Explicit hemisphere selection requires --laterality-source")
    return "both" if mode=="auto" else mode


def screen_hemisphere(path):
    settings=path/"summary.json"
    return json.loads(settings.read_text()).get("hemisphere_mode","both") if settings.exists() else "both"


def scan_levels(slices, annotation):
    records=[]
    for ap,plane in enumerate(annotation):
        mask=binary_fill_holes(plane>0)
        if mask.sum()<300:
            continue
        box=bounds(mask)
        for orientation in ("native_dv","reversed_dv"):
            fits=[fit_mask(s.mask,mask,box,orientation) for s in slices]
            if any(fit is None for fit in fits):
                continue
            scores=[fit[0] for fit in fits]
            records.append((ap,orientation,float(np.median(scores)),float(np.min(scores)),fits))
    if not records:
        raise ValueError("No coronal atlas plane fits all footprints at the allowed size")
    return sorted(records,key=lambda x:(-x[2],-x[3],x[0]))


def choose_display(candidates):
    picked=[]
    for item in candidates:
        if not any(abs(item[0]-x[0])<4 and item[1]==x[1] for x in picked):
            picked.append(item)
        if len(picked)==4:
            break
    # Include both vertical orientations when both remain plausible.
    seen={item[1] for item in picked}
    alternate=next((item for item in candidates if item[1] not in seen),None)
    if alternate:
        picked=picked[:3]+[alternate]
    return picked


def fit_plot(out, records, candidates, picked):
    fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
    for orientation,color in (("native_dv","#236689"),("reversed_dv","#a9532d")):
        rows=sorted((r for r in records if r[1]==orientation),key=lambda r:r[0])
        if rows:
            ax.plot([r[0]*.1 for r in rows],[r[2] for r in rows],"-o",ms=3,
                    color=color,label=orientation.replace("_"," "))
    ax.axhline(records[0][2]-TOP_DICE_TOLERANCE,color=".4",ls=":",label="Screen tolerance")
    ax.scatter([r[0]*.1 for r in picked],[r[2] for r in picked],marker="*",s=115,
               facecolor="#efd452",edgecolors=".25",zorder=4,label="Shown in overlays")
    ax.set_xlabel("Allen CCF AP coordinate (mm from template anterior origin)")
    ax.set_ylabel("Median outline Dice across sections")
    ax.set_title("Coronal atlas outline matches")
    ax.legend(frameon=False,ncols=2)
    fig.savefig(out,dpi=175)
    plt.close(fig)


def render_candidates(path, preview, slices, labels, template, picked, raw):
    cache={}
    handles=[Line2D([],[],color=COLORS[i],marker="s",lw=0,label=name)
             for i,name in enumerate(REGIONS) if i>=2]
    with PdfPages(path) as pdf:
        for ref_i,s in enumerate(slices):
            image,pixel,area,_,_,_,_=raster_to_image(s,raw)
            if image not in cache:
                cache[image]=open_overview(raw/image)
            data,scale=cache[image]
            xy=pixel*scale
            outline=area*scale
            lower=np.maximum(np.floor(outline.min(0)-18).astype(int),0)
            upper=np.minimum(np.ceil(outline.max(0)+18).astype(int),[data.shape[1],data.shape[0]])
            x0,y0=lower
            x1,y1=upper
            fig,axs=plt.subplots(2,len(picked)+1,figsize=(3*(len(picked)+1),6.6),
                                 layout="constrained",squeeze=False)
            for row in axs:
                for a in row:
                    a.axis("off")
            axs[0,0].imshow(data[y0:y1,x0:x1],extent=(x0,x1,y1,y0))
            axs[0,0].plot(*np.vstack((outline,outline[0])).T,lw=.7,color="white")
            axs[0,0].set_title("Optical and acquisition boundary")
            axs[1,0].text(.03,.93,"Outline-only registration\n\n"
                          "Colored areas are atlas projections.\n"
                          "Optical landmarks and section orientation\n"
                          "need review before naming MSI regions.",
                          size=10,transform=axs[1,0].transAxes,va="top")
            for j,(ap,orientation,_,_,fits) in enumerate(picked,start=1):
                fit=fits[ref_i]
                region=project(labels[ap],fit)[s.grid_y,s.grid_x]
                img=data[y0:y1,x0:x1]
                axs[0,j].imshow(img,extent=(x0,x1,y1,y0))
                identified=region>=2
                axs[0,j].scatter(*xy[identified].T,c=np.array(COLORS)[region[identified]],
                                 s=2.6,lw=0,alpha=.58,rasterized=True)
                axs[0,j].set_xlim(x0,x1)
                axs[0,j].set_ylim(y1,y0)
                axs[0,j].set_title(f"CCF AP {ap*.1:.1f} mm\n{orientation.replace('_',' ')} · Dice {fit[0]:.3f}")
                projected=project(template[ap],fit)
                axs[1,j].imshow(projected,cmap="gray")
                mapped=project(labels[ap],fit)
                for region_id in range(2,len(REGIONS)):
                    mask=mapped==region_id
                    if np.any(mask):
                        axs[1,j].contour(mask,levels=[.5],colors=[COLORS[region_id]],linewidths=.9)
                axs[1,j].set_title("Atlas anatomical template",fontsize=9)
            fig.legend(handles=handles,ncols=len(handles),loc="outside lower center",frameon=False)
            fig.suptitle(f"{slug(s.id)} · candidate Allen mouse atlas projections")
            pdf.savefig(fig)
            if ref_i==0:
                fig.savefig(preview,dpi=150)
            plt.close(fig)


def summaries(slices, labels, candidates, out):
    calls=[]
    for i,s in enumerate(slices):
        assignments=np.stack([project(labels[ap],fits[i])[s.grid_y,s.grid_x]
                              for ap,_,_,_,fits in candidates])
        for domain in sorted(set(s.domains)):
            mask=s.domains==domain
            mass=assignments[:,mask]
            uniform=np.all(mass==mass[0],axis=0)
            for j,name in enumerate(REGIONS):
                fractions=(mass==j).mean(axis=1)
                calls.append((s.id,domain,int(mask.sum()),name,float(np.min(fractions)),
                              float(np.median(fractions)),float(np.max(fractions)),
                              float(np.mean(uniform&(mass[0]==j)))))
    write_table(out,("acquisition","msi_domain","measured_pixels","atlas_region","candidate_min_fraction",
                     "candidate_median_fraction","candidate_max_fraction","fraction_agreeing_on_all_candidates"),calls)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("atlas","masks","raw","out"):
        parser.add_argument(field,type=Path)
    hemisphere_arguments(parser)
    args=parser.parse_args(argv)
    mode=reviewed_hemisphere(args)
    annotation=hemisphere_array(read_nrrd(args.atlas/"annotation_100.nrrd"),mode)
    template=read_nrrd(args.atlas/"average_template_100.nrrd")
    simplified=simplify_atlas(annotation,args.atlas/"structures.json")
    slices=load_masks(args.masks)
    records=scan_levels(slices,annotation)
    candidates=[r for r in records if r[2]>=records[0][2]-TOP_DICE_TOLERANCE]
    picked=choose_display(candidates)
    args.out.mkdir(parents=True,exist_ok=False)
    write_table(args.out/"coronal_level_scores.tsv",
                ("allen_ap_index","allen_ap_um","vertical_orientation","median_outline_dice",
                 "minimum_outline_dice","within_screen_tolerance","displayed","acquisition","outline_dice",
                 "dv_stretch","ml_stretch"),
                [(i,i*MOUSE_ATLAS_STEP_UM,o,d,m,d>=candidates[-1][2],
                  (i,o) in {(r[0],r[1]) for r in picked},s.id,fit[0],*fit[4])
                 for i,o,d,m,fits in records for s,fit in zip(slices,fits)])
    write_table(args.out/"level_rankings.tsv",("acquisition_id","atlas_system","hemisphere_mode","coronal_index",
                "bregma_mm","interaural_mm","dv_orientation","lr_provenance","contour_dice","selected"),
                ((sl.id,"allen_ccf",mode,i,None,None,o,args.laterality_source,fit[0],(i,o)==records[0][:2])
                 for i,o,_,_,fits in records for sl,fit in zip(slices,fits)))
    ap,_,_,_,fits=records[0]
    with gzip.open(args.out/"pixel_atlas_labels.tsv.gz","wt",newline="") as stream:
        writer=csv.writer(stream,delimiter="\t")
        writer.writerow(("acquisition_id","pixel_idx","x","y","native_roi","atlas_structure_id",
                         "atlas_acronym","atlas_name","fit_confidence"))
        for sl,fit in zip(slices,fits):
            ids=project(annotation[ap],fit)[sl.grid_y,sl.grid_x]
            labels=project(simplified[ap],fit)[sl.grid_y,sl.grid_x]
            writer.writerows((sl.id,j,x,y,roi,int(id_),"",REGIONS[family],"exploratory_outline_only")
                             for j,(x,y,roi,id_,family) in enumerate(zip(sl.x,sl.y,sl.domains,ids,labels)))
    fit_plot(args.out/"coronal_level_scores.png",records,candidates,picked)
    summaries(slices,simplified,candidates,args.out/"candidate_domain_overlap.tsv")
    render_candidates(args.out/"candidate_atlas_overlays.pdf",args.out/"candidate_atlas_preview.png",
                      slices,simplified,template,picked,args.raw)
    payload={
        "hemisphere_mode":mode,"lr_provenance":args.laterality_source,
        "sections":len(slices),"scope":"coronal outline screen; no anatomical labels validated",
        "ccf_resolution_um":MOUSE_ATLAS_STEP_UM,"best_allen_ap_um":records[0][0]*MOUSE_ATLAS_STEP_UM,
        "best_vertical_orientation":records[0][1],"best_median_outline_dice":records[0][2],
        "best_minimum_outline_dice":records[0][3],"screen_tolerance":TOP_DICE_TOLERANCE,
        "plausible_levels_and_orientations":len(candidates),
        "ap_coordinate_range_um":[min(r[0] for r in candidates)*100,max(r[0] for r in candidates)*100],
        "orientations_in_range":sorted({r[1] for r in candidates}),
        "shown":[{"allen_ap_um":r[0]*100,"orientation":r[1],"median_outline_dice":r[2]} for r in picked],
        "ap_axis_origin":"Allen CCF template anterior coordinate origin, not bregma",
    }
    (args.out/"summary.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2),flush=True)


if __name__=="__main__":
    main()
