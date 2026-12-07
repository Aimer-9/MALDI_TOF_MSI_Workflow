"""Joint, condition-blind MSI segmentation and region-matched sensitivity analysis."""
import argparse

from msi_workflow.cli import path_arguments, resolve_paths, audit_file, qc_pass, apparent_shortlist, read_normalization, photo_registration_file
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from msi_workflow.spatial.domains import (
    AREA_FRACTION, MIN_REGION_PIXELS, embed, fit_models, load_slices, name, slug,
)
from msi_workflow.spatial.clustering import LEGACY_METHODS, METHODS
from msi_workflow.spatial.benchmark import best_model
from msi_workflow.spatial.sweep import publish_sweep
from msi_workflow.tables import match_key, read_table as table, write_table
from msi_workflow.spatial.region_optical import open_overview, raster_to_image


COLORS = (*plt.get_cmap("tab10").colors,*plt.get_cmap("tab20").colors)*4


def plot_grid(n):
    columns=min(5,n)
    rows=(n+columns-1)//columns
    fig,axes=plt.subplots(rows,columns,squeeze=False,figsize=(2.8*columns,3.5*rows),layout="constrained")
    for ax in axes.ravel()[n:]:
        ax.set_axis_off()
    return fig,axes


def area_plot(path,slices,labels,k,method=None):
    fig,axes=plot_grid(len(slices))
    has_noise=any(np.any(y<0) for y in labels)
    cmap=ListedColormap(([(.67,.67,.67)] if has_noise else [])+list(COLORS[:k]))
    for ax,sl,label in zip(axes.flat,slices,labels):
        grid=np.full((sl.y.max()-sl.y.min()+1,sl.x.max()-sl.x.min()+1),np.nan)
        grid[sl.y-sl.y.min(),sl.x-sl.x.min()]=label
        ax.imshow(grid,cmap=cmap,vmin=-1.5 if has_noise else -.5,vmax=k-.5,interpolation="nearest")
        ax.set_title(f"{slug(sl.id)}"+(" • held out" if sl.split=="holdout" else ""))
        ax.set_axis_off()
    fig.legend(handles=[Line2D([],[],marker="s",lw=0,color=COLORS[i],label=name(i)) for i in range(k)],
               loc="outside lower center",ncol=k,frameon=False)
    title=f"{method} · {k} domains" if method else "Joint MSI segmentation in acquisition coordinates"
    fig.suptitle(title)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def optical_plot(path,slices,labels,k,raw,per_acquisition=False):
    cache={}
    fig,axes=plot_grid(len(slices))
    diagnostics=[]
    for ax,sl,label in zip(axes.flat,slices,labels):
        try:
            image,pixel,polygon,fraction,tied,ref,step=raster_to_image(sl,raw)
            if image not in cache:
                cache[image]=open_overview(raw/image)
            data,scale=cache[image]
            xy,area=pixel*scale,polygon*scale
            low=np.maximum(np.floor(area.min(0)-25).astype(int),0)
            high=np.minimum(np.ceil(area.max(0)+25).astype(int),[data.shape[1],data.shape[0]])
            if np.any(high<=low) or not np.all((xy>=0)&(xy<[data.shape[1],data.shape[0]])):
                raise ValueError("mapped positions outside the optical image")
            x0,y0=low
            x1,y1=high
            ax.imshow(data[y0:y1,x0:x1],extent=(x0,x1,y1,y0))
            ax.scatter(*xy.T,c=np.array([*COLORS,(.67,.67,.67)])[label],s=3.2,alpha=.51,lw=0,rasterized=True)
            ax.plot(*np.vstack((area,area[0])).T,color="white",alpha=.8,lw=.6)
            ax.set_xlim(x0,x1); ax.set_ylim(y1,y0)
            ax.set_title(f"{slug(sl.id)} · {fraction:.1%} inside")
            diagnostics.append((sl.id,image,fraction,tied,*ref,step,"geometric fit; anatomical borders unverified"))
            if per_acquisition:
                export, panel = plt.subplots(figsize=(6,5),layout="constrained")
                panel.imshow(data[y0:y1,x0:x1],extent=(x0,x1,y1,y0))
                panel.scatter(*xy.T,c=np.array([*COLORS,(.67,.67,.67)])[label],s=3,alpha=.55,lw=0)
                panel.set_title(slug(sl.id))
                panel.axis("off")
                export.savefig(path.parent/"overlays"/f"{sl.id}_brightfield_domains.png",dpi=300)
                plt.close(export)
        except (ValueError,OSError,KeyError) as err:
            ax.text(.5,.5,f"{slug(sl.id)}\nOptical fit unavailable",ha="center",va="center")
            diagnostics.append((sl.id,"","","","","","",str(err)))
        ax.axis("off")
    fig.legend(handles=[Line2D([],[],marker="s",lw=0,color=COLORS[i],label=name(i)) for i in range(k)],
               loc="outside lower center",ncol=k,frameon=False)
    fig.suptitle("MSI domains on the acquisition optical image")
    fig.savefig(path,dpi=165)
    plt.close(fig)
    return diagnostics


def paired_overlays(out,pairing,raw,slices,labels):
    import csv
    import gzip

    coords={}
    with gzip.open(pairing/"msi_to_bright_pixels.tsv.gz","rt") as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            coords[row["acquisition"],int(row["msi_x"]),int(row["msi_y"])]=(
                float(row["preview_x_px"]),float(row["preview_y_px"]))
    image,_=open_overview(raw/"1_0000.jpg")
    path=out/"overlays"
    path.mkdir(exist_ok=True)
    for sample,label in zip(slices,labels):
        xy=np.array([coords[sample.id,int(x),int(y)] for x,y in zip(sample.x,sample.y)])
        fig,ax=plt.subplots(figsize=(7,6),layout="constrained")
        ax.imshow(image)
        ax.scatter(*xy.T,c=np.array([*COLORS,(.67,.67,.67)])[label],s=3,linewidth=0,alpha=.55)
        ax.set(xlim=(max(0,xy[:,0].min()-25),min(image.shape[1],xy[:,0].max()+25)),
               ylim=(min(image.shape[0],xy[:,1].max()+25),max(0,xy[:,1].min()-25)),title=sample.id)
        ax.set_axis_off()
        fig.savefig(path/f"{sample.id}_brightfield_domains.png",dpi=300)
        plt.close(fig)


def region_analysis(slices,labels,margins,features,focus,k,out,scale):
    records=[]
    by_domain={}
    strong_rows=[]
    for sl,label,margin in zip(slices,labels,margins):
        for domain in range(-1,k):
            mask=np.ones(len(label),bool) if domain<0 else label==domain
            count=int(mask.sum())
            region="whole" if domain<0 else name(domain)
            qualifies=count>=max(MIN_REGION_PIXELS,AREA_FRACTION*len(label))
            if not qualifies:
                continue
            avg=sl.signal[mask][:,focus].mean(0,dtype=np.float64)*scale
            rate=sl.detected[mask][:,focus].mean(0)
            by_domain[sl.id,domain]=(avg,rate,count)
            for j,f in enumerate(focus):
                peak=features[f]["mz"]
                records.append((sl.id,sl.condition,region,peak,count,count/len(label),rate[j],avg[j]))
            exclusive=mask&(margin>=.10)
            if domain>=0 and exclusive.sum()>=max(MIN_REGION_PIXELS,AREA_FRACTION*len(label)):
                strict=sl.detected[exclusive][:,focus].mean(0)
                strong_rows.extend((sl.id,region,features[f]["mz"],int(exclusive.sum()),strict[j])
                                   for j,f in enumerate(focus))
    write_table(out/"region_peak_metrics.tsv",("acquisition","condition","region","mz","pixels",
                                               "area_fraction","detection_fraction","mean_signal"),records)
    write_table(out/"high_confidence_detection.tsv",("acquisition","region","mz","pixels","detection_fraction"),strong_rows)
    shared=[i for i in range(k) if all((sl.id,i) in by_domain for sl in slices)]
    weights=None
    if shared:
        weights=np.mean([[
            by_domain[sl.id,i][2]/sum(by_domain[sl.id,d][2] for d in shared)
            for i in shared
        ] for sl in slices if sl.split in ("train","training")],axis=0)
        for sl in slices:
            stacked=[by_domain[sl.id,i] for i in shared]
            by_domain[sl.id,k]=(
                np.average([v[0] for v in stacked],axis=0,weights=weights),
                np.average([v[1] for v in stacked],axis=0,weights=weights),sum(v[2] for v in stacked))
    groups=sorted({sl.condition for sl in slices})
    comparison=[]
    regional_effects=[]
    for domain in range(-1,k+1):
        region="whole" if domain<0 else ("composition_standardized" if domain==k else name(domain))
        included=[sl for sl in slices if (sl.id,domain) in by_domain]
        patients=[[sl for sl in included if sl.condition==g] for g in groups]
        for g,part in zip(groups,patients):
            if len(part)<3:
                continue
            base=np.array([by_domain[sl.id,-1][1] for sl in part])
            after=np.array([by_domain[sl.id,domain][1] for sl in part])
            for j,f in enumerate(focus):
                comparison.append((region,g,features[f]["mz"],len(part),base[:,j].min(),base[:,j].max(),
                                   after[:,j].min(),after[:,j].max(),after[:,j].mean(),
                                   np.ptp(base[:,j])-np.ptp(after[:,j])))
        if len(groups)==2 and min(map(len,patients))>=3:
            a,b=(np.array([by_domain[sl.id,domain][0] for sl in part]) for part in patients)
            pooled=np.vstack((a,b))
            floor=np.array([np.quantile(col[col>0],.10) if np.any(col>0) else 1. for col in pooled.T])
            effect=np.log2(b+floor).mean(0)-np.log2(a+floor).mean(0)
            for j,f in enumerate(focus):
                regional_effects.append((region,features[f]["mz"],groups[1],groups[0],len(b),len(a),
                                         effect[j],a[:,j].mean(),b[:,j].mean()))
    write_table(out/"within_group_region_sensitivity.tsv",
                ("region","condition","mz","acquisitions","same_acquisitions_whole_min_detection",
                 "same_acquisitions_whole_max_detection","region_min_detection","region_max_detection",
                 "region_mean_detection","detection_range_reduction"),comparison)
    write_table(out/"regional_exploratory_contrasts.tsv",
                ("region","mz","numerator","denominator","n_numerator","n_denominator",
                 "log2_effect","denominator_mean_signal","numerator_mean_signal"),regional_effects)
    return shared,weights,by_domain


def focus_plot(path,slices,labels,k,feature,focus_index,estimates,scale):
    fig,axs=plt.subplots(3,1,figsize=(12,11),layout="constrained")
    groups=sorted({sl.condition for sl in slices})
    x=np.arange(len(slices))
    area=np.stack([np.bincount(row,minlength=k)/len(row) for row in labels]).T
    base=np.zeros(len(slices))
    for i,values in enumerate(area):
        axs[0].bar(x,100*values,bottom=base,color=COLORS[i],label=name(i))
        base+=100*values
    axs[0].set_ylabel("Domain coverage (%)")
    axs[0].legend(ncol=k,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.25))
    for domain in range(-1,k+1):
        region="Whole slice" if domain<0 else ("Fixed domain mixture" if domain==k else name(domain))
        color="black" if domain<0 else ("#555555" if domain==k else COLORS[domain])
        for j,(metric,unit) in enumerate(((1,"Pixels detected (%)"),(0,"Mean quantitative signal")),start=1):
            measures=[estimates[sl.id,domain][metric][focus_index] if (sl.id,domain) in estimates else np.nan for sl in slices]
            measures=np.array(measures)*(100 if metric==1 else 1)
            if not np.isfinite(measures).any():
                continue
            for g in groups:
                group_index=[i for i,sl in enumerate(slices) if sl.condition==g]
                axs[j].plot(x[group_index],measures[group_index],"o--" if domain==k else "o-",
                            color=color,label=region if g==groups[0] else None,alpha=1 if domain in (-1,k) else .58,
                            lw=2 if domain in (-1,k) else .9)
            axs[j].set_ylabel("Mean signal per million TIC" if metric==0 and scale==1e6 else unit)
    for ax in axs:
        ax.set_xticks(x,[slug(sl.id) for sl in slices])
        for index in range(1,len(slices)):
            if slices[index-1].condition!=slices[index].condition:
                ax.axvline(index-.5,ls=":",lw=1,color=".4")
    axs[-1].legend(frameon=False,ncols=min(k+2,6),loc="upper center",bbox_to_anchor=(.5,-.15))
    fig.suptitle(f"Region-matched sensitivity for m/z {float(feature):.5f}")
    fig.savefig(path,dpi=170)
    plt.close(fig)


def bilateral_review(slices, labels, k, out):
    """Compare x-low and x-high raster halves using the acquisition outline."""
    records, midlines = [], []
    for sl,label in zip(slices,labels):
        points={(int(x),int(y)):n for n,(x,y) in enumerate(zip(sl.x,sl.y))}
        center=int(sl.x.min()+sl.x.max())
        axis=max(range(center-12,center+13), key=lambda a:(
            sum((a-x,y) in points for x,y in points),-abs(a-center)
        ))
        low=2*sl.x<axis
        high=2*sl.x>axis
        left_ix=np.array([i for (x,y),i in points.items() if 2*x<axis and (axis-x,y) in points])
        right_ix=np.array([points[axis-int(sl.x[i]),int(sl.y[i])] for i in left_ix])
        if not len(left_ix):
            raise ValueError(f"{sl.id}: no raster mirror pairs")
        midlines.append((sl.id,axis/2,int(low.sum()),int(high.sum()),len(left_ix)))
        for i in range(k):
            predominant=label==i
            left,right=predominant[left_ix],predominant[right_ix]
            denom=left.sum()+right.sum()
            dice=2*np.sum(left&right)/denom if denom else np.nan
            records.append((sl.id,sl.split,name(i),int((low&predominant).sum()),
                            int((high&predominant).sum()),
                            np.mean(predominant[low]),np.mean(predominant[high]),dice))
    write_table(out/"raster_midlines.tsv",
                ("acquisition","approximate_raster_midline_x","x_low_pixels","x_high_pixels","mirror_pairs"),midlines)
    write_table(out/"bilateral_coverage.tsv",
                ("acquisition","split","fine_domain","x_low_pixels","x_high_pixels",
                 "fraction_x_low","fraction_x_high","mirror_overlap_dice"),records)
    return {
        name(i):{
            "median_mirror_dice":float(np.nanmedian([r[7] for r in records if r[2]==name(i)])),
            "slices_with_at_least_50_pixels_per_side":int(sum(
                min(r[3:5])>=MIN_REGION_PIXELS for r in records if r[2]==name(i)
            )),
        }
        for i in range(k)
    }


def compare_coarse(slices, fine_labels, k, masks, out):
    """Compare independent fits at two resolutions on the same acquired pixels."""
    counts=defaultdict(int)
    details=[]
    for sl,label in zip(slices,fine_labels):
        pixels=table(masks/f"{sl.id}.tsv")
        indexed={(int(row["x"]),int(row["y"])):row["roi"] for row in pixels}
        if len(indexed)!=len(pixels):
            raise ValueError(f"{sl.id}: duplicate coordinates in coarse mask")
        coarse=np.array([indexed.get(xy,"") for xy in zip(sl.x,sl.y)])
        available=np.char.startswith(coarse,"domain_")
        for i in range(k):
            local=(label==i)&available
            for base in sorted(set(coarse[available])):
                overlap=int(np.sum((coarse==base)&local))
                counts[name(i),base]+=overlap
                details.append((sl.id,name(i),base,overlap,overlap/local.sum() if local.sum() else 0))
    write_table(out/"coarse_fine_overlap_by_slice.tsv",
                ("acquisition","fine_domain","coarse_domain","overlap_pixels","fraction_of_fine_domain"),details)
    rows=[]
    for i in range(k):
        local=[(base,v) for (fine,base),v in sorted(counts.items()) if fine==name(i)]
        total=sum(v for _,v in local)
        rows.extend((name(i),base,v,v/total) for base,v in local if total)
    write_table(out/"coarse_fine_overlap.tsv",
                ("fine_domain","coarse_domain","overlap_pixels","fraction_of_fine_domain"),rows)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    fields={'run': '--run', 'atlas': '--audit', 'contrasts': '--shortlist', 'raw': '--raw', 'out': '--out'}
    path_arguments(parser,fields)
    parser.add_argument("--norm-summary",type=Path)
    parser.add_argument("--norm-method",choices=("none","tic","median","rms"))
    parser.add_argument("--photo-pairing",type=Path)
    parser.add_argument("--methods",nargs="+",choices=(*dict.fromkeys((*METHODS,*LEGACY_METHODS)),"all"),default=["sa_kmeans"],
                        help="Compare intensity clustering methods on the same acquisitions")
    spatial=parser.add_mutually_exclusive_group()
    spatial.add_argument("--spatial-weight",type=float)
    spatial.add_argument("--spatial-weights",nargs="+",type=float)
    parser.add_argument("--connectivity",type=int,choices=(4,8),default=4)
    parser.add_argument("--n-pcs",type=int,default=15)
    parser.add_argument("--betas","--beta",nargs="+",type=float,default=[.5,1.5])
    parser.add_argument("--min-cluster-size",type=int,default=150)
    parser.add_argument("--snn-neighbors",type=int,default=20,help="Training neighbors for both SNN graphs")
    parser.add_argument("--snn-prune",type=float,default=1/15,help="Prune Jaccard weights at or below this value")
    parser.add_argument("--gae-epochs",type=int,default=35)
    parser.add_argument("--domains",nargs="+",type=int,choices=range(2,21),default=[3,4,5,6])
    parser.add_argument("--reference-method",choices=(*METHODS,*LEGACY_METHODS))
    graph=parser.add_mutually_exclusive_group()
    graph.add_argument("--resolution",type=float,help="Single graph/density resolution")
    graph.add_argument("--resolutions",nargs="+",type=float,default=[.2,.4,.6,.8,1.,1.2])
    parser.add_argument("--spatial-radius",type=int,default=1,help="SSC Gaussian radius in raster steps")
    parser.add_argument("--ssc-kernel",choices=("gaussian","adaptive"),default="gaussian")
    parser.add_argument("--shrinkage",nargs="+",type=float,default=[.5,3.,6.])
    parser.add_argument("--coarse-masks", type=Path, help="Compare with the prior coarse ROI masks")
    parser.add_argument("--fit-all", action="store_true", help="Fit clustering jointly across all acquisitions without holdout")
    args=resolve_paths(parser,parser.parse_args(argv),fields,optional=("raw",))
    weights=args.spatial_weights or ([args.spatial_weight] if args.spatial_weight is not None else [.25,.50])
    if any(not 0<=w<=1 for w in weights):
        parser.error("Spatial weights must be between zero and one")
    methods=METHODS if "all" in args.methods else tuple(dict.fromkeys(args.methods))
    if args.reference_method and args.reference_method not in methods:
        parser.error("--reference-method must be among the methods being fitted")
    resolutions=[args.resolution] if args.resolution is not None else args.resolutions
    if any(not np.isfinite(r) or r<=0 for r in resolutions):
        parser.error("Resolutions must be finite and positive")
    if args.n_pcs<2 or args.min_cluster_size<2 or args.gae_epochs<1:
        parser.error("Use at least two principal components or cluster members and at least one GAE epoch")
    if args.snn_neighbors<2 or not 0<=args.snn_prune<1:
        parser.error("Use at least two SNN neighbors and an SNN pruning threshold in [0, 1)")
    if any(not np.isfinite(b) or b<0 for b in args.betas):
        parser.error("Potts beta values must be finite and nonnegative")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    if args.spatial_radius<1 or any(not np.isfinite(s) or s<0 for s in args.shrinkage):
        parser.error("--spatial-radius must be positive and --shrinkage finite and nonnegative")
    analysis=read_normalization(args.run/"summary.json",args.norm_summary,args.norm_method)
    features=[row for row in table(args.run/"features.tsv") if row["selected"]=="True"]
    atlas={match_key(row["reference_mz"]):row for row in table(audit_file(args.atlas))}
    shortlist={match_key(row["mz"]) for row in table(args.contrasts)
               if apparent_shortlist(row)}
    available={match_key(row["mz"]) for row in features}
    if not shortlist.issubset(available) or available!=set(atlas):
        raise ValueError("Expected the shortlist and atlas from this preprocessing run")
    focus=[i for i,row in enumerate(features) if match_key(row["mz"]) in shortlist]
    eligible=np.array([match_key(row["mz"]) not in shortlist
                       and qc_pass(atlas[match_key(row["mz"])]) for row in features])
    slices=load_slices(args.run,features,{**analysis,"segment_all_tissue":True})
    if args.fit_all:
        from dataclasses import replace
        slices=[replace(sl,split="train") for sl in slices]
    train=[i for i,sl in enumerate(slices) if sl.split in ("train","training")]
    scale=1e6 if analysis["selected_normalization"]=="tic" else 1.
    print(f"Read {len(slices)} slices and {len(features)} peaks",flush=True)
    coords,used,pca,fit_index,ions=embed(slices,train,eligible,scale,bench=True,n_pcs=args.n_pcs)
    counts=tuple(dict.fromkeys(args.domains))
    models,failures=fit_models(slices,coords,fit_index,counts,methods=methods,ions=ions,
        resolutions=tuple(dict.fromkeys(resolutions)),spatial_weights=tuple(dict.fromkeys(weights)),
        shrinkage=tuple(dict.fromkeys(args.shrinkage)),spatial_radius=args.spatial_radius,
        coarse_masks=args.coarse_masks,betas=tuple(dict.fromkeys(args.betas)),
        min_cluster_size=args.min_cluster_size,connectivity=args.connectivity,gae_epochs=args.gae_epochs,
        ssc_kernel=args.ssc_kernel,snn_neighbors=args.snn_neighbors,snn_prune=args.snn_prune,
        fit_all=args.fit_all)
    primary=best_model([m for m in models if m.trial.domains in counts] or models)
    chosen=primary.trial
    k,weight=chosen.domains,chosen.neighbour_weight
    print(f"Selected {chosen.method}, {k} joint domains, spatial weight {weight}",flush=True)
    args.out.mkdir(parents=True,exist_ok=False)
    if failures:
        write_table(args.out/"segmentation_failed_trials.tsv",
                    ("method","neighbour_weight","domains","method_param","error"),failures)
    write_table(args.out/"features_for_segmentation.tsv",("mz","used","on_differential_shortlist","alignment_flags"),
                [(row["mz"],flag,match_key(row["mz"]) in shortlist,atlas[match_key(row["mz"])].get("review_flags",""))
                 for row,flag in zip(features,used)])
    calibration={row["acquisition_id"]:(float(row["raster_x_um"]),float(row["raster_y_um"]))
                 for row in table(args.run/"manifest.tsv")}
    labels,references=publish_sweep(args.out,slices,models,primary,methods,counts,
        args.reference_method or "sa_kmeans",features,used,calibration)
    margins=primary.margins
    side_stats=bilateral_review(slices,labels,k,args.out) if args.coarse_masks is not None else None
    if args.coarse_masks is not None:
        compare_coarse(slices,labels,k,args.coarse_masks,args.out)
    area_plot(args.out/"domain_maps.png",slices,labels,k)
    optical_error=None
    diagnostics=[]
    paired_status="not_requested"
    if args.photo_pairing:
        try:
            registration=photo_registration_file(args.photo_pairing)
            if args.raw is None:
                metadata=json.loads(registration.read_text())
                if metadata.get("raw_dir"):
                    args.raw=Path(metadata["raw_dir"])
            if args.raw is None:
                raise ValueError("No raw image directory supplied or recorded in photo registration")
            paired_overlays(args.out,registration.parent,args.raw,slices,labels)
            paired_status="written"
        except (ValueError,OSError,KeyError) as error:
            optical_error=str(error)
            paired_status="unavailable"
            print(f"Optional photo overlay unavailable: {error}",flush=True)
    if args.raw:
        diagnostics=optical_plot(args.out/"optical_overlays.png",slices,labels,k,args.raw,
                                 per_acquisition=paired_status!="written")
        write_table(args.out/"optical_registration.tsv",("acquisition","image","fraction_inside_mis_polygon",
                    "tied_lattice_origins","reference_grid_x","reference_grid_y","optical_pixels_per_raster_step",
                    "status"),diagnostics)
    shared,weights,results=region_analysis(slices,labels,margins,features,focus,k,args.out,scale)
    example=min(range(len(focus)),key=lambda j:abs(float(features[focus[j]]["mz"])-376.70327084405)) if focus else None
    if example is not None:
        focus_plot(args.out/"focus_376_70327.png",slices,labels,k,features[focus[example]]["mz"],example,results,scale)
    payload={
        "cluster_labels":"exploratory metabolic domains",
        "design":"provisional condition labels, acquisition-level descriptive effects",
        "domains":k,"neighbour_weight":weight,"features_used":int(used.sum()),
        "clustering_method":chosen.method,"methods_requested":list(methods),
        "methods_completed":list(dict.fromkeys(model.trial.method for model in models)),
        "completed_clustering_trials":len(models),"failed_clustering_trials":len(failures),
        "target_domains":list(counts),"resolutions":resolutions,"spatial_weights":list(dict.fromkeys(
            args.spatial_weights or ([args.spatial_weight] if args.spatial_weight is not None else [.25,.50]))),
        "reference_method":references[str(chosen.target_k)],"reference_methods_by_target_k":references,
        "spatial_radius":args.spatial_radius,"ssc_kernel":args.ssc_kernel,"selected_target_k":chosen.target_k,
        "noise_pixel_pct":chosen.noise_pixel_pct,
        "snn_neighbors":args.snn_neighbors,"snn_prune":args.snn_prune,
        "method_parameter":chosen.method_param if np.isfinite(chosen.method_param) else None,
        "n_active_features":chosen.n_active_features,
        "normalization":analysis["selected_normalization"],
        "shortlist_excluded":len(shortlist),"pca_components":args.n_pcs,
        "training_explained_variance":float(pca.explained_variance_ratio_.sum()),
        "segmentation_gate_passed":chosen.passed,
        "validation_adequate_domains":chosen.min_holdout_adequate_domains,
        "validation_min_silhouette":chosen.min_holdout_silhouette,
        "validation_min_seed_agreement":chosen.min_holdout_seed_ARI,
        "max_scan_order_eta2":chosen.scan_order_eta2,"max_tic_eta2":chosen.tic_eta2,
        "optical_overlays":sum(row[1]!="" for row in diagnostics),
        "paired_photo_overlays":paired_status,"paired_photo_error":optical_error,
        "composition_standardization_weights":dict(zip([name(d) for d in shared],
                                                   [float(x) for x in weights] if weights is not None else [])),
        "focus_mz":float(features[focus[example]]["mz"]) if example is not None else None,
        "held_out":[sl.id for sl in slices if sl.split=="holdout"],
        "approximate_raster_half_review":side_stats,
    }
    (args.out/"summary.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2),flush=True)


if __name__=="__main__":
    main()
