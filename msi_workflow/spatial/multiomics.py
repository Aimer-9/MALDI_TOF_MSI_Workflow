"""Validate a cross-modality transform and aggregate MSI support onto ST spots."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from ..cli import audit_file, qc_pass
from ..preprocessing.normalization import normalize
from ..statistics.contrasts import bh
from ..tables import match_key, read_table, write_table


def affine_from_landmarks(rows,pitch):
    src=np.array([[float(r["msi_x"]),float(r["msi_y"])] for r in rows])
    dst=np.array([[float(r["spot_x_um"]),float(r["spot_y_um"])] for r in rows])
    train=np.array([r["split"] in {"train","training"} for r in rows])
    inputs=np.c_[src,np.ones(len(src))]
    if not np.isfinite(inputs).all() or not np.isfinite(dst).all() or np.linalg.matrix_rank(inputs[train])<3 or not (~train).any():
        raise ValueError("Supply three noncollinear training landmarks and independent holdout landmarks")
    fit=np.linalg.lstsq(inputs[train],dst[train],rcond=None)[0]
    if not np.isfinite(pitch) or pitch<=0 or np.linalg.matrix_rank(fit[:2])<2:
        raise ValueError("A positive spot pitch and nonsingular spatial transform are required")
    error=float(np.sqrt(np.mean(np.sum((inputs[~train]@fit-dst[~train])**2,axis=1))))
    if error>=pitch:
        raise ValueError(f"Held-out landmark RMSE {error:.2f} µm exceeds the spot pitch {pitch:.2f} µm")
    return fit,error


def footprint(center,tree,inverse,diameter,shape):
    # Deterministic sample of spot area, then query which native square pixel
    # owns each point. This preserves overlap and avoids double-counting area.
    step=(np.arange(64)+.5)/64-.5
    u,v=np.meshgrid(step,step)
    grid=np.c_[u.ravel(),v.ravel()]
    if shape=="circle":
        grid=grid[np.sum(grid**2,axis=1)<=.25]
    native=(center+diameter*grid)@inverse
    _,ids=tree.query(native,p=np.inf)
    pixels=tree.data[ids]
    assigned=ids[np.all(abs(pixels-native)<=.5+1e-9,axis=1)]
    indices,counts=np.unique(assigned,return_counts=True)
    return indices,counts/len(grid)


def torus_associations(xy,expression,ions,gene_names,feature_names,iterations):
    """Use shared torus shifts on complete rectangular spot grids only."""
    x,ix=np.unique(np.round(xy[:,0],5),return_inverse=True)
    y,iy=np.unique(np.round(xy[:,1],5),return_inverse=True)
    ix=ix.astype(int)
    iy=iy.astype(int)
    if (len(x)*len(y)!=len(xy) or len(x)<3 or len(y)<3 or
            not np.allclose(np.diff(x),np.diff(x)[0],rtol=1e-3) or
            not np.allclose(np.diff(y),np.diff(y)[0],rtol=1e-3)):
        return [],"regular_grid_spatial_null_unavailable"
    use=np.all(np.isfinite(ions),axis=0)&(np.nanstd(ions,axis=0)>0)
    genes=np.std(expression,axis=0)>0
    if not use.any() or not genes.any():
        return [],"no_complete_nonconstant_features"
    a=rankdata(expression[:,genes],axis=0)
    b=rankdata(ions[:,use],axis=0)
    for v in (a,b):
        v-=v.mean(axis=0)
        v/=np.linalg.norm(v,axis=0)
    effect=a.T@b
    idx=np.empty((len(y),len(x)),dtype=int)
    idx[iy,ix]=np.arange(len(xy))
    shifts=np.array([(j,k) for j in range(len(y)) for k in range(len(x)) if j or k])
    rng=np.random.default_rng(8721)
    shifts=shifts[rng.choice(len(shifts),min(iterations,len(shifts)),replace=False)]
    exceed=np.ones(effect.shape)
    for dy,dx in shifts:
        shifted=np.roll(idx,(dy,dx),axis=(0,1))[iy,ix]
        exceed+=abs(a.T@b[shifted])>=abs(effect)-1e-12
    p=exceed/(len(shifts)+1)
    q=bh(p.ravel()).reshape(p.shape)
    rows=[(g,m,float(effect[i,j]),float(p[i,j]),float(q[i,j]),len(xy))
          for i,g in enumerate(np.array(gene_names)[genes]) for j,m in enumerate(np.array(feature_names)[use])]
    return rows,"complete_grid_torus"


def main(argv=None):
    import anndata as ad
    import pandas as pd
    from scipy.sparse import issparse

    parser=argparse.ArgumentParser(description=__doc__)
    for opt in ("msi-run","st-h5ad","out"):
        parser.add_argument(f"--{opt}",type=Path,required=True)
    for opt in ("msi-audit","msi-annotations","msi-domains","photo-pairing","landmarks"):
        parser.add_argument(f"--{opt}",type=Path)
    parser.add_argument("--acquisition")
    parser.add_argument("--coordinate-units",choices=("um","px"))
    parser.add_argument("--um-per-px",type=float)
    parser.add_argument("--spot-pitch-um",type=float)
    parser.add_argument("--spot-shape",choices=("circle","square"),default="circle")
    parser.add_argument("--spot-diameter-um",type=float,required=True)
    parser.add_argument("--min-msi-coverage",type=float,default=.50)
    parser.add_argument("--aggregation",choices=("mean","median","coverage_weighted_mean"),default="coverage_weighted_mean")
    parser.add_argument("--permutations",type=int,default=199)
    args=parser.parse_args(argv)
    if not 0<args.min_msi_coverage<=1 or not np.isfinite(args.spot_diameter_um) or args.spot_diameter_um<=0 or args.permutations<1:
        parser.error("Require valid spot geometry, coverage and permutation count")
    st=ad.read_h5ad(args.st_h5ad)
    config=st.uns.get("spatial_multiomics",{})
    manifest=read_table(args.msi_run/"manifest.tsv")
    acquisition=args.acquisition or config.get("acquisition_id") or (manifest[0]["acquisition_id"] if len(manifest)==1 else None)
    row=next((r for r in manifest if r["acquisition_id"]==acquisition),None)
    if row is None:
        parser.error("Identify the MSI acquisition using --acquisition or ST metadata")
    if "spatial" in st.obsm:
        xy=np.asarray(st.obsm["spatial"],dtype=float).copy()
    elif {"spot_x","spot_y"}.issubset(st.obs):
        xy=st.obs[["spot_x","spot_y"]].to_numpy(dtype=float,copy=True)
    else:
        parser.error("Provide spatial coordinates in obsm['spatial'] or obs spot_x and spot_y")
    if xy.shape!=(st.n_obs,2):
        parser.error("Expected two spot coordinates per RNA observation")
    units=args.coordinate_units or config.get("coordinate_units")
    scalar=args.um_per_px or config.get("um_per_px")
    if units=="px" and scalar and np.isfinite(scalar) and scalar>0:
        xy*=scalar
    elif units!="um":
        parser.error("Supply spot coordinate units and a positive µm/px scale for pixel coordinates")
    if not np.isfinite(xy).all() or len(xy)<2 or len(np.unique(xy,axis=0))!=len(xy):
        parser.error("Spot coordinates must be finite and unique")
    pitch=args.spot_pitch_um or config.get("spot_pitch_um") or np.median(cKDTree(xy).query(xy,k=2)[0][:,1])
    marks=read_table(args.landmarks) if args.landmarks else config.get("landmarks")
    if not isinstance(marks,(list,tuple)) or not marks:
        parser.error("Supply held-out landmark pairs using --landmarks")
    fit,error=affine_from_landmarks(marks,pitch)
    photo=None
    if args.photo_pairing:
        import csv
        import gzip

        with gzip.open(args.photo_pairing/"msi_to_bright_pixels.tsv.gz","rt") as stream:
            photo={(int(r["msi_x"]),int(r["msi_y"])):(float(r["bright_x_px"]),float(r["bright_y_px"]))
                   for r in csv.DictReader(stream,delimiter="\t") if r["acquisition"]==acquisition}
    with np.load(args.msi_run/"matrix"/f"{acquisition}.npz",allow_pickle=False) as d:
        data={key:d[key] for key in d.files}
    mode=json.loads((args.msi_run/"summary.json").read_text())["selected_normalization"]
    signal,valid=normalize(data["values"],mode,data["tic"],data["median"])
    valid &= (data["roi"]!="off_tissue")&(data["roi"]!="")
    if not valid.any():
        raise ValueError("No valid MSI pixels are available for spot aggregation")
    native=np.c_[data["x"][valid],data["y"][valid]]
    pitch_xy=np.array([float(row["raster_x_um"]),float(row["raster_y_um"])])
    grid=native*pitch_xy
    if photo is not None:
        grid=np.array([photo[tuple(p)] for p in native])
        fitted=np.linalg.lstsq(np.c_[native,np.ones(len(native))],grid,rcond=None)[0]
        pixel_matrix=fitted[:2]@fit[:2]
    else:
        pixel_matrix=np.diag(pitch_xy)@fit[:2]
    mapped=np.c_[grid,np.ones(len(grid))]@fit
    labels=data["roi"][valid]
    if args.msi_domains:
        domains={(int(r["x"]),int(r["y"])):r["roi"] for r in read_table(args.msi_domains/f"{acquisition}.tsv")}
        labels=np.array([domains.get(tuple(p),"") for p in native])
    signal,det=signal[valid],data["detected"][valid]
    n_features=signal.shape[1]
    ions=np.full((len(xy),n_features),np.nan,dtype="f4")
    fraction=np.full_like(ions,np.nan)
    coverage=[]
    inverse=np.linalg.inv(pixel_matrix)
    tree=cKDTree(mapped@inverse)
    for i,center in enumerate(xy):
        ix,w=footprint(center,tree,inverse,args.spot_diameter_um,args.spot_shape)
        covered=float(w.sum())
        ok=len(ix)>=2 and covered>=args.min_msi_coverage
        roi,purity="",0.
        if len(ix):
            categories,domain_index=np.unique(labels[ix],return_inverse=True)
            parts=np.bincount(domain_index,weights=w)
            roi,purity=categories[parts.argmax()],float(parts.max()/covered)
        if ok:
            if args.aggregation=="coverage_weighted_mean":
                ions[i]=np.average(signal[ix],weights=w,axis=0)
            elif args.aggregation=="median":
                ions[i]=np.median(signal[ix],axis=0)
            else:
                ions[i]=signal[ix].mean(axis=0)
            fraction[i]=det[ix].mean(axis=0)
        coverage.append((str(st.obs_names[i]),*center,len(ix),covered,roi,purity,ok))
    masses=data["mz"]
    qc={match_key(r.get("reference_mz",r.get("mz_center"))):qc_pass(r) for r in read_table(audit_file(args.msi_audit))} if args.msi_audit else {}
    ann={}
    if args.msi_annotations:
        for a in read_table(args.msi_annotations):
            ann.setdefault(match_key(a.get("obs_mz",a.get("mz"))),set()).add(a.get("kegg_id",a.get("kegg_compound","")))
    expressed=np.asarray(st.X.toarray() if issparse(st.X) else st.X,dtype="f4")
    idx=[f"msi:{m:.9f}" for m in masses]
    # Infer on complete measured maps and preserve missing spot coverage.
    keep=np.array([qc.get(match_key(m),not bool(qc)) for m in masses])
    associations,status=torus_associations(xy,expressed,ions[:,keep],st.var_names,np.array(idx)[keep],args.permutations)
    obs=pd.DataFrame(coverage,columns=("spot_id","spot_x_um","spot_y_um","msi_n_pixels",
                     "msi_footprint_coverage","native_msi_roi","roi_purity","msi_coverage_ok")).set_index("spot_id",drop=False)
    for field in ("acquisition_id","specimen_id","condition"):
        obs[field]=row[field]
    var=pd.DataFrame(index=[f"rna:{name}" for name in st.var_names]+idx)
    var["modality"]=["transcriptomics"]*st.n_vars+["metabolomics"]*len(idx)
    var["mz"]=np.r_[np.full(st.n_vars,np.nan),masses]
    var["qc_flag"]=[""]*st.n_vars+["pass" if q else "exclude" for q in keep]
    var["kegg_ids"]=[""]*st.n_vars+[";".join(sorted(ann.get(match_key(m),()))) for m in masses]
    joint=ad.AnnData(X=np.column_stack((expressed,ions)),obs=obs,var=var)
    joint.layers["msi_detected_frac"]=np.column_stack((np.full_like(expressed,np.nan),fraction))
    joint.obsm["spatial"]=xy.astype("f4")
    info={"coordinate_units":"um","input_units":units,"affine_matrix":fit.tolist(),"landmark_rmse_um":error,
          "spot_pitch_um":float(pitch),"aggregation":args.aggregation,"spatial_null":status,
          "registration_mode":"photo_bridge" if photo is not None else "native_affine","coverage_subgrid":64}
    joint.uns["spatial_multiomics"]=info
    args.out.mkdir(parents=True,exist_ok=False)
    joint.write_h5ad(args.out/"joint_multiomics.h5ad",compression="gzip")
    import csv
    import gzip
    with gzip.open(args.out/"spot_msi_coverage.tsv.gz","wt",newline="") as stream:
        writer=csv.writer(stream,delimiter="\t")
        writer.writerow(("spot_id","spot_x_um","spot_y_um","msi_n_pixels","msi_footprint_coverage",
                         "dominant_native_roi","roi_purity","msi_coverage_ok"))
        writer.writerows(coverage)
    (args.out/"registration_qc.json").write_text(json.dumps(info,indent=2)+"\n")
    write_table(args.out/"gene_metabolite_associations.tsv",
                ("gene_symbol","msi_feature_id","mz","candidate_metabolites","scope","effect_r",
                 "spatial_null_pvalue","bh_fdr","n_valid_spots","n_specimens"),
                ((gene,feat,var.loc[feat,"mz"],var.loc[feat,"kegg_ids"],"whole_tissue",effect,p,q,n,
                  int(bool(row["specimen_id"]))) for gene,feat,effect,p,q,n in associations))
