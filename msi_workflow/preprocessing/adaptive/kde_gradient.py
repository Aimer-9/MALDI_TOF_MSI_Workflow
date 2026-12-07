"""Resolution-adaptive KDE modes and symmetric target/decoy scoring."""
from dataclasses import dataclass
import json
from math import ceil

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.sparse import csr_matrix, load_npz, save_npz
from scipy.spatial import cKDTree

from ...tables import read_table, write_table
from ..progressive import blocks
from .anchors import guide_mass
from .calibration import load_drift
from .matrix_db import matrix_overlap


SNR_GRID=np.array([20.,15.,12.,10.,8.,6.,5.,4.,3.5,3.,2.5,2.])
DECOY_DA=.3700
MASS_GATE=10.
TRACKS=("target","shifted_decoy")


@dataclass
class Geometry:
    origin: float
    step_ppm: float
    width: int
    sigma_bins: float

    def tick(self,mass):
        return np.rint((np.log(mass)-self.origin)*1e6/self.step_ppm).astype(np.int32)

    def mz(self,tick):
        return np.exp(self.origin+tick*self.step_ppm*1e-6)


def geometry(sections,power):
    ranges=[s.mass_limits or (s.events["mz"].min(),s.events["mz"].max()) for s in sections]
    limits=(max(1.e-5,min(a for a,_ in ranges)-1.),max(b for _,b in ranges)+1.2)
    low,high=np.log(limits)
    step=min(2.,1e6/power/12)
    return Geometry(low,step,int((high-low)*1e6/step)+3,1e6/power/2.355/step)


def calibrate_centroids(section,guide,drift,e,shift):
    values=guide_mass(guide,e["mz"]+shift,e["pixel"])
    return (drift.corrected(section,values,e["pixel"]) if drift is not None and drift.accepted
            else values)


def retained_tracks(section,guide,drift,e,matrix_masses):
    target=calibrate_centroids(section,guide,drift,e,0.)
    if len(matrix_masses):
        kept=~matrix_overlap(target,matrix_masses,10)
        e,target=e[kept],target[kept]
    # The decoy shift is applied after calibration and common event removal.
    return e,(target,target+DECOY_DA)


def histogram_section(section,guide,out,setup,matrix_masses=()):
    shape=(len(TRACKS),len(SNR_GRID),setup.width)
    weights=np.zeros(shape,dtype=np.float32)
    counts=np.zeros(shape,dtype=np.uint32)
    if section.tissue is not None and np.any(~section.tissue):
        on_counts=np.zeros_like(counts)
    else:
        on_counts=None
    drift=load_drift(out,section.id)
    remaining_tic=np.zeros(len(section.x))
    stripped=0
    for raw in blocks(section.events):
        e,tracks=retained_tracks(section,guide,drift,raw,matrix_masses)
        if len(matrix_masses):
            stripped+=len(raw)-len(e)
            remaining_tic += np.bincount(e["pixel"],weights=e["height"],minlength=len(section.x))
        stage=len(SNR_GRID)-np.searchsorted(SNR_GRID[::-1],e["snr"],side="right")
        weight=np.log1p(e["height"])
        for i,masses in enumerate(tracks):
            ticks=setup.tick(masses)
            if np.any((ticks<0)|(ticks>=setup.width)):
                raise ValueError("Calibrated m/z outside KDE grid")
            np.add.at(weights[i],(stage,ticks),weight)
            np.add.at(counts[i],(stage,ticks),1)
            if on_counts is not None:
                use=section.tissue[e["pixel"]]
                np.add.at(on_counts[i],(stage[use],ticks[use]),1)
    hist=out/"histograms"
    np.save(hist/f"{section.id}.counts.npy",counts)
    np.save(hist/f"{section.id}.weights.npy",weights)
    if on_counts is not None:
        np.save(hist/f"{section.id}.on.npy",on_counts)
    if len(matrix_masses):
        np.save(hist/f"{section.id}.clean_tic.npy",remaining_tic)
        (hist/f"{section.id}.stripped.json").write_text(json.dumps({"n_stripped_matrix_peaks":stripped})+"\n")
    print(f"{section.id}: target and shifted-decoy KDE inputs ready",flush=True)


@dataclass
class Modes:
    bins: np.ndarray
    left: np.ndarray
    right: np.ndarray
    counts: np.ndarray
    prevalence: np.ndarray
    ratio: np.ndarray
    approx_p90: np.ndarray
    approx_iqr: np.ndarray

    def possible(self,step):
        return np.flatnonzero((self.approx_p90<=MASS_GATE+step)&(self.counts>=3))


def percentile_radius(counts,centers,left,right,fraction):
    c=np.r_[0,np.cumsum(counts,dtype=np.int64)]
    threshold=np.maximum(1,np.ceil((c[right]-c[left])*fraction)).astype(np.int64)
    lo=np.zeros(len(centers),dtype=int)
    hi=np.maximum(centers-left,right-1-centers)
    while np.any(hi>lo):
        mid=(lo+hi)//2
        mass_count=c[np.minimum(right,centers+mid+1)]-c[np.maximum(left,centers-mid)]
        fits=mass_count>=threshold
        hi=np.where(fits,mid,hi)
        lo=np.where(fits,lo,np.minimum(hi,mid+1))
    return lo


def find_modes(density,counts,section_counts,setup):
    peaks,_=find_peaks(density)
    if not len(peaks):
        empty=np.empty(0,dtype=int)
        return Modes(empty,empty,empty,empty,empty,empty,empty,empty)
    valley=np.array([a+np.argmin(density[a:b+1]) for a,b in zip(peaks[:-1],peaks[1:])],dtype=int)
    left=np.r_[0,valley+1]
    right=np.r_[valley+1,len(density)]
    prefix=np.r_[0,np.cumsum(counts,dtype=np.int64)]
    hits=prefix[right]-prefix[left]
    passed=hits>0
    valley_height=np.maximum(density[np.maximum(0,left-1)],density[right-1])
    floor=max(density.max()*1e-8,np.finfo(float).tiny)
    ratio=density[peaks]/np.maximum(valley_height,floor)
    shared=np.zeros(len(peaks),dtype=int)
    for c in section_counts:
        sums=np.r_[0,np.cumsum(c,dtype=np.int64)]
        shared+=(sums[right]-sums[left])>0
    rad=percentile_radius(counts,peaks,left,right,.90)*setup.step_ppm
    iqr=(percentile_radius(counts,peaks,left,right,.75)
         -percentile_radius(counts,peaks,left,right,.25))*setup.step_ppm
    return Modes(peaks[passed],left[passed],right[passed],hits[passed],shared[passed],
                 ratio[passed],rad[passed],iqr[passed])


def modes_by_step(sections,out,setup):
    result={}
    hist=out/"histograms"
    count_src=[np.load(hist/f"{s.id}.counts.npy",mmap_mode="r") for s in sections]
    weight_src=[np.load(hist/f"{s.id}.weights.npy",mmap_mode="r") for s in sections]
    on_src=[np.load(hist/f"{s.id}.on.npy",mmap_mode="r") if (hist/f"{s.id}.on.npy").exists()
            else None for s in sections]
    for track in range(len(TRACKS)):
        total=np.zeros(setup.width,dtype=np.int64)
        weight=np.zeros(setup.width)
        on=np.zeros((len(sections),setup.width),dtype=np.uint32)
        for level in range(len(SNR_GRID)):
            for i,(counts,weights) in enumerate(zip(count_src,weight_src)):
                total+=counts[track,level]
                weight+=weights[track,level]
                source=counts if on_src[i] is None else on_src[i]
                on[i]+=source[track,level]
            curve=gaussian_filter1d(weight,setup.sigma_bins,mode="constant")
            result[track,level]=find_modes(curve,total,on,setup)
    return result


def adjacency(section):
    x=np.unique(section.x)
    y=np.unique(section.y)
    dx=np.median(np.diff(x)) if len(x)>1 else 1.
    dy=np.median(np.diff(y)) if len(y)>1 else 1.
    coords=np.c_[section.x/max(dx,1.e-8),section.y/max(dy,1.e-8)]
    pairs=cKDTree(coords).query_pairs(1.05,p=np.inf,output_type="ndarray")
    on=section.on
    pairs=pairs[on[pairs].all(axis=1)]
    a,b=pairs.T
    return csr_matrix((np.ones(2*len(pairs),dtype=np.int16),(np.r_[a,b],np.r_[b,a])),
                      shape=(len(on),len(on)),dtype=np.int16)


def precision_candidates(sections,guides,out,setup,all_modes,matrix_masses=()):
    # Bins with an approximate p90 above the necessary mass gate are never
    # assembled into pixel maps. Re-evaluate the surviving intervals exactly.
    assays={}
    for key,modes in all_modes.items():
        indices=modes.possible(setup.step_ppm)
        if not len(indices):
            continue
        lut=np.full(setup.width,-1,dtype=np.int32)
        for j,idx in enumerate(indices):
            lut[modes.left[idx]:modes.right[idx]]=j
        assays[key]={"indices":indices,"lookup":lut,"on":np.zeros(len(indices),dtype=int),
                     "off":np.zeros(len(indices),dtype=int),"shared":np.zeros(len(indices),dtype=int),
                     "neighbors":np.zeros(len(indices),dtype=int),"sections":[],"peaks":[]}
    if not assays:
        return assays
    search=np.zeros((len(TRACKS),setup.width),dtype=bool)
    for (track,_),assay in assays.items():
        search[track] |= assay["lookup"]>=0
    for section,guide in zip(sections,guides):
        drift=load_drift(out,section.id)
        active={key:np.zeros((len(a["indices"]),len(section.x)),dtype=np.float32) for key,a in assays.items()}
        for raw in blocks(section.events):
            e,tracks=retained_tracks(section,guide,drift,raw,matrix_masses)
            for track,mass in enumerate(tracks):
                ticks=setup.tick(mass)
                possible=search[track,ticks]
                if not possible.any():
                    continue
                ticks=ticks[possible]
                foreground=e[possible]
                mass=mass[possible]
                for key,assay in assays.items():
                    if key[0]!=track:
                        continue
                    target=assay["lookup"][ticks]
                    keep=(target>=0)&(foreground["snr"]>=SNR_GRID[key[1]])
                    if not keep.any():
                        continue
                    k=target[keep]
                    pixel=foreground["pixel"][keep]
                    np.maximum.at(active[key],(k,pixel),foreground["height"][keep])
                    truth=setup.mz(all_modes[key].bins[assay["indices"][k]])
                    err=np.abs(1e6*(mass[keep]-truth)/truth)
                    assay["peaks"].append((k,err.astype(np.float32),foreground["snr"][keep]))
        graph=adjacency(section)
        on=section.on
        for key,assay in assays.items():
            matrix=active[key]
            seen=matrix>0
            seen_on=seen&on
            assay["on"]+=seen_on.sum(axis=1)
            assay["off"]+=(seen&~on).sum(axis=1)
            assay["shared"]+=seen_on.any(axis=1)
            counts=(graph@seen_on.T).T
            assay["neighbors"]+=((counts>=2)&seen_on).sum(axis=1)
            assay["sections"].append(csr_matrix(matrix.T))
        print(f"{section.id}: exact precision-candidate QC ready",flush=True)
    return assays


def write_modes(out,modes,setup):
    path=out/"events"/"modes.npz"
    columns={}
    for (i,j),mode in modes.items():
        for key,value in vars(mode).items():
            columns[f"{i}_{j}_{key}"]=value
    np.savez(path,**columns)
    print(f"{sum(len(m.possible(setup.step_ppm)) for m in modes.values())} precision candidates "
          "across all target and decoy sweeps",flush=True)


def read_modes(out):
    with np.load(out/"events"/"modes.npz") as data:
        return {(i,j):Modes(*(data[f"{i}_{j}_{key}"] for key in Modes.__dataclass_fields__))
                for i in range(len(TRACKS)) for j in range(len(SNR_GRID))}


def write_precision(section,guide,out,setup,modes,matrix_masses=()):
    audits=precision_candidates([section],[guide],out,setup,modes,matrix_masses)
    loc=out/"events"
    arrays={}
    for (i,j),a in audits.items():
        prefix=f"{i}_{j}_"
        for key in ("indices","on","off","shared","neighbors"):
            arrays[prefix+key]=a[key]
        cols=list(zip(*a["peaks"]))
        for name,blocks in zip(("mode","error","snr"),cols):
            arrays[prefix+name]=np.concatenate(blocks)
        save_npz(loc/f"{section.id}.{i}.{j}.npz",a["sections"][0])
    np.savez_compressed(loc/f"{section.id}.precision.npz",**arrays)


def read_precision(sections,out,modes,setup):
    loc=out/"events"
    assembled={}
    archive=[np.load(loc/f"{s.id}.precision.npz") for s in sections]
    try:
        for (i,j),mode in modes.items():
            if not len(mode.possible(setup.step_ppm)):
                continue
            prefix=f"{i}_{j}_"
            assays={"indices":archive[0][prefix+"indices"],
                    "sections":[load_npz(loc/f"{s.id}.{i}.{j}.npz") for s in sections],
                    "peaks":[tuple(a[prefix+x] for x in ("mode","error","snr"))
                             for a in archive if prefix+"mode" in a]}
            for key in ("on","off","shared","neighbors"):
                assays[key]=np.sum([a[prefix+key] for a in archive],axis=0)
            assembled[i,j]=assays
    finally:
        for a in archive:
            a.close()
    return assembled


def score_candidates(sections,setup,all_modes,assays,out):
    has_tissue=all(s.tissue is not None for s in sections)
    all_on=sum(int(s.on.sum()) for s in sections)
    all_off=sum(int((~s.on).sum()) for s in sections)
    controls=has_tissue and all_off>0
    suite=[]
    details=[]
    accepted={}
    wider=[]
    for key,modes in all_modes.items():
        n=len(modes.bins)
        broad_shared=np.mean(modes.prevalence>=ceil(.8*len(sections))) if n else np.nan
        broad_ppm=float(np.median(modes.approx_p90)) if n else np.nan
        broad_ratio=float(np.median(modes.ratio)) if n else np.nan
        assay=assays.get(key)
        qualified=precise=spatial=0
        rates=[]
        enrichments=[]
        selected_cols=[]
        exact={}
        if assay is not None and assay["peaks"]:
            index=np.concatenate([p[0] for p in assay["peaks"]])
            errors=np.concatenate([p[1] for p in assay["peaks"]])
            snr=np.concatenate([p[2] for p in assay["peaks"]])
            order=np.argsort(index)
            groups=np.split(order,np.flatnonzero(np.diff(index[order]))+1)
            for segment in groups:
                col=index[segment[0]]
                mode=assay["indices"][col]
                q25,q75,p90=np.percentile(errors[segment],[25,75,90])
                shares=assay["shared"][col]/len(sections)
                nearby=assay["neighbors"][col]/max(1,assay["on"][col])
                abundance=((assay["on"][col]/all_on+1e-4)/(assay["off"][col]/all_off+1e-4)
                            if controls else np.nan)
                mass_ok=p90<=MASS_GATE
                spatial_ok=shares>=.8 or nearby>=.65
                ready=mass_ok and spatial_ok and controls and abundance>=3.
                precise+=mass_ok
                spatial+=mass_ok and spatial_ok
                qualified+=ready
                if mass_ok:
                    rates.append(nearby)
                    if controls:
                        enrichments.append(abundance)
                if ready:
                    selected_cols.append(col)
                exact[mode]=(shares,nearby,abundance,q75-q25,p90,float(np.mean(snr[segment])),
                             mass_ok,spatial_ok,bool(ready))
        for mode in range(n):
            quality=exact.get(mode,(modes.prevalence[mode]/len(sections),np.nan,np.nan,np.nan,np.nan,np.nan,
                                    False,False,False))
            details.append((TRACKS[key[0]],SNR_GRID[key[1]],int(mode),setup.mz(modes.bins[mode]),
                            setup.mz(modes.left[mode]),setup.mz(modes.right[mode]),int(modes.counts[mode]),
                            modes.ratio[mode],modes.approx_p90[mode],modes.approx_iqr[mode],*quality))
        accepted[key]=(selected_cols,exact)
        suite.append((TRACKS[key[0]],SNR_GRID[key[1]],n,broad_shared,broad_ppm,broad_ratio,
                      precise,spatial,float(np.mean(rates)) if rates else np.nan,
                      float(np.median(enrichments)) if enrichments else np.nan,
                      qualified if controls else np.nan))
    write_table(out/"kde_modes.tsv",("track","snr","mode","mz","left_mz","right_mz","centroids",
                "peak_to_valley","grid_abs_p90_ppm","grid_absolute_ppm_iqr","cross_slice_rate","neighbor_codetect_rate",
                "tissue_enrichment_ratio","ppm_iqr","ppm_p90","mean_snr","mass_passed",
                "spatial_passed","admitted"),details)
    return suite,accepted,controls


def run_sweep(sections,out,setup,staged,max_fdr,guides,matrix_masses=()):
    from .diagnostics import publish
    if (out/"events"/"modes.npz").exists():
        modes=read_modes(out)
        candidates=read_precision(sections,out,modes,setup)
    else:
        modes=modes_by_step(sections,out,setup)
        candidates=precision_candidates(sections,guides,out,setup,modes,matrix_masses)
    if len(matrix_masses):
        rows=[]
        for section in sections:
            path=out/"histograms"/f"{section.id}.stripped.json"
            stripped=json.loads(path.read_text())["n_stripped_matrix_peaks"]
            rows.append((section.id,len(section.events),stripped,len(section.events)-stripped))
        write_table(out/"matrix_stripping_qc.tsv",("section","input_centroids","n_stripped_matrix_peaks",
                    "remaining_centroids"),rows)
        staged=dict(staged,n_stripped_matrix_peaks=sum(row[2] for row in rows))
    observations,accepted,controls=score_candidates(sections,setup,modes,candidates,out)
    publish(sections,out,setup,staged,max_fdr,modes,candidates,observations,accepted,controls)
