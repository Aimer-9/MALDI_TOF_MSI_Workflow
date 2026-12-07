"""Train a four-dimensional local regression and audit its mass residuals."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates
from scipy.signal import find_peaks, peak_widths
from scipy.spatial import cKDTree

from ...tables import write_table
from ..anchors import nearest_index
from .anchors import PARENT
from .matrix_db import CARBON_13_SHIFT


GRID_SHAPE = (12,6,6,5)


def predictors(section, masses, pixels):
    return np.c_[masses,section.x[pixels],section.y[pixels],
                 np.log10(np.maximum(section.tic[pixels],np.finfo(float).tiny))]


@dataclass
class Drift:
    means: np.ndarray
    scales: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    field: np.ndarray
    accepted: bool

    def shift(self, section, masses, pixels):
        u=(predictors(section,masses,pixels)-self.means)/self.scales
        idx=(np.clip(u,self.lower,self.upper)-self.lower)/(self.upper-self.lower)
        return map_coordinates(self.field,(idx*(np.array(self.field.shape)-1)).T,order=1,mode="nearest")

    def corrected(self, section, masses, pixels, use_unaccepted=False):
        if self.accepted or use_unaccepted:
            return masses/(1+self.shift(section,masses,pixels)*1e-6)
        return masses


def local_regression(x,y):
    mean=x.mean(0)
    sd=np.maximum(x.std(0),1e-4)
    z=(x-mean)/sd
    lower=np.quantile(z,.01,axis=0)
    upper=np.maximum(np.quantile(z,.99,axis=0),lower+1e-3)
    lattice=np.meshgrid(*(np.linspace(a,b,n) for a,b,n in zip(lower,upper,GRID_SHAPE)),indexing="ij")
    probes=np.stack(lattice,axis=-1).reshape(-1,4)
    d,idx=cKDTree(z).query(probes,k=min(100,len(x)))
    weights=np.maximum(1-(d/np.maximum(d[:,-1:],1e-6))**3,.00001)**3
    basis=np.concatenate((np.ones((*idx.shape,1)),z[idx]-probes[:,None,:]),axis=2)
    actual=y[idx]
    penalty=np.diag([.001,.06,.06,.06,.06])
    for _ in range(2):
        # Batched ridge-stabilized local linear regressions on a regular lattice.
        trans=np.swapaxes(basis,1,2)
        coeff=np.linalg.solve((trans*weights[:,None,:])@basis+penalty,
                             ((trans*weights[:,None,:])@actual[...,None]))
        err=actual-(basis@coeff)[...,0]
        weights *= np.minimum(1.,8/np.maximum(abs(err),1e-4))
    field=coeff[:,0,0].reshape(GRID_SHAPE)
    return Drift(mean,sd,lower,upper,field,False)


ANCHOR_SOURCES=("endogenous_M0","endogenous_M1","matrix_M0","matrix_M1")


def thin_plate_regression(x,y):
    """Fit a regularized TPS and sample it onto the bounded correction grid."""
    mean=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),1e-4)
    z=(x-mean)/scale
    # A constant TIC or a linear acquisition raster can reduce affine rank.
    centered=z-z.mean(axis=0)
    _,singular,basis=np.linalg.svd(centered,full_matrices=False)
    directions=basis[singular>max(singular[0]*1e-10,1e-10)].T
    lower=np.quantile(z,.01,axis=0)
    upper=np.maximum(np.quantile(z,.99,axis=0),lower+1e-3)
    lattice=np.meshgrid(*(np.linspace(a,b,n) for a,b,n in zip(lower,upper,GRID_SHAPE)),indexing="ij")
    probes=np.stack(lattice,axis=-1).reshape(-1,4)
    if directions.shape[1]:
        fit=RBFInterpolator(z@directions,y,kernel="thin_plate_spline",smoothing=.6)
        values=fit(probes@directions)
    else:
        values=np.full(len(probes),np.median(y))
    return Drift(mean,scale,lower,upper,values.reshape(GRID_SHAPE),False)


def cohort_pairs(data, ids, masses, cut, section):
    if not len(masses):
        return np.empty(0,dtype=data.dtype),np.empty(0,dtype=int)
    row=np.full(int(max(data["anchor"].max(initial=0),ids.max(initial=0)))+1,-1,dtype=int)
    row[ids]=np.arange(len(ids))
    index=row[data["anchor"]]
    use=(index>=0)&(data["snr"]>=cut)&section.on[data["pixel"]]
    use &= abs(data["guide"]-masses[np.maximum(index,0)])*1e6 <= 32*masses[np.maximum(index,0)]
    return data[use],index[use]


def metrics(values, expected):
    if not len(values):
        return np.nan,np.nan
    ppm=1e6*(values-expected)/expected
    return float(np.median(ppm)),float(np.quantile(abs(ppm),.9))


def calibrated_section(section, parents, ids, masses, held, cut, matrix_rows=None,
                       *, isotopes=None, matrix_family=None):
    hybrid=matrix_rows is not None
    family=np.arange(len(masses))
    source=np.zeros(len(masses),dtype=int)
    obs,index=cohort_pairs(parents,ids,masses,cut,section)
    if isotopes is not None:
        data,chosen=isotopes
        expected=masses[chosen]+CARBON_13_SHIFT
        # The cohort median SNR and isolation fraction are assessed on all
        # matches. Individual anchors must also be strong and isolated.
        data=data[data["isolated"]]
        extra,refs=cohort_pairs(data[list(PARENT.names)].astype(PARENT),ids[chosen],expected,15.,section)
        near=abs(extra["guide"]-expected[refs])*1e6<=15*expected[refs]
        index=np.r_[index,refs[near]+len(masses)]
        obs=np.concatenate((obs,extra[near]))
        family=np.r_[family,np.flatnonzero(chosen)]
        masses=np.r_[masses,expected]
        held=np.r_[held,held[chosen]]
        source=np.r_[source,np.ones(len(expected),dtype=int)]
    if hybrid:
        matrix_data,matrix_ids,matrix_masses,matrix_held=matrix_rows
        matrix_index=np.full(int(max(matrix_ids.max(initial=0),matrix_data["anchor"].max(initial=0)))+1,-1,dtype=int)
        matrix_index[matrix_ids]=np.arange(len(matrix_ids))
        mapped=matrix_index[matrix_data["anchor"]]
        present=mapped>=0
        if matrix_family is None:
            matrix_family=matrix_ids
        source=np.r_[source,2+(matrix_family!=matrix_ids).astype(int)]
        family=np.r_[family,matrix_family+len(masses)]
        index=np.r_[index,mapped[present]+len(masses)]
        obs=np.concatenate((obs,matrix_data[present]))
        masses=np.r_[masses,matrix_masses]
        held=np.r_[held,matrix_held]
    discovery=section.discovery[obs["pixel"]]
    train=discovery&~held[index]
    audit=~discovery&held[index]
    if hybrid:
        for kind in range(len(ANCHOR_SOURCES)):
            if not np.any(held&(source==kind)):
                audit |= ~discovery&(source[index]==kind)
    expected=masses[index[audit]]
    ppm=lambda values:(values-expected)*1e6/expected
    old_raw,old_guide=obs["raw"][audit],obs["guide"][audit]
    raw,guide=metrics(old_raw,expected),metrics(old_guide,expected)
    model=None
    tested_mass=np.full(len(expected),np.nan)
    n_train=int(train.sum())
    n_marks=len(np.unique(family[index[train]]))
    n_audit=int(audit.sum())
    selected=[]
    if (len(np.unique(family))>=(10 if hybrid else 15) and n_marks>=10 and n_train>=150
            and len(np.unique(family[index[audit]]))>=3 and n_audit>=40):
        rng=np.random.default_rng(241101)
        groups=np.unique(index[train] if hybrid else family[index[train]])
        cap=min(450,max(1,1500//len(groups))) if hybrid else 450
        for mark in groups:
            labels=index if hybrid else family[index]
            available=np.flatnonzero(train&(labels==mark))
            selected.extend(rng.choice(available,min(cap,len(available)),replace=False))
        chosen=obs[np.asarray(selected)]
        values=chosen["guide"]
        anchor=masses[index[np.asarray(selected)]]
        fit=thin_plate_regression if hybrid else local_regression
        model=fit(predictors(section,values,chosen["pixel"]),1e6*(values-anchor)/anchor)
        tested_mass=model.corrected(section,old_guide,obs["pixel"][audit],use_unaccepted=True)
    tested=metrics(tested_mass,expected)
    errors=np.c_[ppm(old_raw),ppm(old_guide),ppm(tested_mass)]
    audits={}
    groups=ANCHOR_SOURCES if hybrid else ("endogenous",)
    enabled=set(source)|({0,2} if hybrid and not np.isin(source,[2,3]).any() else {0})
    for kind,name in enumerate(groups):
        mask=source[index[audit]]==kind
        residual=errors[mask]
        n=int((train&(source[index]==kind)).sum())
        after=residual[:,2]
        valid=np.isfinite(after)
        passed=(n>=6 and valid.sum()>=6 and np.median(abs(after[valid]))<1
                and np.quantile(abs(after[valid]),.9)<min(np.quantile(abs(residual[valid,0]),.9),
                                                        np.quantile(abs(residual[valid,1]),.9)))
        audits[name]=(n,residual,bool(passed))
    if model is not None:
        step=(model.upper[0]-model.lower[0])*model.scales[0]/(model.field.shape[0]-1)
        bounded=np.max(abs(model.field))<=150 and np.max(abs(np.diff(model.field,axis=0)))<=50*step
        if hybrid:
            model.accepted=bool(bounded and all(audits[ANCHOR_SOURCES[i]][2] for i in enabled))
        else:
            model.accepted=bool(bounded and abs(tested[0])<1 and tested[1]<raw[1] and tested[1]<guide[1]-.20)
    passed=bool(model is not None and model.accepted)
    take=np.linspace(0,len(expected)-1,min(1500,len(expected))).astype(int) if model is not None else np.empty(0,dtype=int)
    residual_rows=np.c_[expected[take],obs["pixel"][audit][take],errors[take]]
    row=(section.id,n_marks,n_train,n_audit,*raw,*guide,*tested,passed,len(selected))
    return model,row,residual_rows,audits


def residual_stats(values):
    finite=values[np.isfinite(values)]
    if not len(finite):
        return None,None,None
    return float(np.median(finite)),float(np.median(abs(finite))),float(np.quantile(abs(finite),.9))


def calibrate(sections,out,ids,masses,held,cut,matrix=None,isotopes=None):
    rows=[]
    residuals=[]
    by_source=[]
    pooled={}
    training_counts={}
    for section in sections:
        with np.load(out/"topology"/f"{section.id}.npz") as d:
            parents=d["parents"]
        matrix_rows=matrix_family=isotope_rows=None
        if matrix is not None:
            with np.load(out/"topology"/f"{section.id}.matrix.npz") as d:
                matrix_rows=(d["events"],*matrix[:3])
            matrix_family=matrix[3]
        if isotopes is not None and isotopes.any():
            with np.load(out/"topology"/f"{section.id}.isotopes.npz") as d:
                isotope_rows=(d["events"],isotopes)
        model,row,marks,audits=calibrated_section(section,parents,ids,masses,held,cut,matrix_rows,
                                                isotopes=isotope_rows,matrix_family=matrix_family)
        if model is not None:
            np.savez(out/"calibration"/f"{section.id}.npz",means=model.means,scales=model.scales,
                     lower=model.lower,upper=model.upper,field=model.field,accepted=model.accepted)
        rows.append(row)
        residuals.extend((section.id,*r) for r in marks)
        for source,(n,errors,passed) in audits.items():
            raw,guide,local=(residual_stats(col) for col in errors.T)
            applied_fit=bool(model is not None and model.accepted)
            post=local if applied_fit else guide
            by_source.append((section.id,source,n,len(errors),raw[0],raw[2],guide[0],guide[2],
                              local[0],local[2],passed,local[1],post[1],post[2]))
            applied=errors[:,2] if applied_fit else errors[:,1]
            pooled.setdefault(source,[]).append(np.c_[errors,applied])
            training_counts[source]=training_counts.get(source,0)+n
    write_table(out/"calibration_qc.tsv",("slice_id","training_anchors","training_events","heldout_events",
                "raw_signed_median_ppm","raw_abs_p90_ppm","guide_signed_median_ppm","guide_abs_p90_ppm",
                "local_signed_median_ppm","local_abs_p90_ppm","local_passed","fit_control_points"),rows)
    write_table(out/"heldout_anchor_residuals.tsv",("slice_id","anchor_mz","pixel","raw_ppm","guide_ppm",
                                                  "local_ppm"),residuals)
    write_table(out/"calibration_by_source.tsv",("slice_id","anchor_source","training_events","heldout_events",
                "raw_signed_median_ppm","raw_abs_p90_ppm","guide_signed_median_ppm","guide_abs_p90_ppm",
                "local_signed_median_ppm","local_abs_p90_ppm","source_passed","local_abs_median_ppm",
                "post_abs_median_ppm","post_abs_p90_ppm"),by_source)
    summary={}
    for name,parts in pooled.items():
        values=np.concatenate(parts)
        raw,guide,local,post=(residual_stats(col) for col in values.T)
        summary[name]={"training_events":training_counts[name],"heldout_events":len(values),
                       "raw_p90_ppm":raw[2],"guide_p90_ppm":guide[2],"proposed_p90_ppm":local[2],
                       "post_p90_ppm":post[2],"post_median_abs_ppm":post[1]}
    return summary


def load_drift(out,name):
    path=out/"calibration"/f"{name}.npz"
    if not path.exists():
        return None
    with np.load(path) as d:
        return Drift(d["means"],d["scales"],d["lower"],d["upper"],d["field"],bool(d["accepted"]))


def resolution_power(sections, anchors, override, profiles):
    if override is not None:
        return float(override)
    if profiles is None:
        raise ValueError("Supply --resolving-power or the saved vendor --profiles")
    estimates=[]
    for s in sections:
        with np.load(profiles/f"{s.id}.npz") as data:
            axis=data["mz"]
            signal=data["mean"]
        peaks,properties=find_peaks(signal,distance=4,
                                     prominence=max(np.quantile(signal,.9),np.finfo(float).eps))
        if len(anchors) and len(peaks):
            trial=nearest_index(axis[peaks],anchors)
            used=np.unique(trial[abs(axis[peaks][trial]-anchors)<.12])
        else:
            used=np.argsort(properties["prominences"])[-30:]
        if len(used)==0:
            continue
        widths=peak_widths(signal,peaks[used],rel_height=.5)[0]*np.median(np.diff(axis))
        valid=(widths>1.3*np.median(np.diff(axis)))&(widths<.5)
        estimates.extend(axis[peaks[used][valid]]/widths[valid])
    if len(estimates)<8:
        raise ValueError("Insufficient measured peak widths. Supply --resolving-power")
    return float(np.clip(np.median(estimates),1000,200000))
