"""Discover isolated anchors supported by spatially co-localized chemical pairs."""
from math import ceil

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from ..anchors import nearest_index
from ..progressive import blocks
from ...tables import write_table
from .matrix_db import CARBON_13_SHIFT, matrix_overlap


PAIR_SHIFTS = {"13C":CARBON_13_SHIFT,"Na-H":21.981944,"K-H":37.955882}
PARENT = np.dtype([("pixel","<i4"),("anchor","<i4"),("raw","<f8"),("guide","<f8"),
                   ("height","<f4"),("snr","<f4")])
PARTNER = np.dtype([("pixel","<i4"),("request","<i4"),("mz","<f8"),("height","<f4"),
                    ("raw","<f8"),("snr","<f4"),("isolated", "?")])


def guide_mass(model, mz, pixel):
    return mz if model is None else model.corrected(mz,pixel)


def proposal_seeds(sections, guides):
    low = min(float(s.events["mz"].min()) for s in sections)-.2
    high = max(float(s.events["mz"].max()) for s in sections)+.2
    step=.005
    width=int((high-low)/step)+2
    hist=np.zeros(width)
    for section,model in zip(sections,guides):
        for events in blocks(section.events):
            keep=(events["snr"]>=15)&(events["nearest_ppm"]>25)&section.on[events["pixel"]]
            data=events[keep]
            corrected=guide_mass(model,data["mz"],data["pixel"])
            idx=np.rint((corrected-low)/step).astype(int)
            hist += np.bincount(idx,minlength=width)/len(section.x)
    pooled=gaussian_filter1d(hist,1.5)/len(sections)
    peaks,_=find_peaks(pooled,distance=12,prominence=.002)
    if len(peaks)<15:
        raise ValueError("Too few candidate seed modes for chemical anchor discovery")
    return low + step*peaks


def deduplicate(data, ids, n, rank=None):
    key=data["pixel"].astype(np.int64)*n+ids
    rank=data["height"] if rank is None else rank
    if not len(key):
        return data
    order=np.lexsort((-data["height"],-rank,key))
    selected=np.r_[True,np.diff(key[order])!=0]
    return data[order[selected]]


def topology_observations(section, guide, seeds, positive_adducts, matrix_masses=()):
    if not len(seeds):
        return np.empty(0,dtype=PARENT),np.empty(0,dtype=PARTNER)
    types = list(PAIR_SHIFTS) if positive_adducts else ["13C"]
    targets = (seeds[:,None] + np.array([PAIR_SHIFTS[t] for t in types])).ravel()
    sort = np.argsort(targets)
    expected=targets[sort]
    parent_rows,partner_rows = [],[]
    on=section.on
    matrix_masses=np.asarray(matrix_masses)
    for event in blocks(section.events):
        masses=guide_mass(guide,event["mz"],event["pixel"])
        clean=~matrix_overlap(masses,matrix_masses,20)
        use = (event["snr"]>=15)&(event["nearest_ppm"]>25)&on[event["pixel"]]&clean
        strong=event[use]
        strong_mz=masses[use]
        index=nearest_index(seeds,strong_mz)
        near=abs(strong_mz-seeds[index])*1e6 <= 35*seeds[index]
        r=np.empty(int(near.sum()),dtype=PARENT)
        r["pixel"],r["anchor"]=strong["pixel"][near],index[near]
        r["raw"],r["guide"]=strong["mz"][near],strong_mz[near]
        r["height"],r["snr"]=strong["height"][near],strong["snr"][near]
        parent_rows.append(r)
        # Partner masses bypass the high-SNR threshold. A true M+1 can be weak.
        candidate = nearest_index(expected,masses)
        take = abs(masses-expected[candidate])*1e6 <= 30*expected[candidate]
        take &= on[event["pixel"]]&clean
        r=np.empty(int(take.sum()),dtype=PARTNER)
        r["pixel"],r["request"]=event["pixel"][take],sort[candidate[take]]
        r["mz"],r["height"]=masses[take],event["height"][take]
        r["raw"],r["snr"]=event["mz"][take],event["snr"][take]
        r["isolated"]=event["nearest_ppm"][take]>25
        partner_rows.append(r)
    parents=np.concatenate(parent_rows)
    partners=np.concatenate(partner_rows)
    return (deduplicate(parents,parents["anchor"],len(seeds),parents["snr"]),
            deduplicate(partners,partners["request"],len(targets)))


def evaluate_topology(section, parents, partners, seeds, positive_adducts):
    """Use discovery pixels for anchor definition, including chemical evidence."""
    types=list(PAIR_SHIFTS) if positive_adducts else ["13C"]
    shape=(len(seeds),len(section.x))
    pair=np.zeros((len(types),*shape),dtype=np.float32)
    pair_mz=np.zeros_like(pair,dtype=np.float64)
    good=section.discovery[partners["pixel"]]
    subset=partners[good]
    p_type=subset["request"]%len(types)
    p_index=subset["request"]//len(types)
    pair[p_type,p_index,subset["pixel"]]=subset["height"]
    pair_mz[p_type,p_index,subset["pixel"]]=subset["mz"]
    results=[]
    for cut in (20.,15.):
        subset=parents[(parents["snr"]>=cut)&section.discovery[parents["pixel"]]]
        span=abs(subset["guide"]-seeds[subset["anchor"]])*1e6 <= 15*seeds[subset["anchor"]]
        subset=subset[span]
        values=np.zeros(shape,dtype=np.float32)
        precursors=np.zeros(shape)
        values[subset["anchor"],subset["pixel"]]=subset["height"]
        precursors[subset["anchor"],subset["pixel"]]=subset["guide"]
        count=(values>0).sum(axis=1)
        center=np.array([np.median(precursors[i,values[i]>0]) if count[i]>=3 else np.nan
                         for i in range(len(seeds))])
        for i,t in enumerate(types):
            for index in np.flatnonzero(count>=3):
                first,second=values[index],pair[i,index]
                both=(first>0)&(second>0)
                if both.sum()<8:
                    continue
                delta=pair_mz[i,index,both]-precursors[index,both]-PAIR_SHIFTS[t]
                ppm=float(np.median(delta/(precursors[index,both]+PAIR_SHIFTS[t])*1e6))
                signal=(first>0)|(second>0)
                a,b=first[signal],second[signal]
                rho=float(np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else 0.
                ratio=float(np.median(second[both]/first[both]))
                passing=abs(ppm)<5 and (rho>.80 and .03<=ratio<=.60 if t=="13C" else rho>.75)
                results.append((cut,index,t,int(both.sum()),ppm,rho,ratio,bool(passing)))
        if cut==20.:
            high=count.copy(),center.copy()
        else:
            lower=count.copy(),center.copy()
    return np.stack((high[0],lower[0])),np.stack((high[1],lower[1])),results


ISOTOPE = np.dtype(PARENT.descr+[("isolated","?"),("spacing","f8"),("parent_snr","f4")])


def endogenous_isotopes(parents, partners, seeds, positive_adducts):
    """Record paired centroids before applying cohort-level quality gates."""
    n_types=len(PAIR_SHIFTS) if positive_adducts else 1
    data=partners[partners["request"]%n_types==0]
    if not len(data):
        return np.empty(0,dtype=ISOTOPE)
    n=len(seeds)
    out=np.empty(len(data),dtype=ISOTOPE)
    for name,source in (("pixel","pixel"),("raw","raw"),("guide","mz"),
                        ("height","height"),("snr","snr"),("isolated","isolated")):
        out[name]=data[source]
    out["anchor"]=data["request"]//n_types
    out["spacing"],out["parent_snr"]=np.nan,0.
    if len(parents):
        parent_keys=parents["pixel"].astype(np.int64)*n+parents["anchor"]
        keys=data["pixel"].astype(np.int64)*n+out["anchor"]
        order=np.argsort(parent_keys)
        index=order[np.minimum(np.searchsorted(parent_keys[order],keys),len(order)-1)]
        matched=parent_keys[index]==keys
        parent=parents[index[matched]]
        out["spacing"][matched]=data["mz"][matched]-parent["guide"]
        out["parent_snr"][matched]=parent["snr"]
    return out


def isotope_matches(data, seed, reference):
    return (data["anchor"]==seed)&(abs(data["guide"]-reference)*1e6<=15*reference)


def isotope_quality(data, reference, sections, total_sections, cut):
    """Gate the population before filtering individual weak or crowded peaks."""
    snr=float(np.median(data["snr"])) if len(data) else np.nan
    isolation=float(data["isolated"].mean()) if len(data) else np.nan
    parent=reference-CARBON_13_SHIFT
    paired=(data["parent_snr"]>=cut)&(abs(data["guide"]-data["spacing"]-parent)*1e6<=15*parent)
    spacing=float((np.median(data["spacing"][paired])-CARBON_13_SHIFT)*1e6/reference) if paired.any() else np.nan
    passed=(snr>=15 and isolation>=.80 and sections>=ceil(.8*total_sections) and abs(spacing)<=2.5)
    return snr,isolation,spacing,bool(passed)


def isotope_promotion(masses,good):
    expected=masses+CARBON_13_SHIFT
    second=expected[good]+CARBON_13_SHIFT
    ambiguous=matrix_overlap(masses,second,15)
    promoted=good&~ambiguous&~matrix_overlap(expected,masses[~ambiguous],15)
    return promoted&~matrix_overlap(expected,second,15),ambiguous


def weighted_median(values, weights):
    finite=np.isfinite(values)&(weights>0)
    values,weights=values[finite],weights[finite]
    if not len(values):
        return np.nan
    order=np.argsort(values)
    values,weights=values[order],weights[order]
    index=np.searchsorted(np.cumsum(weights),weights.sum()/2)
    return float(values[index])


def final_anchors(seeds, evidence, output, hybrid=False):
    support=np.stack([result[0] for result in evidence])
    centers=np.stack([result[1] for result in evidence])
    minimum=ceil(.8*len(evidence))
    combined=[]
    for cut,index in ((20.,0),(15.,1)):
        n=(support[:,index,:]>=3).sum(axis=0)
        chemistry=np.zeros(len(seeds),dtype=int)
        for _,_,rows in evidence:
            hit={int(r[1]) for r in rows if r[0]==cut and r[-1]}
            chemistry[list(hit)] += 1
        good=(n>=minimum)&(chemistry>0)
        if hybrid:
            med=np.array([weighted_median(centers[:,index,i],support[:,index,i])
                          for i in np.flatnonzero(good)])
        else:
            med=np.nanmedian(centers[:,index,good],axis=0) if good.any() else np.empty(0)
        combined.append((cut,np.flatnonzero(good),med,n[good],chemistry[good]))
    chosen=combined[0] if len(combined[0][1])>=(10 if hybrid else 15) else combined[1]
    cut, ids,mass,seens,pairs=chosen
    order=np.argsort(mass)
    ids,mass,seens,pairs = (v[order] for v in (ids,mass,seens,pairs))
    held=np.arange(len(mass))%4==2
    write_table(output/"reference_anchors.tsv",("seed_index","seed_mz","reference_mz","sections_at_15ppm",
                "sections_with_chemical_pair","snr_cut","held_out_for_calibration"),
                zip(ids,seeds[ids],mass,seens,pairs,np.full(len(mass),cut),held))
    return ids,mass,held,cut,tuple(len(v[1]) for v in combined)
