"""Screen matrix references and retain independently clean M+1 centroids."""
from dataclasses import replace

import numpy as np

from ..anchors import nearest_index
from ..progressive import CHUNK, blocks
from .anchors import PARENT, deduplicate, guide_mass
from .matrix_db import MATRIX_HIGH, MATRIX_LOW, matrix_overlap


FALLBACK = np.dtype([("anchor","i4"),("pixel","i4"),("height","f4"),
                     ("saturated","?"),("broadened","?"),("rescued","?")])
OBSERVATION = np.dtype(PARENT.descr+[("isolated","?"),("broadened","?")])


def matrix_isotope_library(ions):
    """Expand one generation, keeping chlorine isotope masses stripping-only."""
    reserved=np.unique([mass for ion in ions for mass in (ion.theoretical_mz,ion.chlorine_37_mz)
                        if mass is not None])
    library=list(ions)
    families=list(range(len(ions)))
    for index,ion in enumerate(ions):
        mass=ion.theoretical_m1_mz
        if (ion.use_for_calibration and mass is not None and MATRIX_LOW<=ion.theoretical_mz
                and mass<=MATRIX_HIGH and not matrix_overlap(mass,reserved,40)):
            library.append(replace(ion,ion_name=f"{ion.ion_name} M+1",theoretical_mz=mass,
                                   theoretical_m1_mz=None,chlorine_37_mz=None))
            families.append(index)
    return library,np.array(families,dtype=int)


def scan_matrix(section,guide,indices,masses):
    observed=[]
    for offset,raw in enumerate(blocks(section.events)):
        window=(raw["mz"]>=masses[0]-.30)&(raw["mz"]<=masses[-1]+.30)
        e=raw[window]
        if not len(e):
            continue
        values=guide_mass(guide,e["mz"],e["pixel"])
        loc=nearest_index(masses,values)
        keep=abs(values-masses[loc])*1e6<=20*masses[loc]
        subset=e[keep]
        detail=np.empty(len(subset),dtype=OBSERVATION)
        detail["pixel"],detail["anchor"]=subset["pixel"],indices[loc[keep]]
        detail["raw"],detail["guide"]=subset["mz"],values[keep]
        detail["height"],detail["snr"]=subset["height"],subset["snr"]
        detail["isolated"]=subset["nearest_ppm"]>25
        detail["broadened"]=False
        if section.broadened is not None:
            start=offset*CHUNK
            detail["broadened"]=section.broadened[start:start+len(raw)][window][keep]
        observed.append(detail)
    return np.concatenate(observed) if observed else np.empty(0,dtype=OBSERVATION)


def matrix_observations(section,guide,ions,ceiling=None,*,families=None,return_fallback=False):
    families=np.arange(len(ions)) if families is None else families
    indexed=sorted((ion.theoretical_mz,i) for i,ion in enumerate(ions) if ion.use_for_calibration
                   and MATRIX_LOW<=ion.theoretical_mz<=MATRIX_HIGH)
    accepted={}
    rejected={}
    audit=[]
    if indexed:
        masses,indices=map(np.asarray,zip(*indexed))
        observed=scan_matrix(section,guide,indices,masses)
    for mz,index in indexed:
        family=families[index]
        isotope=family!=index
        data=observed[observed["anchor"]==index]
        learn=data[section.discovery[data["pixel"]]&data["isolated"]]
        limit=float(np.quantile(learn["height"],.98)) if len(learn) else np.nan
        if ceiling is not None and np.isfinite(limit):
            limit=min(limit,ceiling)
        saturated=data["height"]>limit
        if ceiling is not None:
            saturated |= data["height"]>=ceiling
        broad=data["broadened"]
        if not isotope:
            rejected[index]=deduplicate(data[saturated|broad],data["anchor"][saturated|broad],len(ions))
        keep=data["isolated"]&~(saturated|broad)
        if isotope:
            keep &= data["snr"]>=15
        stable=data[keep]
        stable=deduplicate(stable,stable["anchor"],len(ions),stable["snr"])
        learn=stable[section.discovery[stable["pixel"]]]
        on_count=off_count=0
        gap=np.nan
        status="off_tissue_unverified"
        eligible=stable[:0]
        if section.tissue is not None:
            on=section.tissue[learn["pixel"]]
            on_count,off_count=int(on.sum()),int((~on).sum())
            if on_count>=3 and off_count>=3:
                gap=float((np.median(learn["guide"][on])-np.median(learn["guide"][~on]))*1e6/mz)
            if off_count<3:
                status="off_tissue_insufficient"
            elif isotope and (on_count<3 or abs(gap)>5):
                status="isotope_tissue_inconsistent"
            elif on_count<3 or abs(gap)>5:
                status="off_tissue_only" if on_count<3 else "off_tissue_only_interference"
                eligible=stable[~section.tissue[stable["pixel"]]]
            else:
                status="isotope_quality_verified" if isotope else "both_tissue_classes"
                eligible=stable
        if len(eligible):
            accepted[index]=eligible[list(PARENT.names)].astype(PARENT)
        audit.append((section.id,index,ions[index].ion_name,mz,int(data["isolated"].sum()),
                      int(saturated.sum()),limit,on_count,off_count,gap,status))
    events=np.concatenate(list(accepted.values())) if accepted else np.empty(0,dtype=PARENT)
    if not return_fallback:
        return events,audit

    supported={int(families[i]):i for i in accepted if i!=families[i]}
    saturated_rows=[]
    limits={row[1]:row[6] for row in audit}
    for family,rows in rejected.items():
        retained=accepted.get(family,events[:0])
        rows=rows[~np.isin(rows["pixel"],retained["pixel"])]
        result=np.empty(len(rows),dtype=FALLBACK)
        result["anchor"],result["pixel"],result["height"]=family,rows["pixel"],rows["height"]
        result["saturated"]=rows["height"]>limits[family]
        if ceiling is not None:
            result["saturated"] |= rows["height"]>=ceiling
        result["broadened"]=rows["broadened"]
        isotope=accepted.get(supported.get(family),events[:0])
        result["rescued"]=np.isin(rows["pixel"],isotope["pixel"])
        saturated_rows.append(result)
    fallback=np.concatenate(saturated_rows) if saturated_rows else np.empty(0,dtype=FALLBACK)
    return events,audit,fallback
