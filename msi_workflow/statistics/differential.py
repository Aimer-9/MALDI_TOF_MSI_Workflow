"""Acquisition summaries, reproducibility checks, and differential tests."""


import argparse

from msi_workflow.cli import path_arguments, resolve_paths, audit_file
import csv
from datetime import datetime
import gzip
from itertools import combinations, product
from math import comb
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from ..annotation.mass_match import ION_SCENARIOS, annotate, load_reference
from ..preprocessing.normalization import normalize
from ..preprocessing.adaptive.matrix_db import matrix_overlap
from ..tables import match_key, read_table as table, write_table
from .contrasts import bh, log_transform
from .pathways import pathway_test
from .reports import draw_report

MIN_SECTIONS = 3


def metadata(manifest, raw):
    records = []
    for row in manifest:
        aid = row["acquisition_id"]
        meta = dict(line.strip().split(": ",1) for line in
                    (raw/f"{aid}_info.txt").read_text().splitlines() if ": " in line)
        moment = datetime.strptime(meta["Start Time"], "%a, %d.%m.%Y %H:%M:%S")
        records.append((aid, row["condition"], row["specimen_id"], row["batch"], moment,
                        int(meta["Laser Power"]), meta["Method"].split("\\")[-1]))
    return records


def measurements(run,roi_dir,manifest,min_domain_pixels=50):
    processed = json.loads((run/"summary.json").read_text())
    outputs = {key: [] for key in ("tic","median","domain")}
    detected, areas = [], []
    level = None
    for row in manifest:
        aid = row["acquisition_id"]
        domains = {(int(r["x"]),int(r["y"])):r["roi"] for r in table(roi_dir/f"{aid}.tsv")}
        with np.load(run/"matrix"/f"{aid}.npz") as data:
            mz = data["mz"]
            target = data["roi"] == processed["roi"]
            if level is not None and not np.array_equal(level, mz):
                raise ValueError("Peak windows differ between acquisitions")
            level = mz
            for method in ("tic","median"):
                scaled, valid = normalize(data["values"], method, data["tic"], data["median"])
                pixels = target & valid
                if not pixels.any():
                    raise ValueError(f"{aid}: no valid tissue pixels")
                outputs[method].append(scaled[pixels].mean(axis=0))
                if method == "tic":
                    detected.append(data["detected"][pixels].mean(axis=0))
                    labels = np.array([domains[x,y] for x,y in zip(data["x"][pixels],data["y"][pixels])])
                    values = scaled[pixels]
                    counts = np.array([(labels == f"domain_{i}").sum() for i in range(1,4)])
                    if np.any(counts < min_domain_pixels) or counts.sum() != pixels.sum():
                        raise ValueError(f"{aid}: incomplete three-domain masks")
                    outputs["domain"].append(np.array([values[labels == f"domain_{i}"].mean(axis=0)
                                                       for i in range(1,4)]))
                    areas.append(counts / pixels.sum())
    domain_weights = np.mean(areas, axis=0)
    outputs = {name: np.array(values) for name, values in outputs.items()}
    outputs["domain"] = np.einsum("nkf,k->nf", outputs["domain"], domain_weights)
    return level, outputs, np.array(detected), np.array(areas), domain_weights


def allocations(group, blocks=None):
    n=len(group)
    blocks=np.zeros(n,dtype=int) if blocks is None else np.asarray(blocks)
    indices=[np.flatnonzero(blocks==block) for block in np.unique(blocks)]
    sizes=[int(group[block].sum()) for block in indices]
    total=1
    for block,size in zip(indices,sizes):
        total*=comb(len(block),size)
    if total>100000:
        # Use a shared, reproducible Monte Carlo null when enumeration would
        # create an impractically large permutation-by-feature matrix.
        rng=np.random.default_rng(715221)
        result=np.zeros((10000,n),dtype=float)
        result[0]=group
        for i in range(1,len(result)):
            for block,size in zip(indices,sizes):
                if size:
                    result[i,rng.choice(block,size,replace=False)]=1.
        return result,0
    result=np.zeros((total,n),dtype=float)
    for i,selected in enumerate(product(*(combinations(block,size) for block,size in zip(indices,sizes)))):
        result[i,[j for chunk in selected for j in chunk]]=1.
    realized,=np.flatnonzero(np.all(result==group,axis=1))
    return result,int(realized)


def permutation_units(records, values, group):
    by_specimen={}
    for i,row in enumerate(records):
        by_specimen.setdefault(row[2] or row[0],[]).append(i)
    members=list(by_specimen.values())
    for ix in members:
        if len(set(group[ix]))!=1 or len({records[i][3] for i in ix})!=1:
            raise ValueError("A specimen must have one condition and one batch")
    units=np.array([values[ix].mean(axis=0) for ix in members])
    groups=np.array([group[ix[0]] for ix in members])
    batches=[records[ix[0]][3] or "" for ix in members]
    if min(groups.sum(),(~groups).sum())<2:
        raise ValueError("Permutation testing requires at least two independent units per condition")
    return units,groups,batches


def group_effect(values, group):
    return values[group].mean(axis=0) - values[~group].mean(axis=0)


def permutation_stats(data, indicators):
    n1 = indicators.sum(axis=1)[:,None]
    n0 = data.shape[0] - n1
    centered = data - data.mean(axis=0)
    a, b = indicators, 1-indicators
    m1, m0 = a@centered/n1, b@centered/n0
    v1 = np.maximum(a@(centered**2)-n1*m1*m1, 0)/(n1-1)
    v0 = np.maximum(b@(centered**2)-n0*m0*m0, 0)/(n0-1)
    return (m1-m0) / np.maximum(np.sqrt(v1/n1+v0/n0), 1e-8)


def probable_isotopes(masses, means, clean):
    # Pair only high-correlation, weaker peaks with the expected spacing.
    rank = rankdata(means, axis=0)
    corr = np.nan_to_num(np.corrcoef(rank.T))
    signal = np.median(means, axis=0)
    representatives = np.arange(len(masses))
    for parent in np.flatnonzero(clean):
        for delta in (1.003355, 2.006710):
            lo, hi = np.searchsorted(masses,[masses[parent]+delta-.010,masses[parent]+delta+.010])
            for child in range(lo,hi):
                if (clean[child] and representatives[child] == child and
                    signal[child] < .80*signal[parent] and corr[parent,child] >= .80):
                    representatives[child] = representatives[parent]
    return representatives


def matrix_control_drift(mz, matrices, detected, matrix_masses, ppm=15.0):
    """Estimate per-acquisition log2 drift from matrix-matched control ions."""
    if not len(matrix_masses):
        return np.zeros(len(detected), dtype=float), 0
    min_req = max(2, int(np.ceil(0.8 * len(detected))))
    ctrl = matrix_overlap(mz, matrix_masses, ppm) & ((detected >= 0.10).sum(axis=0) >= min_req)
    if ctrl.sum() < 2 and ppm < 25.0:
        ctrl = matrix_overlap(mz, matrix_masses, 25.0) & ((detected >= 0.10).sum(axis=0) >= min_req)
    if not ctrl.any():
        return np.zeros(len(detected), dtype=float), 0
    log_ctrl = log_transform(matrices["tic"][:, ctrl])
    ref = np.median(log_ctrl, axis=0)
    drift = np.median(log_ctrl - ref[None, :], axis=1)
    drift = drift - np.median(drift)
    return drift, int(ctrl.sum())


def contrast(mz,matrices,detected,records,review,matrix_masses=(),matrix_control_adjust=False):
    labels=sorted({row[1] for row in records})
    if len(labels)!=2 or not all(labels):
        raise ValueError("Expected two verified or explicitly provisional condition labels")
    group=np.array([row[1]==labels[1] for row in records])
    drift, n_ctrl = matrix_control_drift(mz, matrices, detected, matrix_masses) if matrix_control_adjust else (np.zeros(len(records), dtype=float), 0)
    adj_tic = matrices["tic"] * (2.0 ** (-drift[:, None])) if n_ctrl else matrices["tic"]
    log = {k:log_transform(v) - (drift[:, None] if n_ctrl else 0.0) for k,v in matrices.items()}
    units,groups,batches=permutation_units(records,log["tic"],group)
    observed=group_effect(units,groups)
    median_effect=group_effect(permutation_units(records,log["median"],group)[0],groups)
    domain_effect=group_effect(permutation_units(records,log["domain"],group)[0],groups)
    start = min(r[4] for r in records)
    minutes = np.array([(r[4]-start).total_seconds()/60 for r in records])
    t=(minutes-minutes.mean())/max(minutes.std(),1e-12)
    laser = np.array([r[5] for r in records],dtype=float)
    laser=(laser-laser.mean())/max(laser.std(),1e-12)
    model = np.c_[np.ones(len(t)),group,t,laser]
    timing = np.linalg.lstsq(model,log["tic"],rcond=None)[0][1]
    leave_one_out=np.array([group_effect(np.delete(units,i,axis=0),np.delete(groups,i))
                            for i in range(len(groups))])
    stable = np.all(np.sign(leave_one_out)==np.sign(observed),axis=0)
    direction = np.sign(observed)
    sensitivity = (np.sign(median_effect)==direction)&(np.sign(domain_effect)==direction)
    presence = (detected >= .10).sum(axis=0)
    flags=np.array([review.get(match_key(m),"unreviewed") for m in mz])
    clean=(presence>=MIN_SECTIONS)&(flags=="")&~matrix_overlap(mz,matrix_masses,10)
    abundance=rankdata(adj_tic,axis=0)
    abundance-=abundance.mean(axis=0)
    covariates=rankdata(np.c_[minutes,laser],axis=0)
    covariates-=covariates.mean(axis=0)
    denom=np.linalg.norm(abundance,axis=0)[:,None]*np.linalg.norm(covariates,axis=0)
    corr=np.divide(abundance.T@covariates,denom,out=np.zeros((len(mz),2)),where=denom>0)
    technical=np.max(abs(corr),axis=1)
    reps=probable_isotopes(mz,adj_tic,clean)
    permutations,realiz=allocations(groups,batches)
    scores=permutation_stats(units,permutations)
    n1=permutations.sum(axis=1)[:,None]
    n0=len(units)-n1
    pathway_effects=permutations@units/n1-(1-permutations)@units/n0
    nominal = (abs(scores) >= abs(scores[realiz])-1e-8).mean(axis=0)
    nominal[~clean]=np.nan
    if len(permutations)<2:
        nominal[:]=np.nan
    q = bh(nominal)
    priority = clean & stable & sensitivity & (abs(observed)>=.25) & (q<=.05)
    return {
        "group":group,"minutes":minutes,"laser":laser,"observed":observed,"median":median_effect,
        "domain":domain_effect,"linear_time_laser":timing,"stable":stable,"sensitivity":sensitivity,
        "flags":flags,"presence":presence,"clean":clean,"reps":reps,"scores":scores,"realiz":realiz,
        "nominal":nominal,"q":q,"priority":priority,"technical_corr":technical,"permutations":permutations,"labels":labels,"pathway_effects":pathway_effects,
        "matrix_control_ions":n_ctrl,"matrix_control_drift_log2":drift.tolist(),
    }


def write_outputs(out,mz,matrices,detected,areas,weights,records,reference,result,scenarios=None,roi="acquired_pixels"):
    compound, neutral, paths=load_reference(reference)
    tested = result["clean"]
    reps = result["reps"]
    priority = result["priority"]
    priority_order = sorted(np.flatnonzero(priority),
                            key=lambda i:(result["nominal"][i],-abs(result["scores"][result["realiz"],i])))
    all_order=sorted(range(len(mz)), key=lambda i: (not priority[i],not tested[i],
                      np.nan_to_num(result["nominal"][i],nan=2.), -abs(result["observed"][i])))
    annotated={}
    pathways={}
    detail_rows=[]
    annotation_rows=[]
    names=list(scenarios or ("negative_25ppm","negative_50ppm","negative_75ppm","positive_50ppm_sensitivity"))
    for scenario in dict.fromkeys(names):
        ppm,adducts=ION_SCENARIOS[scenario]
        matches=annotate(mz,tested,compound,neutral,ppm,adducts)
        annotated[scenario]=matches
        rank,details=pathway_test(matches,paths,result)
        pathways[scenario]=rank
        detail_rows.extend((scenario,"mmu"+path,mz[i],w,result["observed"][i],
                            result["nominal"][i],priority[i]) for path,i,w in details)
        annotation_rows.extend((scenario,mz[i],cid,name,adduct,mass,error,
                                ";".join("mmu"+p for p in db if p),
                                priority[i],mz[reps[i]])
                               for i in sorted(matches) for cid,name,adduct,mass,error,db
                               in sorted(matches[i],key=lambda a:(abs(a[4]),a[0])))
    key="negative_50ppm" if "negative_50ppm" in annotated else names[0]
    primary=annotated[key]
    group=result["group"]
    headings=("mz","qc_tested","alignment_flags","acquisitions_with_10pct_detection","log2_MX_over_IFNa_TIC",
              "log2_MX_over_IFNa_median_normalized","log2_MX_over_IFNa_fixed_MSI_domain_mix",
              "log2_MX_over_IFNa_linear_time_laser_sensitivity","leave_one_acquisition_out_sign_stable",
              "normalization_and_domain_sign_stable","nominal_permutation_p","BH_q_conditional",
              "exploratory_priority","representative_mz_for_pathways","negative_mass_candidates_50ppm",
              "feature_id","roi","qc_flag","mean_group_a","mean_group_b","det_rate_a","det_rate_b","log2fc",
              "perm_pvalue","bh_fdr","alt_norm_log2fc","fixed_mixture_log2fc","loo_direction_stable",
              "max_tech_confounder_r","is_priority")
    rows=[(mz[i], tested[i],result["flags"][i],result["presence"][i],result["observed"][i],
           result["median"][i],result["domain"][i],result["linear_time_laser"][i],result["stable"][i],
           result["sensitivity"][i],result["nominal"][i],result["q"][i],priority[i],mz[reps[i]],
           len({r[0] for r in primary.get(i,[])}),f"feature_{i+1}",roi,"pass" if tested[i] else "exclude",
           matrices["tic"][~group,i].mean(),matrices["tic"][group,i].mean(),detected[~group,i].mean(),
           detected[group,i].mean(),result["observed"][i],result["nominal"][i],result["q"][i],result["median"][i],
           result["domain"][i],result["stable"][i],result["technical_corr"][i],priority[i]) for i in all_order]
    write_table(out/"differential_features.tsv",headings,rows)
    write_table(out/"priority_features.tsv",headings,[r for r in rows if r[12]])
    with gzip.open(out/"compound_candidates.tsv.gz", "wt", newline="") as handle:
        writer=csv.writer(handle, delimiter="\t")
        writer.writerow(("scenario","mz","kegg_compound","name","adduct","neutral_exact_mass",
                         "mass_error_ppm","linked_mouse_map_ids","priority_feature","representative_mz"))
        writer.writerows(annotation_rows)
    write_table(out/"pathway_results.tsv",("scenario","mouse_pathway","name","category","matched_features",
                "candidate_compound_ids","effective_feature_weight","priority_features","observed_pathway_score",
                "median_null_score","weighted_log2_MX_over_IFNa_descriptive",
                "nominal_permutation_p","BH_q_within_scenario"),
                [(scenario,"mmu"+row[0],*row[1:]) for scenario in pathways for row in pathways[scenario]])
    write_table(out/"pathway_feature_weights.tsv",("scenario","mouse_pathway","mz","weight","log2_MX_over_IFNa",
                "nominal_permutation_p","priority"),detail_rows)
    write_table(out/"acquisition_design.tsv",("acquisition","filename_condition","specimen_id","batch",
                "scan_start_local","elapsed_minutes","laser_power","recorded_method",
                "domain_1_area","domain_2_area","domain_3_area"),
                [(r[0],r[1],r[2],r[3],r[4].isoformat(),result["minutes"][i],r[5],r[6],*areas[i])
                 for i,r in sorted(enumerate(records),key=lambda t:t[1][4])])
    write_table(out/"acquisition_intensities.tsv",("acquisition","group","mz","mean_TIC_normalized",
                "mean_median_normalized","fixed_domain_mixture","detected_fraction"),
                [(records[j][0],records[j][1],mz[i],matrices["tic"][j,i],matrices["median"][j,i],
                  matrices["domain"][j,i],detected[j,i])
                 for j in range(len(records)) for i in range(len(mz))])
    report_pathways=pathways[key]
    np.savez_compressed(out/"pathway_permutations.npz",mz=mz,clean=result["clean"],reps=result["reps"],
                        scores=result["scores"],pathway_effects=result["pathway_effects"],realiz=result["realiz"],priority=result["priority"],
                        observed=result["observed"],allocations=result["permutations"])
    summary={
        "observational_unit":"specimen if identified, acquisition otherwise",
        "contrast_positive_direction":f"{result['labels'][1]} higher than {result['labels'][0]}",
        "acquisitions":len(records),"observed_features":len(mz),"qc_tested_features":int(tested.sum()),
        "priority_features":len(priority_order),"priority_positive_effect":int((priority&(result["observed"]>0)).sum()),
        "priority_negative_effect":int((priority&(result["observed"]<0)).sum()),
        "priority_same_sign_time_and_laser_sensitivity":int((priority&(np.sign(result["observed"])==
                                                  np.sign(result["linear_time_laser"]))).sum()),
        "nominal_q_le_0_10":int((result["q"]<=.10).sum()),"label_allocations":len(result["scores"]),
        "acquisition_order_and_condition_correlation":float(np.corrcoef(np.argsort(np.argsort(result["minutes"])),
                                                                         result["group"])[0,1]),
        "number_of_probable_isotope_peaks_collapsed_for_pathways":int((reps!=np.arange(len(mz))).sum()),
        "primary_scenario":key,"primary_adducts":list(ION_SCENARIOS[key][1]),
        "mass_tolerance":"maximum of 0.007 Da and stated ppm; no external absolute-mass calibrants",
        "primary_matched_features":len(primary),
        "primary_priority_features_with_candidates":sum(i in primary for i in priority_order),
        "mouse_paths_tested":{k:len(v) for k,v in pathways.items()},
        "mouse_paths_q_le_0_10":{k:int(sum(r[-1]<=.10 for r in v)) for k,v in pathways.items()},
        "top_primary_pathways":[{"pathway":"mmu"+r[0],"name":r[1],"p":float(r[-2]),"q":float(r[-1])}
                                 for r in report_pathways[:5]],
        "fixed_metabolic_domain_weights":weights.tolist(),
        "matrix_control_ions":result.get("matrix_control_ions",0),
        "matrix_control_drift_log2":result.get("matrix_control_drift_log2",[]),
    }
    if result["labels"]==["IFNa","MX"]:
        summary.update(priority_MX_higher=summary["priority_positive_effect"],
                       priority_IFNa_higher=summary["priority_negative_effect"])
    if "negative_50ppm" in annotated:
        summary.update(negative_50ppm_matched_features=len(annotated["negative_50ppm"]),
                       negative_50ppm_priority_features_with_candidates=sum(i in annotated["negative_50ppm"]
                                                                           for i in priority_order))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    from hashlib import sha256
    provenance={"scenarios":names,"permutations":len(result["scores"]),"reference_sha256":
                {p:sha256((reference/p).read_bytes()).hexdigest() for p in ("compounds.tsv.gz","pathways.tsv")}}
    if (reference/"reference_provenance.json").exists():
        provenance["reference_metadata"]=json.loads((reference/"reference_provenance.json").read_text())
    (out/"reference_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    draw_report(out,mz,matrices,records,result,pathways)
    print(json.dumps(summary,indent=2),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    fields={'run': '--run', 'peak_atlas': '--audit', 'native_domains': '--roi-masks', 'raw': '--raw', 'kegg_reference': '--reference', 'out': '--out'}
    path_arguments(parser,fields)
    parser.add_argument("--min-domain-pixels",type=int,default=50)
    parser.add_argument("--scenarios",nargs="+",choices=ION_SCENARIOS)
    parser.add_argument("--matrix-strip",type=Path)
    parser.add_argument("--matrix-control-adjust",action="store_true")
    args=resolve_paths(parser,parser.parse_args(argv),fields)
    manifest=table(args.run/"manifest.tsv")
    records=metadata(manifest,args.raw)
    mz,matrices,detected,areas,weights=measurements(args.run,args.native_domains,manifest,args.min_domain_pixels)
    review={match_key(r.get("reference_mz",r.get("mz_center"))):r.get("review_flags","" if r.get("qc_flag")=="pass" else r.get("qc_flag","unreviewed"))
            for r in table(audit_file(args.peak_atlas))}
    strip=np.unique([float(r["theoretical_mz"]) for r in table(args.matrix_strip)]) if args.matrix_strip else ()
    if args.min_domain_pixels<1:
        parser.error("--min-domain-pixels must be positive")
    result=contrast(mz,matrices,detected,records,review,strip,matrix_control_adjust=args.matrix_control_adjust)
    args.out.mkdir(parents=True,exist_ok=False)
    roi=json.loads((args.run/"summary.json").read_text())["roi"]
    write_outputs(args.out,mz,matrices,detected,areas,weights,records,args.kegg_reference,result,args.scenarios,roi)
