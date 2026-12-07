"""Review a relative-mass-alignment trial against an already processed baseline."""
import argparse

from msi_workflow.cli import path_arguments, resolve_paths, validate_manifest_design
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from msi_workflow.tables import write_table


def rows(path, key):
    with path.open(newline="") as handle:
        return {row[key]: row for row in csv.DictReader(handle, delimiter="\t")}


def qc_loss(run, method, split):
    values = [
        float(row["tile_split_disagreement"])
        for key, row in rows_by_method(run).items()
        if key[0] == method and row["split"] == split
    ]
    return float(np.median(values))


def rows_by_method(run):
    with (run / "normalization_qc.tsv").open(newline="") as handle:
        return {(r["method"], r["acquisition_id"]): r for r in csv.DictReader(handle, delimiter="\t")}


def detection_support(run, manifest, threshold=.10):
    """Count acquisitions with signal over the pixel detection threshold."""
    evidence = {}
    with (run / "roi_summary.tsv").open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            acquisition = row["acquisition_id"]
            condition = manifest[acquisition]["condition"]
            counts = evidence.setdefault(float(row["mz"]), {})
            counts[condition] = counts.get(condition, 0) + (
                float(row["detected_fraction"]) >= threshold
            )
    return evidence


def nearby_matches(before,after,ppm=10):
    """Unique mutual mass-window assignments, ordered by observed mass."""
    keys=np.array(sorted(after,key=float))
    if not len(keys):
        return []
    m=np.asarray(keys,dtype=float)
    found=[]
    for left in sorted(before,key=float):
        mass=float(left)
        i=np.searchsorted(m,mass)
        indices=np.unique(np.clip([i-1,i],0,len(m)-1))
        j=min(indices,key=lambda k:abs(m[k]-mass))
        error=(m[j]-mass)*1e6/mass
        if abs(error)<=ppm:
            found.append((left,keys[j],error))
    best={}
    for row in found:
        if row[1] not in best or abs(row[2])<abs(best[row[1]][2]):
            best[row[1]]=row
    return list(best.values())


def grouped_effects(run,manifest):
    from .normalization import normalize
    from ..statistics.contrasts import log_transform

    summary=json.loads((run/"summary.json").read_text())
    samples={}
    groups={}
    masses=None
    for aid,row in manifest.items():
        with np.load(run/"matrix"/f"{aid}.npz") as data:
            if masses is not None and not np.array_equal(masses,data["mz"]):
                raise ValueError(f"{aid}: inconsistent mass vector")
            masses=data["mz"]
            signal,valid=normalize(data["values"],summary["selected_normalization"],data["tic"],data["median"])
            ok=valid&(data["roi"]==summary["roi"])
            if not ok.any():
                raise ValueError(f"{aid}: no valid ROI pixels")
            unit=row["specimen_id"] or aid
            if unit in groups and groups[unit]!=row["condition"]:
                raise ValueError("Each specimen must belong to one condition")
            groups[unit]=row["condition"]
            samples.setdefault(unit,[]).append(np.mean(signal[ok],axis=0))
    conditions=sorted(set(groups.values()))
    if len(conditions)!=2 or any(sum(g==v for g in groups.values())<2 for v in conditions):
        raise ValueError("Two conditions with at least two independent units each are required")
    labels=np.array([groups[unit]==conditions[1] for unit in samples])
    data=log_transform(np.array([np.mean(v,axis=0) for v in samples.values()]))
    effect=lambda a,b:a[b].mean(0)-a[~b].mean(0)
    full=effect(data,labels)
    loo=np.array([effect(np.delete(data,i,axis=0),np.delete(labels,i)) for i in range(len(data))])
    flip=np.any(np.sign(loo)!=np.sign(full),axis=0)
    change=np.abs(loo-full)/np.maximum(abs(full),1e-12)
    units=list(samples)
    return {f"{m:.9f}":(f,low,high,bool(sw),float(ch),units[i]) for m,f,low,high,sw,ch,i in
            zip(masses,full,loo.min(axis=0),loo.max(axis=0),flip,change.max(axis=0),change.argmax(axis=0))}


def compare_matrices(args,manifest):
    before=grouped_effects(args.baseline,manifest)
    after=grouped_effects(args.trial,manifest)
    assignments=nearby_matches(before,after)
    rows=[]
    effects=[]
    for base,aligned,error in assignments:
        aa,bb=before[base],after[aligned]
        direction=bool(np.sign(aa[0])==np.sign(bb[0]) and aa[0]!=0)
        short=bool(direction and not aa[3] and not bb[3] and max(aa[4],bb[4])<=.5
                   and min(abs(aa[0]),abs(bb[0]))>=.25)
        rows.append((aligned,base,aligned,error,aa[0],bb[0],direction,short,short))
        effects.append((aligned,*bb))
    args.out.mkdir(parents=True,exist_ok=False)
    write_table(args.out/"contrast_review.tsv",("mz","mz_baseline","mz_aligned","mz_shift_ppm",
                "log2fc_baseline","log2fc_aligned","direction_consistent","in_shortlist",
                "prioritize_for_manual_review"),rows)
    write_table(args.out/"effect_sensitivity.tsv",("mz","full_effect","loo_min_effect","loo_max_effect","sign_flip",
                "max_relative_change","driver_acquisition_id"),effects)
    (args.out/"comparison.json").write_text(json.dumps({"matched_features":len(rows),"summary_units":"specimen or acquisition"},indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(6,5),layout="constrained")
    ax.scatter([r[4] for r in rows],[r[5] for r in rows],s=10,alpha=.5)
    ax.set(xlabel="Baseline log2 fold change",ylabel="Aligned log2 fold change")
    fig.savefig(args.out/"trial_comparison.png",dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    fields={'baseline': '--baseline', 'trial': '--aligned', 'out': '--out'}
    path_arguments(parser,fields)
    parser.add_argument("--design",type=Path)
    args = resolve_paths(parser,parser.parse_args(argv),fields)
    manifests = [rows(run / "manifest.tsv", "acquisition_id") for run in (args.baseline, args.trial)]
    if manifests[0] != manifests[1]:
        raise ValueError("Trials must use identical inputs and splits")
    if args.design:
        validate_manifest_design(manifests[0].values(),args.design)
    if args.design or not all((run/"exploratory_contrast.tsv").exists() for run in (args.baseline,args.trial)):
        compare_matrices(args,manifests[0])
        return
    ids = sorted(manifests[0])
    held = [aid for aid in ids if manifests[0][aid]["split"] == "holdout"]
    summaries = [json.loads((run / "summary.json").read_text()) for run in (args.baseline, args.trial)]
    masses = [rows(run / "mass_qc.tsv", "acquisition_id") for run in (args.baseline, args.trial)]
    effects = [rows(run / "exploratory_contrast.tsv", "mz") for run in (args.baseline, args.trial)]
    if any(run["inference"] for run in summaries):
        raise ValueError("Use the exploratory pipeline outputs for this sensitivity review")
    matched=nearby_matches(*effects)
    common=[after for _,after,_ in matched]
    reference_keys={float(after):float(before) for before,after,_ in matched}
    comparison=[]
    for before_key,key,_ in matched:
        before,after=effects[0][before_key],effects[1][key]
        if (before["numerator"], before["denominator"]) != (after["numerator"], after["denominator"]):
            raise ValueError("Contrast orientation changed between trials")
        a, b = float(before["log2_effect"]), float(after["log2_effect"])
        stable = [c["all_methods_same_direction"] == c["leave_one_unit_out_same_direction"] == "True"
                  for c in (before, after)]
        comparison.append((float(key), a, b, *stable, np.sign(a) == np.sign(b) and a != 0))
    reliable = [r for r in comparison if r[3] and abs(r[1]) >= .25]
    retained_reliable = [r for r in reliable if r[4] and r[5]]
    detection = [detection_support(run, manifests[i])
                 for i,run in enumerate((args.baseline,args.trial))]
    group_counts = {}
    for row in manifests[0].values():
        group = row["condition"]
        group_counts[group] = group_counts.get(group,0) + 1
    evidence = []
    for feature,a,b,stable_a,stable_b,direction in comparison:
        by_condition = [
            (g,detection[0].get(reference_keys.get(feature,feature),{}).get(g,0),detection[1].get(feature,{}).get(g,0))
            for g in sorted(group_counts)
        ]
        replicable = any(min(n_a,n_b) >= max(2,int(np.ceil(.60*group_counts[g])))
                         for g,n_a,n_b in by_condition)
        prioritize = stable_a and stable_b and direction and min(abs(a),abs(b)) >= .25 and replicable
        evidence.append((feature,a,b,stable_a and stable_b and direction,replicable,prioritize,
                         *[value for g,n_a,n_b in by_condition for value in (n_a,n_b)]))
    evidence.sort(key=lambda row:(not row[5], -min(abs(row[1]),abs(row[2]))))
    # This effect-size guard prioritizes robustness rather than discovery count.
    same_effect = len(retained_reliable) / len(reliable) if reliable else None
    p95_before, p95_after = map(np.array, (
        [float(ms[aid]["p95_absolute_ppm"]) for aid in ids] for ms in masses
    ))
    matches = [[int(ms[aid]["matches"]) for aid in ids] for ms in masses]
    held_matches = [sum(int(ms[aid]["matches"]) for aid in held) for ms in masses]
    losses = {
        split: [qc_loss(run, summary["selected_normalization"], split)
                for run,summary in zip((args.baseline,args.trial),summaries)]
        for split in ("training","holdout")
    }
    comparable = (
        np.median(p95_after) <= .95*np.median(p95_before)
        and held_matches[1] >= .98*held_matches[0]
        and all(after <= 1.05*before for before,after in losses.values())
        and summaries[1]["normalization_holdout_passed"] and summaries[1]["peak_panel_holdout_passed"]
        and same_effect is not None and same_effect >= .90
    )
    report = {
        "recommendation": "mass_alignment" if comparable else "unaligned_baseline",
        "acquisition_median_p95_absolute_ppm": [float(np.median(p95_before)), float(np.median(p95_after))],
        "peak_matches": [sum(match) for match in matches], "holdout_peak_matches": held_matches,
        "tile_split_disagreement": losses, "selected_feature_counts": [len(x) for x in effects],
        "common_features": len(common),
        "same_direction_across_trials": sum(bool(r[5]) for r in comparison),
        "stable_across_trials_normalizations_and_omissions": sum(bool(r[3] and r[4] and r[5]) for r in comparison),
        "baseline_stable_effect_abs_log2_at_least_0.25": len(reliable),
        "retained_stable_effects": len(retained_reliable),
        "fraction_retained_stable_effects": same_effect,
        "prioritized_with_pixel_detection_support": sum(bool(row[5]) for row in evidence),
        "prioritization_min_detected_pixel_fraction": .10,
        "prioritization_min_acquisition_fraction_in_one_condition": .60,
        "same_holdout_reused_for_sensitivity": True,
        "absolute_mass_accuracy_verified": False,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    comparison.sort(key=lambda r: -abs(r[1]))
    write_table(args.out / "effect_sensitivity.tsv",
                ("mz","baseline_log2_effect","aligned_log2_effect","baseline_direction_robust",
                 "aligned_direction_robust","same_direction_across_trials"), comparison)
    write_table(args.out / "contrast_review.tsv",
                ("mz","baseline_log2_effect","aligned_log2_effect","direction_robust",
                 "pixel_detection_support","prioritize_for_manual_review",
                 *[f"{group}_{trial}_acquisitions_detected"
                   for group in sorted(group_counts) for trial in ("baseline","aligned")]),
                evidence)
    fig, (mass_ax,effect_ax) = plt.subplots(1,2,figsize=(12,5),layout="constrained")
    x = np.arange(len(ids))
    mass_ax.plot(x,p95_before,"o-",label="Unaligned")
    mass_ax.plot(x,p95_after,"o-",label="Relative alignment")
    mass_ax.set_xticks(x,["-".join(aid.split("-")[-2:]) for aid in ids],rotation=50)
    mass_ax.set_ylabel("95th percentile absolute residual (ppm)")
    mass_ax.set_title("Mass agreement with training reference")
    mass_ax.legend()
    bounds = np.max(np.abs(np.array([(r[1],r[2]) for r in comparison])))
    effect_ax.plot([-bounds,bounds],[-bounds,bounds],color="0.5",lw=1)
    for prioritized, color, label in (
        (False, "#7d858a", "Other features"),
        (True, "#21658c", "Prioritized for review"),
    ):
        plot = [r for r in evidence if r[5] == prioritized]
        effect_ax.scatter([r[1] for r in plot],[r[2] for r in plot],color=color,
                          s=18 if prioritized else 10,alpha=.75,label=f"{label} ({len(plot)})")
    effect_ax.legend(loc="lower right")
    excluded = max((r for r in evidence if r[3] and not r[4]), key=lambda r:abs(r[1]), default=None)
    if excluded is not None and abs(excluded[1]) > 1:
        effect_ax.annotate(f"m/z {excluded[0]:.4f}\nBelow detection gate",
                           xy=(excluded[1],excluded[2]), xytext=(12,10),
                           textcoords="offset points", fontsize=9,
                           arrowprops={"arrowstyle":"-","color":"0.35"})
    effect_ax.set_xlabel("Unaligned log2 effect")
    effect_ax.set_ylabel("Aligned log2 effect")
    effect_ax.set_title("Sensitivity of exploratory contrasts")
    fig.savefig(args.out / "trial_comparison.png", dpi=175)
    plt.close(fig)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
