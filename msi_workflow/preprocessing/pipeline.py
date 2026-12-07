"""Technical quality tuning and exploratory contrasts for flexImaging MSI."""


import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

from msi_workflow.preprocessing.rapiflex import Acquisition, read_roi_files
from ..design import read_design
from ..statistics.contrasts import bh, contrasts
from ..tables import acquisition_rois, read_table, roi_by_acquisition, write_table
from .calibration import align_mass_axes, match_landmarks
from .normalization import METHODS, normalize, quality
from .plots import draw_maps
from .spectra import SNR_LEVELS, make_features, quantify, scan_profiles


def log(message):
    print(message, flush=True)


@dataclass
class PeakWindows:
    mz: np.ndarray
    width: np.ndarray
    prominence: np.ndarray
    train_idx: np.ndarray
    held_idx: np.ndarray
    mass_axes: dict
    support: np.ndarray
    models: list
    sentinel: np.ndarray


@dataclass
class Settings:
    normalization: str
    training_choice: str
    validated: bool
    normalization_qc: dict
    snr: int
    panel_stats: dict
    held_coverage: dict
    features: np.ndarray


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path, help="Folder containing matched DAT and logs")
    parser.add_argument("--out", required=True, type=Path, help="New, run-specific output directory")
    parser.add_argument("--design", type=Path, help="Verified specimen and condition metadata TSV")
    roi=parser.add_mutually_exclusive_group()
    roi.add_argument("--roi-dir", type=Path, help="One x/y/roi TSV per acquisition")
    roi.add_argument("--roi", type=Path, help="One acquisition_id/x/y/roi TSV for the cohort")
    parser.add_argument("--analysis-roi", default="acquired_pixels")
    parser.add_argument("--holdout", nargs="+", required=True, help="Acquisition IDs to exclude from tuning")
    parser.add_argument("--align-mass", action="store_true", help="Audit optional offset/affine relative alignment")
    parser.add_argument("--max-features", type=int, default=650)
    parser.add_argument("--infer", action="store_true", help="Run specimen-level tests with an approved design and ROIs")
    args = parser.parse_args(argv)
    if args.infer and (args.design is None or (args.roi_dir is None and args.roi is None)):
        parser.error("--infer requires verified --design and --roi or --roi-dir")
    if args.max_features < 10:
        parser.error("--max-features must be at least 10")
    return args, parser


def configure_run(args, parser):
    acquisitions = [Acquisition(path) for path in sorted(args.raw.glob("*.dat"))]
    ids = [a.id for a in acquisitions]
    holdout = set(args.holdout)
    training = [a for a in acquisitions if a.id not in holdout]
    if not holdout.issubset(ids) or len(training) < 3:
        parser.error("Holdout IDs must exist and leave at least three training acquisitions")
    design = read_design(args.design, acquisitions)
    if args.design and (
        {design[aid][0] for aid in holdout} & {design[a.id][0] for a in training}
    ):
        raise ValueError("Keep all acquisitions for a specimen on the same side of the split")
    roi_files = read_roi_files(args.roi_dir)
    if args.roi_dir and set(roi_files) != set(ids):
        raise ValueError("ROI filenames must match the complete set of acquisition IDs")
    if args.roi:
        regions=roi_by_acquisition(args.roi)
        if set(regions)!=set(ids):
            raise ValueError("ROI acquisition IDs must match the profiles")
        rois={a.id:np.array([label for label,_ in acquisition_rois(a,regions[a.id])]) for a in acquisitions}
    else:
        rois = {a.id: a.roi_labels(roi_files.get(a.id)) for a in acquisitions}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "profiles").mkdir()
    (args.out / "maps").mkdir()
    (args.out / "matrix").mkdir()
    (args.out / "config.json").write_text(json.dumps({
        **{key:str(value) if isinstance(value, Path) else value for key,value in vars(args).items()},
        "source": "Bruker flexImaging DAT profile cache", "numpy": np.__version__,
        "scipy": __import__("scipy").__version__, "matplotlib": matplotlib.__version__,
        "normalizations_tested": METHODS, "peak_snr_tested": SNR_LEVELS,
    }, indent=2) + "\n")
    enriched={r["acquisition_id"]:r for r in read_table(args.design)} if args.design else {}
    write_table(args.out / "manifest.tsv",
                ("acquisition_id","specimen_id","condition","batch","split","spots","mass_start",
                 "mass_end","bins","raster_x_um","raster_y_um","image","dat","polarity","n_pixels","mz_min","mz_max","section_order"),
                [(a.id, *design[a.id], "holdout" if a.id in holdout else "training",
                  len(a.x),a.mass[0],a.mass[-1],a.bins,*a.pitch,a.image,a.path,
                  enriched.get(a.id,{}).get("polarity") or a.info.get("Polarity",""),
                  len(a.x),a.mass[0],a.mass[-1],enriched.get(a.id,{}).get("section_order","")) for a in acquisitions])
    if args.design is None:
        write_table(args.out / "design_to_confirm.tsv",
                    ("acquisition_id","specimen_id","condition","batch"),
                    [(a.id, *design[a.id]) for a in acquisitions])
    return acquisitions, ids, holdout, training, design, rois


def scan_acquisitions(args, acquisitions, ids, rois):
    profiles = {}
    scan_qc = []
    for a in acquisitions:
        log(f"Scanning {a.id}")
        target = np.where(rois[a.id] == args.analysis_roi, rois[a.id], "")
        mean, tic, median, fraction_zero = scan_profiles(a, target)
        profiles[a.id] = mean, tic, median
        np.savez_compressed(args.out / "profiles" / (a.id + ".npz"), mz=a.mass, mean=mean)
        write_table(args.out / "maps" / (a.id + "_pixels.tsv"),
                    ("x","y","scan_order","roi","tic","median","zero_fraction"),
                    zip(a.x,a.y,a.scan_order,rois[a.id],tic,median,fraction_zero))
        order_corr = spearmanr(a.scan_order, tic).statistic
        stripe_corr = spearmanr(a.y, tic).statistic
        scan_qc.append((a.id,len(a.x),int((target != "").sum()),int((tic <= 0).sum()),
                        int((median <= 0).sum()),float(np.median(tic)),order_corr,stripe_corr,
                        "warn_scan_tic_drift" if abs(order_corr)>.5 else "pass"))
    write_table(args.out / "acquisition_qc.tsv",
                ("acquisition_id","spots","target_roi_pixels","zero_tic_pixels","zero_median_pixels",
                 "median_tic","tic_vs_scan_order_spearman","tic_vs_y_spearman","qc_status"),scan_qc)
    statuses={r[0]:(r[5],r[-1]) for r in scan_qc}
    path=args.out/"manifest.tsv"
    manifest=read_table(path)
    write_table(path,(*manifest[0],"raw_tic_median","qc_status"),
                ((*row.values(),*statuses[row["acquisition_id"]]) for row in manifest))
    draw_maps(args.out / "maps/tic.png", acquisitions,
              [profiles[aid][1] for aid in ids], "Raw total ion current",
              [np.ones(len(a.x), bool) for a in acquisitions], "TIC")
    return profiles


def prepare_windows(args, acquisitions, ids, holdout, training, profiles):
    mz, width, prominence = make_features(
        acquisitions, profiles, training, args.max_features
    )
    log(f"{len(mz)} common mass windows")
    train_idx = np.array([i for i, aid in enumerate(ids) if aid not in holdout])
    held_idx = np.array([i for i, aid in enumerate(ids) if aid in holdout])
    mass_axes = {a.id:a.mass for a in acquisitions}
    support, residual = match_landmarks(acquisitions, profiles, mz, width, mass_axes)
    models = []
    if args.align_mass:
        mass_axes,support,residual,models = align_mass_axes(
            acquisitions,profiles,mz,width,mass_axes,support,residual,train_idx,require_rmse=True
        )
        write_table(args.out / "mass_alignment.tsv",
                    ("acquisition_id","accepted_model","proposed_model","fit_landmarks","audit_landmarks",
                     "audit_p95_before_da","proposed_audit_p95_after_da","offset_da","slope","pre_rmse_ppm","post_rmse_ppm"),
                    models)
    audit={r[0]:r for r in models}
    write_table(args.out/"mass_qc.tsv",
                ("acquisition_id","matches","median_absolute_ppm","p95_absolute_ppm","split",
                 "model_type","pre_rmse_ppm","post_rmse_ppm","alignment_accepted"),
                ((aid,int(np.isfinite(line).sum()),*np.nanpercentile(abs(line),[50,95]),
                  "holdout" if aid in holdout else "train",audit[aid][1] if aid in audit else "none",
                  audit[aid][-2] if aid in audit else "",audit[aid][-1] if aid in audit else "",
                  bool(aid in audit and audit[aid][1]!="none")) for aid,line in zip(ids,residual)))
    core = (support[train_idx] >= 5).mean(0) >= .75
    sentinel = np.flatnonzero(core)
    if len(sentinel) < 5:
        raise ValueError("Fewer than five stable training landmarks")
    sentinel = sentinel[np.argsort(prominence[sentinel])[-12:]]
    return PeakWindows(mz, width, prominence, train_idx, held_idx, mass_axes, support, models, sentinel)


def quantify_acquisitions(args, acquisitions, ids, holdout, profiles, rois, windows):
    mz, width, mass_axes, sentinel = windows.mz, windows.width, windows.mass_axes, windows.sentinel
    scores = {method:{} for method in METHODS}
    summaries = {method:{} for method in METHODS}
    detection, flank_counts = {}, []
    for a in acquisitions:
        log(f"Quantifying {a.id}")
        values, detected, flanks = quantify(a, mz, width, mass_axes[a.id])
        _, tic, median = profiles[a.id]
        roi = rois[a.id]
        target = roi == args.analysis_roi
        flank_counts.append(flanks)
        detection[a.id] = detected[target & (tic > 0)].mean(0)
        np.savez_compressed(
            args.out / "matrix" / (a.id + ".npz"), values=values, detected=detected,
            x=a.x, y=a.y, roi=roi, tic=tic, median=median, mz=mz,x_um=a.x*a.pitch[0],y_um=a.y*a.pitch[1],
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            for method in METHODS:
                transformed, valid = normalize(values, method, tic, median)
                if not np.any(target & valid):
                    scores[method][a.id] = (np.nan,np.nan,0,0)
                    continue
                summaries[method][a.id] = transformed[target & valid].mean(0)
                scores[method][a.id] = quality(
                    a, transformed, valid, np.where(target, roi, ""), sentinel, values
                )
    write_table(args.out / "normalization_qc.tsv",
                ("method","acquisition_id","split","tile_split_disagreement","spatial_rho_p10",
                 "retained_pixels","tile_feature_pairs"),
                [(method,aid,"holdout" if aid in holdout else "training",*metric)
                 for method,d in scores.items() for aid,metric in d.items()])
    detect = np.array([detection[aid] for aid in ids])
    return scores, summaries, detect, flank_counts


def choose_settings(scores, training, holdout, detect, flank_counts, windows):
    support, train_idx, held_idx = windows.support, windows.train_idx, windows.held_idx
    def qc_check(method, selected_ids):
        values = np.array([scores[method][aid] for aid in selected_ids])
        base = np.array([scores["none"][aid] for aid in selected_ids])
        disagreement = float(np.median(values[:,0]))
        guard = (
            np.isfinite(disagreement) and np.all(values[:,1] >= .80)
            and np.all(values[:,2] >= .99 * base[:,2]) and np.all(values[:,3] > 0)
        )
        return disagreement, bool(guard)

    sets = {"training":[a.id for a in training], "holdout":sorted(holdout)}
    metrics = {method:{split:qc_check(method, part) for split,part in sets.items()} for method in METHODS}
    base_score = metrics["none"]["training"][0]
    candidates = [m for m in METHODS[1:] if metrics[m]["training"][1]
                  and metrics[m]["training"][0] <= .97 * base_score]
    selected_method = min(candidates, key=lambda method:metrics[method]["training"][0]) if candidates else "none"
    trial_choice = selected_method
    held_score, held_guard = metrics[selected_method]["holdout"]
    held_base = metrics["none"]["holdout"][0]
    validated = bool(held_guard and held_score <= 1.05 * held_base)
    if not validated:
        selected_method = "none"

    usable_flanks = np.min(flank_counts, axis=0) >= 4
    reliability = (np.median(detect[train_idx], axis=0) >= .20) & usable_flanks
    panels = {snr: (support[train_idx] >= snr).mean(0) >= .75 for snr in SNR_LEVELS}
    panel_stats = {snr:(int(panel.sum()),int((panel & reliability).sum()))
                   for snr,panel in panels.items()}
    total5, reliable5 = panel_stats[5]
    rate5 = reliable5 / max(1,total5)
    selected_snr = 5
    n3, r3 = panel_stats[3]
    n8, r8 = panel_stats[8]
    if n3 and r3 >= max(reliable5 + 1, 1.05*reliable5) and r3/n3 >= rate5-.10:
        selected_snr = 3
    elif n8 and r8 >= .95*reliable5 and r8/n8 >= rate5+.10:
        selected_snr = 8
    panel = panels[selected_snr]
    held_coverage = {snr:float(np.mean((support[held_idx][:, mask] >= snr)))
                     if np.any(mask) else 0. for snr,mask in panels.items()}
    snr_validation = held_coverage[selected_snr] >= .80
    if not snr_validation:
        selected_snr = 5
        panel = panels[5]
    final_features = panel & usable_flanks
    if not np.any(final_features):
        raise ValueError("Selected panel has no measurable features")
    return Settings(selected_method, trial_choice, validated, metrics, selected_snr, panel_stats, held_coverage, final_features)


def publish_features(args, acquisitions, ids, rois, summaries, detect, windows, settings):
    mz, width, prominence, sentinel = windows.mz, windows.width, windows.prominence, windows.sentinel
    support, train_idx, held_idx = windows.support, windows.train_idx, windows.held_idx
    selected_method, selected_snr = settings.normalization, settings.snr
    metrics, panel_stats = settings.normalization_qc, settings.panel_stats
    held_coverage, final_features = settings.held_coverage, settings.features
    write_table(args.out / "decisions.tsv",
                ("family","candidate","training_primary","holdout_primary","training_guard","holdout_guard","decision"),
                [("normalization",m,metrics[m]["training"][0],metrics[m]["holdout"][0],
                  metrics[m]["training"][1],metrics[m]["holdout"][1],"selected" if m==selected_method else "compared")
                 for m in METHODS] + [
                 ("snr",s,panel_stats[s][1],held_coverage[s],panel_stats[s][0],held_coverage[s]>=.80,
                  "selected" if s==selected_snr else "compared") for s in SNR_LEVELS])
    write_table(args.out / "features.tsv",
                ("mz","half_window_da","prominence","training_support","holdout_support",
                 "median_pixel_detection","fixed_qc_ion","selected","feature_id","mz_center","mz_left","mz_right","window_width_ppm","train_detection_rate","holdout_detection_rate"),
                zip(mz,width,prominence,(support[train_idx]>=selected_snr).mean(0),
                    (support[held_idx]>=selected_snr).mean(0),np.median(detect,axis=0),
                    np.isin(np.arange(len(mz)),sentinel),final_features,
                    (f"feature_{i+1}" for i in range(len(mz))),mz,mz-width,mz+width,2*width/mz*1e6,
                    np.median(detect[train_idx],axis=0),np.median(detect[held_idx],axis=0)))
    for index in sentinel[np.argsort(prominence[sentinel])[-4:]]:
        pixels, valid_pixels = [], []
        for aid in ids:
            with np.load(args.out / "matrix" / (aid + ".npz")) as artifact:
                values = artifact["values"][:,index:index+1]
                scaled, good = normalize(values, selected_method, artifact["tic"], artifact["median"])
                pixels.append(scaled[:,0])
                valid_pixels.append(good & (rois[aid] == args.analysis_roi))
        draw_maps(args.out / "maps" / f"ion_{mz[index]:.4f}.png", acquisitions,pixels,
                  f"m/z {mz[index]:.4f} ({selected_method})",valid_pixels,"Integrated signal")
    final = summaries[selected_method]
    write_table(args.out / "roi_summary.tsv",
                ("acquisition_id","roi","mz","mean_signal","detected_fraction"),
                [(aid,args.analysis_roi,mz[i],final[aid][i],detect[j,i])
                 for j,aid in enumerate(ids) for i in np.flatnonzero(final_features)])
    return final


def publish_contrasts(args, mz, ids, design, summaries, final, settings):
    selected_method, final_features, metrics = settings.normalization, settings.features, settings.normalization_qc
    completed_models = {
        method:contrasts(summaries[method],design,ids,args.infer)
        for method in METHODS if set(summaries[method]) == set(ids)
    }
    chosen = completed_models[selected_method]
    if chosen is not None:
        groups,effect,se,p,_ = chosen
        q = np.full(len(p), np.nan)
        q[final_features] = bh(p[final_features])
        # Include sensitivity for all computable normalizations. Report separately
        # whether the sign also survives methods that pass the technical gates.
        effects = {m:result[1] for m,result in completed_models.items() if result is not None}
        acceptable = [m for m in effects if all(portion[1] for portion in metrics[m].values())]
        directions = np.stack([np.sign(effects[m]) for m in effects])
        stable = np.all(directions == directions[0],axis=0) & (directions[0]!=0)
        if len(acceptable) > 1:
            admitted = np.stack([np.sign(effects[m]) for m in acceptable])
            admissible_sign = np.all(admitted==admitted[0],axis=0) & (admitted[0]!=0)
        else:
            admissible_sign = np.full(len(mz), "NA")
        deleted = []
        if not args.infer:
            for aid in ids:
                specimen = design[aid][0] or aid
                remaining = [other for other in ids if (design[other][0] or other) != specimen]
                loo = contrasts(final,design,remaining,False)
                if loo is not None:
                    deleted.append(loo[1])
        loo_stable = np.all(np.sign(deleted)==np.sign(effect),axis=0) if deleted else np.full(len(mz),"NA")
        order = np.flatnonzero(final_features)
        order = order[np.argsort(-np.abs(effect[order]))]
        write_table(args.out / ("differential.tsv" if args.infer else "exploratory_contrast.tsv"),
                    ("mz","numerator","denominator","log2_effect","all_methods_same_direction",
                     "qc_methods_same_direction","leave_one_unit_out_same_direction","se_hc3","p_value","bh_fdr",
                     *[f"log2_{m}" for m in effects]),
                    [(mz[i],groups[1],groups[0],effect[i],stable[i],admissible_sign[i],loo_stable[i],
                      se[i],p[i],q[i],*[effects[m][i] for m in effects]) for i in order])
    return completed_models


def publish_summary(args, acquisitions, ids, models, settings, completed_models):
    selected_method, selected_snr = settings.normalization, settings.snr
    trial_choice, validated, metrics = settings.training_choice, settings.validated, settings.normalization_qc
    held_coverage, final_features = settings.held_coverage, settings.features
    result = {
        "acquisitions": len(ids), "spots": sum(len(a.x) for a in acquisitions),
        "pilot_normalization": trial_choice, "selected_normalization": selected_method,
        "normalization_holdout_passed": validated, "selected_snr": selected_snr,
        "peak_panel_holdout_passed": bool(held_coverage[selected_snr] >= .80),
        "features": int(final_features.sum()),
        "mass_alignment_applied": sum(row[1] != "none" for row in models), "qc_acceptable_normalizations": [
            m for m in METHODS if m in completed_models and all(portion[1] for portion in metrics[m].values())
        ], "inference": args.infer,
        "roi": args.analysis_roi, "roi_user_verified": bool(args.roi_dir or args.roi),
        "mass_accuracy": "relative agreement with a training reference, no external calibrants",
        "group_labels": "confirmed design" if args.design else "provisional filename labels",
    }
    (args.out / "summary.json").write_text(json.dumps(result,indent=2)+"\n")
    log(json.dumps(result))


def main(argv=None):
    args, parser = parse_args(argv)
    acquisitions, ids, holdout, training, design, rois = configure_run(args, parser)
    profiles = scan_acquisitions(args, acquisitions, ids, rois)
    windows = prepare_windows(args, acquisitions, ids, holdout, training, profiles)
    scores, summaries, detect, flanks = quantify_acquisitions(
        args, acquisitions, ids, holdout, profiles, rois, windows
    )
    settings = choose_settings(scores, training, holdout, detect, flanks, windows)
    final = publish_features(args, acquisitions, ids, rois, summaries, detect, windows, settings)
    models = publish_contrasts(args, windows.mz, ids, design, summaries, final, settings)
    publish_summary(args, acquisitions, ids, windows.models, settings, models)
