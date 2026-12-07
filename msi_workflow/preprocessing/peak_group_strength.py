"""Compare peak mass agreement, signal and detection within each condition."""
import argparse

from msi_workflow.cli import path_arguments, resolve_paths, audit_file, validate_manifest_design, apparent_shortlist
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import spearmanr

from msi_workflow.preprocessing.normalization import normalize
from msi_workflow.tables import match_key, read_table as table, write_table


MIN_PIXEL_DETECTION = .10
DETECTION_SPREAD = .35
SIGNAL_SPREAD = 2.
RESIDUAL_CORRELATION = .80
FEATURES_PER_PAGE = 3


def safe_float(value):
    return float(value) if value else np.nan


def rgb_group(i):
    return plt.get_cmap("tab10")(i)


def load_inputs(run, atlas, contrasts):
    manifest = table(run / "manifest.tsv")
    settings = json.loads((run / "summary.json").read_text())
    index_path=audit_file(atlas)
    atlas=index_path.parent
    atlas_summary = json.loads((atlas / "summary.json").read_text())
    index = table(index_path)
    review = {match_key(row["mz"]): row for row in table(contrasts)}
    candidates = {key for key,row in review.items() if apparent_shortlist(row)}
    audit = {(row["acquisition_id"], int(row["feature"])): row
             for row in table(atlas / "acquisition_peak_audit.tsv")}
    if (len(audit) != len(index) * len(manifest)
            or any(not row["condition"] for row in manifest)
            or len({match_key(row["reference_mz"]) for row in index}) != len(index)
            or not candidates.issubset({match_key(row["reference_mz"]) for row in index})):
        raise ValueError("Incomplete group or peak audit inputs")
    return sorted(manifest,key=lambda r:(r["condition"],r["acquisition_id"])), settings, atlas_summary, index, review, candidates, audit


def sample_signals(run, manifest, settings, index, audit):
    results = {}
    for row in manifest:
        aid = row["acquisition_id"]
        with np.load(run / "matrix" / f"{aid}.npz") as matrix:
            matrix_mz = matrix["mz"]
            feature_mz = np.array([float(row["reference_mz"]) for row in index])
            high = np.clip(np.searchsorted(matrix_mz,feature_mz),0,len(matrix_mz)-1)
            low = np.maximum(high-1,0)
            selected = np.where(abs(matrix_mz[low]-feature_mz) < abs(matrix_mz[high]-feature_mz),low,high)
            if np.any(abs(matrix_mz[selected]-feature_mz) > 1e-8) or len(np.unique(selected)) != len(index):
                raise ValueError(f"{aid}: could not match audit m/z to matrix columns")
            values = matrix["values"][:, selected]
            scaled,valid = normalize(values,settings["selected_normalization"],matrix["tic"],matrix["median"])
            target = valid & (matrix["roi"] == settings["roi"])
            if not np.any(target):
                raise ValueError(f"{aid}: no valid pixels in selected ROI")
            # TIC means integrated feature signal per million TIC counts.
            if settings["selected_normalization"] == "tic":
                scaled *= 1e6
            pixel_values = scaled[target]
            detection = matrix["detected"][:,selected][target].mean(axis=0)
            quantiles = np.quantile(pixel_values,[.10,.25,.50,.75,.90],axis=0)
            means = pixel_values.mean(axis=0,dtype=np.float64)
        mass = [audit[aid,int(peak["feature"])] for peak in index]
        results[aid] = {
            "mean":means, "quantiles":quantiles, "detection":detection,
            "residual_ppm":np.array([safe_float(p["aligned_residual_ppm"]) for p in mass]),
            "snr":np.array([safe_float(p["aligned_peak_snr"]) for p in mass]),
        }
    return results


def group_metrics(samples, mz, native_step):
    detection = np.array([sample["detection"] for sample in samples])
    mean = np.array([sample["mean"] for sample in samples])
    mass = np.array([sample["residual_ppm"] for sample in samples]) * mz / 1e6
    snr = np.array([sample["snr"] for sample in samples])
    low_detection,high_detection = detection.min(0),detection.max(0)
    low_signal,high_signal = np.percentile(mean,[10,90],axis=0)
    ratio = np.full(len(mz), np.inf)
    np.divide(high_signal,low_signal,out=ratio,where=low_signal>0)
    ratio[high_signal == 0] = np.nan
    supports = (detection >= MIN_PIXEL_DETECTION).sum(0)
    flags = defaultdict(list)
    associations = np.full(len(mz),np.nan)
    for i in range(len(mz)):
        if high_detection[i] >= .25 and high_detection[i] - low_detection[i] >= DETECTION_SPREAD:
            flags[i].append("uneven_detection")
        if supports[i] >= max(2, int(np.ceil(.60*len(samples)))) and ratio[i] >= SIGNAL_SPREAD:
            flags[i].append("uneven_signal")
        good = np.isfinite(mass[:,i]) & (mean[:,i]>0)
        if good.sum() >= 4 and np.ptp(abs(mass[good,i])) >= native_step and ratio[i] >= 1.5:
            if np.ptp(mean[good,i]) > 0:
                association = spearmanr(mean[good,i],abs(mass[good,i])).statistic
                associations[i] = association
                if abs(association) >= RESIDUAL_CORRELATION and supports[i] >= 2:
                    flags[i].append("signal_linked_mass_residual")
    return {
        "n":len(samples), "supports":supports, "low_detection":low_detection, "high_detection":high_detection,
        "signal_ratio":ratio, "minimum_snr":np.min(snr,axis=0), "association":associations, "flags":flags,
    }


def display_num(value):
    if np.isnan(value):
        return ""
    return f"{value:.8g}"


def report_tables(root,index,manifest,signals,metrics,review,candidates):
    heading = (
        "feature","reference_mz","alignment_atlas_page","strength_atlas_page","shortlisted",
        "alignment_flags","within_group_flags","review_status","aligned_log2_effect",
        *[f"{group}_{field}" for group in metrics for field in (
            "n_acquisitions","n_detected","min_pixel_detection","max_pixel_detection",
            "p90_p10_signal_ratio","min_peak_snr","signal_vs_abs_mass_residual_rho"
        )]
    )
    flagged, flagged_shortlist = Counter(),Counter()
    detail = []
    focus = [i for i,peak in enumerate(index) if match_key(peak["reference_mz"]) in candidates]
    pages = {i:1+rank//FEATURES_PER_PAGE for rank,i in enumerate(focus)}
    for i,peak in enumerate(index):
        key = match_key(peak["reference_mz"])
        group_flags = [f"{g}:{flag}" for g,stats in metrics.items() for flag in stats["flags"][i]]
        has_mass_flag = bool(peak["review_flags"])
        if has_mass_flag and group_flags:
            status = "review_alignment_and_signal"
        elif has_mass_flag:
            status = "review_alignment"
        elif group_flags:
            status = "review_signal_heterogeneity"
        else:
            status = "no_flag_by_these_checks"
        flagged[status] += 1
        if i in pages:
            flagged_shortlist[status] += 1
        detail.append((
            peak["feature"],peak["reference_mz"],peak["atlas_page"],pages.get(i,""),i in pages,
            peak["review_flags"],";".join(group_flags),status,review.get(key,{}).get("aligned_log2_effect",""),
            *[field for stats in metrics.values() for field in (
                stats["n"],stats["supports"][i],display_num(stats["low_detection"][i]),
                display_num(stats["high_detection"][i]),display_num(stats["signal_ratio"][i]),
                display_num(stats["minimum_snr"][i]),display_num(stats["association"][i])
            )]
        ))
    write_table(root / "peak_group_review.tsv",heading,detail)
    write_table(root / "acquisition_signal_distribution.tsv",(
        "feature","reference_mz","condition","acquisition_id","pixel_detection","mean_signal",
        "signal_p10","signal_p25","signal_p50","signal_p75","signal_p90","mass_residual_ppm","peak_snr",
        "specimen_id","batch"
    ), [
        (peak["feature"],peak["reference_mz"],row["condition"],row["acquisition_id"],
         *map(display_num,(sample["detection"][i],sample["mean"][i],*sample["quantiles"][:,i],
                           sample["residual_ppm"][i],sample["snr"][i])),row["specimen_id"],row["batch"])
        for i,peak in enumerate(index) for row in manifest for sample in (signals[row["acquisition_id"]],)
    ])
    return focus, flagged, flagged_shortlist


def plot_feature(axs, i, peak, manifest, signals, groups, method, primary):
    names = ["-".join(row["acquisition_id"].split("-")[-2:]) for row in manifest]
    colors = [rgb_group(groups.index(row["condition"])) for row in manifest]
    signal = np.array([signals[row["acquisition_id"]]["quantiles"][:,i] for row in manifest])
    mean = [signals[row["acquisition_id"]]["mean"][i] for row in manifest]
    detections = [signals[row["acquisition_id"]]["detection"][i] for row in manifest]
    ppm = [signals[row["acquisition_id"]]["residual_ppm"][i] for row in manifest]
    rel_half_width = 1e6 * float(peak["half_window_da"]) / float(peak["reference_mz"])
    pos = np.arange(len(names))
    positive = signal[signal > 0]
    if len(positive) and signal.max() > 20 * np.percentile(positive,10):
        axs[0].set_xscale("symlog",linthresh=np.percentile(positive,10)*.5)
    for y,(q,center,color) in enumerate(zip(signal,mean,colors)):
        axs[0].plot([q[0],q[4]],[y,y],lw=1.0,color=color,alpha=.75)
        axs[0].plot([q[1],q[3]],[y,y],lw=4.5,color=color,alpha=.75)
        axs[0].plot(q[2],y,"|",color="black",markersize=7)
        axs[0].scatter(center,y,color=color,s=13,facecolors="white",zorder=3)
    axs[1].barh(pos,100*np.array(detections),color=colors,alpha=.78,height=.55)
    axs[1].axvline(100*MIN_PIXEL_DETECTION,color=".35",ls=":",lw=1)
    axs[1].set_xlim(0,100)
    axs[2].axvspan(-rel_half_width,rel_half_width,color="#e6cc9c",alpha=.32)
    axs[2].axvline(0,color=".35",ls=":",lw=1)
    axs[2].scatter(ppm,pos,c=colors,s=23)
    for ax in axs:
        ax.set_ylim(len(names)-.55,-.55)
        ax.tick_params(axis="both",labelsize=7)
    axs[0].set_yticks(pos,names)
    for ax in axs[1:]:
        ax.set_yticks(pos,[])
    axs[0].set_xlabel("Pixel signal per million TIC" if method=="tic" else "Normalized pixel signal",fontsize=8)
    axs[1].set_xlabel("Pixels detected (%)",fontsize=8)
    axs[2].set_xlabel("Aligned residual (ppm)",fontsize=8)
    axs[0].set_title(f"m/z {float(peak['reference_mz']):.5f}",loc="left",fontsize=10,weight="bold")
    if primary:
        axs[1].set_title(primary,fontsize=8,color="#8f461d",loc="left")


def plots(root,index,manifest,signals,metrics,focus,settings):
    groups = list(metrics)
    legend = [Line2D([],[],color=rgb_group(i),label=group,lw=4) for i,group in enumerate(groups)]
    with PdfPages(root / "shortlist_group_strength.pdf") as pdf:
        for start in range(0,len(focus),FEATURES_PER_PAGE):
            fig,axes = plt.subplots(FEATURES_PER_PAGE,3,figsize=(12,11),squeeze=False)
            fig.subplots_adjust(left=.105,right=.98,top=.925,bottom=.06,hspace=.66,wspace=.20)
            fig.legend(handles=legend,loc="upper center",ncol=len(legend),frameon=False,fontsize=9)
            for j in range(FEATURES_PER_PAGE):
                if start+j >= len(focus):
                    for ax in axes[j]:
                        ax.axis("off")
                    continue
                i=focus[start+j]
                notices = [f"{g}: {', '.join(m['flags'][i]).replace('_',' ')}"
                           for g,m in metrics.items() if m["flags"][i]]
                subtitle = " | ".join(notices)
                plot_feature(axes[j],i,index[i],manifest,signals,groups,settings["selected_normalization"],subtitle)
            pdf.savefig(fig)
            plt.close(fig)
    fig,ax = plt.subplots(1,len(groups),figsize=(12,4.5),squeeze=False,sharex=True,sharey=True,
                          layout="constrained")
    for i,(group,m) in enumerate(metrics.items()):
        current=ax[0,i]
        x=100*(m["high_detection"]-m["low_detection"])
        y=np.log2(m["signal_ratio"])
        good=np.isfinite(y)
        current.scatter(x[good],y[good],s=12,color=".6",alpha=.45,label="All peaks")
        shortlist = [j for j in focus if good[j]]
        current.scatter(x[shortlist],y[shortlist],s=20,color=rgb_group(i),alpha=.8,label="Differential shortlist")
        current.axvline(100*DETECTION_SPREAD,ls=":",lw=1,color=".3")
        current.axhline(np.log2(SIGNAL_SPREAD),ls=":",lw=1,color=".3")
        current.set_yscale("symlog",linthresh=1.5)
        current.set(title=group,xlabel="Within-group detection range (percentage points)",
                    ylabel="Signal spread, log₂(p90 / p10 of acquisition means)")
        current.legend(loc="upper left",frameon=False)
    fig.savefig(root / "within_group_variability.png",dpi=170)
    plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    fields={'run': '--aligned', 'atlas': '--audit', 'contrasts': '--shortlist', 'out': '--out'}
    path_arguments(parser,fields)
    parser.add_argument("--design",type=Path)
    args=resolve_paths(parser,parser.parse_args(argv),fields)
    manifest,settings,atlas,index,review,candidates,audit=load_inputs(args.run,args.atlas,args.contrasts)
    if args.design:
        validate_manifest_design(manifest,args.design)
    signals=sample_signals(args.run,manifest,settings,index,audit)
    grouping=defaultdict(list)
    for row in manifest:
        grouping[row["condition"]].append(signals[row["acquisition_id"]])
    if any(len(rows)<2 for rows in grouping.values()) or not candidates:
        raise ValueError("Group review requires replication and a populated contrast shortlist")
    mz=np.array([float(peak["reference_mz"]) for peak in index])
    metrics={g:group_metrics(samples,mz,atlas["median_native_grid_step_da"]) for g,samples in grouping.items()}
    args.out.mkdir(parents=True,exist_ok=False)
    focus,all_flags,shortlist_flags=report_tables(args.out,index,manifest,signals,metrics,review,candidates)
    plots(args.out,index,manifest,signals,metrics,focus,settings)
    summary = {
        "features":len(index),"shortlisted":len(focus),"acquisitions":len(manifest),
        "normalization":settings["selected_normalization"],"group_labels":settings["group_labels"],
        "status_counts":dict(all_flags),"shortlist_status_counts":dict(shortlist_flags),
        "group_flags":{g:dict(Counter(flag for flags in m["flags"].values() for flag in flags))
                       for g,m in metrics.items()},
        "review_thresholds":{
            "minimum_pixel_detection_for_support":MIN_PIXEL_DETECTION,
            "minimum_detected_acquisition_fraction_for_signal_spread":.60,
            "uneven_detection_range":DETECTION_SPREAD,"uneven_detection_minimum_peak_fraction":.25,
            "signal_p90_p10_ratio":SIGNAL_SPREAD,"signal_abs_residual_spearman":RESIDUAL_CORRELATION,
        },
    }
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
