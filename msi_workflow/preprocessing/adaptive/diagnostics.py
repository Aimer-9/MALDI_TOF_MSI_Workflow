"""Choose a diagnostic cutoff, plot evidence, and export a qualified H5AD."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import vstack

from ...tables import read_table, write_table
from .matrix_db import matrix_overlap


def draw_report(out,tables,cutoff,controls,max_ratio):
    fig,axs=plt.subplots(2,2,figsize=(13,8.3),layout="constrained")
    ax=axs[0,0]
    residual=read_table(out/"heldout_anchor_residuals.tsv")
    for column,label,color in (("guide_ppm","Coarse guide","#596978"),("local_ppm","Proposed 4D correction","#227c65")):
        arr=[float(r[column]) for r in residual]
        masses=[float(r["anchor_mz"]) for r in residual]
        if arr:
            ax.scatter(masses,arr,s=5,alpha=.18,color=color,label=label,rasterized=True)
    ax.axhline(0,color="black",lw=.6)
    if residual:
        ax.legend(frameon=False,markerscale=2)
    ax.set(xlabel="Held-out anchor m/z",ylabel="Signed residual (ppm)",title="Held-out anchor drift")
    for ax in axs.ravel()[1:]:
        ax.set_xlabel("SNR threshold")
        ax.set_xlim(20.7,1.3)
        ax.set_xticks([20,15,12,10,8,6,4,2])
    for kind,label,style in ((0,"Target","-"),(1,"Shifted decoy","--")):
        rows=tables[kind]
        snr=np.array([r[1] for r in rows])
        share=np.array([r[3] for r in rows])
        neighbor=np.array([r[8] for r in rows])
        valley=np.array([r[5] for r in rows])
        enrichment=np.array([r[9] for r in rows])
        axs[0,1].plot(snr,share,style,marker="o",color="#197b8c",label=f"{label} · shared modes")
        if np.isfinite(neighbor).any():
            axs[0,1].plot(snr,neighbor,style,marker="s",color="#ab633c",label=f"{label} · co-detection")
        axs[1,0].plot(snr,valley,style,marker="o",color="#6376ad",label=f"{label} · KDE peak/valley")
        if np.isfinite(enrichment).any():
            axs[1,0].plot(snr,enrichment,style,marker="s",color="#7e8c3c",label=f"{label} · tissue enrichment")
    axs[0,1].set(title="Cross-section sharing and 8-neighbor co-detection",ylabel="Fraction",ylim=(-.03,1.03))
    axs[1,0].set(title="Tissue enrichment and KDE peak-to-valley ratio",ylabel="Ratio",yscale="log")
    if not controls:
        axs[1,0].text(.03,.10,"Tissue enrichment unavailable",transform=axs[1,0].transAxes,fontsize=9)
    ratios=np.array([r[-3] for r in tables[0]])
    axs[1,1].axhline(max_ratio,color="#555555",lw=1,ls=":",label=f"Cutoff {max_ratio:g}")
    if np.isfinite(ratios).any():
        axs[1,1].plot([r[1] for r in tables[0]],ratios,color="#98456b",marker="o",label="Shifted-decoy ratio")
    else:
        axs[1,1].set_ylim(0,max(.1,2*max_ratio))
        axs[1,1].text(.5,.66,"Ratio unavailable",transform=axs[1,1].transAxes,ha="center")
    axs[1,1].set(title="Target / shifted-decoy threshold check",ylabel="Shifted-decoy / target")
    for ax in axs.ravel()[1:]:
        if cutoff is not None:
            ax.axvline(cutoff,ls=":",color="black",lw=1)
        ax.legend(frameon=False,fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(out/"alignment_diagnostic_report.png",dpi=155)
    fig.savefig(out/"alignment_diagnostic_report.pdf")
    plt.close(fig)


def export_h5ad(sections,out,modes,setup,assay,accepted,level,threshold,ratio):
    import anndata as ad
    import pandas as pd

    columns,exact=accepted[(0,level)]
    kept=assay["indices"][columns]
    strip=out/"matrix_stripping_masses.npy"
    if strip.exists():
        outside=~matrix_overlap(setup.mz(modes.bins[kept]),np.load(strip),10)
        columns,kept=columns[outside],kept[outside]
    if not len(kept):
        return 0
    frames=[]
    for s in sections:
        clean=out/"histograms"/f"{s.id}.clean_tic.npy"
        tic=np.load(clean) if clean.exists() else s.tic
        frames.append(pd.DataFrame({"slice_id":s.id,
                                    "pixel_id":np.arange(len(s.x)) if s.pixel_ids is None else s.pixel_ids,
                                    "x":s.x,"y":s.y,"tic":tic,"raw_tic":s.tic,"is_on_tissue":s.on}))
    obs=pd.concat(frames,ignore_index=True)
    obs.index=obs["slice_id"].astype(str)+":"+obs["pixel_id"].astype(str)
    var=pd.DataFrame([exact[i] for i in kept],columns=["cross_slice_rate","neighbor_codetect_rate",
                      "tissue_enrichment_ratio","ppm_iqr","ppm_p90","mean_snr","mass_passed","spatial_passed",
                      "admitted"])
    var["mz"]=setup.mz(modes.bins[kept])
    var.index=[f"mode_{i}" for i in kept]
    data=vstack([x[:,columns] for x in assay["sections"]],format="csr")
    result=ad.AnnData(X=data,obs=obs,var=var)
    result.uns["threshold_snr"]=float(threshold)
    result.uns["shifted_decoy_ratio"]=float(ratio)
    result.uns["decoy_ratio_is_validated_fdr"]=False
    result.uns["tic_source"]=("matrix-stripped extracted centroid intensity"
                              if (out/"matrix_library.tsv").exists() else "input TIC")
    result.write_h5ad(out/"aligned_feature_matrix.h5ad",compression="gzip")
    return len(kept)


def publish(sections,out,setup,staged,max_ratio,modes,assays,observations,accepted,controls):
    records=read_table(out/"calibration_qc.tsv")
    passed=sum(r["local_passed"]=="True" for r in records)
    residual_gate=all(np.isfinite(float(r["local_abs_p90_ppm"])) and float(r["local_abs_p90_ppm"])<=5 for r in records)
    target=[r for r in observations if r[0]=="target"]
    decoy=[r for r in observations if r[0]=="shifted_decoy"]
    ceiling=max([r[5] for r in target if np.isfinite(r[5])],default=np.nan)
    rows=[[],[]]
    cutoff=None
    exported=None
    exported_features=0
    for i,(t,d) in enumerate(zip(target,decoy)):
        ratio=d[-1]/max(t[-1],1) if controls else np.nan
        retained=bool(np.isfinite(ceiling) and t[5]>.5*ceiling)
        eligible=bool(controls and t[-1]>0 and ratio<=max_ratio and retained)
        if eligible:
            cutoff=i
        rows[0].append((*t,ratio,retained,eligible))
        rows[1].append((*d,ratio,retained,eligible))
    columns=("track","snr","kde_modes","cross_section_sharing","median_grid_mode_p90_ppm","median_peak_to_valley",
             "mass_eligible_modes","mass_and_spatial_eligible_modes","mean_neighbor_codetection_mass_eligible",
             "median_enrichment_mass_eligible","admitted_modes","shifted_decoy_ratio","peak_valley_guard","cutoff_eligible")
    with (out/"snr_gradient_metrics.csv").open("w",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows[0]+rows[1])
    if cutoff is not None and passed==len(sections) and residual_gate:
        target_key=(0,cutoff)
        exported_features=export_h5ad(sections,out,modes[target_key],setup,assays[target_key],accepted,cutoff,
                                      target[cutoff][1],rows[0][cutoff][-3])
        if exported_features:
            exported="aligned_feature_matrix.h5ad"
    median=lambda key:float(np.median([float(r[key]) for r in records if np.isfinite(float(r[key]))])) \
        if any(np.isfinite(float(r[key])) for r in records) else None
    nominal=next((r for r in target if r[1]==12.),None)
    summary={
        **staged,"slices":len(sections),"pixels":sum(len(s.x) for s in sections),
        "centroid_candidates":sum(len(s.events) for s in sections),
        "four_dimensional_models_passing":passed,
        "median_heldout_raw_abs_p90_ppm":median("raw_abs_p90_ppm"),
        "median_heldout_coarse_guide_abs_p90_ppm":median("guide_abs_p90_ppm"),
        "median_heldout_proposed_4d_abs_p90_ppm":median("local_abs_p90_ppm"),
        "median_heldout_accepted_strategy_abs_p90_ppm":float(np.nanmedian([
            float(r["local_abs_p90_ppm"] if r["local_passed"]=="True" else r["guide_abs_p90_ppm"])
            for r in records])) if any(np.isfinite(float(r["guide_abs_p90_ppm"])) for r in records) else None,
        "heldout_pairs":sum(int(r["heldout_events"]) for r in records),
        "verified_off_tissue_controls":controls,
        "fixed_shift_null_is_validated_fdr":False,
        "sweep_mass_grid_step_ppm":setup.step_ppm,
        "snr12_target_modes":None if nominal is None else nominal[2],
        "snr12_target_mass_spatial_eligible":None if nominal is None else int(nominal[7]),
        "max_target_mass_spatial_eligible_modes":int(max(r[7] for r in target)),
        "selected_snr":float(target[cutoff][1]) if exported else None,
        "shifted_ratio_and_kde_candidate_snr":float(target[cutoff][1]) if cutoff is not None else None,
        "retained_features":exported_features,
        "matrix_features_remaining":0 if exported and (out/"matrix_stripping_masses.npy").exists() else None,
        "matrix":exported,
        "qc_reasons":[reason for yes,reason in (
            (not controls,"verified_off_tissue_controls_unavailable"),
            (not staged.get("hybrid_supported",True),"verified_hybrid_anchor_support_incomplete"),
            (passed<len(sections),"one_or_more_local_calibrations_failed"),
            (cutoff is None,"no_admissible_snr_cutoff"),
            (not residual_gate,"post_calibration_p90_above_5ppm_or_unavailable"),
            (cutoff is not None and passed==len(sections) and residual_gate and not exported,"no_features_after_matrix_stripping"),
            (True,"uniform_shift_does_not_validate_empirical_fdr")) if yes],
    }
    draw_report(out,rows,target[cutoff][1] if cutoff is not None else None,controls,max_ratio=max_ratio)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
