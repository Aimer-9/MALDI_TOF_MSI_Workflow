"""Audit pre/post alignment of each selected m/z using saved mean profiles."""
import argparse

from msi_workflow.cli import path_arguments, resolve_paths
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
from scipy.signal import find_peaks

from msi_workflow.preprocessing.calibration import align_mass_axes, match_landmarks
from msi_workflow.preprocessing.spectra import robust_noise
from msi_workflow.tables import write_table

PEAKS_PER_PAGE = 5


def read_table(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_alignment(baseline, aligned):
    manifest = read_table(aligned / "manifest.tsv")
    if manifest != read_table(baseline / "manifest.tsv"):
        raise ValueError("Baseline and alignment manifests differ")
    features = read_table(aligned / "features.tsv")
    original = read_table(baseline / "features.tsv")
    fields = ("mz", "half_window_da")
    if [tuple(row[key] for key in fields) for row in features] != [
        tuple(row[key] for key in fields) for row in original
    ]:
        raise ValueError("The two trials used different peak windows")
    mz = np.array([float(row["mz"]) for row in features])
    half = np.array([float(row["half_window_da"]) for row in features])
    selected = np.array([row["selected"] == "True" for row in features])
    acquisitions, profiles, raw_axes = [], {}, {}
    for row in manifest:
        aid = row["acquisition_id"]
        with np.load(aligned / "profiles" / f"{aid}.npz") as data:
            axis, profile = data["mz"], data["mean"]
        acq = SimpleNamespace(id=aid, mass=axis)
        acquisitions.append(acq)
        profiles[aid] = (profile,)
        raw_axes[aid] = axis
    train_idx = np.flatnonzero([row["split"] == "training" for row in manifest])
    raw_strength, raw_residual = match_landmarks(acquisitions, profiles, mz, half, raw_axes)
    saved_models=read_table(aligned/"mass_alignment.tsv")
    strict=bool(saved_models and "pre_rmse_ppm" in saved_models[0])
    corrected, strengths, residuals, models = align_mass_axes(
        acquisitions, profiles, mz, half, raw_axes, raw_strength, raw_residual, train_idx,require_rmse=strict
    )
    for model, saved in zip(models, saved_models):
        values = [float(saved[key]) for key in (
            "audit_p95_before_da", "proposed_audit_p95_after_da", "offset_da", "slope"
        )]
        if (model[0], model[1]) != (saved["acquisition_id"], saved["accepted_model"]) or not np.allclose(
            model[5:9], values, equal_nan=True
        ):
            raise ValueError(f"Could not reproduce model for {saved['acquisition_id']}")
    if len(models) != len(saved_models):
        raise ValueError("Could not reproduce all recorded alignment models")
    for run, residual in ((baseline, raw_residual), (aligned, residuals)):
        saved = read_table(run / "mass_qc.tsv")
        if len(saved) != len(manifest):
            raise ValueError(f"Missing acquisition QC rows in {run}")
        for row, ids, sample in zip(saved, manifest, residual):
            expected = [np.isfinite(sample).sum(), *np.nanpercentile(abs(sample), [50, 95])]
            cols = ("matches", "median_absolute_ppm", "p95_absolute_ppm")
            if ids["acquisition_id"] != row["acquisition_id"] or not np.allclose(
                expected, [float(row[key]) for key in cols], equal_nan=True
            ):
                raise ValueError(f"Could not reproduce saved matching for {row['acquisition_id']}")
    return manifest, profiles, raw_axes, corrected, mz[selected], half[selected]


def nearest_candidates(axis, peaks, mz, half):
    mass = axis[peaks]
    right = np.clip(np.searchsorted(mass, mz), 0, len(peaks) - 1)
    left = np.maximum(right - 1, 0)
    closest = np.where(abs(mass[left] - mz) <= abs(mass[right] - mz), left, right)
    return np.where(abs(mass[closest] - mz) <= half, closest, -1)


def candidate_audit(profile, axes, mz, half):
    noise = robust_noise(profile)
    peaks, props = find_peaks(profile, prominence=2 * noise)
    if len(peaks) == 0:
        return (
            np.full((2, len(mz)), -1, dtype=int),
            np.full((2, len(mz)), np.nan),
            np.full((2, len(mz)), np.nan),
            np.zeros((2, len(mz)), dtype=int),
        )
    strengths = props["prominences"] / noise
    indices, residuals, snr, candidate_counts = [], [], [], []
    for axis in axes:
        closest = nearest_candidates(axis, peaks, mz, half)
        matched = closest >= 0
        indices.append(np.where(matched, peaks[closest], -1))
        residuals.append(np.where(matched, axis[peaks[closest]] - mz, np.nan))
        snr.append(np.where(matched, strengths[closest], np.nan))
        strong=strengths>=5
        strong_mass=axis[peaks[strong]]
        prominence=props["prominences"][strong]
        low=np.searchsorted(strong_mass,mz-half)
        high=np.searchsorted(strong_mass,mz+half,side="right")
        candidate_counts.append(np.array([int(np.count_nonzero(prominence[a:b]>.4*prominence[a:b].max()))
                                          if b>a else 0 for a,b in zip(low,high)]))
    return tuple(np.asarray(x) for x in (indices, residuals, snr, candidate_counts))


def audit(manifest, profiles, raw, corrected, mz, half):
    records = [
        candidate_audit(profiles[aid][0], (raw[aid], corrected[aid]), mz, half)
        for aid in (row["acquisition_id"] for row in manifest)
    ]
    indices, residuals, snr, counts = (np.stack(arr, axis=1) for arr in zip(*records))
    matched = indices >= 0
    switched = matched[0] & matched[1] & (indices[0] != indices[1])
    grid_step = np.median([axis[1] - axis[0] for axis in raw.values()])
    review = []
    for i, (_, width) in enumerate(zip(mz, half)):
        same_apex = matched[0, :, i] & matched[1, :, i] & ~switched[:, i]
        post = residuals[1, :, i]
        pre_p95 = post_p95 = np.nan
        if same_apex.sum() >= 2:
            pre_p95, post_p95 = np.percentile(abs(residuals[:, same_apex, i]), 95, axis=1)
        flags = []
        if not matched[1, :, i].all():
            flags.append("missing_match")
        if np.any(snr[1, :, i] < 5):
            flags.append("weak_match")
        if np.any(counts[1, :, i] > 1):
            flags.append("crowded_window")
        if switched[:, i].any():
            flags.append("different_local_apex")
        if np.any(abs(post) >= .8 * width):
            flags.append("near_window_edge")
        if post_p95 - pre_p95 >= grid_step:
            flags.append("worse_same_apex_residual")
        review.append((flags, pre_p95, post_p95, int(same_apex.sum())))
    return indices, residuals, snr, counts, switched, review, float(grid_step)


def overview(path, mz, half, manifest, residuals, review):
    fig = plt.figure(figsize=(13.5, 9.0), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=(1.0, 1.0, .85))
    axes = [fig.add_subplot(grid[i]) for i in range(3)]
    labels = ["-".join(row["acquisition_id"].split("-")[-2:]) for row in manifest]
    scaled = residuals / half
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#444444")
    for j, (ax, name) in enumerate(zip(axes, ("Native mass axis", "Relative alignment"))):
        image = ax.imshow(scaled[j], cmap=cmap, norm=TwoSlopeNorm(0, -1, 1), aspect="auto",
                          interpolation="nearest", origin="upper")
        ax.set_yticks(np.arange(len(labels)), labels)
        ax.set_title(name, loc="left", fontsize=12, weight="bold")
        indices = np.linspace(0, len(mz)-1, 9, dtype=int)
        ax.set_xticks(indices, [f"{mz[k]:.1f}" for k in indices])
        ax.set_xlabel("Selected features ordered by m/z")
    cb = fig.colorbar(image, ax=axes[:2], shrink=.9, pad=.02)
    cb.set_label("Signed residual / integration half-width")
    altered = [i for i, row in enumerate(review) if row[0]]
    ax = axes[2]
    ax.hist(mz, bins=32, color="#a4b4c0", label="All selected")
    if altered:
        ax.hist(mz[altered], bins=np.histogram_bin_edges(mz, bins=32),
                color="#bd632f", label="Flagged for visual review")
    ax.legend(frameon=False)
    ax.set_xlabel("Reference m/z")
    ax.set_ylabel("Feature count")
    fig.suptitle("MALDI-TOF peak alignment across ten acquisitions\n"
                 "Dark gray marks a missing local match. Review flags are shown in the atlas index.",
                 fontsize=15)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def draw_page(peak_indices, mz, half, manifest, profiles, axes_by_state, matched, review):
    fig, plots = plt.subplots(len(peak_indices), 2, figsize=(13, 11.2), squeeze=False)
    fig.subplots_adjust(left=.08, right=.98, top=.91, bottom=.055, wspace=.17, hspace=.72)
    palette = plt.get_cmap("tab10").colors
    legend = []
    for row, color in zip(manifest, palette):
        label = "-".join(row["acquisition_id"].split("-")[-2:])
        legend.append(Line2D([], [], color=color, linestyle="--" if row["split"] == "holdout" else "-",
                             label=label + (" (holdout)" if row["split"] == "holdout" else "")))
    fig.legend(handles=legend, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(.5, .983))
    for slot, i in enumerate(peak_indices):
        peak, width = mz[i], half[i]
        span = max(.11, 2.6 * width)
        flags = ", ".join(review[i][0]).replace("_", " ")
        for j, (ax, axis_map, title) in enumerate(zip(plots[slot], axes_by_state, ("Native", "Aligned"))):
            for n, row in enumerate(manifest):
                aid = row["acquisition_id"]
                raw_axis, alt_axis = (state[aid] for state in axes_by_state)
                start = min(np.searchsorted(axis, peak-span) for axis in (raw_axis, alt_axis))
                stop = max(np.searchsorted(axis, peak+span, side="right") for axis in (raw_axis, alt_axis))
                trace = profiles[aid][0][start:stop]
                floor = np.min(trace)
                scale = max(np.max(trace)-floor, np.finfo(float).eps)
                line = (trace-floor)/scale
                axis = axis_map[aid]
                ax.plot(axis[start:stop]-peak, line, color=palette[n], lw=.9, alpha=.78,
                        ls="--" if row["split"] == "holdout" else "-")
                pos = matched[j,n,i]
                if pos >= 0:
                    ax.scatter(axis[pos]-peak, (profiles[aid][0][pos]-floor)/scale,
                               color=palette[n], s=12, alpha=.9, zorder=3)
            ax.axvspan(-width, width, color="#f0d6a5", alpha=.45, zorder=-1)
            ax.axvline(0, color="#444444", lw=.7, ls=":")
            ax.set_xlim(-span, span)
            ax.set_ylim(-.045, 1.09)
            ax.tick_params(labelsize=7)
            ax.set_title(f"{i+1:03d}  m/z {peak:.5f}  |  {title}  "
                         f"({int((matched[j,:,i]>=0).sum())}/{len(manifest)} matched)", loc="left", fontsize=9)
            if j == 0:
                ax.set_ylabel("Scaled profile", fontsize=8)
            if slot == len(peak_indices)-1:
                ax.set_xlabel("Offset from reference m/z (Da)", fontsize=8)
            if flags and j == 1:
                ax.text(.99, .98, flags, transform=ax.transAxes, ha="right", va="top",
                        color="#9a4c21", fontsize=7,
                        bbox={"facecolor":"white","edgecolor":"none","alpha":.8,"pad":1})
    return fig


def format_number(value):
    return f"{value:.9g}" if np.isfinite(value) else ""


def audit_adapted(args):
    if args.cache is None:
        raise ValueError("A centroid-adapted peak audit requires --cache")
    from .centroids import cache_events
    from .progressive import blocks
    from collections import defaultdict

    manifest=read_table(args.aligned/"manifest.tsv")
    features=read_table(args.aligned/"features.tsv")
    masses=np.array([float(r["mz"]) for r in features])
    args.out.mkdir(parents=True,exist_ok=False)
    detail=[]
    evidence=defaultdict(list)
    with PdfPages(args.out/"peak_alignment_atlas.pdf") as pdf:
        by_sample={}
        for row in manifest:
            aid=row["acquisition_id"]
            ev,meta=cache_events(args.cache,aid)
            found=defaultdict(list)
            for block in blocks(ev):
                observed=block["mz"]
                where=np.searchsorted(masses,observed)
                r=where.clip(0,len(masses)-1)
                l=(where-1).clip(0,len(masses)-1)
                match=np.where(abs(observed-masses[l])<abs(observed-masses[r]),l,r)
                error=(observed-masses[match])*1e6/masses[match]
                take=(abs(error)<=50)&(block["snr"]>=5)
                for feat in np.unique(match[take]):
                    use=take&(match==feat)
                    found[feat].append(np.column_stack((error[use],block["snr"][use])))
            by_sample[aid]=found
        for start in range(0,len(masses),PEAKS_PER_PAGE):
            fig,axs=plt.subplots(PEAKS_PER_PAGE,1,figsize=(10,6),layout="constrained")
            for i,ax in enumerate(axs,start):
                if i>=len(masses):
                    ax.axis("off")
                    continue
                for row in manifest:
                    aid=row["acquisition_id"]
                    segments=by_sample[aid].get(i,())
                    obs=np.concatenate(segments) if segments else np.empty((0,2))
                    count=len(obs)
                    ppm=float(np.median(obs[:,0])) if count else np.nan
                    snr=float(np.median(obs[:,1])) if count else np.nan
                    if count:
                        ax.hist(obs[:,0],bins=np.linspace(-50,50,41),histtype="step",lw=.7)
                        evidence[i].append((ppm,snr))
                    detail.append((i+1,masses[i],aid,row["split"],masses[i]*(1+ppm*1e-6),"",ppm,"",snr,"",count,"",False))
                ax.axvline(0,c="#636b73",lw=.6)
                ax.set(xlim=(-50,50),title=f"m/z {masses[i]:.6f} · raw centroid residuals",xlabel="ppm")
            pdf.savefig(fig)
            plt.close(fig)
    write_table(args.out/"acquisition_peak_audit.tsv",
                ("feature","reference_mz","acquisition_id","split","raw_apex_mz","aligned_apex_mz",
                 "raw_residual_ppm","aligned_residual_ppm","raw_peak_snr","aligned_peak_snr",
                 "raw_candidates_snr5","aligned_candidates_snr5","different_local_apex"),detail)
    rows=[]
    for i,mass in enumerate(masses):
        vals=np.array(evidence[i])
        ppm=float(np.median(vals[:,0])) if len(vals) else np.nan
        flags="warn_drift" if np.isfinite(ppm) and abs(ppm)>5 else ("exclude" if not len(vals) else "")
        rows.append((i+1,mass,i//PEAKS_PER_PAGE+1,flags,ppm,"pass" if not flags else flags))
    write_table(args.out/"peak_index.tsv",("feature","reference_mz","atlas_page","review_flags","median_residual_ppm","qc_flag"),rows)
    (args.out/"summary.json").write_text(json.dumps({"source":"raw_centroid_residuals",
             "median_native_grid_step_da":meta["native_grid_step_da"]},indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    fields={'baseline': '--baseline', 'aligned': '--aligned', 'out': '--out'}
    path_arguments(parser,fields)
    parser.add_argument("--cache",type=Path)
    args = resolve_paths(parser,parser.parse_args(argv),fields)
    summary=json.loads((args.aligned/"summary.json").read_text())
    if summary.get("source")=="centroid_adapter":
        audit_adapted(args)
        return
    manifest,profiles,raw,corrected,mz,_=load_alignment(args.baseline,args.aligned)
    half=mz*50e-6
    indices, residuals, snr, counts, switched, review, grid_step = audit(
        manifest, profiles, raw, corrected, mz, half
    )
    args.out.mkdir(parents=True, exist_ok=False)
    root = args.out
    flag_counts = {}
    for flags, *_ in review:
        for flag in flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1
    header = (
        "feature","reference_mz","atlas_page","half_window_da","raw_matches","aligned_matches",
        "same_apex_pairs","raw_same_apex_p95_da","aligned_same_apex_p95_da","review_flags","feature_id","mz_center","qc_flag","median_residual_ppm","iqr_residual_ppm",
        "median_local_snr","competing_apex_rate"
    )
    write_table(root / "peak_index.tsv", header, [
        (i+1,f"{peak:.9f}",1+i//PEAKS_PER_PAGE,f"{half[i]:.9f}",
         int((indices[0,:,i]>=0).sum()),int((indices[1,:,i]>=0).sum()),
         n,format_number(before),format_number(after),";".join(flags),f"feature_{i+1}",peak,
         "warn_competing_apex" if "crowded_window" in flags else ("warn_drift" if flags else "pass"),
         format_number(float(np.nanmedian(residuals[1,:,i]))*1e6/peak) if np.isfinite(residuals[1,:,i]).any() else "",
         format_number(float(np.diff(np.nanpercentile(residuals[1,:,i],[25,75]))[0])*1e6/peak)
         if np.isfinite(residuals[1,:,i]).any() else "",
         format_number(float(np.nanmedian(snr[1,:,i]))) if np.isfinite(snr[1,:,i]).any() else "",
         float(np.mean(counts[1,:,i]>1)))
        for i,(peak,(flags,before,after,n)) in enumerate(zip(mz,review))
    ])
    write_table(root / "acquisition_peak_audit.tsv", (
        "feature","reference_mz","acquisition_id","split",
        "raw_apex_mz","aligned_apex_mz","raw_residual_ppm","aligned_residual_ppm",
        "raw_peak_snr","aligned_peak_snr","raw_candidates_snr5","aligned_candidates_snr5",
        "different_local_apex"
    ), [
        (i+1,f"{peak:.9f}",row["acquisition_id"],row["split"],
         *[format_number(peak+v) for v in residuals[:,a,i]],
         *[format_number(1e6*v/peak) for v in residuals[:,a,i]],
         *[format_number(v) for v in snr[:,a,i]],*counts[:,a,i],bool(switched[a,i]))
        for i,peak in enumerate(mz) for a,row in enumerate(manifest)
    ])
    overview(root / "alignment_overview.png", mz, half, manifest, residuals, review)
    with PdfPages(root / "peak_alignment_atlas.pdf") as pdf:
        for start in range(0,len(mz),PEAKS_PER_PAGE):
            fig = draw_page(
                range(start,min(start+PEAKS_PER_PAGE,len(mz))), mz, half, manifest, profiles,
                (raw, corrected), indices, review,
            )
            pdf.savefig(fig)
            plt.close(fig)
            if start % 100 == 0:
                print(f"Rendered atlas through feature {min(start+PEAKS_PER_PAGE,len(mz))}", flush=True)
    raw_all = np.all(indices[0] >= 0, axis=0)
    aligned_all = np.all(indices[1] >= 0, axis=0)
    summary = {
        "features": len(mz),
        "acquisitions": len(manifest),
        "raw_matches": int((indices[0] >= 0).sum()),
        "aligned_matches": int((indices[1] >= 0).sum()),
        "raw_all_acquisitions": int(raw_all.sum()),
        "aligned_all_acquisitions": int(aligned_all.sum()),
        "aligned_all_acquisitions_snr5": int((aligned_all & np.all(snr[1]>=5,axis=0)).sum()),
        "flagged_features": sum(bool(row[0]) for row in review),
        "flag_counts": flag_counts,
        "median_native_grid_step_da": grid_step,
        "atlas_pages": (len(mz)+PEAKS_PER_PAGE-1)//PEAKS_PER_PAGE,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
