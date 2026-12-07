"""Anchor-guided alignment, progressive SNR binning, and sparse MSI export."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.sparse import csr_matrix, save_npz

from msi_workflow.preprocessing.rapiflex import Acquisition
from ..tables import write_table
from .anchors import Calibration, fit_calibrations, nearest_index
from .centroids import load_centroids


THRESHOLDS = np.array([20, 15, 12, 10, 8, 6, 5, 4, 3, 2.5, 2.])
LOG_STEP_PPM = 2.5
CHUNK = 600_000
MATCHED = np.dtype([("pixel","<i4"), ("bin","<i4"), ("stage","u1"),
                    ("error","<f4"), ("height","<f4")])


def stage_index(snr):
    return len(THRESHOLDS) - np.searchsorted(THRESHOLDS[::-1], snr, side="right")


def blocks(events):
    for start in range(0, len(events), CHUNK):
        yield events[start:start + CHUNK]


def histogram_geometry(acquisitions):
    low = min(a.mass[0] for a in acquisitions) - .2
    high = max(a.mass[-1] for a in acquisitions) + .2
    log_min = np.log(low)
    scale = 1e6/LOG_STEP_PPM
    width = int((np.log(high) - log_min)*scale) + 2
    return log_min, scale, width


def section_histogram(events, model, geometry):
    log_min, scale, width = geometry
    hist = np.zeros((len(THRESHOLDS),width), dtype=np.int32)
    for chunk in blocks(events):
        mass = model.corrected(chunk["mz"], chunk["pixel"])
        ticks = np.rint((np.log(mass) - log_min)*scale).astype(int)
        levels = stage_index(chunk["snr"])
        np.add.at(hist, (levels,ticks), 1)
    return hist


def find_bins(hist, geometry, anchors, min_pixels, tolerance):
    # Peaks discovered at higher SNR retain their centers as lower-SNR data arrive.
    log_min, scale, width = geometry
    proposals, first = [], []
    # Disjoint search windows make the sweep invariant to future bins.
    spacing = int(np.ceil(2 * tolerance / LOG_STEP_PPM)) + 2
    accumulated = np.zeros(width, dtype=np.int64)
    for step, values in enumerate(hist):
        accumulated += values
        smooth = gaussian_filter1d(accumulated.astype(float), 1.25)
        broad = gaussian_filter1d(smooth, max(5, spacing))
        prominence = np.maximum(max(1., .025*min_pixels), .15*broad)
        peaks, _ = find_peaks(smooth, distance=spacing, height=max(2., .08*min_pixels),
                              prominence=prominence)
        search = list(peaks)
        if step == 0:
            anchor_ticks = np.rint((np.log(anchors)-log_min)*scale).astype(int)
            search.extend(int(p) for p in anchor_ticks if smooth[p] > 0)
        for p in sorted(set(search), key=lambda i: (-smooth[i], i)):
            idx = bisect_left(proposals,p)
            if ((idx and p-proposals[idx-1]<spacing)
                    or (idx<len(proposals) and proposals[idx]-p<spacing)):
                continue
            proposals.insert(idx,int(p))
            first.insert(idx,step)
    centers = np.exp(log_min + np.array(proposals)/scale)
    if not centers.size:
        raise ValueError("No reproducible centroid histogram modes found")
    return centers, np.array(first)


def match_section(events, model, centers, tolerance):
    grouped = []
    start = 0
    while start < len(events):
        stop = min(start + CHUNK, len(events))
        if stop < len(events):
            # Keep each pixel within one chunk, including its possible duplicate centroids.
            boundary = events["pixel"][stop - 1]
            stop += np.searchsorted(events["pixel"][stop:stop+100_000], boundary, side="right")
        chunk = events[start:stop]
        start = stop
        observed = model.corrected(chunk["mz"], chunk["pixel"])
        match = nearest_index(centers, observed)
        ppm = (observed - centers[match]) / centers[match] * 1e6
        keep = abs(ppm) <= tolerance
        data = np.empty(int(keep.sum()), dtype=MATCHED)
        data["pixel"] = chunk["pixel"][keep]
        data["bin"] = match[keep]
        data["stage"] = stage_index(chunk["snr"][keep])
        data["error"] = abs(ppm[keep])
        data["height"] = chunk["height"][keep]
        if len(data):
            key = data["pixel"].astype(np.int64)*len(centers)+data["bin"]
            order = np.lexsort((data["error"],-chunk["snr"][keep],key))
            distinct = np.r_[True, np.diff(key[order]) != 0]
            grouped.append(data[order[distinct]])
    return np.concatenate(grouped) if grouped else np.empty(0,dtype=MATCHED)


def neighbours(acquisition):
    xy = np.c_[acquisition.x, acquisition.y]
    local = xy - xy.min(0) + 1
    width, height = local.max(0) + 2
    pixels = np.full((height, width),-1,dtype=int)
    x,y = local.T
    pixels[y,x] = np.arange(len(x))
    halves = ((1,0),(1,-1),(0,-1),(-1,-1))
    forward = np.stack([pixels[y+dy,x+dx] for dx,dy in halves])
    backward = np.stack([pixels[y-dy,x-dx] for dx,dy in halves])
    degree = (forward >= 0).sum(0)+(backward >= 0).sum(0)
    return forward, degree


def section_counts(events, acq, width, mass_gate):
    n = len(THRESHOLDS)
    shape = (n,width)
    stages = events["stage"].astype(int)
    bins = events["bin"].astype(int)
    packed = stages*width+bins
    count = np.bincount(packed,minlength=n*width).reshape(shape)
    near = np.bincount(packed[events["error"] < mass_gate],minlength=n*width).reshape(shape)
    forward, degree = neighbours(acq)
    denom = np.bincount(packed,weights=degree[events["pixel"]],minlength=n*width).reshape(shape)
    nodal = np.zeros(shape,dtype=np.int64)
    if not len(events):
        return count, near, nodal, denom
    # Store one byte per potential pixel/bin in the working section. A missing
    # event uses a sentinel outside the SNR sweep. The exported matrix is sparse.
    arrival = np.full((len(acq.x),width),len(THRESHOLDS),dtype=np.uint8)
    arrival[events["pixel"],bins] = stages
    for start in range(0,len(events),CHUNK):
        segment = slice(start,start+CHUNK)
        j = events["pixel"][segment]
        local_bins = bins[segment]
        for next_pixel in forward:
            adjacent = next_pixel[j]
            use = np.flatnonzero(adjacent >= 0)
            other_stage = arrival[adjacent[use],local_bins[use]]
            valid = other_stage < n
            keep = use[valid]
            last_stage = np.maximum(stages[segment][keep],other_stage[valid])
            pair_counts = np.bincount(last_stage*width+local_bins[keep],minlength=n*width)
            nodal += 2*pair_counts.reshape(shape)
    return tuple(np.cumsum(a, axis=0) for a in (count,near,nodal,denom))


@dataclass
class Sweep:
    rows: list
    included: list
    selected: int | None


def errors_for(matches, stage, mask):
    if not mask.any():
        return np.nan, np.nan
    result = [e["error"][(e["stage"] <= stage)&mask[e["bin"]]] for e in matches]
    joined = np.concatenate(result)
    return tuple(np.percentile(joined,(50,90))) if len(joined) else (np.nan,np.nan)


def residual_histograms(matches, width, ppm_gate, assignment_ppm):
    # Bounded 0.05 ppm precision at the default gate. The bin upper edge
    # provides a conservative percentile for selecting a threshold.
    step = ppm_gate / 200
    n = round(assignment_ppm / step) + 2
    hist = np.zeros((len(THRESHOLDS),width,n),dtype=np.uint32)
    for sample in matches:
        for batch in blocks(sample):
            bucket = np.floor(batch["error"]/step).astype(int)
            bucket = np.minimum(bucket,n-1)
            np.add.at(hist,(batch["stage"],batch["bin"],bucket),1)
    for i in range(1,len(hist)):
        hist[i] += hist[i-1]
    return hist,step


def histogram_percentiles(hist, step, mask):
    cumulative = np.cumsum(hist[mask].sum(0))
    if not cumulative[-1]:
        return np.nan,np.nan
    indices = np.searchsorted(cumulative,1+np.ceil(np.array([.5,.9])*(cumulative[-1]-1)))
    return tuple((indices+1)*step)


def sweep(residuals, statistics, acquisitions, first, *, min_pixels, min_sections,
          ppm_gate, sharp_drop, strict):
    hist, precision = residuals
    counts, close, neighbors, opportunities = (np.stack(a) for a in zip(*statistics))
    total = counts.sum(axis=0)
    close = close.sum(axis=0)
    neighbors = neighbors.sum(axis=0)
    opportunities = opportunities.sum(axis=0)
    per_section = np.array([max(3, ceil(.002*len(a.x))) for a in acquisitions])
    seen = (counts >= per_section[:, None, None]).sum(axis=0)
    rows, masks = [], []
    prior = np.zeros(len(first), dtype=bool)
    sharing_peak = neighbor_peak = 0.
    sustained = True
    selected = None
    for level, snr in enumerate(THRESHOLDS):
        mask = ((first <= level) & (total[level] >= min_pixels) & (seen[level] >= min_sections))
        if strict:
            # Use the higher order statistic as a conservative test of p90.
            needed = np.ceil(.9*np.maximum(total[level]-1,0)).astype(np.int64)+1
            mask &= close[level] >= needed
        masks.append(mask)
        new = mask & ~prior
        lost = prior & ~mask
        sharing = float(np.mean(seen[level,mask] >= ceil(.8*len(acquisitions)))) if np.any(mask) else np.nan
        ratios = np.divide(neighbors[level,mask],opportunities[level,mask],
                           out=np.zeros(int(mask.sum())),where=opportunities[level,mask]>0)
        spatial = float(np.mean(ratios)) if len(ratios) else np.nan
        mass_med, mass_p90 = histogram_percentiles(hist[level],precision,new)
        full_med, full_p90 = histogram_percentiles(hist[level],precision,mask)
        drop = bool(np.any(mask) and (sharing_peak-sharing > sharp_drop or neighbor_peak-spatial > sharp_drop))
        if drop:
            sustained = False
        if np.any(mask):
            sharing_peak = max(sharing_peak,sharing)
            neighbor_peak = max(neighbor_peak,spatial)
        mass_ok = (int(new.sum()) == 0 or mass_p90 < ppm_gate) and full_p90 < ppm_gate
        eligible = bool(np.any(mask) and sustained and mass_ok)
        if eligible:
            selected = level
        rows.append((snr,int(mask.sum()),int(new.sum()),int(lost.sum()),sharing,spatial,
                     mass_med,mass_p90,full_med,full_p90,drop,mass_ok,eligible))
        prior = mask
    return Sweep(rows,masks,selected)


def draw_curves(output, full, screened, which, ppm_gate):
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 8.7), layout="constrained", sharex=True)
    x = np.arange(len(THRESHOLDS))
    for sweep_result, label, alpha, style in ((full, "All supported bins", .48, "--"),
                                               (screened, "Bins passing the within-bin p90 check", 1., "-")):
        values = np.array(sweep_result.rows, dtype=float)
        axes[0].plot(x,values[:,4],style,marker="o",color="#23798c",alpha=alpha,
                     label=f"Shared across ≥80% of sections · {label}")
        axes[0].plot(x,values[:,5],style,marker="s",color="#ab5b30",alpha=alpha,
                     label=f"8-neighbor co-detection · {label}")
        for col, name, color in ((6,"Median","#468845"),(7,"90th percentile","#933e79")):
            axes[1].plot(x,values[:,col],style,marker="o",color=color,alpha=alpha,
                         label=f"{name} · {label}")
        axes[2].plot(x,values[:,2]-values[:,3],style,marker="o",
                     color="#50639a",alpha=alpha,label=label)
    axes[0].set_ylim(-.02,1.02)
    axes[0].set_title("A. Sharing and spatial reproducibility")
    axes[0].set_ylabel("Fraction")
    axes[1].set_title("B. Absolute centroid residuals in newly admitted bins")
    axes[1].set_ylabel("ppm")
    axes[1].axhline(ppm_gate, color="black",lw=.7,ls=":",label=f"{ppm_gate:g} ppm target")
    axes[2].set_title("C. Change in valid bin count per step")
    axes[2].set_ylabel("Δ bins")
    axes[2].axhline(0,color="#444444",linewidth=.7)
    axes[2].set_xlabel("Pixel centroid SNR threshold")
    axes[2].set_xticks(x,[f"{v:g}" for v in THRESHOLDS])
    for ax in axes:
        ax.legend(frameon=False,fontsize=7)
        ax.grid(axis="y",alpha=.16)
        if which is not None:
            ax.axvline(which,color="#444444",linestyle=":",linewidth=.8)
    fig.savefig(output/"snr_sweep.png",dpi=160)
    fig.savefig(output/"snr_sweep.pdf")
    plt.close(fig)


def export_matrix(output, acquisitions, matches, centers, selected, stage):
    remap = np.full(len(centers),-1,dtype=np.int32)
    remap[selected] = np.arange(selected.sum())
    heights, rows, cols = [], [], []
    n_pixels = sum(len(a.x) for a in acquisitions)
    pointers = np.r_[0, np.cumsum([len(a.x) for a in acquisitions])]
    sections = np.zeros(int(selected.sum()),dtype=int)
    n_observations = np.zeros(int(selected.sum()),dtype=int)
    for e,a,offset in zip(matches,acquisitions,pointers[:-1]):
        keep = (e["stage"]<=stage)&selected[e["bin"]]
        heights.append(e["height"][keep])
        rows.append(e["pixel"][keep]+offset)
        columns = remap[e["bin"][keep]]
        cols.append(columns)
        counts = np.bincount(columns,minlength=int(selected.sum()))
        sections += counts >= max(3,ceil(.002*len(a.x)))
        n_observations += counts
    data = csr_matrix((np.concatenate(heights), (np.concatenate(rows),np.concatenate(cols))),
                      shape=(n_pixels, int(selected.sum())),dtype=np.float32)
    if data.nnz != int(n_observations.sum()):
        raise ValueError("Sparse matrix assembly changed the unique pixel-bin event count")
    save_npz(output/"aligned_matrix.npz",data)
    write_table(output/"pixels.tsv",("row","acquisition","pixel_index","x","y","scan_order"),
                ((int(start)+i,a.id,i,x,y,order) for a,start in zip(acquisitions,pointers[:-1])
                 for i,(x,y,order) in enumerate(zip(a.x,a.y,a.scan_order))))
    write_table(output/"features.tsv",("column","mz","sections_detected","pixels_detected","threshold_snr"),
                ((i,mz,sections[i],n_observations[i],THRESHOLDS[stage])
                 for i,mz in enumerate(centers[selected])))
    return data.shape, data.nnz


def export_sweeps(output, full, screened, centers, first, statistics):
    write_table(output/"snr_sweep.tsv", (
        "track","snr","valid_bins","new_bins","lost_bins","cross_section_sharing",
        "neighborhood_codetection","new_median_absolute_ppm","new_p90_absolute_ppm",
        "all_median_absolute_ppm","all_p90_absolute_ppm","sharp_drop","ppm_gate_passed","eligible",
        "net_valid_bin_gain",
    ), [(name,*row,row[2]-row[3]) for name,result in (("all_supported",full),("bin_p90_screened",screened))
        for row in result.rows])
    total = np.stack([stat[0] for stat in statistics]).sum(axis=0)
    write_table(output/"bin_candidates.tsv",
                ("bin","mz","first_proposed_snr","pixels_at_snr_2","supported_at_snr_2",
                 "mass_screened_at_snr_2"),
                ((i,mz,THRESHOLDS[first[i]],total[-1,i],full.included[-1][i],screened.included[-1][i])
                 for i,mz in enumerate(centers)))


def read_calibration(output, acq):
    with np.load(output/"calibration"/f"{acq.id}.npz") as data:
        return Calibration(float(data["mass_center"]),float(data["mass_scale"]),
                           tuple(data["mass_bounds"]),data["section"],data["tile"],
                           data["tile_yx_by_pixel"],str(data["model"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("centroids",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--target-ppm",type=float,default=10.)
    parser.add_argument("--assign-ppm",type=float,default=25.)
    parser.add_argument("--isolation-ppm",type=float,default=25.)
    parser.add_argument("--tile-size",type=int,default=24,help="Spatial drift tile side in MSI pixels")
    parser.add_argument("--min-bin-pixels",type=int,default=40)
    parser.add_argument("--min-sections",type=int,default=2)
    parser.add_argument("--sharp-drop",type=float,default=.08,help="Maximum drop in either A curve, as a fraction")
    parser.add_argument("--stage",choices=("all","calibrate","histogram","bins","match","finish"),default="all")
    parser.add_argument("--samples",nargs="+",help="Exact IDs to process in histogram or match stages")
    args=parser.parse_args(argv)
    if not 0<args.target_ppm<args.assign_ppm or args.isolation_ppm<=0 or not 0<args.sharp_drop<1:
        parser.error("Require 0 < target ppm < assignment ppm, positive isolation ppm and 0 < sharp drop < 1")
    if args.min_bin_pixels<1 or args.tile_size<4:
        parser.error("Require positive pixel support and tile size ≥4")
    acquisitions=[Acquisition(p) for p in sorted(args.raw.glob("*.dat"))]
    if len(acquisitions)<3 or not 1<=args.min_sections<=len(acquisitions):
        parser.error("Require at least three acquisitions and a feasible minimum section count")
    if args.samples and args.stage not in ("histogram","match"):
        parser.error("--samples applies to histogram or match")
    phase_config = {key:(str(val.resolve()) if isinstance(val,Path) else val)
                    for key,val in vars(args).items() if key not in ("stage","samples","out")}
    phase_config["acquisitions"] = [acq.id for acq in acquisitions]
    output = args.out
    manifest = output/"stages.json"
    if args.stage in ("all","calibrate"):
        event_data = [load_centroids(args.centroids,acq) for acq in acquisitions]
        if any(not len(e) for e in event_data):
            raise ValueError("One or more sections contain no centroid events")
        output.mkdir(parents=True,exist_ok=False)
        _, calibration, anchors = fit_calibrations(
            acquisitions,event_data,args.isolation_ppm,args.tile_size,output
        )
        np.save(output/"anchors.npy", anchors)
        (output/"histograms").mkdir()
        (output/"assignments").mkdir()
        manifest.write_text(json.dumps(phase_config,indent=2)+"\n")
        print(f"Learned {len(anchors)} anchors from {sum(len(e) for e in event_data):,} pixel centroids",flush=True)
    elif json.loads(manifest.read_text()) != phase_config:
        parser.error("Arguments must match the calibration run")
    if args.stage=="calibrate":
        return

    anchors = np.load(output/"anchors.npy")
    geometry = histogram_geometry(acquisitions)
    selected = [a for a in acquisitions if not args.samples or a.id in args.samples]
    if args.samples and {a.id for a in selected} != set(args.samples):
        parser.error("One or more requested acquisitions are absent")

    if args.stage in ("all","histogram"):
        for acq in selected:
            histogram = section_histogram(load_centroids(args.centroids,acq),read_calibration(output,acq),geometry)
            np.save(output/"histograms"/f"{acq.id}.npy",histogram)
            print(f"{acq.id}: histogram ready",flush=True)
    if args.stage=="histogram":
        return

    if args.stage in ("all","bins"):
        hist = np.zeros((len(THRESHOLDS),geometry[-1]),dtype=np.int64)
        for acq in acquisitions:
            hist += np.load(output/"histograms"/f"{acq.id}.npy")
        centers, first = find_bins(hist,geometry,anchors,args.min_bin_pixels,args.assign_ppm)
        np.savez(output/"proposed_bins.npz",centers=centers,first=first)
        print(f"Proposed {len(centers):,} non-overlapping bin windows",flush=True)
    if args.stage=="bins":
        return

    with np.load(output/"proposed_bins.npz") as data:
        centers, first = data["centers"], data["first"]
    if args.stage in ("all","match"):
        for acq in selected:
            matched = match_section(load_centroids(args.centroids,acq),read_calibration(output,acq),
                                    centers,args.assign_ppm)
            counts = section_counts(matched,acq,len(centers),args.target_ppm)
            np.save(output/"assignments"/f"{acq.id}.npy",matched)
            np.save(output/"assignments"/f"{acq.id}.counts.npy",np.stack(counts))
            print(f"{acq.id}: {len(matched):,} pixel/bin assignments",flush=True)
    if args.stage=="match":
        return

    matches = [np.load(output/"assignments"/f"{acq.id}.npy",mmap_mode="r") for acq in acquisitions]
    counts = [np.load(output/"assignments"/f"{acq.id}.counts.npy") for acq in acquisitions]
    event_count = sum(len(load_centroids(args.centroids,a)) for a in acquisitions)
    model_names = [read_calibration(output,acq).model for acq in acquisitions]
    kwargs=dict(min_pixels=args.min_bin_pixels,min_sections=args.min_sections,ppm_gate=args.target_ppm,
                sharp_drop=args.sharp_drop)
    print("Summarizing spatial support and centroid residuals across all thresholds",flush=True)
    residuals=residual_histograms(matches,len(centers),args.target_ppm,args.assign_ppm)
    full=sweep(residuals,counts,acquisitions,first,strict=False,**kwargs)
    strict=sweep(residuals,counts,acquisitions,first,strict=True,**kwargs)
    track = "all_supported" if full.selected is not None else "bin_p90_screened"
    choice = full if full.selected is not None else strict
    stage = choice.selected
    export_sweeps(args.out,full,strict,centers,first,counts)
    draw_curves(args.out,full,strict,stage,args.target_ppm)
    summary={
        "acquisitions":len(acquisitions),"pixels":sum(len(a.x) for a in acquisitions),
        "centroids_snr2":event_count,"isolated_anchor_ppm":args.isolation_ppm,"anchors":len(anchors),
        "sections_with_section_correction":model_names.count("section"),
        "sections_with_spatial_correction":model_names.count("section_tile"),
        "absolute_mass_verified":False,"target_relative_ppm":args.target_ppm,"assignment_ppm":args.assign_ppm,
        "sharp_drop_fraction":args.sharp_drop,
        "all_supported_curve_selected_snr":None if full.selected is None else float(THRESHOLDS[full.selected]),
        "selected_track":track if stage is not None else None,
        "selected_snr":None if stage is None else float(THRESHOLDS[stage]),
        "matrix_status":"no_threshold_passed",
    }
    if stage is not None:
        shape, nnz=export_matrix(args.out,acquisitions,matches,centers,choice.included[stage],stage)
        _, exact_p90=errors_for(matches,stage,choice.included[stage])
        if exact_p90>=args.target_ppm:
            raise ValueError("Exported matrix failed the exact relative p90 check")
        shared = int(round(choice.rows[stage][1]*choice.rows[stage][4]))
        summary.update(matrix_shape=list(shape),matrix_nonzeros=int(nnz),
                       final_centroid_p90_absolute_ppm=float(exact_p90),
                       cross_section_sharing=float(choice.rows[stage][4]),
                       spatial_codetection=float(choice.rows[stage][5]),
                       bins_detected_in_at_least_80pct_of_sections=shared,
                       matrix_status="shared_bins_retained" if shared else "diagnostic_only_no_shared_bins")
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
