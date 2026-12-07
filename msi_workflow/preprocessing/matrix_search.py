"""Audit candidate MALDI matrix ions against cached Bruker pixel centroids."""
import argparse
import csv
import hashlib
import json
from types import SimpleNamespace
from collections import defaultdict
from math import ceil
from pathlib import Path

import numpy as np

from msi_workflow.preprocessing.rapiflex import Acquisition
from ..tables import write_table
from ..cli import path_arguments, resolve_paths
from .centroids import cache_events, cached_pixels, load_centroids
from .adaptive.matrix_db import matrix_ion
from .progressive import blocks, read_calibration


CATALOG = Path(__file__).resolve().parents[2] / "references" / "matrix_ions.csv"
EVIDENCE = {"published_calibrant", "published_ion", "theoretical"}
MODES = ("negative", "positive")
HIT = np.dtype([("pixel", "i4"), ("ppm", "f8"), ("snr", "f4"), ("height", "f4")])
DETAIL = ("section", "axis", "matrix_type", "polarity", "ion_name", "theoretical_mz",
          "evidence", "in_range", "pixels", "wide_pixels", "tight_pixels", "strong_tight_pixels",
          "section_support_pixels", "wide_median_ppm", "wide_p90_abs_ppm", "wide_median_snr",
          "tight_median_ppm", "tight_p90_abs_ppm", "tight_median_snr")


def candidates(path, matrix, polarity):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream,delimiter="\t" if path.suffix==".tsv" else ",") if r["matrix_type"].casefold() == matrix.casefold()
                and (polarity == "both" or r["polarity"] == polarity)]
    if not rows:
        raise ValueError(f"No catalog entries for {matrix} in {polarity} mode")
    seen = set()
    for row in rows:
        mass = float(row["theoretical_mz"])
        key = row["polarity"], mass
        if (not np.isfinite(mass) or mass <= 0 or key in seen
                or row["polarity"] not in MODES or row["evidence"] not in EVIDENCE
                or not row["ion_name"]):
            raise ValueError(f"Invalid or duplicate candidate: {row}")
        row["theoretical_mz"] = mass
        seen.add(key)
    expanded=[]
    for row in rows:
        mode=row["polarity"]
        ion=matrix_ion(row["ion_name"],row["theoretical_mz"],mode,True,row.get("formula",""),
                       int(row.get("charge") or (1 if mode=="positive" else -1)))
        for label,mass in (("M0",ion.theoretical_mz),("M1",ion.theoretical_m1_mz),("Cl37",ion.chlorine_37_mz)):
            if mass is not None:
                expanded.append({**row,"theoretical_mz":mass,"isotope_order":label,
                                 "ion_name":row["ion_name"] if label=="M0" else f'{row["ion_name"]} {label}'})
    return sorted(expanded,key=lambda r:(r["polarity"],r["theoretical_mz"]))


def correction_bound(model):
    if model is None or model.model == "identity":
        return 0.
    # The guide clips its mass predictor, and interpolates tile coefficients linearly.
    u = max(abs((np.asarray(model.bounds) - model.center) / model.scale))
    bound = np.polynomial.polynomial.polyval(u, abs(model.section))
    if model.model == "section_tile":
        bound += np.max(abs(model.tile[..., 0])) + u * np.max(abs(model.tile[..., 1]))
    return bound


def pixel_hits(hits, tolerance, min_snr):
    hits = hits[(abs(hits["ppm"]) <= tolerance) & (hits["snr"] >= min_snr)]
    # Use one centroid per pixel and window. Higher SNR wins, then nearer mass.
    order = np.lexsort((abs(hits["ppm"]), -hits["snr"], hits["pixel"]))
    hits = hits[order]
    return hits[np.r_[True, np.diff(hits["pixel"]) != 0]] if len(hits) else hits


def scan(events, references, model, wide, snr, isolation):
    masses = sorted(set(references))
    if not masses:
        return {}
    extension = correction_bound(model) + masses[-1] * wide / 1e6
    # Cheap integer mass prefilter before evaluating the guide or exact search windows.
    bins = np.zeros(int(masses[-1] + extension) + 1, dtype=bool)
    for mass in masses:
        bins[max(0, int(mass - extension)):int(mass + extension) + 1] = True
    hits = defaultdict(list)
    for block in blocks(events):
        mass_bins = block["mz"].astype(np.int32)
        keep = (mass_bins >= 0) & (mass_bins < len(bins))
        keep[keep] = bins[mass_bins[keep]]
        subset = block[keep & (block["snr"] >= snr) & (block["nearest_ppm"] > isolation)]
        if not len(subset):
            continue
        axes = {"raw": subset["mz"]}
        if model is not None:
            axes["guide"] = model.corrected(subset["mz"], subset["pixel"])
        for axis, observed in axes.items():
            order = observed.argsort()
            ordered = observed[order]
            for mass in masses:
                delta = mass * wide / 1e6
                start = np.searchsorted(ordered, mass - delta)
                stop = np.searchsorted(ordered, mass + delta, side="right")
                if start == stop:
                    continue
                matched = subset[order[start:stop]]
                detail = np.empty(len(matched), dtype=HIT)
                detail["ppm"] = (ordered[start:stop] - mass) / mass * 1e6
                detail["pixel"], detail["snr"], detail["height"] = (
                    matched["pixel"], matched["snr"], matched["height"])
                hits[axis, mass].append(detail)
    return {key: np.concatenate(parts) for key, parts in hits.items()}


def metrics(hits):
    if not len(hits):
        return "", "", ""
    return float(np.median(hits["ppm"])), float(np.quantile(abs(hits["ppm"]), .9)), float(np.median(hits["snr"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    fields={"raw":"--raw","centroids":"--cache","out":"--out"}
    argv=None if argv is None else list(argv)
    # Named cache-only mode is unambiguous, while the old three path form still works.
    path_arguments(parser,fields)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--matrix-type", required=True)
    parser.add_argument("--polarity", choices=(*MODES, "both"), required=True,
                        help="Use both to audit separate mass hypotheses when polarity is unconfirmed")
    parser.add_argument("--guide-run", type=Path, help="Optional existing progressive alignment run")
    parser.add_argument("--tight-ppm", type=float, default=20.)
    parser.add_argument("--wide-ppm", type=float, default=100.)
    parser.add_argument("--min-snr", type=float, default=5.)
    parser.add_argument("--strong-snr", type=float, default=20.)
    parser.add_argument("--isolation-ppm", type=float, default=25.)
    args=resolve_paths(parser,parser.parse_args(argv),fields,optional=("raw",))
    thresholds = [args.tight_ppm, args.wide_ppm, args.min_snr, args.strong_snr, args.isolation_ppm]
    if (not np.isfinite(thresholds).all() or not 0 < args.tight_ppm <= args.wide_ppm < 10000
            or not 2 <= args.min_snr <= args.strong_snr or args.isolation_ppm < 0):
        parser.error("Invalid mass, SNR or isolation thresholds")
    try:
        ions = candidates(args.catalog, args.matrix_type, args.polarity)
    except ValueError as error:
        parser.error(str(error))
    modern=sorted(args.centroids.glob("*.meta.json"))
    if modern:
        def samples():
            for path in modern:
                name=path.name.removesuffix(".meta.json")
                a=Acquisition(args.raw/f"{name}.dat") if args.raw else None
                events,meta=cache_events(args.centroids,name,a)
                if meta["minimum_snr"]>args.min_snr:
                    raise ValueError(f"{name}: cache minimum SNR exceeds requested audit cutoff")
                pixels=cached_pixels(args.centroids,name)
                yield (SimpleNamespace(id=name,x=pixels["x"],y=pixels["y"],mass=meta["mass_limits"]),
                       events,np.asarray(pixels["is_on_tissue"],dtype=object),meta.get("param_hash"))
        n_sections=len(modern)
    elif args.raw:
        paths=sorted(args.raw.glob("*.dat"))
        def samples():
            for path in paths:
                a=Acquisition(path)
                yield a,load_centroids(args.centroids,a),np.full(len(a.x),None),None
        n_sections=len(paths)
    else:
        parser.error("A legacy centroid cache requires --raw")
    if not n_sections:
        parser.error("No acquisitions to screen")
    args.out.mkdir(parents=True, exist_ok=True)
    axes = ("raw", "guide") if args.guide_run else ("raw",)
    detail_rows = []
    qualification=defaultdict(list)
    hashes={}
    summary = defaultdict(list)
    total_events, total_pixels = 0, 0
    pixels_by_ion = []
    empty = np.empty(0, dtype=HIT)
    for section,(acq,events,tissue,hash_) in enumerate(samples()):
        hashes[acq.id]=hash_
        model = read_calibration(args.guide_run, acq) if args.guide_run else None
        n_pixels = len(acq.x)
        total_events += len(events)
        total_pixels += n_pixels
        support = max(3, ceil(.002 * n_pixels))
        masses = [r["theoretical_mz"] for r in ions if acq.mass[0] <= r["theoretical_mz"] <= acq.mass[-1]]
        all_hits = scan(events, masses, model, args.wide_ppm, args.min_snr, args.isolation_ppm)
        for axis in axes:
            for ion, ref in enumerate(ions):
                mass = ref["theoretical_mz"]
                in_range = acq.mass[0] <= mass <= acq.mass[-1]
                counts = [0, 0, 0]
                wide_stats = tight_stats = ("", "", "")
                if in_range:
                    hits = all_hits.get((axis, mass), empty)
                    wide = pixel_hits(hits, args.wide_ppm, args.min_snr)
                    tight = pixel_hits(hits, args.tight_ppm, args.min_snr)
                    strong = pixel_hits(hits, args.tight_ppm, args.strong_snr)
                    counts = [len(wide), len(tight), len(strong)]
                    wide_stats, tight_stats = metrics(wide), metrics(tight)
                    summary[axis, ion].append((counts, support, wide_stats, tight_stats))
                    if axis==axes[-1]:
                        off=tissue==False
                        on=tissue==True
                        off_hit=off[tight["pixel"]]
                        on_hit=on[tight["pixel"]]
                        cap=float(np.quantile(tight["height"],.98)) if len(tight) else None
                        rate=float(off_hit.sum()/off.sum()) if off.any() else None
                        gap=(float(np.median(tight["ppm"][on_hit])-np.median(tight["ppm"][off_hit]))
                             if on_hit.any() and off_hit.any() else None)
                        if rate is not None:
                            qualification[ion].append((rate,gap,cap,int(off_hit.sum())))
                        pixels_by_ion.extend((acq.id,ref["polarity"], ref["ion_name"],mass,
                                              acq.x[p],acq.y[p],err,snr,height,p,tissue[p],
                                              mass*(1+err*1e-6),cap is not None and height>cap)
                                             for p,err,snr,height in tight)
                detail_rows.append((acq.id, axis, ref["matrix_type"], ref["polarity"], ref["ion_name"], mass,
                                    ref["evidence"], in_range, n_pixels, *counts, support, *wide_stats, *tight_stats))
        print(f"{section + 1}/{n_sections} {acq.id} ({n_pixels} pixels)", flush=True)

    vetted=[]
    for i,ref in enumerate(ions):
        quality=qualification[i]
        qualified=[r for r in quality if r[0]>=.05 and r[3]>=3]
        if qualified and ref["isotope_order"]!="Cl37":
            gaps=[v[1] for v in qualified if v[1] is not None]
            if ref["isotope_order"]=="M1" and (not gaps or any(abs(g)>5 for g in gaps)):
                continue
            vetted.append((ref["ion_name"],ref["polarity"],ref["theoretical_mz"],ref["isotope_order"],
                           ref.get("formula",""),float(np.median([r[2] for r in qualified])),
                           bool(gaps and all(abs(g)<=5 for g in gaps))))
    write_table(args.out/"approved_matrix_anchors.tsv",
                ("ion_name","polarity","theoretical_mz","isotope_order","formula","sat_ceiling_intensity","allow_on_tissue"),
                vetted)
    write_table(args.out/"matrix_strip_list.tsv",("ion_name","polarity","theoretical_mz","isotope_order"),
                ((r["ion_name"],r["polarity"],r["theoretical_mz"],r["isotope_order"]) for r in ions))
    ranked = []
    for axis in axes:
        for ion, ref in enumerate(ions):
            data = summary[axis, ion]
            sections = [sum(counts[i] >= support for counts, support, *_ in data) for i in range(3)]
            pixels = [sum(counts[i] for counts, *_ in data) for i in range(3)]
            p90s = [tight[1] for _, _, _, tight in data if tight[1] != ""]
            status = "outside_acquisition_range" if not data else "no_tight_match"
            if pixels[1]:
                status="matrix_origin_unverified"
                if qualification[ion]:
                    status="off_tissue_support" if any(q[0]>=.05 and q[3]>=3 for q in qualification[ion]) else "off_tissue_low_support"
            ranked.append((ref["matrix_type"], ref["polarity"], ref["ion_name"], ref["theoretical_mz"],
                           ref["evidence"], ref["source"], axis, len(data), *sections, *pixels,
                           float(np.median(p90s)) if p90s else "",status,ref["isotope_order"],
                           float(np.median([q[0] for q in qualification[ion]])) if qualification[ion] else "",
                           float(np.median(gaps)) if (gaps:=[q[1] for q in qualification[ion] if q[1] is not None]) else "",
                           float(np.median(caps)) if (caps:=[q[2] for q in qualification[ion] if q[2] is not None]) else ""))
    ranked.sort(key=lambda r:(r[6],r[1],-r[10],-r[9],-r[12],r[3]))
    ion_columns=("matrix_type","polarity","ion_name","theoretical_mz","evidence","source","axis",
                 "in_range_sections","wide_sections","tight_sections","strong_tight_sections",
                 "wide_pixels","tight_pixels","strong_tight_pixels","median_section_tight_p90_abs_ppm",
                 "status","isotope_order","off_tissue_det_rate","on_vs_off_ppm_diff","sat_ceiling_intensity")
    pixel_columns=("section","polarity","ion_name","theoretical_mz","x","y","signed_ppm","snr","height",
                   "pixel_idx","is_on_tissue","obs_mz","is_saturated")
    def write_audit(out,mode=None):
        select=lambda records,column:(r for r in records if mode is None or r[column]==mode)
        write_table(out/"ion_summary.tsv",ion_columns,select(ranked,1))
        write_table(out/"section_matches.tsv",DETAIL,select(detail_rows,3))
        write_table(out/"tight_pixel_matches.tsv",pixel_columns,select(pixels_by_ion,1))
    write_audit(args.out)
    if args.polarity=="both":
        for mode in MODES:
            target=args.out/mode
            target.mkdir(exist_ok=True)
            write_audit(target,mode)
        write_table(args.out/"polarity_comparison.tsv",("polarity","ions_with_tight_support","approved_anchors"),
                    ((mode,sum(r[1]==mode and r[6]==axes[-1] and r[9]>0 for r in ranked),
                      sum(row[1]==mode for row in vetted)) for mode in MODES))
    summary = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    summary.update(sections=n_sections, pixels=total_pixels, centroids_scanned=total_events,
                   candidate_ions=len(ions), pixel_export_axis=axes[-1], verified_anchors=len(vetted),cache_fingerprints=hashes,
                   catalog_sha256=hashlib.sha256(args.catalog.read_bytes()).hexdigest())
    (args.out / "search_settings.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
