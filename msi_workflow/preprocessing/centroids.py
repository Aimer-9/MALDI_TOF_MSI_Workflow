"""Extract low-SNR centroid events from a streamed profile acquisition."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from msi_workflow.preprocessing.rapiflex import Acquisition
from ..cli import path_arguments, resolve_paths
from ..tables import acquisition_rois, read_table, roi_by_acquisition, write_table

EVENT = np.dtype([("pixel", "<i4"), ("mz", "<f8"), ("height", "<f4"),
                  ("snr", "<f4"), ("nearest_ppm", "<f4")])
LOW_SNR = 2.0
NOISE_BLOCK = 512


def noise_by_block(spectra):
    """Estimate per-pixel local noise from the MAD of adjacent differences."""
    diff = np.diff(spectra, axis=1)
    n = diff.shape[1] // NOISE_BLOCK
    if not n:
        diff = diff[:, None, :]
    else:
        remainder = diff[:, n * NOISE_BLOCK:]
        last = diff[:, -NOISE_BLOCK:] if remainder.shape[1] else None
        diff = diff[:, :n * NOISE_BLOCK].reshape(len(spectra), n, NOISE_BLOCK)
        if last is not None:
            diff = np.concatenate((diff, last[:, None, :]), axis=1)
    med = np.median(diff, axis=2, keepdims=True)
    sigma = 1.4826 / np.sqrt(2) * np.median(abs(diff - med), axis=2)
    positive = np.where(sigma > 0, sigma, np.inf)
    floor = np.min(positive, axis=1) * .20
    floor = np.where(np.isfinite(floor), floor, np.finfo(np.float32).eps)
    return np.maximum(sigma, floor[:, None])


def centroid_block(spectra, mass, first_pixel, baseline_bins, minimum_snr=LOW_SNR):
    if not np.isfinite(spectra).all():
        raise ValueError("Profile block contains nonfinite intensities")
    # A flat morphological opening estimates the local baseline without
    # following narrow peaks. All reported intensities are baseline heights.
    local_min = minimum_filter1d(spectra, baseline_bins, axis=1)
    signal = spectra - maximum_filter1d(local_min, baseline_bins, axis=1)
    sigma = noise_by_block(spectra)
    interior = signal[:, 1:-1]
    # Choose the first maximum of a flat top.
    pixels, apex = np.where((interior > signal[:, :-2]) & (interior >= signal[:, 2:]))
    apex += 1
    height = signal[pixels, apex]
    local_snr = height / sigma[pixels, np.minimum(apex // NOISE_BLOCK, sigma.shape[1]-1)]
    keep = local_snr >= minimum_snr
    pixels, apex, height, local_snr = (item[keep] for item in (pixels, apex, height, local_snr))
    left = signal[pixels, apex - 1].astype(float)
    right = signal[pixels, apex + 1].astype(float)
    curvature = left + right - 2 * height
    offset = np.divide(.5 * (left - right), curvature, out=np.zeros_like(left), where=curvature < 0)
    offset = np.clip(offset, -.5, .5)
    pos = mass[apex] + offset * ((mass[apex + 1] - mass[apex - 1]) / 2)
    adjacent = np.where(np.diff(pixels) == 0, np.diff(pos), np.inf)
    nearest = np.minimum(np.r_[np.inf, adjacent], np.r_[adjacent, np.inf]) if len(pos) else pos
    events = np.empty(len(pos), dtype=EVENT)
    events["pixel"] = pixels + first_pixel
    events["mz"] = pos
    events["height"] = height
    events["snr"] = local_snr
    events["nearest_ppm"] = nearest / pos * 1e6
    return events


def cache_paths(out, sample):
    return out / f"{sample}.centroids", out / f"{sample}.json"


def cache_fingerprint(metadata):
    keys=("raw","raw_bytes","raw_mtime_ns","pixels","baseline_da","minimum_snr","roi_hash","adc_ceiling","design_hash")
    return hashlib.sha256(json.dumps({key:metadata.get(key) for key in keys},sort_keys=True).encode()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def extract_centroids(acquisition, out, baseline_da=.65, block_size=48, *,
                      minimum_snr=LOW_SNR, regions=None, design=None, adc_ceiling=None, sidecar=False):
    events_path, meta_path = cache_paths(out, acquisition.id)
    published=out/f"{acquisition.id}.meta.json"
    metadata_path=published if published.exists() else meta_path
    region_hash=fingerprint(regions) if regions is not None else None
    design_hash=fingerprint(design) if design is not None else None
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        expected = {"raw": str(acquisition.path.resolve()), "raw_bytes": acquisition.path.stat().st_size,
                    "raw_mtime_ns": acquisition.path.stat().st_mtime_ns, "baseline_da": baseline_da,
                    "minimum_snr": minimum_snr,"roi_hash":region_hash,"adc_ceiling":adc_ceiling,"design_hash":design_hash}
        if (all(metadata.get(k) == v for k, v in expected.items())
                and events_path.stat().st_size == EVENT.itemsize * metadata["events"]
                and (not sidecar or (published.exists() and (out/f"{acquisition.id}.pixels.parquet").exists()))):
            print(f"{acquisition.id}: reused {metadata['events']:,} centroids", flush=True)
            return
        raise ValueError(f"{acquisition.id}: centroid cache does not match the requested inputs")
    step = acquisition.mass[1] - acquisition.mass[0]
    baseline_bins = max(5, round(baseline_da / step) | 1)
    counts = np.zeros(3, dtype=np.int64)
    n=len(acquisition.x)
    raw_tic=np.zeros(n)
    peaks=np.zeros(n,dtype=np.int64)
    clipped=np.zeros(n,dtype=bool)
    with NamedTemporaryFile(dir=out, prefix=f".{acquisition.id}.", delete=False) as handle:
        temporary = Path(handle.name)
        for block, spectra in acquisition.blocks(block_size=block_size):
            events = centroid_block(spectra, acquisition.mass, block.start, baseline_bins, minimum_snr)
            if sidecar:
                raw_tic[block]=spectra.sum(axis=1,dtype=float)
                peaks[block]=np.bincount(events["pixel"]-block.start,minlength=len(spectra))
                if adc_ceiling is not None:
                    saturated=spectra>=adc_ceiling
                    clipped[block]=np.any(saturated[:,:-1]&saturated[:,1:],axis=1)
            events.tofile(handle)
            high = events["snr"] >= 20
            counts += len(events), high.sum(), (high & (events["nearest_ppm"] > 25)).sum()
    temporary.replace(events_path)
    meta = {
        "acquisition": acquisition.id, "raw": str(acquisition.path.resolve()),
        "raw_bytes": acquisition.path.stat().st_size,
        "raw_mtime_ns": acquisition.path.stat().st_mtime_ns,
        "pixels": len(acquisition.x), "native_grid_step_da": step, "baseline_da": baseline_da,
        "baseline_bins": baseline_bins, "minimum_snr": minimum_snr,
        "roi_hash":region_hash,"adc_ceiling":adc_ceiling,"design_hash":design_hash,
        "events": int(counts[0]), "snr20_events": int(counts[1]), "isolated_snr20_events_25ppm": int(counts[2]),
    }
    if sidecar:
        labels,tissue=zip(*(regions or [("acquired_pixels",None)]*n))
        end=np.cumsum(peaks)
        log_tic=np.full(n,np.nan)
        np.log10(raw_tic,out=log_tic,where=raw_tic>0)
        columns={
            "pixel_idx":np.arange(n,dtype=np.int32),
            "x":(acquisition.x*acquisition.pitch[0]).astype(np.float32),
            "y":(acquisition.y*acquisition.pitch[1]).astype(np.float32),
            "raster_x":acquisition.x,"raster_y":acquisition.y,"roi":labels,
            "is_on_tissue":tissue,"raw_tic":raw_tic.astype("f4"),
            "log10_tic":log_tic.astype("f4"),"n_peaks":peaks.astype("i4"),
            "event_start":end-peaks,"event_end":end,"is_clipped":clipped if adc_ceiling is not None else
            [None]*n,
        }
        write_cached_pixels(out/f"{acquisition.id}.pixels.parquet",columns)
        on=np.array([value is True for value in tissue])
        off=np.array([value is False for value in tissue])
        sample=on if on.any() else np.ones(n,dtype=bool)
        zero=100*float(np.mean(peaks[sample]==0))
        meta.update(schema_version=2,n_pixels=n,n_events=int(counts[0]),mass_limits=[float(acquisition.mass[0]),float(acquisition.mass[-1])],
                    raster_pitch=list(acquisition.pitch),param_hash=cache_fingerprint(meta),design=design or {},
                    polarity=(design or {}).get("polarity") or acquisition.info.get("Polarity",""),
                    extraction_qc=[acquisition.id,n,int(counts[0]),float(np.median(peaks[on])) if on.any() else None,
                                   float(np.median(peaks[off])) if off.any() else None,zero,
                                   "warn_zero_peaks" if zero>5 else ("pass" if on.any() else "tissue_unverified")])
        published.write_text(json.dumps(meta,indent=2)+"\n")
    meta_path.write_text(json.dumps(meta, indent=2)+"\n")
    print(f"{acquisition.id}: extracted {counts[0]:,}; {counts[2]:,} isolated SNR ≥20", flush=True)


def cache_events(out,sample,acquisition=None):
    event_path,legacy=cache_paths(out,sample)
    modern=out/f"{sample}.meta.json"
    meta=json.loads((modern if modern.exists() else legacy).read_text())
    source=acquisition.path if acquisition is not None else Path(meta["raw"])
    if source.exists():
        stat=source.stat()
        if (meta["raw"]!=str(source.resolve()) or meta["raw_bytes"]!=stat.st_size
                or meta["raw_mtime_ns"]!=stat.st_mtime_ns):
            raise ValueError(f"{sample}: centroid cache source changed")
    if (acquisition is not None and meta["pixels"]!=len(acquisition.x)
            or meta["minimum_snr"]<LOW_SNR or event_path.stat().st_size!=meta["events"]*EVENT.itemsize
            or "param_hash" in meta and meta["param_hash"]!=cache_fingerprint(meta)):
        raise ValueError(f"{sample}: inconsistent centroid cache")
    events=np.memmap(event_path,mode="r",dtype=EVENT) if meta["events"] else np.empty(0,dtype=EVENT)
    return events,meta


def load_centroids(out,acquisition):
    events,meta=cache_events(out,acquisition.id,acquisition)
    if meta["minimum_snr"]!=LOW_SNR:
        raise ValueError(f"{acquisition.id}: alignment requires a centroid cache extracted down to SNR 2")
    return events


def write_cached_pixels(path, columns):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as error:
        if error.name!="pyarrow":
            raise
        import polars as pl

        table=pl.DataFrame(columns,schema_overrides={"is_on_tissue":pl.Boolean,"is_clipped":pl.Boolean})
        table.write_parquet(path,compression="snappy")
    else:
        for name in ("is_on_tissue","is_clipped"):
            columns[name]=pa.array(columns[name],type=pa.bool_())
        pq.write_table(pa.table(columns),path)


def cached_pixels(out,sample):
    path=out/f"{sample}.pixels.parquet"
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as error:
        if error.name!="pyarrow":
            raise
        import polars as pl

        return pl.read_parquet(path).to_dict(as_series=False)
    return pq.read_table(path).to_pydict()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    fields={"raw":"--raw","out":"--out"}
    path_arguments(parser,fields)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--roi",type=Path)
    parser.add_argument("--adc-ceiling",type=float)
    parser.add_argument("--min-snr",type=float,default=LOW_SNR)
    parser.add_argument("--samples", nargs="+", help="Exact acquisition IDs ⋅ default all DATs")
    parser.add_argument("--baseline-da", type=float, default=.65)
    args=resolve_paths(parser,parser.parse_args(argv),fields)
    files = sorted(p for p in args.raw.glob("*.dat") if not args.samples or p.stem in args.samples)
    if not files or (args.samples and set(args.samples) != {f.stem for f in files}):
        parser.error("One or more acquisition DAT profiles are absent")
    if not np.isfinite(args.baseline_da) or args.baseline_da <= 0:
        parser.error("Baseline width must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(args.min_snr) or args.min_snr<LOW_SNR:
        parser.error("--min-snr must be finite and at least 2")
    if args.adc_ceiling is not None and (not np.isfinite(args.adc_ceiling) or args.adc_ceiling<=0):
        parser.error("--adc-ceiling must be positive")
    manifest={r["acquisition_id"]:r for r in read_table(args.manifest)} if args.manifest else {}
    roi=roi_by_acquisition(args.roi) if args.roi else {}
    for path in files:
        a=Acquisition(path)
        if args.manifest and a.id not in manifest or args.roi and a.id not in roi:
            parser.error(f"Metadata is missing for {a.id}")
        regions=acquisition_rois(a,roi[a.id]) if a.id in roi else None
        extract_centroids(a,args.out,args.baseline_da,minimum_snr=args.min_snr,regions=regions,
                          design=manifest.get(a.id),adc_ceiling=args.adc_ceiling,sidecar=True)
    if not args.samples:
        write_table(args.out/"extraction_qc.tsv",
                    ("acquisition_id","n_pixels","n_events","median_peaks_on_tissue","median_peaks_off_tissue",
                     "zero_peak_pixel_pct","qc_status"),
                    (json.loads((args.out/f"{p.stem}.meta.json").read_text())["extraction_qc"] for p in files))
