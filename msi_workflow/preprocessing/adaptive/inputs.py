"""Read a long peak table or the equivalent streamed Bruker centroid cache."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msi_workflow.preprocessing.rapiflex import Acquisition
from ...tables import read_table
from ..centroids import EVENT, cache_events, cached_pixels, load_centroids


@dataclass
class Section:
    id: str
    x: np.ndarray
    y: np.ndarray
    tic: np.ndarray
    tissue: np.ndarray | None
    events: np.ndarray
    native_step: float
    mass_limits: tuple | None = None
    pixel_ids: np.ndarray | None = None
    broadened: np.ndarray | None = None

    @property
    def on(self):
        return self.tissue if self.tissue is not None else np.ones(len(self.x), dtype=bool)

    @property
    def discovery(self):
        # Stable split by pixel index, independent of SNR and TIC.
        return (np.arange(len(self.x)) * 2654435761 % 17) >= 4


def read_mask(path, x, y):
    mapping = {(float(r["x"]), float(r["y"])): r["is_on_tissue"].strip().lower()
               for r in read_table(path)}
    if set(mapping) != set(zip(x,y)) or set(mapping.values()) - {"true","false","1","0"}:
        raise ValueError(f"{path}: expected a verified boolean tissue label for every coordinate")
    return np.array([mapping[xy] in {"true","1"} for xy in zip(x,y)])


def read_cache(cache, raw, maps, masks):
    sections = []
    for path in sorted(raw.glob("*.dat")):
        a = Acquisition(path)
        raster = read_table(maps / f"{a.id}_pixels.tsv")
        x = np.array([int(r["x"]) for r in raster])
        y = np.array([int(r["y"]) for r in raster])
        if not (np.array_equal(x,a.x) and np.array_equal(y,a.y)):
            raise ValueError(f"{a.id}: TIC and profile coordinates differ")
        tissue = read_mask(masks/f"{a.id}.tsv",x,y) if masks is not None else None
        tic = np.array([float(r["tic"]) for r in raster])
        sections.append(Section(a.id,x*a.pitch[0],y*a.pitch[1],tic,tissue,
                                load_centroids(cache,a),float(a.mass[1]-a.mass[0]),(a.mass[0],a.mass[-1])))
    return sections


def read_metadata_cache(cache,masks=None):
    sections=[]
    for path in sorted(cache.glob("*.meta.json")):
        name=path.name.removesuffix(".meta.json")
        events,meta=cache_events(cache,name)
        if meta["minimum_snr"]!=2:
            raise ValueError(f"{name}: alignment requires a centroid cache extracted down to SNR 2")
        pixels=cached_pixels(cache,name)
        if len(pixels["pixel_idx"])!=meta["pixels"] or pixels["pixel_idx"]!=list(range(meta["pixels"])):
            raise ValueError(f"{name}: cache pixel sidecar does not match centroid indices")
        labels=pixels["is_on_tissue"]
        tissue=np.array(labels,dtype=bool) if None not in labels else None
        if masks is not None:
            tissue=read_mask(masks/f"{name}.tsv",pixels["raster_x"],pixels["raster_y"])
        sections.append(Section(name,np.array(pixels["x"]),np.array(pixels["y"]),np.array(pixels["raw_tic"]),
                                tissue,events,meta["native_grid_step_da"],tuple(meta["mass_limits"]),
                                pixel_ids=np.array(pixels["pixel_idx"])))
    return sections


def read_long_table(path):
    import polars as pl

    scan = pl.scan_parquet(path) if path.suffix.lower()==".parquet" else pl.scan_ipc(path)
    required = {"slice_id", "pixel_id", "x", "y", "mz", "intensity", "snr", "is_on_tissue"}
    schema = scan.collect_schema() if hasattr(scan, "collect_schema") else scan.schema
    if not required.issubset(schema):
        raise ValueError("Long peak table is missing one or more required columns")
    names = scan.select("slice_id").unique().collect()["slice_id"].to_list()
    sections=[]
    for name in sorted(names):
        raw = scan.filter(pl.col("slice_id")==name).sort(["pixel_id","mz"]).collect()
        ids = raw["pixel_id"].to_numpy()
        if not len(ids):
            continue
        keys, starts, inverse = np.unique(ids,return_index=True,return_inverse=True)
        tissue = raw["is_on_tissue"].to_numpy()
        x,y = raw["x"].to_numpy(),raw["y"].to_numpy()
        if (any(raw[key].null_count() for key in required) or raw.schema["is_on_tissue"] != pl.Boolean
                or not np.all(tissue == tissue[starts][inverse])
                or not np.all(x == x[starts][inverse]) or not np.all(y == y[starts][inverse])):
            raise ValueError(f"{name}: inconsistent pixel identity, coordinates, or tissue labels")
        mz,snr,signal = (raw[key].to_numpy() for key in ("mz","snr","intensity"))
        if not (all(np.isfinite(v).all() for v in (mz,snr,signal)) and np.all(mz>0)
                and np.all((signal>=0)&(snr>=2))):
            raise ValueError(f"{name}: expected finite, positive masses and SNR ≥2")
        gaps=np.where(np.diff(inverse)==0,np.diff(mz),np.inf)
        nearest=np.minimum(np.r_[np.inf,gaps],np.r_[gaps,np.inf])
        events=np.empty(len(mz),dtype=EVENT)
        events["pixel"],events["mz"],events["height"]=inverse,mz,signal
        events["snr"],events["nearest_ppm"]=snr,1e6*nearest/mz
        broadened=None
        if "is_broadened" in schema:
            flag=raw["is_broadened"]
            if flag.dtype!=pl.Boolean or flag.null_count():
                raise ValueError(f"{name}: is_broadened must be a non-null Boolean")
            broadened=flag.to_numpy()
        sections.append(Section(str(name),x[starts],y[starts],np.bincount(inverse,weights=signal),
                                tissue[starts],events,np.nan,pixel_ids=keys,broadened=broadened))
    return sections


def cohorted(sections):
    if len(sections)<3 or any(not len(s.events) or len(s.x)<20 or not s.on.any() for s in sections):
        raise ValueError("At least three sections with sufficient on-tissue pixels and peak data are required")
    if len({s.id for s in sections})!=len(sections):
        raise ValueError("Duplicate section ID")
    if any(Path(s.id).name!=s.id or s.id in {".",".."} for s in sections):
        raise ValueError("Slice names must be single filename components")
    return sections
