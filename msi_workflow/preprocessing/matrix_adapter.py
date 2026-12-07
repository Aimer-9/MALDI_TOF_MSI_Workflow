"""Bridge centroid matrices to the native-raster quantitative run layout."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from ..tables import read_table, write_table


def source_matrix(path):
    if path.is_file() and path.suffix==".h5ad":
        import anndata

        data=anndata.read_h5ad(path)
        pixels=data.obs.to_dict("records")
        masses=np.asarray(data.var["mz"],dtype=float)
        return data.X,pixels,masses
    data=load_npz(path/"aligned_matrix.npz")
    pixels=read_table(path/"pixels.tsv")
    features=read_table(path/"features.tsv")
    return data,pixels,np.array([float(row["mz"]) for row in features])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True,help="H5AD or progressive output directory")
    parser.add_argument("--profile-run",type=Path,required=True,help="Native raster, verified design, TIC and scan-order metadata")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args(argv)
    values,pixels,masses=source_matrix(args.input)
    if values.shape!=(len(pixels),len(masses)) or not len(masses) or not np.isfinite(masses).all():
        raise ValueError("Invalid centroid matrix dimensions or feature masses")
    order=np.argsort(masses)
    masses=masses[order]
    if np.any(masses<=0) or np.any(np.diff(masses)<=0):
        raise ValueError("Feature masses must be unique and positive")
    rows=read_table(args.profile_run/"manifest.tsv")
    by_id=defaultdict(list)
    for i,row in enumerate(pixels):
        aid=row.get("slice_id") or row.get("acquisition_id") or row.get("section") or row.get("acquisition")
        by_id[aid].append((i,row))
    if set(by_id)!={r["acquisition_id"] for r in rows}:
        raise ValueError("Centroid and profile acquisitions differ")
    prior=json.loads((args.profile_run/"summary.json").read_text())
    args.out.mkdir(parents=True,exist_ok=False)
    for sub in ("matrix","maps"):
        (args.out/sub).mkdir()
    handoffs={}
    for row in rows:
        aid=row["acquisition_id"]
        old=read_table(args.profile_run/"maps"/f"{aid}_pixels.tsv")
        coords={(int(r["x"]),int(r["y"])):i for i,r in enumerate(old)}
        pitch=(float(row["raster_x_um"]),float(row["raster_y_um"]))
        indexed={}
        for i,r in by_id[aid]:
            position=tuple(float(r[key]) for key in ("x","y"))
            # H5AD coordinates are physical. Progressive outputs store raster indices.
            if args.input.is_file():
                native=tuple(int(round(v/u)) for v,u in zip(position,pitch))
                if any(abs(v-n*u)>.01 for v,n,u in zip(position,native,pitch)):
                    raise ValueError(f"{aid}: H5AD coordinates do not map to the native raster")
            else:
                native=tuple(map(int,position))
                if native!=position:
                    raise ValueError(f"{aid}: progressive coordinates must be integer raster indices")
            if native in indexed or native not in coords:
                raise ValueError(f"{aid}: invalid or duplicate centroid pixel {native}")
            indexed[native]=(i,r)
        known=[key for key in coords if key in indexed]
        ranked=[indexed[key] for key in known]
        block=values[[i for i,_ in ranked]][:,order]
        data=np.asarray(block.toarray() if hasattr(block,"toarray") else block,dtype="f4")
        if not np.isfinite(data).all() or np.any(data<0):
            raise ValueError(f"{aid}: invalid centroid intensities")
        info=[old[coords[key]] for key in known]
        rng=[(float(r["tic"]),float(r.get("raw_tic",r["tic"]))) if "tic" in r else
             (float(meta["tic"]),float(meta["tic"])) for (_,r),meta in zip(ranked,info)]
        tic,raw_tic=np.array(rng).T
        # Centroid scaling uses the median observed feature intensity.
        median=np.array([np.median(px[px>0]) if np.any(px>0) else 0. for px in data])
        x,y=np.array(known).T
        roi=np.array([r["roi"] if str(p.get("is_on_tissue","")).lower()!="false" else "off_tissue"
                      for (_,p),r in zip(ranked,info)])
        np.savez_compressed(args.out/"matrix"/f"{aid}.npz",values=data,detected=data>0,mz=masses,
                            x=x,y=y,x_um=x*pitch[0],y_um=y*pitch[1],roi=roi,tic=tic,raw_tic=raw_tic,median=median)
        write_table(args.out/"maps"/f"{aid}_pixels.tsv",("x","y","scan_order","roi","tic","median"),
                    ((xx,yy,r["scan_order"],reg,t,med) for (xx,yy),r,reg,t,med in zip(known,info,roi,tic,median)))
        handoffs[aid]=len(data)
    write_table(args.out/"manifest.tsv",tuple(rows[0]),([r[k] for k in rows[0]] for r in rows))
    write_table(args.out/"features.tsv",("mz","feature_id","selected"),
                ((mz,f"centroid_{i+1}",True) for i,mz in enumerate(masses)))
    prior.update(source="centroid_adapter",centroid_input=str(args.input.resolve()),
                 centroid_pixel_counts=handoffs,selected_normalization="tic",
                 detection_source="observed aligned centroid")
    (args.out/"summary.json").write_text(json.dumps(prior,indent=2)+"\n")
