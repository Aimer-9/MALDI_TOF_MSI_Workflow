"""Pixel normalization and tile-based technical checks."""


import numpy as np
from scipy.stats import spearmanr

METHODS = ("none", "tic", "median")


def detrend_scan_order(values, y, valid, sentinel=None):
    """Remove monotonic/quadratic within-section y (scan-order) drift on valid pixels."""
    use = valid & np.isfinite(y)
    if use.sum() < 16 or np.ptp(y[use]) == 0:
        return values, valid
    cols = values[use] if sentinel is None else values[use][:, sentinel]
    sig = np.log1p(np.maximum(cols.sum(axis=1, dtype=float), 0.0))
    y_u = (y[use].astype(float) - float(y[use].mean())) / max(float(y[use].std()), 1e-12)
    deg = 2 if len(np.unique(y_u)) >= 6 else 1
    trend = np.polyval(np.polyfit(y_u, sig, deg), y_u)
    trend = np.clip(trend - np.median(trend), -2.0, 2.0)
    out = values.copy()
    out[use] = values[use] / np.exp(trend)[:, None]
    return out, valid


def normalize(values, method, tic, median, y=None, sentinel=None):
    base = "rms" if method == "rms_detrend" else method
    denom = np.sqrt(np.mean(values.astype(float)**2,axis=1)) if base=="rms" else {
        "none": np.ones(len(tic)), "tic": tic, "median": median}[base]
    valid = (denom > 0) & (tic > 0)
    out = np.zeros_like(values)
    np.divide(values, denom[:,None], out=out, where=valid[:,None])
    if method == "rms_detrend" and y is not None:
        return detrend_scan_order(out, y, valid, sentinel)
    return out, valid


def quality(acquisition, values, valid, roi, sentinel, raw):
    # Compare interleaved pixel sets inside the same spatial tiles and ROI.
    # This is a technical sampling diagnostic, not a biological replicate.
    rows = []
    pos = np.column_stack((acquisition.x // 12, acquisition.y // 12))
    _, tile = np.unique(pos, axis=0, return_inverse=True)
    parity = (acquisition.x + acquisition.y) % 2 == 0
    use = valid & (roi != "")
    for k in np.unique(tile[use]):
        for region in np.unique(roi[(tile == k) & use]):
            selected = (tile == k) & (roi == region) & use
            a, b = selected & parity, selected & ~parity
            if min(a.sum(), b.sum()) < 8:
                continue
            one = values[a][:, sentinel].mean(axis=0)
            two = values[b][:, sentinel].mean(axis=0)
            present = (one + two) > 0
            rows.extend((2 * abs(one[present] - two[present]) / (one[present] + two[present])).tolist())
    spatial = []
    for index in sentinel if use.sum() >= 3 else []:
        if np.ptp(values[use, index]) > 0 and np.ptp(raw[use, index]) > 0:
            spatial.append(spearmanr(values[use, index], raw[use, index]).statistic)
    return (
        float(np.median(rows)) if rows else np.nan,
        float(np.percentile(spatial, 10)) if spatial else np.nan,
        int(use.sum()),
        len(rows),
    )


def main(argv=None):
    import argparse
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..cli import audit_file, qc_pass
    from ..tables import match_key, read_table, write_table

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--audit",type=Path)
    parser.add_argument("--methods",choices=(*METHODS,"rms","rms_detrend"),nargs="+",default=METHODS)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args(argv)
    manifest=read_table(args.run/"manifest.tsv")
    run=json.loads((args.run/"summary.json").read_text())
    roi=run["roi"]
    passes=({match_key(row.get("reference_mz",row.get("mz_center"))) for row in read_table(audit_file(args.audit))
             if qc_pass(row)} if args.audit else None)
    rows=[]
    for row in manifest:
        aid=row["acquisition_id"]
        with np.load(args.run/"matrix"/f"{aid}.npz",allow_pickle=False) as data:
            raw,det=data["values"],data["detected"]
            tic,median,x,y=(data[k] for k in ("tic","median","x","y"))
            labels=np.asarray(data["roi"])
            region=np.where(labels==roi,labels,"")
            masses=data["mz"]
        eligible=np.array([passes is None or match_key(m) in passes for m in masses])
        if not eligible.any():
            raise ValueError(f"{aid}: no features pass the audit")
        sentinel=np.flatnonzero(eligible)
        sentinel=sentinel[np.argsort(det[:,sentinel].mean(axis=0))[-12:]]
        common=(region!="")&(tic>0)
        if "median" in args.methods:
            common &= median>0
        if "rms" in args.methods or "rms_detrend" in args.methods:
            common &= np.any(raw!=0,axis=1)
        top=np.divide(raw.max(axis=1),tic,out=np.zeros_like(tic,dtype=float),where=tic>0)
        tiles=np.column_stack((x//12,y//12))
        parity=(x+y)%2
        tile_count=0
        if common.any():
            _,ix=np.unique(tiles[common],axis=0,return_inverse=True)
            tile_count=int(((np.bincount(ix,weights=parity[common])>=8)&
                           (np.bincount(ix,weights=1-parity[common])>=8)).sum())
        for method in dict.fromkeys(args.methods):
            scaled,valid=normalize(raw,method,tic,median,y=y,sentinel=sentinel)
            loss,rank,_,n=quality(SimpleNamespace(x=x,y=y),scaled,valid&common,region,sentinel,raw)
            share=float(np.nanmax(top[common])) if common.any() else np.nan
            rows.append((aid,row["split"],roi,method,tile_count,n,int(((region!="")&~valid).sum()),
                         loss/2,rank,share,bool(method=="tic" and rank<.85),loss/np.sqrt(2)))
    training=[r for r in rows if r[1] in {"train","training"}]
    methods=list(dict.fromkeys(args.methods))
    def score(method,cohort):
        vals=[r[7] for r in cohort if r[3]==method and np.isfinite(r[7])]
        return float(np.median(vals)) if vals else None
    train_scores={m:score(m,training) for m in methods}
    warned=[r[0] for r in training if r[10]]
    ranked=sorted(methods,key=lambda m:(m=="tic" and bool(warned) and "median" in methods,
                                        float("inf") if train_scores[m] is None else train_scores[m]))
    estimable=any(v is not None for v in train_scores.values())
    selected=ranked[0] if estimable or run.get("selected_normalization") not in ranked else run["selected_normalization"]
    fallback=next((method for method in ranked if method!=selected),None)
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    write_table(out/"normalization_qc.tsv",("acquisition_id","split","roi","method","n_valid_tiles","n_valid_obs",
                "zero_denom_pixels","interleaved_rmad_median","sentinel_spearman_r","top1_ion_tic_share",
                "tic_suppression_warn","interleaved_cv_median"),rows)
    holdout=[r for r in rows if r[1]=="holdout"]
    holdout_scores={m:score(m,holdout) for m in methods}
    def improvement(stats):
        base=stats.get("none")
        value=stats[selected]
        return 100*(base-value)/base if base and value is not None else None
    summary={"selected_method":selected,"fallback_method":fallback,"training_qc_estimable":estimable,
             "training_dispersion":train_scores,"holdout_dispersion":holdout_scores,"train_rmad_improvement_pct":improvement(train_scores),
             "holdout_rmad_improvement_pct":improvement(holdout_scores),
             "tic_suppression_acquisitions":warned,"common_support_required":True}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for axis,label,index in zip(axes,("Interleaved dispersion","Sentinel rank agreement"),(7,8)):
        for i,m in enumerate(methods):
            values=[r[index] for r in rows if r[3]==m and np.isfinite(r[index])]
            if values:
                axis.scatter([i]*len(values),values,alpha=.65)
        axis.set(xticks=np.arange(len(methods)),xticklabels=methods,title=label)
    fig.savefig(out/"normalization_diagnostics.png",dpi=160)
    plt.close(fig)
