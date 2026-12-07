"""Match neutral exact masses under explicit ion hypotheses."""


import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..tables import match_key, read_table as table, write_table
from ..cli import path_arguments, resolve_paths, audit_file
from ..preprocessing.adaptive.matrix_db import matrix_overlap

PROTON = 1.007276466621
POSITIVE_ADDUCTS={"[M+H]+":PROTON,"[M+Na]+":22.989220702,"[M+K]+":38.963157907}
ION_SCENARIOS = {
    "negative_10ppm":(10,{"[M-H]-":-PROTON}),
    "negative_cl_50ppm":(50,{"[M-H]-":-PROTON,"[M+Cl]-":34.969401261}),
    "positive_10ppm":(10,POSITIVE_ADDUCTS),
    "positive_50ppm":(50,POSITIVE_ADDUCTS),
    "negative_50ppm": (50, {"[M-H]-": -PROTON}),
    "negative_25ppm": (25, {"[M-H]-": -PROTON}),
    "negative_75ppm": (75, {"[M-H]-": -PROTON}),
    "positive_50ppm_sensitivity": (50, {"[M+H]+": PROTON, "[M+Na]+": 22.989220702,
                                       "[M+K]+": 38.963157907}),
}


def load_reference(path):
    with gzip.open(path/"compounds.tsv.gz","rt") as f:
        compound_rows = list(csv.DictReader(f,delimiter="\t"))
    compound_rows.sort(key=lambda r:float(r["exact_mass"]))
    masses = np.array([float(r["exact_mass"]) for r in compound_rows])
    rows = table(path/"pathways.tsv")
    paths = {r["map_number"]:(r["mouse_pathway"],r["category"]) for r in rows}
    return compound_rows, masses, paths


def annotate(mz, use, compound, neutral, ppm, adducts, min_da=.007):
    matches = defaultdict(list)
    for i in np.flatnonzero(use):
        tol = max(min_da, mz[i]*ppm/1e6)
        for adduct, shift in adducts.items():
            low, high = np.searchsorted(neutral, [mz[i]-shift-tol,mz[i]-shift+tol])
            for j in range(low,high):
                calc = neutral[j] + shift
                row = compound[j]
                matches[i].append((row["kegg_id"], row["name"], adduct, neutral[j],
                                   (mz[i]-calc)*1e6/calc, re.split(r"[,;]",row["pathway_ids"])))
    return matches


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    fields={"features":"--features","reference":"--reference","out":"--out"}
    path_arguments(parser,fields)
    parser.add_argument("--scenario",choices=ION_SCENARIOS,required=True)
    parser.add_argument("--min-da",type=float,default=.007)
    parser.add_argument("--audit",type=Path)
    parser.add_argument("--matrix-strip",type=Path)
    parser.add_argument("--keep-matrix-hits",action="store_true")
    args=resolve_paths(parser,parser.parse_args(argv),fields)
    if args.out.exists():
        parser.error("Choose a new output file")
    if not np.isfinite(args.min_da) or args.min_da<0:
        parser.error("--min-da must be finite and nonnegative")
    if args.features.suffix==".parquet":
        import pyarrow.parquet as pq
        features=pq.read_table(args.features).to_pylist()
    else:
        features=table(args.features)
    masses=np.array([float(row["mz"]) for row in features])
    if not masses.size or not np.all(np.isfinite(masses)&(masses>0)):
        parser.error("Input requires finite positive m/z values")
    compounds,neutral,paths=load_reference(args.reference)
    ppm,adducts=ION_SCENARIOS[args.scenario]
    polarity="positive" if args.scenario.startswith("positive") else "negative"
    strip=np.unique([float(r["theoretical_mz"]) for r in table(args.matrix_strip)
                     if r.get("polarity",polarity)==polarity]) if args.matrix_strip else ()
    matrix=matrix_overlap(masses,strip,10)
    audit={match_key(r.get("reference_mz",r.get("mz_center"))):r.get("qc_flag","exclude" if r.get("review_flags") else "pass")
           for r in table(audit_file(args.audit))} if args.audit else {}
    matches=annotate(masses,~matrix|args.keep_matrix_hits,compounds,neutral,ppm,adducts,args.min_da)
    records=[]
    for i,candidates in matches.items():
        count=len({cand[0] for cand in candidates})
        for cid,name,adduct,mass,err,links in candidates:
            theo=mass+adducts[adduct]
            linked=[(p,paths[p]) for p in links if p in paths]
            records.append((args.scenario,masses[i],cid,name,adduct,mass,err,";".join(p for p,_ in linked),
                            features[i].get("feature_id") or f"feature_{i+1}",masses[i],masses[i]-adducts[adduct],
                            theo,err,abs(masses[i]-theo),cid,name,";".join(p for p,_ in linked),
                            ";".join(v[0] for _,v in linked),";".join(v[1] for _,v in linked),
                            count,1/count,bool(matrix[i]),audit.get(match_key(masses[i]),"unreviewed"),"MS1_exact_mass"))
    write_table(args.out,("scenario","mz","kegg_compound","name","adduct","neutral_exact_mass","mass_error_ppm",
                "reference_pathways","feature_id","obs_mz","inferred_neutral_mass","theoretical_adduct_mz",
                "signed_ppm_error","abs_da_error","kegg_id","compound_name","pathway_ids","pathway_names",
                "pathway_categories","n_feature_candidates","ambiguity_weight","is_matrix_ion","qc_flag","evidence_level"),records)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    provenance={"feature_sha256":sha(args.features),"reference_sha256":{n:sha(args.reference/n) for n in
                ("compounds.tsv.gz","pathways.tsv")},"scenario":args.scenario,"min_da":args.min_da,"ppm":ppm,
                "adduct_mass_shifts":adducts,"matched_features":len(matches),"matrix_features":int(matrix.sum()),
                "candidate_rows":len(records),"multi_hit_features":sum(len({c[0] for c in row})>1 for row in matches.values())}
    (args.out.parent/"annotation_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
