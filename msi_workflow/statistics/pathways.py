"""Score pathways with ambiguous candidates and shared label permutations."""


from collections import defaultdict

import numpy as np

from .contrasts import bh


def pathway_test(matches, paths, result):
    use = result["clean"] & (result["reps"] == np.arange(len(result["reps"])))
    universe = sorted(i for i in matches if use[i])
    votes = defaultdict(dict)
    support = defaultdict(set)
    for i in universe:
        links = defaultdict(set)
        for cid, _name, _adduct, _neutral, _error, db in matches[i]:
            links[cid].update(set(db)&paths.keys())
        for path in set().union(*links.values()):
            members = {cid for cid,sets in links.items() if path in sets}
            votes[path][i] = len(members)/len(links)
            support[path].update(members)
    output = []
    details = []
    stats = result.get("pathway_effects",result["scores"])
    realized = result["realiz"]
    for path, mapping in sorted(votes.items()):
        if len(mapping) < 3 or len(support[path]) < 3:
            continue
        idx = np.array(list(mapping.keys()))
        weights = np.array(list(mapping.values()))
        if weights.sum() < 1:
            continue
        # Keep effect directions in the results. The pathway statistic tests
        # for a concentration of large acquisition-level changes either way.
        score = abs(stats[:,idx]) @ weights / weights.sum()
        p = float(np.mean(score >= score[realized]-1e-10))
        name, family = paths[path]
        counts = int(result["priority"][idx].sum())
        signed = np.average(result["observed"][idx],weights=weights)
        output.append((path,name,family,len(idx),len(support[path]),weights.sum(),counts,
                       score[realized],np.median(score),signed,p))
        details.extend((path,int(i),w) for i,w in zip(idx,weights))
    adjusted = bh(np.array([row[-1] for row in output]))
    records = sorted([(*row,q) for row,q in zip(output,adjusted)],key=lambda a:(a[-1],a[-2],-a[7]))
    return records, details


def main(argv=None):
    import argparse
    import hashlib
    import json
    from pathlib import Path

    from ..annotation.mass_match import ION_SCENARIOS, annotate, load_reference
    from ..tables import write_table

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--differential",type=Path,required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--scenarios",nargs="+",choices=ION_SCENARIOS,default=["negative_50ppm"])
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args(argv)
    archive=args.differential/"pathway_permutations.npz"
    if not archive.is_file():
        parser.error("Run differential-pathways with the updated workflow to create pathway_permutations.npz")
    with np.load(archive) as saved:
        result={key:saved[key] for key in saved.files}
    result["realiz"]=int(result["realiz"])
    compound,neutral,paths=load_reference(args.reference)
    records=[]
    details=[]
    for scenario in dict.fromkeys(args.scenarios):
        ppm,adducts=ION_SCENARIOS[scenario]
        matches=annotate(result["mz"],result["clean"],compound,neutral,ppm,adducts)
        scored,weights=pathway_test(matches,paths,result)
        records.extend((scenario,*row) for row in scored)
        details.extend((scenario,path,result["mz"][i],weight,result["observed"][i]) for path,i,weight in weights)
    args.out.mkdir(parents=True,exist_ok=False)
    write_table(args.out/"pathway_results.tsv",("scenario","map_number","pathway_name","category",
                "n_contributing_ions","n_candidate_compounds","total_weight","n_priority_ions","weighted_abs_score",
                "median_null_score","weighted_signed_log2fc","perm_pvalue","bh_fdr"),records)
    write_table(args.out/"pathway_feature_weights.tsv",("scenario","map_number","representative_mz",
                "membership_weight","ion_log2fc"),details)

    provenance={"scenarios":args.scenarios,"permutations":len(result["scores"]),
                "differential":str(args.differential.resolve()),
                "reference_sha256":{name:hashlib.sha256((args.reference/name).read_bytes()).hexdigest()
                                     for name in ("compounds.tsv.gz","pathways.tsv")}}
    (args.out/"reference_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
