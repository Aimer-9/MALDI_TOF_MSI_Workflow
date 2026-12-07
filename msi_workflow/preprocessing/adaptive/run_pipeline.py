"""Adaptive chemical-anchor alignment with KDE and shifted-decoy diagnostics."""
import argparse
import hashlib
from dataclasses import astuple
import json
from pathlib import Path

import numpy as np

from ...tables import read_table, write_table
from ..progressive import read_calibration
from .anchors import (endogenous_isotopes, evaluate_topology, final_anchors, isotope_matches,
                      isotope_promotion, isotope_quality, proposal_seeds, topology_observations)
from .inputs import cohorted, read_cache, read_long_table, read_metadata_cache
from .matrix_anchors import matrix_isotope_library, matrix_observations
from .matrix_db import BASE_MASS, CARBON_13_SHIFT, matrix_library, matrix_overlap, stripping_masses


def arguments(argv):
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input",type=Path,help="Parquet/Arrow peak table or Bruker centroid cache")
    source.add_argument("--cache",type=Path,help="Centroid cache with pixel metadata")
    parser.add_argument("--output-dir","--out",type=Path,required=True)
    parser.add_argument("--matrix-audit",type=Path,help="Approved matrix references and strip list")
    parser.add_argument("--raw",type=Path,help="Bruker profile file directory used to verify the cache")
    parser.add_argument("--maps",type=Path,help="TIC and coordinates in the earlier preprocessing run")
    parser.add_argument("--masks",type=Path,help="Verified x/y/is_on_tissue TSVs by section ID")
    parser.add_argument("--guide-run",type=Path,help="Optional earlier relative alignment for coarse seed lookup")
    parser.add_argument("--profiles",type=Path,help="Saved vendor profiles for effective resolution estimation")
    parser.add_argument("--resolving-power",type=float)
    parser.add_argument("--max-fdr",type=float,default=.05,help="Maximum shifted-decoy ratio")
    parser.add_argument("--positive-adducts",action="store_true",help="Use sodium and potassium pairs in verified positive mode")
    matrix=parser.add_mutually_exclusive_group()
    matrix.add_argument("--matrix-type",choices=BASE_MASS,help="Generate a theoretical matrix whitelist")
    matrix.add_argument("--matrix-whitelist",type=Path,help="Polarity-specific CSV of matrix and fragment ions")
    parser.add_argument("--polarity",choices=("positive","negative"))
    parser.add_argument("--saturation-intensity",type=float,help="Exclude matrix observations at or above this detector limit")
    parser.add_argument("--phase",choices=("all","prepare","topology","calibrate","histogram","modes",
                                          "precision","sweep"),default="all")
    parser.add_argument("--samples",nargs="+",help="Exact section IDs for parallel phases")
    args=parser.parse_args(argv)
    args.input=args.input or args.cache
    del args.cache
    if args.input.is_dir() and not any(args.input.glob("*.meta.json")) and (args.raw is None or args.maps is None):
        parser.error("The centroid cache requires --raw and --maps")
    if args.resolving_power is not None and not 1000<=args.resolving_power<=200000:
        parser.error("Require resolving power within 1000–200000")
    if not 0<=args.max_fdr<=1:
        parser.error("Maximum shifted-decoy ratio must be between zero and one")
    if args.samples and args.phase not in ("topology","histogram","precision"):
        parser.error("--samples is supported in topology, histogram, and precision phases")
    if (args.matrix_whitelist is not None or args.matrix_type=="DAN") and args.polarity is None:
        parser.error("Specify the acquisition polarity for a custom whitelist or DAN")
    if args.saturation_intensity is not None and (not np.isfinite(args.saturation_intensity) or args.saturation_intensity<=0):
        parser.error("Saturation intensity must be finite and positive")
    return args


def inputs(args):
    if args.input.is_dir():
        if any(args.input.glob("*.meta.json")):
            return cohorted(read_metadata_cache(args.input,args.masks))
        return cohorted(read_cache(args.input,args.raw,args.maps,args.masks))
    return cohorted(read_long_table(args.input))


def save_topology(section,model,seeds,args,ions,families,masses):
    parents,partners=topology_observations(section,model,seeds,args.positive_adducts,masses)
    support,centers,evidence=evaluate_topology(section,parents,partners,seeds,args.positive_adducts)
    loc=args.output_dir/"topology"
    np.savez(loc/f"{section.id}.npz",parents=parents,support=support,centers=centers)
    write_table(loc/f"{section.id}.tsv",("snr_cut","seed_index","pair","paired_pixels","median_pair_error_ppm",
                "spatial_r","median_partner_parent_ratio","passed"),evidence)
    if ions:
        isotope=endogenous_isotopes(parents,partners,seeds,args.positive_adducts)
        np.savez(loc/f"{section.id}.isotopes.npz",events=isotope)
        accepted,audit,fallback=matrix_observations(section,model,ions,args.saturation_intensity,
                                                    families=families,return_fallback=True)
        np.savez(loc/f"{section.id}.matrix.npz",events=accepted,fallback=fallback)
        write_table(loc/f"{section.id}.matrix.tsv",MATRIX_QC,
                    ((*row,"M" if row[1]==families[row[1]] else "M+1",ions[families[row[1]]].ion_name)
                     for row in audit))
    print(f"{section.id}: {int(sum(row[-1] for row in evidence))} chemical pair checks passed",flush=True)


def load_evidence(sections,out):
    results=[]
    for s in sections:
        with np.load(out/"topology"/f"{s.id}.npz") as data:
            records=(data["support"],data["centers"])
        rows=[(float(r["snr_cut"]),int(r["seed_index"]),r["pair"],int(r["paired_pixels"]),
               float(r["median_pair_error_ppm"]),float(r["spatial_r"]),float(r["median_partner_parent_ratio"]),
               r["passed"]=="True") for r in read_table(out/"topology"/f"{s.id}.tsv")]
        results.append((*records,rows))
    return results


MATRIX_QC=("section","matrix_index","ion_name","theoretical_mz","isolated_matches","saturation_exclusions",
           "intensity_cap","on_tissue_discovery","off_tissue_discovery","signed_on_minus_off_ppm","decision",
           "isotopologue","parent_anchor")


def collect_hybrid_anchors(sections,out,ions,families,ids,masses,held,cut):
    reports=[]
    support=np.zeros(len(ions),dtype=int)
    expected=masses+CARBON_13_SHIFT
    detected=[[] for _ in ids]
    coverage=np.zeros(len(ids),dtype=int)
    fallback_rows=[]
    for section in sections:
        reports.extend(read_table(out/"topology"/f"{section.id}.matrix.tsv"))
        with np.load(out/"topology"/f"{section.id}.matrix.npz") as d:
            events,fallback=d["events"],d["fallback"]
        training=section.discovery[events["pixel"]]
        support[np.unique(events["anchor"][training])] += 1
        fallback_rows.extend((section.id,ions[r["anchor"]].ion_name,int(r["pixel"]),
                              float(section.x[r["pixel"]]),float(section.y[r["pixel"]]),float(r["height"]),
                              bool(r["saturated"]),bool(r["broadened"]),bool(r["rescued"])) for r in fallback)
        with np.load(out/"topology"/f"{section.id}.isotopes.npz") as d:
            data=d["events"]
        learn=data[section.discovery[data["pixel"]]]
        for i,seed in enumerate(ids):
            match=learn[isotope_matches(learn,seed,expected[i])]
            detected[i].append(match)
            coverage[i] += len(match)>=3
    quality=[isotope_quality(np.concatenate(parts),ref,n,len(sections),cut)
             for parts,ref,n in zip(detected,expected,coverage)]
    good=np.array([q[-1] for q in quality],dtype=bool)
    # A candidate at the second step of an observed isotope ladder is
    # ambiguous at this resolving power, including as a separate M0 seed.
    present,ambiguous=isotope_promotion(masses,good)
    keep=~ambiguous
    write_table(out/"endogenous_isotope_qc.tsv",
                ("seed","m1_mz","sections","median_snr","isolated_fraction","spacing_error_ppm","promoted",
                 "parent_overlaps_m2"),
                ((i,ref,n,*q[:3],bool(pass_),bool(exclude))
                 for i,ref,n,q,pass_,exclude in zip(ids,expected,coverage,quality,present,ambiguous)))
    write_table(out/"matrix_isotope_fallback.tsv",
                ("section","parent_anchor","pixel","x","y","m0_intensity","saturated","broadened","rescued"),
                fallback_rows)
    reference=out/"reference_anchors.tsv"
    references=read_table(reference)
    if references and ambiguous.any():
        headings=tuple(references[0])
        excluded=set(ids[ambiguous])
        write_table(reference,headings,([r[key] for key in headings] for r in references
                                       if int(r["seed_index"]) not in excluded))
    write_table(out/"matrix_anchor_qc.tsv",MATRIX_QC,([r[key] for key in MATRIX_QC] for r in reports))
    index=np.flatnonzero(support)
    theoretical=np.array([ions[i].theoretical_mz for i in index])
    family=families[index]
    independent=np.unique(family)
    audit=np.isin(family,independent[2::4]) if len(independent)>=4 else np.zeros(len(index),dtype=bool)
    typed=[(ions[i].ion_name,ions[i].theoretical_mz,"matrix_M0" if i==families[i] else "matrix_M1",int(support[i]),bool(h),True,
            "M" if i==families[i] else "M+1",ions[families[i]].ion_name,int(support[i]))
           for i,h in zip(index,audit)]
    typed.extend((f"endogenous_{i}",m,"endogenous_M0",None,bool(h),False,"M",f"endogenous_{i}",None)
                 for i,m,h in zip(ids[keep],masses[keep],held[keep]))
    typed.extend((f"endogenous_{i} M+1 (13C)",m,"endogenous_M1",None,bool(h),False,"M+1",f"endogenous_{i}",int(n))
                 for i,m,h,n in zip(ids[present],expected[present],held[present],coverage[present]))
    write_table(out/"hybrid_calibration_anchors.tsv",
                ("name","reference_mz","anchor_source","sections_with_matrix_support",
                 "mass_held_out","theoretical_reference","isotopologue","parent_anchor","sections_with_anchor_support"),
                sorted(typed,key=lambda row:row[1]))
    return (index,theoretical,audit,family),present[keep],keep,fallback_rows


def main(argv=None):
    args=arguments(argv)
    ions=matrix_library(args.matrix_type,args.matrix_whitelist,args.polarity)
    if ions and ions[0].polarity=="negative" and args.positive_adducts:
        raise ValueError("Positive adduct evidence requires positive polarity")
    matrix_masses=stripping_masses(ions)
    if args.matrix_audit:
        if args.polarity is None:
            raise ValueError("Specify polarity when applying a matrix audit")
        audit_dir=args.matrix_audit
        approved=read_table(audit_dir/"approved_matrix_anchors.tsv")
        if not all("polarity" in r for r in approved):
            raise ValueError("Matrix audit references must record polarity")
        # M+1 is regenerated only from its compatible monoisotopic parent.
        from .matrix_db import matrix_ion
        ions=[matrix_ion(r["ion_name"],float(r["theoretical_mz"]),r["polarity"],True,
                         r.get("formula",""),1 if r["polarity"]=="positive" else -1)
              for r in approved if r["polarity"]==args.polarity and r["isotope_order"]=="M0"]
        if not ions:
            raise ValueError("Matrix audit has no approved monoisotopic references for this polarity")
        matrix_masses=np.unique([*stripping_masses(ions),*(float(r["theoretical_mz"])
                    for r in read_table(audit_dir/"matrix_strip_list.tsv") if r["polarity"]==args.polarity)])
    anchor_ions,families=matrix_isotope_library(ions)
    sections=inputs(args)
    guides=[read_calibration(args.guide_run,s) if args.guide_run else None for s in sections]
    out=args.output_dir
    phase_config={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(args).items()
                  if k not in ("phase","samples","output_dir") and
                  (v is not None or k not in ("matrix_type","matrix_whitelist","polarity","saturation_intensity","matrix_audit"))}
    if ions:
        phase_config["matrix_ions"]=[list(astuple(ion)) for ion in ions]
        phase_config["hybrid_anchor_schema"]=3
    if args.matrix_audit:
        phase_config["matrix_audit_sha256"]={name:hashlib.sha256((args.matrix_audit/name).read_bytes()).hexdigest()
                                             for name in ("approved_matrix_anchors.tsv","matrix_strip_list.tsv")}
    phase_config["sections"]=[s.id for s in sections]
    if args.phase in ("prepare","all"):
        out.mkdir(parents=True,exist_ok=False)
        for d in ("topology","calibration","histograms","events"):
            (out/d).mkdir()
        if args.guide_run:
            seeds=np.load(args.guide_run/"anchors.npy")
        else:
            seeds=proposal_seeds(sections,guides)
        if ions:
            seeds=seeds[(seeds>=500)&~matrix_overlap(seeds,matrix_masses,20)]
            write_table(out/"matrix_library.tsv",tuple(ions[0].__dataclass_fields__),map(astuple,ions))
            np.save(out/"matrix_stripping_masses.npy",matrix_masses)
        np.save(out/"seed_masses.npy",seeds)
        (out/"config.json").write_text(json.dumps(phase_config,indent=2)+"\n")
    else:
        prepared=json.loads((out/"config.json").read_text())
        if prepared.get("hybrid_anchor_schema")!=phase_config.get("hybrid_anchor_schema"):
            raise ValueError("Hybrid anchor format changed. Run --phase prepare in a new output directory")
        if prepared!=phase_config:
            raise ValueError("Phase parameters differ from the prepared run")
    if args.phase=="prepare":
        return
    seeds=np.load(out/"seed_masses.npy")
    selected=[i for i,s in enumerate(sections) if not args.samples or s.id in args.samples]
    if args.samples and {sections[i].id for i in selected}!=set(args.samples):
        raise ValueError("One or more sample IDs are absent")
    if args.phase in ("all","topology"):
        for i in selected:
            save_topology(sections[i],guides[i],seeds,args,anchor_ions,families,matrix_masses)
    if args.phase=="topology":
        return
    if args.phase in ("all","calibrate"):
        from .calibration import calibrate, resolution_power
        ids,masses,held,cut,counts=final_anchors(seeds,load_evidence(sections,out),out,hybrid=bool(ions))
        matrix=isotopes=None
        if ions:
            matrix,isotopes,keep,fallback=collect_hybrid_anchors(
                sections,out,anchor_ions,families,ids,masses,held,cut)
            ids,masses,held=ids[keep],masses[keep],held[keep]
        audit=calibrate(sections,out,ids,masses,held,cut,matrix,isotopes)
        if args.resolving_power is None and args.profiles is None and args.phase=="calibrate":
            raise ValueError("Supply --resolving-power or saved vendor --profiles for calibration")
        power=resolution_power(sections,masses,args.resolving_power,args.profiles)
        summary={"anchors":len(masses),"snr_used":cut,"anchors_snr20":counts[0],"anchors_snr15":counts[1],
                 "resolving_power":power,"verified_tissue_labels":all(s.tissue is not None for s in sections)}
        if matrix is not None:
            from .visualization import anchor_coverage
            m1=int(np.count_nonzero(matrix[0]!=matrix[3]))
            counts_by_source={"matrix_M0":len(matrix[0])-m1,"matrix_M1":m1,
                              "endogenous_M0":len(masses),"endogenous_M1":int(isotopes.sum())}
            saturated={(r[0],r[2]) for r in fallback if r[6]}
            rescued={(r[0],r[2]) for r in fallback if r[6] and r[8]}
            recovery=100*len(rescued)/len(saturated) if saturated else None
            points=sum(int(r["fit_control_points"]) for r in read_table(out/"calibration_qc.tsv"))
            summary.update(matrix_anchors=len(matrix[0]),endogenous_anchors=len(masses)+int(isotopes.sum()),
                           matrix_m_plus_1_anchors=m1,endogenous_m_plus_1_anchors=int(isotopes.sum()),
                           endogenous_parent_anchors=len(masses),matrix_library_entries=len(ions),
                           low_mass_matrix_anchors=len(matrix[0]),endogenous_snr_warning=counts[0]<10,
                           hybrid_supported=bool(len(matrix[0]) and len(masses)>=10),
                           anchor_sources={key:{"references":n,**audit[key]} for key,n in counts_by_source.items()},
                           matrix_saturated_m0_pixels=len(saturated),matrix_m1_rescued_pixels=len(rescued),
                           matrix_m1_saturation_recovery_pct=recovery,fit_control_points=points)
            anchor_coverage(out,sections,fallback,points)
        (out/"calibration_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(f"{len(masses)} endogenous references at SNR {cut:g}; effective resolving power {power:.0f}",flush=True)
    if args.phase=="calibrate":
        return

    from .kde_gradient import (geometry, histogram_section, modes_by_step, read_modes,
                               run_sweep, write_modes, write_precision)
    staged=json.loads((out/"calibration_summary.json").read_text())
    setup=geometry(sections,staged["resolving_power"])
    if args.phase in ("all","histogram"):
        for i in selected:
            histogram_section(sections[i],guides[i],out,setup,matrix_masses)
    if args.phase=="histogram":
        return
    if args.phase=="modes":
        write_modes(out,modes_by_step(sections,out,setup),setup)
        return
    if args.phase=="precision":
        modes=read_modes(out)
        for i in selected:
            write_precision(sections[i],guides[i],out,setup,modes,matrix_masses)
        return
    run_sweep(sections,out,setup,staged,args.max_fdr,guides,matrix_masses)
