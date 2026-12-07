"""Publish Stage 09 candidates, label alignment, and reproducibility tables."""

from dataclasses import astuple, fields

import numpy as np
from scipy.sparse import csr_matrix

from .benchmark import align_labels, ari, best_model, consensus, labels_for_all, roi, write_masks
from .clustering import PARADIGMS
from .domains import AREA_FRACTION, MIN_REGION_PIXELS, Trial, name
from .sweep_plots import plot_dashboard, plot_section
from ..tables import write_table


def select_peers(models, methods, counts):
    peers = {}
    for target in counts:
        peers[target] = {}
        for method in methods:
            options = [m for m in models if (m.trial.method,m.trial.target_k)==(method,target)]
            if options:
                gap = min(abs(m.trial.domains-target) for m in options)
                peers[target][method] = best_model([m for m in options if abs(m.trial.domains-target)==gap])
    return peers


def align_strata(models, peers, primary, reference_method, training):
    aligned = {}
    references = {}
    for target,peers_at_k in peers.items():
        if not peers_at_k:
            continue
        reference = peers_at_k.get(reference_method) or best_model(list(peers_at_k.values()))
        references[target] = reference
        max_by_method = {method:max(m.trial.domains for m in models
                                    if (m.trial.target_k,m.trial.method)==(target,method))
                         for method in peers_at_k}
        cursor = reference.trial.domains
        offsets = {}
        for method,length in max_by_method.items():
            offsets[method] = cursor
            cursor += length
        candidates = [m for m in models if m.trial.target_k==target]
        local = {}
        for model in candidates:
            if model is reference:
                mapping = np.arange(model.trial.domains)
            else:
                mapping = align_labels(reference.labels,model.labels,training,model.trial.domains,
                                       offsets[model.trial.method])
            local[id(model)] = mapping
        if target==primary.trial.target_k:
            compact = sorted(set(local[id(primary)]))
            compact.extend(i for i in sorted({j for mapping in local.values() for j in mapping}) if i not in compact)
        else:
            compact = sorted({j for mapping in local.values() for j in mapping})
        relabel = {value:i for i,value in enumerate(compact)}
        for model in candidates:
            mapping = np.array([relabel[j] for j in local[id(model)]],dtype=int)
            labels = [np.where(y>=0,mapping[np.maximum(y,0)],-1) for y in model.labels] if mapping.size else model.labels
            aligned[id(model)] = (labels,mapping)
    return aligned,references


def measure_sections(slices, labels, margins, mapping):
    """Yield per-section coverage and grouped ion detection counts."""
    for sl,y,confidence in zip(slices,labels,margins):
        groups = sorted(mapping)
        if (y<0).any():
            groups.append(-1)
        members = np.array([y==j for j in groups])
        sizes = members.sum(axis=1)
        detected = csr_matrix(members.astype(np.int32)) @ sl.detected.astype(np.int32)
        total = detected.sum(axis=0)
        for j,group in enumerate(groups):
            count = sizes[j]
            mask = members[j]
            yield (sl,group,count,count/len(y),float(np.median(sl.tic[mask])) if count else "",
                   float(np.mean(confidence[mask]>=.10)) if count else "",detected[j],total,len(y))
        yield (sl,None,len(y),1.,float(np.median(sl.tic)),
               float(np.mean(confidence>=.10)),None,None,len(y))


def marker_and_coverage(models, slices, aligned, trial_ids, features, used, out):
    import csv

    used_columns = {f:i for i,f in enumerate(np.flatnonzero(used))}
    with (out/"region_coverage.tsv").open("w",newline="") as coverage, (out/"domain_markers.tsv").open("w",newline="") as markers:
        area_writer = csv.writer(coverage,delimiter="\t")
        marker_writer = csv.writer(markers,delimiter="\t")
        area_writer.writerow(("trial_id","method","effective_n_domains","acquisition_id","specimen_id",
                    "condition","split","roi","n_pixels","pct_on_tissue_area","median_tic",
                    "acquisition","region","pixels","area_fraction","fraction_margin_at_least_0.10","included"))
        marker_writer.writerow(("trial_id","method","roi","feature_id","mz_center","in_domain_det_rate",
                    "out_domain_det_rate","log2_enrichment","ssc_score"))
        for model in models:
            labels,mapping = aligned[id(model)]
            trial = model.trial
            key = trial_ids[id(model)]
            inside = {}; outside = {}
            for sl,group,count,area,tic,strong,detected,total,n in measure_sections(slices,labels,model.margins,mapping):
                region = "whole" if group is None else name(group)
                supported = count>=max(MIN_REGION_PIXELS,int(n*AREA_FRACTION))
                area_writer.writerow((key,trial.method,trial.domains,sl.id,sl.specimen_id,sl.condition,sl.split,
                    region,count,100*area,tic,sl.id,region,count,area,strong,supported))
                if group is None or group<0:
                    continue
                if count:
                    inside.setdefault(group,[]).append(detected/count)
                if count<n:
                    outside.setdefault(group,[]).append((total-detected)/(n-count))
            missing = np.full(len(features),np.nan)
            for original,group in enumerate(mapping):
                a = np.mean(inside[group],axis=0) if group in inside else missing
                b = np.mean(outside[group],axis=0) if group in outside else missing
                fc = np.log2((a+1e-4)/(b+1e-4))
                for i,feature in enumerate(features):
                    score = model.ssc_scores[original,used_columns[i]] if model.ssc_scores is not None and i in used_columns else ""
                    marker_writer.writerow((key,trial.method,name(group),feature.get("feature_id",f"feature_{i+1}"),
                                            feature["mz"],a[i],b[i],fc[i],score))


def pairwise_rows(peers, methods, ids, training, holdout):
    from itertools import combinations

    for target,group in peers.items():
        for a,b in combinations(methods,2):
            ma,mb = group.get(a),group.get(b)
            ka,kb = [m.trial.domains if m else "" for m in (ma,mb)]
            scores = [ari(ma.labels,mb.labels,part) for part in
                      (training,holdout,[*training,*holdout])] if ma and mb else ["","",""]
            yield (target,ka if ka==kb else "",ka,kb,a,ids[id(ma)] if ma else "",b,ids[id(mb)] if mb else "",*scores)


def realized_peers(models, methods, requested):
    groups = {}
    for k in sorted(set(requested)|{m.trial.domains for m in models if m.trial.domains>=2}):
        group = {}
        for method in methods:
            exact = [m for m in models if (m.trial.method,m.trial.domains)==(method,k)]
            if exact:
                group[method] = best_model(exact)
        if k in requested or len(group)>1:
            groups[k] = group
    return groups


def publish_sweep(out,slices,models,primary,methods,counts,reference_method,features,used,pitch):
    train = [i for i,sl in enumerate(slices) if sl.split in ("train","training")]
    holdout = [i for i,sl in enumerate(slices) if sl.split=="holdout"]
    trial_ids = {id(m):f"trial_{i:03d}" for i,m in enumerate(models,1)}
    folders = {id(m):f"roi_masks_{m.trial.method}_k{m.trial.target_k}_{trial_ids[id(m)]}" for m in models}
    peers = select_peers(models,methods,counts)
    peers[primary.trial.target_k][primary.trial.method] = primary
    aligned,references = align_strata(models,peers,primary,reference_method,train)
    primary_labels,_ = aligned[id(primary)]
    write_masks(out/"roi_masks",slices,primary_labels,primary.margins,pitch)
    for model in models:
        write_masks(out/folders[id(model)],slices,aligned[id(model)][0],model.margins,pitch)
    exact = realized_peers(models,methods,counts)
    exact.setdefault(primary.trial.domains,{})[primary.trial.method] = primary
    pairs = list(pairwise_rows(exact,methods,trial_ids,train,holdout))
    pair_fields = ("realized_k_a","realized_k_b","method_a","trial_a","method_b","trial_b",
                   "train_ari","heldout_ari","overall_ari")
    write_table(out/"pairwise_method_ari.tsv",("realized_k",*pair_fields),
                [(k,*row) for k,_,*row in pairs])
    write_table(out/"pairwise_target_bucket_ari.tsv",("target_k","common_realized_k",*pair_fields),
                pairwise_rows(peers,methods,trial_ids,train,holdout))

    fields_ = tuple(field.name for field in fields(Trial))
    headers = ("trial_id","paradigm","effective_n_domains","resolution_or_shrinkage",
               "spatial_weight","n_clustering_features","heldout_stability","mean_peer_ari",
               "tech_confounded_warn","selected","mask_dir",*fields_)
    records = {}
    for model in models:
        t = model.trial
        other = [peer for method,peer in exact.get(t.domains,{}).items() if method!=t.method]
        peer_ari = float(np.mean([ari(model.labels,peer.labels,holdout) for peer in other])) if other else ""
        records[id(model)] = (trial_ids[id(model)],PARADIGMS.get(t.method,"legacy"),t.domains,
            t.method_param,t.neighbour_weight,int(used.sum()),t.min_holdout_seed_ARI,peer_ari,
            max(t.scan_order_eta2,t.tic_eta2)>.35,model is primary,folders[id(model)],*astuple(t))
    write_table(out/"segmentation_trials.tsv",headers,[records[id(m)] for m in models])
    write_table(out/"segmentation_method_comparison.tsv",headers,
                [records[id(m)] for group in peers.values() for m in group.values()])
    marker_and_coverage(models,slices,aligned,trial_ids,features,used,out)

    overlay = out/"overlays"
    overlay.mkdir()
    vote_folder = out/"consensus_masks"
    vote_folder.mkdir()
    for i,sl in enumerate(slices):
        vote_rows = []
        votes = {}
        for target,group in peers.items():
            if len(group)<2:
                continue
            reference_idx = list(group).index(references[target].trial.method)
            values = [aligned[id(m)][0][i] for m in group.values()]
            results = consensus(values,reference_idx)
            votes[target] = results
            winner,agreement,entropy,tied = results
            for idx,x,y,label,detail in labels_for_all(sl,winner,list(zip(agreement,entropy,tied))):
                vote_rows.append((sl.id,idx,x,y,target,roi(label),*(detail or ("","","")),len(group)))
        if vote_rows:
            write_table(vote_folder/f"{sl.id}.tsv",("acquisition_id","pixel_idx","x","y","target_k",
                "consensus_roi","agreement_fraction","disagreement_entropy","is_tie","methods_voting"),vote_rows)
        plot_section(overlay,sl,i,targets=counts,methods=methods,models=models,peers=peers,
                     aligned=aligned,primary=primary,votes=votes)
    plot_dashboard(out/"method_resolution_benchmark.png",models,methods,peers,
                   pairs,aligned,primary,train,int(used.sum()))
    return primary_labels,{str(k):m.trial.method for k,m in references.items()}
