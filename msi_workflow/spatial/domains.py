"""Joint MSI embedding and spatially aware metabolic-domain clustering."""


from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from ..tables import read_table as table
from ..preprocessing.normalization import normalize
from .advanced_clustering import fit_hdbscan, fit_hmrf, graph_autoencoder, umap_projection
from .clustering import (fit_predictor, fit_ssc, gaussian_smooth, leiden_partitions,
                         neighbor_voter, shared_neighbor_graph, snn_embedding, snn_leiden_partitions)

SEED = 241101
MIN_REGION_PIXELS = 50
AREA_FRACTION = .01
MIN_SIGNAL_DETECTION = .20


@dataclass
class Slice:
    id: str
    condition: str
    split: str
    x: np.ndarray
    y: np.ndarray
    scan: np.ndarray
    tic: np.ndarray
    signal: np.ndarray
    detected: np.ndarray
    pixel_idx: np.ndarray = None
    specimen_id: str = ""
    all_x: np.ndarray = None
    all_y: np.ndarray = None
    excluded: np.ndarray = None


def load_slices(run, features, analysis):
    data = []
    mz = np.array([float(row["mz"]) for row in features])
    for row in table(run/"manifest.tsv"):
        aid=row["acquisition_id"]
        with np.load(run/"matrix"/f"{aid}.npz") as matrix:
            masses=matrix["mz"]
            ix=np.searchsorted(masses,mz)
            if np.any(ix>=len(masses)) or not np.array_equal(masses[ix],mz):
                raise ValueError(f"{aid}: feature windows disagree with the stored matrix")
            values,valid=normalize(matrix["values"][:,ix],analysis["selected_normalization"],matrix["tic"],matrix["median"])
            valid &= matrix["roi"]!="off_tissue"
            if not analysis.get("segment_all_tissue"):
                valid &= matrix["roi"]==analysis["roi"]
            pixels={ (int(r["x"]),int(r["y"])):int(r["scan_order"])
                    for r in table(run/"maps"/f"{aid}_pixels.tsv") }
            all_x,all_y=matrix["x"],matrix["y"]
            excluded=np.where(matrix["roi"]=="off_tissue","off_tissue","unassigned")
            x,y=all_x[valid],all_y[valid]
            if not len(x):
                raise ValueError(f"{aid}: no valid acquired tissue pixels for segmentation")
            data.append(Slice(aid,row["condition"],row["split"],x,y,
                              np.array([pixels[xy] for xy in zip(x,y)]),matrix["tic"][valid],
                              values[valid],matrix["detected"][:,ix][valid],np.flatnonzero(valid),
                              row.get("specimen_id",""),all_x,all_y,excluded))
    return data


def subset(slice_, count, seed):
    return np.random.default_rng(seed).choice(len(slice_.x),min(count,len(slice_.x)),replace=False)


def embed(slices, train, feature_ok, scale, *, bench=False, n_pcs=15):
    if not train:
        raise ValueError("Expected training acquisitions")
    train_rate=np.array([slices[i].detected.mean(0) for i in train])
    include=feature_ok & ((train_rate >= MIN_SIGNAL_DETECTION).mean(0) >= .5)
    if include.sum()<20:
        raise ValueError("Fewer than 20 label-blind features are detected in enough learning sections")
    # Normalize to comparable scales across features. Center each section's
    # embedding independently, while preserving original values for quantitation.
    log = [np.log1p(slice_.signal[:,include]*scale) for slice_ in slices]
    center = log if bench else [block-np.median(block,axis=0) for block in log]
    fit_index={i:subset(slices[i],2000,SEED+i) for i in train}
    fit=np.concatenate([center[i][fit_index[i]] for i in train])
    if bench:
        mean = fit.mean(axis=0)
        std = fit.std(axis=0)
        selected = std>1e-8
        include[np.flatnonzero(include)[~selected]]=False
        if selected.sum()<20:
            raise ValueError("Fewer than 20 nonconstant training ions")
        standardized = [(block[:,selected]-mean[selected])/std[selected] for block in log]
        learning = np.concatenate([standardized[i][ix] for i,ix in fit_index.items()])
        if n_pcs>min(learning.shape):
            raise ValueError(f"Requested {n_pcs} PCs but fit has shape {learning.shape}")
        pca = PCA(n_components=n_pcs,svd_solver="randomized",random_state=SEED).fit(learning)
        return [pca.transform(block) for block in standardized],include,pca,fit_index,standardized
    lo,hi=np.quantile(fit,[.01,.99],axis=0)
    spread=np.clip(np.clip(fit,lo,hi).std(0),.1,None)
    pca=PCA(n_components=15,svd_solver="randomized",random_state=SEED).fit(np.clip(fit,lo,hi)/spread)
    projected=[pca.transform(np.clip(block,lo,hi)/spread) for block in center]
    return projected,include,pca,fit_index


def raster_neighbour_indices(slice_, connectivity=4):
    location={(int(x),int(y)):i for i,(x,y) in enumerate(zip(slice_.x,slice_.y))}
    offsets = [(1,0),(-1,0),(0,1),(0,-1)]
    if connectivity==8:
        offsets += [(1,1),(-1,1),(1,-1),(-1,-1)]
    return np.array([[location.get((x+dx,y+dy),-1)
                         for dx,dy in offsets]
                         for x,y in zip(slice_.x,slice_.y)])


def spatial_neighbours(slice_, values, adaptive=False, connectivity=4):
    neighbours = raster_neighbour_indices(slice_,connectivity)
    weights = (neighbours >= 0).astype(float)
    adjacent = values[np.maximum(neighbours, 0)]
    if adaptive:
        squared = np.sum((adjacent - values[:, None, :])**2, axis=2)
        distances = squared[(weights > 0) & (squared > 0)]
        if distances.size:
            weights *= np.exp(-squared / np.median(distances))
    total = weights.sum(axis=1, keepdims=True)
    return np.divide((adjacent * weights[:, :, None]).sum(axis=1), total,
                     out=values.copy(), where=total > 0)


def technical_association(labels,values):
    quartiles=np.unique(np.quantile(values,[.25,.50,.75]))
    return normalized_mutual_info_score(np.searchsorted(quartiles,values),labels)


def cover(labels,k):
    return np.bincount(labels[labels>=0],minlength=k)>=max(MIN_REGION_PIXELS,int(len(labels)*AREA_FRACTION))


def explained_variance(values,labels):
    values=np.asarray(values,dtype=float)
    mean=values.mean()
    total=np.sum((values-mean)**2)
    between=sum(len(v)*(v.mean()-mean)**2 for k in np.unique(labels) if len(v:=values[labels==k]))
    return float(between/total) if total else 0.


@dataclass(frozen=True)
class Trial:
    method: str
    domains: int
    neighbour_weight: float
    min_holdout_silhouette: float
    min_holdout_seed_ARI: float
    min_holdout_adequate_domains: int
    min_training_slices_per_domain: int
    scan_order_eta2: float
    tic_eta2: float
    min_holdout_neighbor_agreement: float
    max_holdout_isolated_fraction: float
    passed: bool
    seed_ari: float = np.nan
    coarse_overlap_ari: float = np.nan
    n_active_features: int = 0
    method_param: float = np.nan
    requested_k: int = None
    target_k: int = None
    noise_pixel_pct: float = 0.
    runtime_sec: float = 0.
    density_min_cluster_size: int = None


@dataclass
class Model:
    trial: Trial
    labels: list
    margins: list
    ssc_scores: np.ndarray = None


def spatial_quality(label, neighbors):
    valid = neighbors >= 0
    same = (label[np.maximum(neighbors, 0)] == label[:, None]) & valid
    supported = valid.any(axis=1)
    if not supported.any():
        return np.nan, np.nan
    return float(same.sum()/valid.sum()), float((~same.any(axis=1))[supported].mean())


def evaluate(method, k, weight, labels, repeat, slices, hold, fit_index, geometry,
             active, parameter, coarse, requested, target, runtime, density_size):
    valid = [cover(label,k) for label in labels]
    holdout_coverage = min(valid[i].sum() for i in hold)
    train_presence = np.min(np.sum([valid[i] for i in fit_index],axis=0)) if k else 0
    stability = min(adjusted_rand_score(labels[i], repeat[i]) for i in hold)
    seed_ari = min(adjusted_rand_score(labels[i], repeat[i]) for i in fit_index)
    silhouettes = []
    spatial = []
    for i, (index, distances, neighbors) in zip(hold, geometry):
        sample = labels[i][index]
        assigned = sample>=0
        known = sample[assigned]
        if 1 < len(np.unique(known)) < len(known):
            value = silhouette_score(distances[np.ix_(assigned,assigned)],known,metric="precomputed")
            silhouettes.append(value*assigned.mean())
        else:
            silhouettes.append(-1.)
        spatial.append(spatial_quality(labels[i], neighbors))
    scan = max(explained_variance(sl.scan, label) for sl,label in zip(slices,labels))
    tic = max(explained_variance(sl.tic, label) for sl,label in zip(slices,labels))
    passed = (k>=2 and holdout_coverage == k and train_presence >= int(np.ceil(.75*len(fit_index)))
              and stability >= .55 and max(scan,tic) <= .35)
    agreement, isolated = np.array(spatial).T
    overlap = [adjusted_rand_score(labels[i][idx], previous) for i,idx,previous in coarse]
    noise_pct = 100*sum(np.count_nonzero(y<0) for y in labels)/sum(map(len,labels))
    return Trial(method,k,weight,float(min(silhouettes)),float(stability),int(holdout_coverage),
                 int(train_presence),scan,tic,float(min(agreement)),float(max(isolated)),bool(passed),
                 float(seed_ari),float(np.mean(overlap)) if overlap else np.nan,active,float(parameter),
                 requested,target,float(noise_pct),float(runtime),density_size)


def choose_trial(trials):
    basis = [row for row in trials if row.passed] or trials
    best = max(row.min_holdout_silhouette for row in basis)
    return min((row for row in basis if row.min_holdout_silhouette >= best-.015),
               key=lambda row: (row.domains, -row.min_holdout_seed_ARI,
                                row.neighbour_weight, row.method))


def training_edges(slices, fit_index):
    edges = []
    offset = 0
    for i, indices in fit_index.items():
        back = np.full(len(slices[i].x),-1,dtype=int)
        back[indices] = offset+np.arange(len(indices))
        adjacent = raster_neighbour_indices(slices[i])[indices]
        targets = np.where(adjacent>=0,back[np.maximum(adjacent,0)],-1)
        sources = np.broadcast_to(back[indices,None],targets.shape)
        edge = targets>sources
        edges.append(np.column_stack((sources[edge],targets[edge])))
        offset += len(indices)
    return np.concatenate(edges)


def previous_labels(slices, masks):
    if masks is None:
        return []
    matches = []
    for i,sl in enumerate(slices):
        path = masks/f"{sl.id}.tsv"
        if path.is_file():
            prior = {(float(row["x"]),float(row["y"])):row["roi"] for row in table(path)
                     if row["roi"].startswith("domain_")}
            keep = [(j,prior[xy]) for j,xy in enumerate(zip(sl.x,sl.y)) if xy in prior]
            if len(keep)>1:
                idx,labels = zip(*keep)
                matches.append((i,np.array(idx),labels))
    return matches


def fit_models(slices, projected, fit_index, domains=None, spatial_weight=None, methods=("kmeans",),
               *, ions=None, resolution=None, resolutions=(.2,.4,.6,.8,1.,1.2),
               shrinkage=(.5,3.,6.), spatial_radius=1, coarse_masks=None, spatial_weights=None,
               betas=(.5,1.5), min_cluster_size=150, connectivity=4, gae_epochs=35, ssc_kernel="gaussian",
               snn_neighbors=20, snn_prune=1/15, fit_all=False):
    from sklearn.metrics import euclidean_distances

    hold = [i for i,sl in enumerate(slices) if sl.split=="holdout"]
    if not hold:
        if not fit_all:
            raise ValueError("Expected at least one held-out acquisition")
        hold = list(range(len(slices)))
    adjacent = [raster_neighbour_indices(sl) for sl in slices]
    parity = [(sl.x+sl.y)%2 for sl in slices]
    geometry = []
    for i in hold:
        ix = subset(slices[i],1200,SEED+2*i)
        geometry.append((ix,euclidean_distances(projected[i][ix]),adjacent[i]))
    models, failures = [], []
    counts = (3,4,5,6) if domains is None else ((domains,) if isinstance(domains,int) else tuple(domains))
    coarse = previous_labels(slices,coarse_masks)
    feature_count = ions[0].shape[1] if ions is not None else projected[0].shape[1]
    weights_grid = spatial_weights or ((spatial_weight,) if spatial_weight is not None else (.25,.50))
    resolution_grid = (resolution,) if resolution is not None else resolutions

    def fail(method,weight,k,parameter,error):
        failures.append((method,weight,k,parameter,str(error)))
        print(f"Skipping {method} trial ({k or 'automatic K'}, parameter {parameter}): {error}",flush=True)

    def record(method,k,weight,outputs,alternate,parameter,started,requested,score=None,density=None,shared=0):
        labels,margins = map(list,zip(*outputs))
        alternate_labels = [item[0] for item in alternate]
        active = int(np.any(score!=0,axis=0).sum()) if score is not None else feature_count
        target = min(counts,key=lambda value:(abs(value-k),value))
        elapsed = perf_counter()-started+shared
        trial = evaluate(method,k,weight,labels,alternate_labels,slices,hold,fit_index,
                         geometry,active,parameter,coarse,requested,target,elapsed,density)
        learning = np.concatenate([labels[i][ix] for i,ix in fit_index.items()])
        order = np.argsort(-np.bincount(learning[learning>=0],minlength=k),kind="stable")
        rename = np.argsort(order)
        assignments = [np.where(y>=0,rename[np.maximum(y,0)],-1) for y in labels] if k else labels
        models.append(Model(trial,assignments,margins,score[order] if score is not None else None))

    def fit_data(blocks):
        return np.concatenate([blocks[i][ix] for i,ix in fit_index.items()])

    snn_graph = None
    snn_queries = {}
    snn_error = None
    snn_runtime = 0.
    if {"snn","snn_leiden"}.intersection(methods):
        started = perf_counter()
        try:
            snn_graph = shared_neighbor_graph(fit_data(projected),snn_neighbors,snn_prune)
        except (ValueError,RuntimeError) as error:
            snn_error = error
        snn_runtime = (perf_counter()-started)/sum(method in ("snn","snn_leiden") for method in methods)

    for method in methods:
        print(f"Fitting segmentation method {method}",flush=True)
        if method=="umap_hdbscan":
            started = perf_counter()
            try:
                a,b = (umap_projection(projected,fit_index,seed) for seed in (SEED,SEED+1))
            except (ValueError,RuntimeError,ImportError) as error:
                fail(method,0,"","",error)
                continue
            shared = (perf_counter()-started)/len(resolution_grid)
            for value in resolution_grid:
                started = perf_counter()
                size = max(2,round(min_cluster_size/value))
                try:
                    k,outputs = fit_hdbscan(*a,size)
                    _,repeat = fit_hdbscan(*b,size)
                    record(method,k,0,outputs,repeat,value,started,None,density=size,shared=shared)
                except (ValueError,RuntimeError,ImportError) as error:
                    fail(method,0,"",value,error)
            continue

        if method in ("snn","snn_leiden") and snn_error is not None:
            fail(method,0,"","",snn_error)
            continue
        if method in ("spatial_leiden","snn_leiden"):
            for weight in (weights_grid if method=="spatial_leiden" else (0.,)):
                try:
                    started = perf_counter()
                    if method=="spatial_leiden":
                        partitions,search = leiden_partitions(fit_data(projected),training_edges(slices,fit_index),
                                                              weight,resolution_grid,SEED)
                        shared = (perf_counter()-started)/len(partitions)
                    else:
                        partitions,search = snn_leiden_partitions(snn_graph,resolution_grid,SEED)
                        shared = (perf_counter()-started+snn_runtime)/len(partitions)
                    cache = snn_queries if method=="snn_leiden" else {}
                    for value,pair in partitions.items():
                        started = perf_counter()
                        neighbors = search.n_neighbors if method=="snn_leiden" else 15
                        a,b = (neighbor_voter(search,label,cache,neighbors) for label in pair)
                        k = int(pair[0].max())+1
                        record(method,k,weight,[a(x) for x in projected],[b(x) for x in projected],
                               value,started,None,shared=shared)
                except (ValueError,RuntimeError,ImportError) as error:
                    fail(method,weight,"","",error)
            continue

        setup = perf_counter()
        try:
            if method=="ssc":
                combined = [gaussian_smooth(sl,x,spatial_radius,adaptive=ssc_kernel=="adaptive")
                            for sl,x in zip(slices,ions)]
            elif method=="spatial_gae":
                latent = [graph_autoencoder(projected,adjacent,fit_index,seed,gae_epochs)
                          for seed in (SEED,SEED+1)]
                combined = latent[0]
            else:
                combined = projected
        except (ValueError,RuntimeError,ImportError) as error:
            fail(method,0,"","",error)
            continue
        spatial = method in ("sa_kmeans","spatial_pca_kmeans","spatial_pca_gmm","adaptive-kmeans")
        weights = weights_grid if spatial else (0.,)
        parameters = shrinkage if method=="ssc" else betas if method=="hmrf" else (np.nan,)
        neighbors = [spatial_neighbours(sl,x,adaptive=(method=="adaptive-kmeans"),connectivity=connectivity)
                     for sl,x in zip(slices,projected)] if spatial and any(weights) else None
        shared = (perf_counter()-setup)/(len(counts)*len(weights)*len(parameters))
        for weight in weights:
            blocks = [(1-weight)*x+weight*y for x,y in zip(projected,neighbors)] if weight else combined
            training = fit_data(blocks)
            graph = None
            if method=="snn":
                started = perf_counter()
                try:
                    graph = (*snn_embedding(snn_graph,max(counts),SEED),snn_queries)
                except (ValueError,RuntimeError) as error:
                    fail(method,weight,"","",error)
                    continue
                shared += (perf_counter()-started+snn_runtime)/len(counts)
            for k in counts:
                for parameter in parameters:
                    started = perf_counter()
                    score = None
                    try:
                        if method=="hmrf":
                            a,b = (fit_hmrf(blocks,adjacent,parity,fit_index,k,parameter,seed)
                                   for seed in (SEED,SEED+1))
                            outputs,repeat = ([fit(i) for i in range(len(slices))] for fit in (a,b))
                        elif method=="spatial_gae":
                            a,b = (fit_predictor("kmeans",fit_data(z),k,seed)
                                   for z,seed in zip(latent,(SEED,SEED+1)))
                            outputs,repeat = [a(x) for x in latent[0]],[b(x) for x in latent[1]]
                        else:
                            if method=="ssc":
                                (a,score),(b,_) = (fit_ssc(training,k,seed,parameter) for seed in (SEED,SEED+1))
                            else:
                                a,b = (fit_predictor(method,training,k,seed,graph) for seed in (SEED,SEED+1))
                            outputs,repeat = [a(x) for x in blocks],[b(x) for x in blocks]
                        record(method,k,weight,outputs,repeat,parameter,started,k,score=score,shared=shared)
                    except (ValueError,RuntimeError,ImportError) as error:
                        fail(method,weight,k,parameter,error)
    if not models:
        raise ValueError(f"No segmentation trials completed: {failures}")
    return models,failures


def name(i):
    return "domain_noise" if i<0 else f"domain_{i+1}"


def slug(aid):
    return "-".join(aid.split("-")[-2:])
