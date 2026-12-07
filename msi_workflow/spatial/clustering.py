"""Fit intensity-based segmentation models and project unseen MSI pixels."""

import numpy as np
from scipy.sparse import csr_matrix, triu
from sklearn.cluster import BisectingKMeans, KMeans, MiniBatchKMeans
from sklearn.manifold import spectral_embedding
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors


METHODS = ("kmeans","bisecting_kmeans","gmm","sa_kmeans","ssc","hmrf",
           "spatial_leiden","umap_hdbscan","spatial_gae","snn","snn_leiden")
RESOLUTION_METHODS = ("spatial_leiden","umap_hdbscan","snn_leiden")
PARADIGMS = {method:family for family,group in (
    ("classical",METHODS[:3]),("spatial_statistical",METHODS[3:6]),
    ("graph_manifold",METHODS[6:8]+METHODS[9:]),("deep_spatial_graph",(METHODS[8],)))
    for method in group}
LEGACY_METHODS = ("kmeans", "gmm", "snn", "adaptive-kmeans", "spatial_pca_kmeans", "spatial_pca_gmm")


def shared_neighbor_graph(training, neighbors=20, prune=1/15):
    """Use Jaccard-overlap weights on the union of directed kNN edges."""
    if len(training)<3:
        raise ValueError("SNN needs at least three training pixels")
    count = min(neighbors, len(training) - 1)
    search = NearestNeighbors(n_neighbors=count).fit(training)
    indices = search.kneighbors(return_distance=False)
    rows = np.repeat(np.arange(len(training)), count)
    graph = csr_matrix((np.ones(len(rows)), (rows, indices.ravel())),
                       shape=(len(training), len(training)))
    candidates = graph.maximum(graph.T)
    overlap = (graph @ graph.T).multiply(candidates).tocsr()
    overlap.data /= 2 * count - overlap.data
    overlap.data[overlap.data <= prune] = 0
    overlap.eliminate_zeros()
    if overlap.nnz == 0:
        raise ValueError("No shared-nearest-neighbor edges survived graph pruning")
    return overlap,search


def snn_embedding(graph, dimensions, seed):
    overlap,search = graph
    coords = spectral_embedding(overlap,n_components=dimensions,
                                drop_first=False,random_state=seed)
    return coords,search


def normalized_rows(values):
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, lengths, out=np.zeros_like(values), where=lengths > 0)


def fit_predictor(method, training, k, seed, graph=None):
    """Return a frozen predictor of domain labels and model-specific margins."""
    if method == "snn":
        coords, search, cache = graph
        model = MiniBatchKMeans(k, batch_size=2048, n_init=5, random_state=seed)
        assigned = model.fit_predict(normalized_rows(coords[:, :k]))

        return neighbor_voter(search,assigned,cache,search.n_neighbors)

    if method in ("gmm", "spatial_pca_gmm"):
        model = GaussianMixture(k, covariance_type="diag", reg_covar=1e-5,
                                n_init=2, random_state=seed).fit(training)
        if not model.converged_:
            raise ValueError("Gaussian mixture did not converge")

        def predict(values):
            probability = model.predict_proba(values)
            return probability.argmax(axis=1), probability.max(axis=1)

        return predict

    if method=="bisecting_kmeans":
        model = BisectingKMeans(n_clusters=k,n_init=3,random_state=seed).fit(training)
    elif method=="kmeans":
        model = KMeans(n_clusters=k,n_init=5,random_state=seed).fit(training)
    else:
        model = MiniBatchKMeans(k,batch_size=2048,n_init=5,random_state=seed).fit(training)

    def predict(values):
        distances = model.transform(values)
        nearest = np.partition(distances, 1, axis=1)[:, :2]
        ratio = np.divide(nearest[:, 0], nearest[:, 1], out=np.ones(len(nearest)),
                          where=nearest[:, 1] > 0)
        return distances.argmin(axis=1), 1-ratio

    return predict


def probability_margin(votes):
    top = np.partition(votes, -2, axis=1)[:, -2:]
    return top[:, 1]-top[:, 0]


def fit_ssc(training, k, seed, shrinkage):
    """Fit Gaussian-smoothed, spatial shrunken centroids in ion space."""
    from scipy.special import softmax

    labels = MiniBatchKMeans(k, batch_size=2048, n_init=3, random_state=seed).fit_predict(training)
    mean = training.mean(axis=0)
    total_ss = np.square(training).sum(axis=0)
    for _ in range(50):
        groups = labels[:, None] == np.arange(k)
        counts = groups.sum(axis=0)
        if np.any(counts < 2):
            raise ValueError("SSC collapsed a training domain")
        centers = (groups.T.astype(training.dtype) @ training) / counts[:, None]
        residual_ss = total_ss - counts @ np.square(centers)
        spread = np.sqrt(np.maximum(residual_ss,0)/(len(training)-k))
        deviation = np.maximum(spread + np.median(spread),1e-8)
        denominator = np.sqrt(1/counts[:, None]-1/len(training))*deviation
        score = (centers-mean)/denominator
        score = np.sign(score)*np.maximum(np.abs(score)-shrinkage,0)
        active = np.any(score != 0,axis=0)
        if not active.any():
            raise ValueError("SSC shrinkage removed all ions")
        scaled_centroids = (mean + score*denominator)[:, active]/deviation[active]
        centroids_sq = np.square(scaled_centroids).sum(axis=1)
        logits = 2*(training[:,active]/deviation[active]) @ scaled_centroids.T-centroids_sq
        updated = logits.argmax(axis=1)
        if np.array_equal(updated, labels):
            break
        labels = updated
    if np.unique(updated).size != k:
        raise ValueError("SSC prediction collapsed a training domain")

    def predict(values):
        logits = 2*(values[:,active]/deviation[active]) @ scaled_centroids.T-centroids_sq
        p = softmax(logits/2,axis=1)
        return p.argmax(axis=1),p.max(axis=1)

    return predict, score


def gaussian_smooth(section, values, radius, adaptive=False):
    """Average in a native raster disk with optional spectral edge weighting."""
    lookup = {(int(x),int(y)):i for i,(x,y) in enumerate(zip(section.x,section.y))}
    rows, cols, weights = [], [], []
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            if dx*dx + dy*dy > radius*radius:
                continue
            at = np.array([lookup.get((x+dx,y+dy),-1) for x,y in lookup])
            valid = at>=0
            rows.extend(np.flatnonzero(valid))
            cols.extend(at[valid])
            weights.extend(np.full(valid.sum(),np.exp(-(dx*dx+dy*dy)/(2*(radius/2)**2))))
    if adaptive:
        row,col = np.asarray(rows),np.asarray(cols)
        distance = np.square(values[row]-values[col]).sum(axis=1)
        positive = distance[distance>0]
        if positive.size:
            weights = np.asarray(weights)*np.exp(-distance/np.median(positive))
    kernel = csr_matrix((weights,(rows,cols)),shape=(len(values),len(values)))
    return (kernel @ values)/np.asarray(kernel.sum(axis=1))


def leiden_partitions(training, raster_edges, weight, resolutions, seed):
    """Fit actual igraph Leiden partitions at common candidate resolutions."""
    count = min(20,len(training)-1)
    search = NearestNeighbors(n_neighbors=count).fit(training)
    distances,indices = search.kneighbors()
    squared = np.square(distances.ravel())
    positive = squared[squared>0]
    bandwidth = np.median(positive) if positive.size else 1.
    feature = csr_matrix((np.exp(-squared/bandwidth),
                         (np.repeat(np.arange(len(training)),count),indices.ravel())),
                         shape=(len(training),len(training)))
    feature = triu(feature.maximum(feature.T),k=1,format="csr")
    joint = feature*(1-weight)/feature.sum()
    if weight and len(raster_edges):
        u,v = raster_edges.T
        spatial = csr_matrix((np.full(len(u),weight/len(u)),(u,v)),shape=feature.shape)
        joint += spatial
    elif weight == 1:
        raise ValueError("No native adjacency edges in the Leiden training graph")
    return igraph_partitions(joint,resolutions,seed),search


def snn_leiden_partitions(graph, resolutions, seed):
    """Partition the shared-neighbor graph, retaining isolated vertices as noise."""
    adjacency,search = graph
    active = np.flatnonzero(np.asarray(adjacency.getnnz(axis=1))>0)
    partitions = igraph_partitions(triu(adjacency[active][:,active],k=1),resolutions,seed)
    restored = {}
    for value,pair in partitions.items():
        labels = [np.full(adjacency.shape[0],-1,dtype=int) for _ in pair]
        for grouping,result in zip(pair,labels):
            result[active] = grouping
        restored[value] = tuple(labels)
    return restored,search


def igraph_partitions(adjacency, resolutions, seed):
    """Run the shared, weighted R igraph partitioner for two independent seeds."""
    from pathlib import Path
    import shutil
    import subprocess
    import tempfile

    if not shutil.which("Rscript"):
        raise ValueError("Leiden requires Rscript with the igraph package")
    n = adjacency.shape[0]
    edges = adjacency.tocoo()
    live = edges.data>0
    if not live.any():
        raise ValueError("Leiden input graph has no positive edges")
    with tempfile.TemporaryDirectory(prefix="msi-leiden-") as temp:
        graph_file = Path(temp)/"edges.tsv"
        output = Path(temp)/"partitions.tsv"
        np.savetxt(graph_file,np.column_stack((edges.row[live]+1,edges.col[live]+1,edges.data[live])),
                   fmt=("%d","%d","%.12g"),delimiter="\t")
        command = ["Rscript",str(Path(__file__).with_name("leiden.R")),str(graph_file),
                   str(output),str(n),str(seed),",".join(map(str,resolutions)) if resolutions else "auto"]
        result = subprocess.run(command,capture_output=True,text=True)
        if result.returncode:
            raise ValueError(result.stderr.strip() or "igraph Leiden failed")
        rows = np.loadtxt(output,delimiter="\t",ndmin=2)
    return {row[0]:(row[1:1+n].astype(int),row[1+n:].astype(int)) for row in rows}


def neighbor_voter(search, labels, cache, neighbors=15):
    """Project via training-neighbor votes and let noise vertices abstain."""
    k = int(labels.max())+1

    def predict(values):
        if not k:
            return np.full(len(values),-1,dtype=int),np.zeros(len(values))
        key = id(values)
        if key not in cache:
            cache[key] = search.kneighbors(values,n_neighbors=min(neighbors,len(labels)),return_distance=False)
        assigned = labels[cache[key]]
        rows,voters = np.where(assigned>=0)
        counts = np.zeros((len(values),k),dtype=np.int16)
        np.add.at(counts,(rows,assigned[rows,voters]),1)
        votes = counts/assigned.shape[1]
        label = np.where(counts.any(axis=1),counts.argmax(axis=1),-1)
        return label,probability_margin(votes) if k>1 else votes[:,0]

    return predict
