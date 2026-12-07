"""Inductive MSI models for Potts, density, and graph-autoencoder clustering."""

import numpy as np
from scipy.special import softmax
from sklearn.cluster import MiniBatchKMeans


def potts_assignment(unary, neighbors, parity, beta, initial=None, iterations=10):
    """Infer a Potts partition using checkerboard iterated conditional modes."""
    labels = unary.argmax(axis=1) if initial is None else initial.copy()
    domains = np.arange(unary.shape[1])
    rows = [np.flatnonzero(parity==side) for side in (0,1)]

    def local(index):
        adjacent = neighbors[index]
        votes = ((labels[np.maximum(adjacent,0),None]==domains)
                 & (adjacent[:,:,None]>=0)).sum(axis=1)
        return unary[index]+beta*votes

    for _ in range(iterations):
        previous = labels.copy()
        for index in rows:
            labels[index] = local(index).argmax(axis=1)
        if np.array_equal(labels,previous):
            break
    probabilities = softmax(local(np.arange(len(labels))),axis=1)
    return labels,probabilities[np.arange(len(labels)),labels]


def fit_hmrf(blocks, neighbors, parity, fit_index, k, beta, seed):
    """Fit diagonal Gaussian emissions with hard EM and native Potts edges."""
    sample = np.concatenate([blocks[i][ix] for i,ix in fit_index.items()])
    initial = MiniBatchKMeans(k,batch_size=2048,n_init=3,random_state=seed).fit(sample)
    labels = {i:initial.predict(blocks[i]) for i in fit_index}
    variance_floor = np.maximum(.03*sample.var(axis=0),1e-6)

    def unary(values):
        inv = 1/variance
        return (-.5*((values*values)@inv.T - 2*values@(centers*inv).T
                     + np.sum(centers*centers*inv+np.log(variance),axis=1))
                + np.log(prior))

    for _ in range(15):
        y = np.concatenate([labels[i][ix] for i,ix in fit_index.items()])
        membership = (y[:,None]==np.arange(k)).astype(sample.dtype)
        count = membership.sum(axis=0)
        if (count<2).any():
            raise ValueError("HMRF training collapsed a domain")
        centers = membership.T @ sample / count[:,None]
        variance = np.maximum(membership.T @ (sample*sample)/count[:,None]-centers*centers,
                              variance_floor)
        prior = (count+1)/(len(sample)+k)
        updated = {i:potts_assignment(unary(blocks[i]),neighbors[i],parity[i],beta,labels[i])[0]
                   for i in fit_index}
        if all(np.array_equal(labels[i],updated[i]) for i in labels):
            break
        labels = updated

    def predict(index):
        return potts_assignment(unary(blocks[index]),neighbors[index],parity[index],beta)

    return predict


def umap_projection(blocks, fit_index, seed):
    try:
        import umap
    except ImportError as error:
        raise ValueError("umap_hdbscan requires umap-learn and its runtime dependencies") from error
    training = np.concatenate([blocks[i][ix] for i,ix in fit_index.items()])
    reducer = umap.UMAP(n_neighbors=min(20,len(training)-1),n_components=6,n_epochs=150,
                        random_state=seed,transform_seed=seed,n_jobs=1).fit(training)
    return reducer.embedding_,[reducer.transform(block) for block in blocks]


def fit_hdbscan(embedding, projected, min_cluster_size):
    try:
        from hdbscan import HDBSCAN, approximate_predict
    except ImportError as error:
        raise ValueError("umap_hdbscan requires hdbscan with approximate_predict") from error
    model = HDBSCAN(min_cluster_size=min_cluster_size,min_samples=10,
                    prediction_data=True,core_dist_n_jobs=1).fit(embedding)
    count = int(model.labels_.max())+1
    if count==0:
        return count,[(np.full(len(block),-1,dtype=int),np.zeros(len(block))) for block in projected]
    return count,[approximate_predict(model,block) for block in projected]


def graph_autoencoder(blocks, neighbors, fit_index, seed, epochs):
    """Fit a CPU graph convolutional autoencoder and freeze its encoder."""
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise ValueError("spatial_gae requires an importable PyTorch installation") from error

    torch.manual_seed(seed)
    torch.set_num_threads(1)

    def tensor_graph(x, adjacent):
        nodes = np.arange(len(x))
        sources,targets = np.where(adjacent>=0)
        edge_from = np.concatenate((nodes,sources))
        edge_to = np.concatenate((nodes,adjacent[sources,targets]))
        degree = np.bincount(edge_from,minlength=len(x))
        affinity = torch.sparse_coo_tensor(np.stack((edge_from,edge_to)),
                    (1/np.sqrt(degree[edge_from]*degree[edge_to])).astype(np.float32),
                    size=(len(x),len(x))).coalesce()
        return torch.as_tensor(x,dtype=torch.float32),affinity

    graphs = [tensor_graph(x,adjacent) for x,adjacent in zip(blocks,neighbors)]
    p = blocks[0].shape[1]
    encoder = nn.Sequential(nn.Linear(p,32),nn.ReLU(),nn.Linear(32,min(12,p)))
    decoder = nn.Sequential(nn.Linear(min(12,p),32),nn.ReLU(),nn.Linear(32,p))
    optimizer = torch.optim.Adam([*encoder.parameters(),*decoder.parameters()],lr=.003)

    def encode(x,adj):
        return encoder(.5*(x+torch.sparse.mm(adj,x)))

    for _ in range(epochs):
        for i in fit_index:
            x,adj = graphs[i]
            optimizer.zero_grad()
            latent = encode(x,adj)
            loss = torch.mean((decoder(latent)-x)**2)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return [encode(x,adj).numpy() for x,adj in graphs]
