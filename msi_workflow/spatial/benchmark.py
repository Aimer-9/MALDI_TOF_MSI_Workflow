"""Align candidate domain labels and write native segmentation benchmarks."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import xlogy
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix

from .domains import choose_trial, name
from ..tables import write_table


SHORT = {"kmeans":"K-means","bisecting_kmeans":"Bisecting K-means","gmm":"GMM",
         "sa_kmeans":"SA k-means","ssc":"SSC","hmrf":"HMRF","spatial_leiden":"Leiden",
         "umap_hdbscan":"UMAP–HDBSCAN","spatial_gae":"Graph AE",
         "snn":"SNN spectral","snn_leiden":"SNN–Leiden"}
COLORS = (*plt.get_cmap("tab10").colors,*plt.get_cmap("tab20").colors)


def best_model(models):
    trial = choose_trial([model.trial for model in models])
    return next(model for model in models if model.trial is trial)


def align_labels(reference, labels, training, n_domains, first_unmatched=None):
    original = np.concatenate([reference[i] for i in training])
    target = np.concatenate([labels[i] for i in training])
    supported = (original>=0)&(target>=0)
    mapping = {}
    if supported.any():
        ref_ids, target_ids = np.unique(original[supported]), np.unique(target[supported])
        counts = contingency_matrix(original[supported],target[supported])
        rows,cols = linear_sum_assignment(counts,maximize=True)
        mapping = {target_ids[c]:ref_ids[r] for r,c in zip(rows,cols) if counts[r,c]>0}
    next_id = max(int(original.max())+1,first_unmatched or 0)
    for label in range(n_domains):
        if label not in mapping:
            mapping[label] = next_id
            next_id += 1
    return np.array([mapping[label] for label in range(n_domains)],dtype=int)


def consensus(assignments, reference_idx):
    stack = np.stack(assignments)+1
    method_count,pixels = stack.shape
    votes = np.zeros((pixels,stack.max()+1),dtype=np.int16)
    np.add.at(votes,(np.arange(pixels)[None,:],stack),1)
    peak = votes.max(axis=1)
    tied = (votes==peak[:,None]).sum(axis=1)>1
    ref = stack[reference_idx]
    winner = np.where(votes[np.arange(pixels),ref]==peak,ref,votes.argmax(axis=1))
    fraction = votes/method_count
    entropy = -xlogy(fraction,fraction).sum(axis=1)/np.log(2)
    return winner-1,peak/method_count,entropy,tied


def ari(left,right,indices):
    return adjusted_rand_score(np.concatenate([left[i] for i in indices]),
                               np.concatenate([right[i] for i in indices]))


def labels_for_all(section, labels, margins):
    if section.all_x is None:
        index = section.pixel_idx if section.pixel_idx is not None else np.arange(len(labels))
        yield from zip(index,section.x,section.y,labels,margins)
        return
    lookup = dict(zip(section.pixel_idx,zip(labels,margins)))
    for idx,(x,y,excluded) in enumerate(zip(section.all_x,section.all_y,section.excluded)):
        label,margin = lookup.get(idx,(excluded,""))
        yield idx,x,y,label,margin


def write_masks(folder, slices, labels, confidence, pitch):
    folder.mkdir()
    for sl,local,score in zip(slices,labels,confidence):
        dx,dy = pitch[sl.id]
        rows = ((sl.id,idx,x,y,roi(label),value,x*dx,y*dy)
                for idx,x,y,label,value in labels_for_all(sl,local,score))
        write_table(folder/f"{sl.id}.tsv",("acquisition_id","pixel_idx","x","y","roi",
                    "assignment_confidence","x_um","y_um"),rows)


def roi(label):
    return label if isinstance(label,str) else name(label)


def draw_raster(axis, section, values, title, **kwargs):
    x,y = section.x,section.y
    grid = np.full((y.max()-y.min()+1,x.max()-x.min()+1),np.nan)
    grid[y-y.min(),x-x.min()] = values
    image = axis.imshow(grid,interpolation="nearest",**kwargs)
    axis.set_title(title,fontsize=9)
    axis.axis("off")
    return image
