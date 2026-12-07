"""Native spatial maps and quantitative figures for a segmentation sweep."""

from math import ceil

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from .benchmark import COLORS, SHORT, best_model, draw_raster
from .clustering import RESOLUTION_METHODS
from .domains import slug


def caption(model):
    trial = model.trial
    label = f"K={trial.domains}"
    if np.isfinite(trial.method_param):
        symbol = "r" if trial.method in RESOLUTION_METHODS else {"ssc":"s","hmrf":"β"}.get(trial.method,"p")
        label += f" · {symbol}={trial.method_param:g}"
    if trial.neighbour_weight:
        label += f" · w={trial.neighbour_weight:g}"
    return label


def draw_labels(ax,sl,labels,title):
    colors = [(0.67,0.67,0.67),*(COLORS[i%len(COLORS)] for i in range(int(labels.max())+1))]
    return draw_raster(ax,sl,labels,title,cmap=ListedColormap(colors),
                       norm=BoundaryNorm(np.arange(len(colors)+1)-1.5,len(colors)))


def sweep_columns(models,methods,targets):
    panels = {}
    for method in methods:
        group = [m for m in models if m.trial.method==method]
        if method in RESOLUTION_METHODS:
            settings = sorted({m.trial.method_param for m in group})
            panels[method] = [best_model([m for m in group if m.trial.method_param==r]) for r in settings]
        else:
            panels[method] = [best_model(items) if (items:=[m for m in group if m.trial.domains==k])
                              else None for k in targets]
    return panels


def plot_section(out,sl,index,*,targets,methods,models,peers,aligned,primary,votes):
    primary_labels = aligned[id(primary)][0][index]
    fig,axes = plt.subplots(1,2,figsize=(6,2.8),layout="constrained")
    draw_labels(axes[0],sl,primary_labels,f"Selected {SHORT.get(primary.trial.method,primary.trial.method)}")
    image = draw_raster(axes[1],sl,primary.margins[index],"Assignment confidence",cmap="viridis",vmin=0,vmax=1)
    fig.colorbar(image,ax=axes[1],fraction=.07)
    fig.suptitle(slug(sl.id))
    fig.savefig(out/f"{sl.id}_native_domains.png",dpi=300)
    plt.close(fig)

    size = ceil((len(methods)+2)/2)
    for target in targets:
        group = peers[target]
        fig,axes = plt.subplots(2,size,figsize=(2.05*size,4.3),squeeze=False,layout="constrained")
        for ax in axes.flat:
            ax.axis("off")
        for ax,method in zip(axes.flat,methods):
            title = SHORT.get(method,method)
            model = group.get(method)
            if model:
                draw_labels(ax,sl,aligned[id(model)][0][index],f"{title}\n{caption(model)}")
            else:
                ax.set_title(title,fontsize=9)
                ax.text(.5,.5,"No candidate",ha="center",va="center",transform=ax.transAxes,fontsize=8)
        if target in votes:
            winner,_,entropy,_ = votes[target]
            draw_labels(axes.flat[len(methods)],sl,winner,"Consensus")
            image = draw_raster(axes.flat[len(methods)+1],sl,entropy,"Disagreement (bits)",
                                cmap="magma",vmin=0,vmax=np.log2(len(group)))
            fig.colorbar(image,ax=axes.flat[len(methods)+1],fraction=.08)
        fig.suptitle(f"{slug(sl.id)} · target K={target}"+(" · held out" if sl.split=="holdout" else ""))
        fig.savefig(out/f"{sl.id}_all_methods_K{target}.png",dpi=300)
        plt.close(fig)

    columns = sweep_columns(models,methods,targets)
    width = max(map(len,columns.values()))
    fig,axes = plt.subplots(len(methods),width,figsize=(1.7*width+1,1.48*len(methods)),
                            squeeze=False,layout="constrained")
    for r,method in enumerate(methods):
        for j,ax in enumerate(axes[r]):
            ax.axis("off")
            if j<len(columns[method]) and (model:=columns[method][j]):
                draw_labels(ax,sl,aligned[id(model)][0][index],caption(model))
            if j==0:
                ax.text(-.08,.5,SHORT.get(method,method),transform=ax.transAxes,ha="right",
                        va="center",fontsize=8)
    fig.suptitle(f"{slug(sl.id)} · granularity sweep")
    fig.savefig(out/f"{sl.id}_granularity_sweep.png",dpi=300)
    plt.close(fig)


def transitions(ax,models,training,aligned,*,resolution=False):
    series = []
    for model in models:
        labels = np.concatenate([aligned[id(model)][0][i] for i in training])
        ids,counts = np.unique(labels,return_counts=True)
        if len(ids)>12:
            keep = ids[np.argsort(-counts,kind="stable")[:11]]
            labels = np.where(np.isin(labels,keep),labels,-2)
            ids,counts = np.unique(labels,return_counts=True)
        order = np.argsort(-counts,kind="stable")
        series.append((labels,ids[order],counts[order]/len(labels)))
    for step,(labels,ids,share) in enumerate(series):
        ax.scatter(np.full(len(ids),step),np.arange(len(ids)),s=230*share+8,zorder=3,
                   color=[COLORS[i%len(COLORS)] if i>=0 else "gray" for i in ids])
        if step==0:
            continue
        before,previous,_ = series[step-1]
        for a,source in enumerate(previous):
            group = before==source
            support = np.count_nonzero(group)
            for b,target in enumerate(ids):
                overlap = np.count_nonzero(group & (labels==target))/support
                if overlap>=.05:
                    ax.plot([step-1,step],[a,b],color=".45",alpha=.30,lw=.4+4*overlap,zorder=1)
    labels = [f"{m.trial.method_param:g}" if resolution else m.trial.domains for m in models]
    ax.set(xticks=range(len(models)),xticklabels=labels,yticks=[])
    ax.tick_params(axis="x",labelsize=7)
    ax.invert_yaxis()


def plot_dashboard(path,models,methods,peers,pairs,aligned,primary,training,feature_count):
    stratum = primary.trial.target_k
    finalists = peers[stratum]
    names = [SHORT.get(method,method) for method in methods]
    fig,ax = plt.subplots(2,3,figsize=(15.4,8.7),layout="constrained")
    for i,method in enumerate(methods):
        sequence = [(k,group[method].trial) for k,group in sorted(peers.items()) if method in group]
        if not sequence:
            continue
        x,y = zip(*sequence)
        ax[0,0].plot(x,[r.min_holdout_seed_ARI for r in y],"-o",ms=3,color=COLORS[i],label=names[i])
        ax[0,0].plot(x,[r.seed_ari for r in y],":.",color=COLORS[i],alpha=.6)
    ax[0,0].set(title="Held-out (solid) and seed ARI (dotted)",xlabel="Target K",ylabel="ARI")
    ax[0,0].legend(fontsize=6,ncol=2)
    ax[0,0].xaxis.set_major_locator(MaxNLocator(integer=True))

    scale = ax[0,1].twinx()
    for method,color in zip(RESOLUTION_METHODS,("tab:purple","tab:green","tab:blue")):
        rows = [m.trial for m in models if m.trial.method==method]
        for weight in sorted({r.neighbour_weight for r in rows}):
            group = sorted((r for r in rows if r.neighbour_weight==weight),key=lambda r:r.method_param)
            label = SHORT[method]+(f" w={weight:g}" if weight else "")
            ax[0,1].plot([r.method_param for r in group],[r.domains for r in group],"o-",ms=3,label=label,color=color)
            if method=="umap_hdbscan":
                scale.plot([r.method_param for r in group],[r.noise_pixel_pct for r in group],
                           "s:",color=color,ms=3)
    ssc = sorted([m.trial for m in models if m.trial.method=="ssc" and m.trial.domains==stratum],
                 key=lambda r:r.method_param)
    if ssc:
        shrink = ax[0,1].twiny()
        active = [r.n_active_features/feature_count/1.05 for r in ssc]
        shrink.plot([r.method_param for r in ssc],active,".--",color="tab:orange",
                    transform=shrink.get_xaxis_transform())
        shrink.set_xlabel("SSC shrinkage",color="tab:orange",fontsize=8)
    scale.set(ylim=(0,105),ylabel="Noise or active ions (%)")
    ax[0,1].set(xlabel="Graph/density resolution",ylabel="Realized domains")
    if ax[0,1].lines:
        ax[0,1].legend(fontsize=6,loc="upper left")

    n = len(methods)
    matrix = np.full((n,n),np.nan)
    for i,method in enumerate(methods):
        if any(m.trial.method==method and m.trial.domains==primary.trial.domains for m in models):
            matrix[i,i] = 1.
    for k,_,_,_,a,_,b,_,_,_,score in pairs:
        if k==primary.trial.domains and score!="":
            i,j = methods.index(a),methods.index(b)
            matrix[i,j] = matrix[j,i] = score
    order = leaves_list(linkage(squareform(1-np.clip(np.nan_to_num(matrix),-1,1),checks=False),
                                method="average")) if n>1 else np.arange(n)
    matrix = matrix[np.ix_(order,order)]
    hm = ax[0,2].imshow(matrix,vmin=-.2,vmax=1,cmap="viridis")
    axis_names = [names[i] for i in order]
    ax[0,2].set(title=f"Cross-method ARI at realized K={primary.trial.domains}",
                xticks=range(n),yticks=range(n),yticklabels=axis_names)
    ax[0,2].set_xticklabels(axis_names,rotation=40,ha="right",fontsize=7)
    ax[0,2].tick_params(axis="y",labelsize=7)
    for i,j in np.ndindex(matrix.shape):
        if np.isfinite(matrix[i,j]):
            ax[0,2].text(j,i,f"{matrix[i,j]:.2f}",ha="center",va="center",
                         color="black" if matrix[i,j]>.6 else "white",fontsize=6)
    fig.colorbar(hm,ax=ax[0,2],fraction=.05)

    x = np.arange(n)
    for i,method in enumerate(methods):
        group = [m.trial for m in models if m.trial.method==method]
        if method in finalists:
            row = finalists[method].trial
            ax[1,0].bar([i-.17,i+.17],[row.tic_eta2,row.scan_order_eta2],.32,
                        color=["tab:blue","tab:orange"])
        ax[1,0].scatter([i-.17]*len(group),[r.tic_eta2 for r in group],s=4,color="tab:blue",alpha=.50)
        ax[1,0].scatter([i+.17]*len(group),[r.scan_order_eta2 for r in group],s=4,color="tab:orange",alpha=.50)
    ax[1,0].axhline(.35,color="black",linestyle="--",lw=1)
    ax[1,0].set(title="TIC (blue) and scan-order (orange) confounding",ylabel="Maximum section η²",xticks=x)
    ax[1,0].set_xticklabels(names,rotation=40,ha="right",fontsize=7)

    sequence = [group[primary.trial.method] for _,group in sorted(peers.items()) if primary.trial.method in group]
    graph = next((method for method in RESOLUTION_METHODS
                  if any(m.trial.method==method for m in models)),None)
    if graph:
        resolution_series = sweep_columns(models,[graph],list(peers))[graph]
        ax[1,1].axis("off")
        top = ax[1,1].inset_axes((0,.58,1,.32))
        bottom = ax[1,1].inset_axes((0,.08,1,.32))
        transitions(top,sequence,training,aligned)
        transitions(bottom,resolution_series,training,aligned,resolution=True)
        top.set_title(f"{SHORT.get(primary.trial.method,primary.trial.method)} transitions by K",fontsize=9)
        bottom.set_title(f"{SHORT[graph]} transitions by resolution",fontsize=9)
    else:
        transitions(ax[1,1],sequence,training,aligned)
        ax[1,1].set(title="Training-pixel transitions by K",xlabel="Domains")
    twin = ax[1,2].twinx()
    for i,method in enumerate(methods):
        if method in finalists:
            model = finalists[method]
            labels,mapping = aligned[id(model)]
            occupancy = np.array([[(label==domain).mean() for domain in mapping] for label in labels])
            ax[1,2].bar(i-.17,model.trial.n_active_features,.32,color="teal")
            if mapping.size:
                twin.bar(i+.17,100*np.median(np.ptp(occupancy,axis=0)),.32,color="darkorange")
    ax[1,2].set(title="Active ions and cross-section area variation",ylabel="Active ions",xticks=x)
    ax[1,2].set_xticklabels(names,rotation=40,ha="right",fontsize=7)
    twin.set_ylabel("Median domain area range (pp)",color="darkorange")
    fig.savefig(path,dpi=300)
    plt.close(fig)
