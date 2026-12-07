"""Draw acquisition-level differential and pathway figures."""


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .contrasts import log_transform


def draw_report(out, mz, matrices, records, result, pathways):
    group = result["group"]
    color = np.where(group,"#b35123","#20748c")
    samples = ["-".join(r[0].split("-")[-2:]) for r in records]
    order = np.argsort(result["minutes"])
    p = result["nominal"]
    effect = result["observed"]
    priority = result["priority"]
    tested = result["clean"]
    shortlist = np.flatnonzero(priority)
    shortlist = sorted(shortlist, key=lambda i:(p[i], -abs(result["scores"][result["realiz"],i])))
    with PdfPages(out/"ifna_mx_results.pdf") as pdf:
        fig, axs = plt.subplots(2,1,figsize=(9.5,6.7),layout="constrained",height_ratios=(1,3))
        ax = axs[0]
        ax.scatter(result["minutes"],[r[5] for r in records],c=color,s=35)
        for i in order:
            ax.annotate(samples[i],(result["minutes"][i],records[i][5]),fontsize=7,
                        xytext=(0,7),textcoords="offset points",ha="center")
        ax.set_xlabel("Minutes from first acquisition")
        ax.set_ylabel("Laser setting")
        laser=[r[5] for r in records]
        ax.set_ylim(min(laser)-.5,max(laser)+.75)
        ax.set_title("Acquisition order")
        ax=axs[1]
        ax.scatter(effect[tested],-np.log10(p[tested]),s=12,lw=0,color="#939a9f",alpha=.65)
        ax.scatter(effect[priority],-np.log10(p[priority]),s=21,lw=0,
                   c=np.where(effect[priority]>0,"#b35123","#20748c"),label="Sensitivity checks passed")
        callouts = []
        for side in (-1,1):
            features = [i for i in shortlist if side*effect[i] > 0]
            if features:
                callouts.append(max(features,key=lambda i:abs(effect[i])))
        for i in callouts:
            ax.annotate(f"{mz[i]:.4f}",(effect[i],-np.log10(p[i])),fontsize=8,
                        xytext=(-5,-14 if effect[i]>0 else 7),textcoords="offset points",ha="right")
        ax.set_xlabel("log₂ MX / IFNa · TIC normalized")
        ax.set_ylabel("−log₁₀ nominal permutation P")
        ax.set_title("Differential MSI features · one value per acquisition")
        if len(shortlist):
            ax.legend(frameon=False,loc="lower right")
        fig.savefig(out/"differential_overview.png",dpi=155)
        pdf.savefig(fig)
        plt.close(fig)

        chosen = shortlist[:8]
        if chosen:
            fig, axs = plt.subplots(2,4,figsize=(11,6),layout="constrained")
            for ax in axs.flat:
                ax.set_axis_off()
            values = log_transform(matrices["tic"])
            for ax,i in zip(axs.flat,chosen):
                ax.set_axis_on()
                jitter=np.array([-.14,-.06,.01,.07,.15]*2)
                ax.scatter(group.astype(float)+jitter, values[:,i], c=color, s=25, lw=0)
                ax.set_xticks([0,1],["IFNa","MX"])
                ax.set_title(f"m/z {mz[i]:.5f}")
                ax.set_ylabel("log₂ normalized signal",fontsize=8)
            fig.suptitle("Acquisition-level intensities for prioritized ions")
            fig.savefig(out/"priority_acquisition_intensity.png",dpi=155)
            pdf.savefig(fig)
            plt.close(fig)

        primary=pathways.get("negative_50ppm",next(iter(pathways.values())))[:12]
        if primary:
            fig, ax = plt.subplots(figsize=(9.5,5.3),layout="constrained")
            index=np.arange(len(primary))
            pvals=np.array([r[-2] for r in primary])
            qvals=np.array([r[-1] for r in primary])
            ax.barh(index,-np.log10(pvals),color=np.where(qvals<=.10,"#20748c","#a2a9ac"))
            ax.set_yticks(index,[r[1] for r in primary],fontsize=9)
            for y,v,q in zip(index,pvals,qvals):
                ax.text(-np.log10(v)+.035,y,f"q={q:.2f}",va="center",fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0,max(1.,max(-np.log10(pvals))+.42))
            ax.set_xlabel("−log₁₀ nominal pathway permutation P")
            ax.set_title("Mouse KEGG pathway screen")
            fig.savefig(out/"pathway_screen.png",dpi=155)
            pdf.savefig(fig)
            plt.close(fig)
