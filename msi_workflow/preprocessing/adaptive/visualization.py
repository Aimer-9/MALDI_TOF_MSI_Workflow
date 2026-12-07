"""Plot hybrid reference coverage and matrix isotope saturation recovery."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from ...tables import read_table


def anchor_coverage(out,sections,fallback,control_points):
    anchors=read_table(out/"hybrid_calibration_anchors.tsv")
    fig,(coverage,spatial)=plt.subplots(2,1,figsize=(12,7),layout="constrained")
    for row,(source,color) in enumerate((("matrix","#286b8c"),("endogenous","#a14e22"))):
        for isotope,marker in ((0,"o"),(1,"D")):
            masses=[float(r["reference_mz"]) for r in anchors if r["anchor_source"]==f"{source}_M{isotope}"]
            y=row+.17*isotope
            coverage.vlines(masses,row-.13,y,color=color,lw=.6,alpha=.65)
            coverage.scatter(masses,np.full(len(masses),y),marker=marker,edgecolors=color,
                             facecolors=color if not isotope else "none",s=30,
                             label=f"{source.title()} M+{isotope} ({len(masses)})")
    coverage.set(ylim=(-.3,1.45),yticks=[0,1],yticklabels=["Matrix","Endogenous"],xlabel="Reference m/z",
                 title=f"A. {len(anchors)} references and {control_points:,} TPS control points across sections")
    mass_ranges=[s.mass_limits for s in sections if s.mass_limits is not None]
    if mass_ranges:
        coverage.set_xlim(min(r[0] for r in mass_ranges),max(r[1] for r in mass_ranges))
    coverage.legend(frameon=False,ncol=4,loc="upper center",fontsize=8)

    by_section={}
    for row in fallback:
        by_section.setdefault(row[0],[]).append(row)
    positive=[row[5] for row in fallback if row[5]>0]
    norm=LogNorm(min(positive),max(positive)) if positive and min(positive)<max(positive) else None
    ticks=[]
    offset=0.
    points=None
    for section in sections:
        x=section.x-min(section.x)+offset
        y=section.y-min(section.y)
        ticks.append((float(np.median(x)),section.id))
        spatial.scatter(x,y,s=2,c="#e7eaed",rasterized=True)
        rows=by_section.get(section.id,())
        for rescued in (False,True):
            selected=[row for row in rows if row[8]==rescued]
            if not selected:
                continue
            pixels=[row[2] for row in selected]
            points=spatial.scatter(x[pixels],y[pixels],s=24 if rescued else 7,
                                   c=[row[5] for row in selected],cmap="cividis",norm=norm,
                                   marker="o" if rescued else "x",
                                   edgecolors="#267a60" if rescued else None,linewidths=.65)
        offset=max(x)+300
    spatial.scatter([],[],s=20,marker="x",c="#525a63",label="Rejected M+0 without rescue")
    spatial.scatter([],[],s=22,marker="o",facecolors="none",edgecolors="#267a60",label="Rescued by M+1")
    spatial.legend(frameon=False,ncol=2,fontsize=8)
    spatial.set(title="B. Saturated or broadened M+0 pixels and M+1 recovery",ylabel="Local raster y (µm)")
    spatial.set_xticks([x for x,_ in ticks],[name for _,name in ticks],rotation=40,ha="right",fontsize=7)
    if points is not None:
        fig.colorbar(points,ax=spatial,label="M+0 peak height")
    else:
        spatial.text(.5,.5,"No flagged matrix pixels",transform=spatial.transAxes,ha="center")
    fig.savefig(out/"01_anchor_coverage_saturation.png",dpi=165)
    plt.close(fig)
