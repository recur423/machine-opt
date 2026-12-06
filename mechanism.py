"""Fixed-layout contrast sweep and energy localization for observed reversals."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
import numpy as np

from material import MATERIALS, ROOT, TensorMesh, phase_matrices
from pilot import nested
from reanalysis import GEOMETRIES, build


def field_values(coarse,fine,phase):
    scale=fine.nx//coarse.nx
    parents,p=nested(coarse,fine,scale)
    cc,uc,_=coarse.solve(phase)
    cf,_,gf=fine.solve(phase[parents])
    gc=(p@uc)[fine.dof]@ROOT
    d=gf-gc
    h=np.where(phase[parents,None,None],fine.h1,fine.h0)
    err=np.einsum("bi,bij,bj->b",d,h,d)
    assert abs(err.sum()-(cf-cc)) < 1e-7*cf
    return cc,cf,err


def neighbor(zone,mesh):
    grid=np.zeros_like(mesh.cell_map,dtype=bool)
    grid[mesh.y,mesh.x]=zone
    grown=grid.copy()
    grown[1:,:] |= grid[:-1,:]
    grown[:-1,:] |= grid[1:,:]
    grown[:,1:] |= grid[:,:-1]
    grown[:,:-1] |= grid[:,1:]
    return grown[mesh.y,mesh.x]


def plot_layout(axes, label, phase, coarse):
    panel=np.full_like(coarse.cell_map,np.nan,dtype=float)
    panel[coarse.y,coarse.x]=phase
    axes.imshow(panel,origin="lower",cmap=ListedColormap(["#e3e9ed","#24576e"]),
                vmin=0,vmax=1,interpolation="nearest")
    axes.set_title(label,loc="left")
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_visible(False)


def draw(output,coarse,fine,a,b,diff,sweep,label):
    fig,axes=plt.subplots(2,2,figsize=(9.6,6.4),layout="constrained")
    plot_layout(axes[0,0],"a  Layout A",a,coarse)
    plot_layout(axes[0,1],"b  Layout B",b,coarse)
    ax=axes[1,0]
    grid=np.full_like(fine.cell_map,np.nan,dtype=float)
    grid[fine.y,fine.x]=np.abs(diff)/max(np.sum(np.abs(diff)),1e-30)
    vmin=max(1e-10,np.nanmax(grid)/1000)
    image=ax.imshow(np.ma.masked_less_equal(grid,0),origin="lower",cmap="magma",
                    norm=LogNorm(vmin=vmin,vmax=np.nanmax(grid)),interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("c  Absolute change in mesh error",loc="left")
    fig.colorbar(image,ax=ax,shrink=.75,label="Fraction of absolute change per fine cell")
    ax=axes[1,1]
    ax.axhline(0,c="#696e72",lw=.9)
    ax.plot([r["contrast"] for r in sweep],[100*r["coarse_ratio"] for r in sweep],
            "o--",label="Coarse Q4 mesh",c="#326c88",lw=1.6,ms=4)
    ax.plot([r["contrast"] for r in sweep],[100*r["fine_ratio"] for r in sweep],
            "s-",label="4× reference mesh",c="#b74c17",lw=1.6,ms=4)
    ax.set_xscale("log")
    ax.set_xlabel(r"$E_\mathrm{stiff}/E_\mathrm{soft}$")
    ax.set_ylabel(r"$100(C_A/C_B-1)$ [%]")
    ax.set_title("d  Rank under a fixed material layout",loc="left")
    ax.legend(frameon=False,fontsize=9)
    fig.suptitle(label)
    fig.savefig(output/"material_mechanism.png",dpi=230)
    fig.savefig(output/"material_mechanism.svg")
    plt.close(fig)


def main():
    output=Path("results")
    with (output/"material_refinement.csv").open(encoding="utf-8") as f:
        specimen=list(csv.DictReader(f))
    results=[]
    for material,phases in MATERIALS.items():
        for family,load in GEOMETRIES:
            available=[r for r in specimen if r["pair"]==material and r["family"]==family]
            if not available:
                continue
            worst=max(available,key=lambda r:abs(float(r["fine8_a"])/float(r["fine8_b"])-1))
            nx,ny=(26,14) if family!="bracket" else (22,18)
            coarse,fine,states=build(nx,ny,family,load,4,phases)
            a,b=[states[int(worst[k])]["phase"] for k in ("a","b")]
            changed=neighbor(a!=b,coarse)
            parents,_=nested(coarse,fine,4)
            region=changed[parents]
            results_subset=[]
            baseline=phases[0][0]/phases[1][0]
            for contrast in sorted({2.,5.,10.,20.,45.,100.,300.,1000.,3309.,10000.,baseline}):
                for case,nu in (("measured",phases[1][1]),("matched",phases[0][1])):
                    law=phase_matrices((phases[0],(phases[0][0]/contrast,nu)))
                    c=TensorMesh(nx,ny,family,load,1,law)
                    f=TensorMesh(nx,ny,family,load,4,law)
                    ca,fa,ea=field_values(c,f,a)
                    cb,fb,eb=field_values(c,f,b)
                    diff=ea-eb
                    q=dict(pair=material,family=family,a=worst["a"],b=worst["b"],contrast=contrast,
                           nu_case=case,coarse_ratio=ca/cb-1,fine_ratio=fa/fb-1,
                           area=region.mean(),affected_absolute=np.abs(diff[region]).sum()/np.abs(diff).sum(),
                           total_net=diff.sum(),near_net=diff[region].sum())
                    results.append(q)
                    if case=="measured":
                        results_subset.append(q)
                        if contrast==baseline:
                            nominal=diff
            if material.endswith("TangoPlus") and family=="cantilever":
                draw(output,coarse,fine,a,b,nominal,results_subset,
                     "Cantilever, binary VeroWhite–TangoPlus material layouts")
            print(material,family,"completed",flush=True)
    with (output/"mechanism.csv").open("w",encoding="utf-8",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=results[0])
        wr.writeheader()
        wr.writerows(results)


if __name__=="__main__":
    main()

