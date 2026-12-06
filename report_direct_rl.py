"""Check the numerical record and plot representative learned structural edits."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

from material import TensorMesh, phase_matrices, MATERIALS
from rl_topology import TEST, Problem
from rl_redesign import TEST as REDESIGN
from pilot import nested

ROOT=Path("results")
SELECTION={
    "direct": ("fitted-q","one-step","fine-sensitivity","fine-simp"),
    "redesign": ("fitted-mc","one-step","fine-sensitivity","fine-simp"),
}


def compare(label):
    r=pd.read_csv(ROOT/("direct_rl.csv" if label=="direct" else "redesign.csv"))
    traditional=pd.read_csv(ROOT/f"{label}_finite_variation.csv")
    if label=="direct":
        r=r.rename(columns={"initial_steps":"stage","initial":"c0"})
    else:
        r=r.rename(columns={"initial":"stage"})
    keys=["family","case","material","stage","budget"]
    t=traditional.rename(columns={"initial":"stage","initial_c":"c0"}).assign(mode="finite-variation")
    keep=[*keys,"mode","c0","final","used","gain"]
    r=pd.concat([r[keep],t[keep]],ignore_index=True)
    assert r.groupby(keys).c0.agg(lambda x:x.max()/x.min()-1).abs().max()<1e-9
    assert r.used.le(r.budget).all()
    assert np.allclose(r.gain,1-r.final/r.c0,atol=1e-10)
    detail=r.groupby(["budget","mode"]).gain.agg(["mean","median","count"])
    print(label, len(r),"\n",100*detail[["mean","median"]])
    rng=np.random.default_rng(317)
    out=[]
    mode=SELECTION[label][0]
    for b in (2,4,6):
        s=r[r.budget.eq(b)].pivot(index=keys[:-1],columns="mode",values="gain").reset_index()
        for baseline in ("one-step","fine-sensitivity","finite-variation","fine-simp"):
            p=s.assign(diff=100*(s[mode]-s[baseline]))
            grouped=p.groupby(keys[:3])["diff"].agg(["sum","count"]).to_numpy()
            resample=rng.integers(0,len(grouped),(10000,len(grouped)))
            v=grouped[resample].sum(axis=1)
            lo,hi=np.quantile(v[:,0]/v[:,1],[.025,.975])
            out.append(dict(study=label,policy=mode,baseline=baseline,budget=b,
                            mean_pp=p["diff"].mean(),lo_pp=lo,hi_pp=hi,
                            wins=int((p["diff"]>1e-8).sum()),
                            losses=int((p["diff"]<-1e-8).sum()),cases=len(p)))
    return r,pd.DataFrame(out)


def decode(record, key):
    return np.array([k=="1" for k in record[key]])


def rerun(label):
    name="direct_rl_layouts.csv" if label=="direct" else "redesign_layouts.csv"
    r=pd.read_csv(ROOT/name,dtype={"initial_bits":str,"final_bits":str})
    col="initial_steps" if label=="direct" else "initial"
    test=TEST if label=="direct" else REDESIGN
    n=38 if label=="direct" else 50
    rows=[]
    for family,loads in test.items():
        for material,phases in MATERIALS.items():
            chosen=r[r.family.eq(family)&r.case.eq(0)&r[col].eq(n)&r.material.eq(material)]
            chosen=chosen[chosen["mode"].isin(SELECTION[label])]
            env=Problem(family,loads[0],phases,4)
            size=env.coarse.nx,env.coarse.ny
            fine=TensorMesh(*size,family,loads[0],8,phase_matrices(phases))
            parents,_=nested(env.coarse,fine,8)
            initial=decode(chosen.iloc[0],"initial_bits")
            ci=fine.solve(initial[parents])[0]
            for _,record in chosen.iterrows():
                z=decode(record,"final_bits")
                assert len(z)==len(initial) and z.sum()==initial.sum()
                cf=fine.solve(z[parents])[0]
                rows.append(dict(study=label,family=family,material=material,mode=record["mode"],
                                 stage=n,coarse_shape=f"{size[0]}x{size[1]}",
                                 hard_count=int(z.sum()),c0=ci,final=cf,gain8=1-cf/ci))
    return rows


def illustrate(results):
    rows=pd.read_csv(ROOT/"direct_rl_layouts.csv",dtype={"initial_bits":str,"final_bits":str})
    traces=pd.read_csv(ROOT/"direct_rl_steps.csv")
    modes=("fitted-q","one-step","fine-sensitivity")
    eligible=results[results.budget.eq(6)].pivot(
        index=["family","case","material","stage"],columns="mode",values="gain").reset_index()
    # Illustrative material movement in the more moderate stiffness-ratio cases.
    picked=eligible[(eligible.material.str.endswith("Shore95"))&
                    eligible["fitted-q"].gt(eligible["one-step"])]
    if len(picked):
        picked=picked.sort_values("fitted-q",ascending=False).iloc[0]
    else:
        picked=eligible[eligible.material.str.endswith("Shore95")].sort_values("fitted-q",ascending=False).iloc[0]
    key=dict(family=picked.family,case=picked.case,material=picked.material,initial_steps=picked.stage)
    select=rows
    for col,x in key.items():
        select=select[select[col].eq(x)]
        traces=traces[traces[col].eq(x)]
    chosen=select[select["mode"].eq("fitted-q")].iloc[0]
    px=np.fromstring(chosen.x,sep=" ",dtype=int)
    py=np.fromstring(chosen.y,sep=" ",dtype=int)
    before=decode(chosen,"initial_bits")
    after=decode(chosen,"final_bits")
    fig,axes=plt.subplots(2,2,figsize=(9.0,6.2),layout="constrained")
    for ax,values,title,color,limits in (
        (axes[0,0],before,"a  Initial layout",["#e7ecef","#285771"],(0,1)),
        (axes[0,1],after,"b  Layout after reinforcement learning",["#e7ecef","#285771"],(0,1)),
        (axes[1,0],after.astype(int)-before.astype(int),"c  Net movement of the stiff phase",
         ["#d67e35","#e5e9ea","#2a617f"],(-1,1)),
    ):
        grid=np.full((chosen.ny,chosen.nx),np.nan)
        grid[py,px]=values
        ax.imshow(grid,cmap=ListedColormap(color),vmin=limits[0],vmax=limits[1],
                   interpolation="nearest",origin="lower")
        ax.set_title(title,loc="left")
        ax.axis("off")
    ax=axes[1,1]
    display={"fitted-q":"Fitted Q","one-step":"One-step learner","fine-sensitivity":"Fine sensitivity"}
    for mode,style,c in zip(modes,("o-","s--","^:"),("#235a76","#a54a26","#65736f")):
        log=traces[traces["mode"].eq(mode)].sort_values("t")
        if len(log):
            y=np.r_[log.c_old.iloc[0],log.c_new]
            ax.plot(np.arange(len(y)),100*y/y[0],style,c=c,label=display[mode],
                    linewidth=1.6,markersize=4)
    ax.set_xlabel("Additional fine analyses")
    ax.set_ylabel("Compliance / initial compliance [%]")
    ax.set_title("d  Realized closed-loop trajectory",loc="left")
    ax.legend(frameon=False)
    fig.suptitle(f"{picked.family.capitalize()}  |  {picked.material}  |  held-out load")
    for extension in ("png","svg"):
        fig.savefig(ROOT/f"direct_rl_mechanism.{extension}",dpi=210)
    plt.close(fig)
    return key


if __name__=="__main__":
    evidence=[]; refs=[]
    for label in ("direct","redesign"):
        table,paired=compare(label)
        evidence.append(paired)
        refs.extend(rerun(label))
        if label=="direct":
            print("Illustration",illustrate(table))
    pd.concat(evidence,ignore_index=True).to_csv(ROOT/"direct_paired_statistics.csv",index=False)
    pd.DataFrame(refs).to_csv(ROOT/"direct_rl_fine8_check.csv",index=False)

