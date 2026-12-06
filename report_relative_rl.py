"""Paired holdout verification for relative multi-step action values."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def calculate():
    root=Path("results")
    r=pd.read_csv(root/"relative_rl.csv")
    keys=["family","case","material","warm","unseen_material"]
    assert len(r)==720 and np.allclose(r.gain,1-r.final/r.c0)
    assert r.used.le(r.budget).all()
    assert r.groupby(keys).c0.agg(lambda z:z.max()/z.min()-1).abs().max()<1e-10
    p=r[r.budget.eq(6)].pivot(index=keys,columns="mode",values="gain").reset_index()
    results=[]
    for group,d in (("All held-out starts",p),("Unseen Shore85",p[p.unseen_material])):
        for base in ("one-step","finite-variation","relative-mc-without-mesh-error"):
            a=d.assign(difference=100*(d["relative-mc"]-d[base]))
            same=a.groupby(keys[:3]).difference.agg(["sum","count"]).to_numpy()
            rng=np.random.default_rng(317)
            index=rng.integers(0,len(same),(10000,len(same)))
            totals=same[index].sum(axis=1)
            lo,hi=np.quantile(totals[:,0]/totals[:,1],[.025,.975])
            results.append(dict(group=group, baseline=base, n=len(a), groups=len(same),
                                mean_pp=a.difference.mean(),lo_pp=lo,hi_pp=hi,
                                wins=int((a.difference>1e-7).sum()),losses=int((a.difference<-1e-7).sum())))
    summary=pd.DataFrame(results)
    summary.to_csv(root/"relative_rl_statistics.csv",index=False)
    print(summary.round(5).to_string(index=False))
    return r,summary


def plot(r,summary):
    fig,axs=plt.subplots(1,2,figsize=(9.4,3.6),layout="constrained",
                         gridspec_kw={"width_ratios":[1.,1.35]})
    data=r.groupby(["mode","budget"]).gain.mean()*100
    colors={"relative-mc":"#265c78","one-step":"#a14b2c","finite-variation":"#6d7477"}
    names={"relative-mc":"Relative multi-step RL","one-step":"One-step learner",
           "finite-variation":"Finite variation"}
    for (mode,color),style in zip(colors.items(),("o-","s--","^:")):
        axs[0].plot([2,4,6],data[mode],style,lw=1.7,ms=4,color=color,label=names[mode])
    axs[0].set_xticks([2,4,6])
    axs[0].set_xlabel("Additional fine analyses")
    axs[0].set_ylabel("Mean reduction in compliance [%]")
    axs[0].set_title("a   48 held-out starts",loc="left",fontsize=11)
    axs[0].legend(frameon=False,fontsize=8,loc="lower right")
    ax=axs[1]
    use=summary[summary.baseline.isin(("one-step","finite-variation"))].reset_index(drop=True)
    ax.axvline(0,lw=.65,color="#747c7f",ls="--")
    for i,r in use.iterrows():
        ax.errorbar(r.mean_pp,i,xerr=[[r.mean_pp-r.lo_pp],[r.hi_pp-r.mean_pp]],
                    fmt="o",capsize=3,ms=5,color=colors[r.baseline])
    ax.set_yticks(range(len(use)),[f"{a}\nvs {names[b]}" for a,b in zip(use.group,use.baseline)],fontsize=8)
    ax.set_ylim(len(use)-.5,-.5)
    ax.set_xlabel("Difference in reduction [percentage points]")
    ax.set_title("b   Six-solve paired differences",loc="left",fontsize=11)
    for ext in ("png","svg"):
        fig.savefig(Path("results")/f"relative_rl_holdout.{ext}",dpi=220)


if __name__=="__main__":
    plot(*calculate())

