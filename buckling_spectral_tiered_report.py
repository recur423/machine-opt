"""Independent-grid audit of the exploratory fidelity schedules."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from buckling_latent_sensing_policy import probability
from buckling_single_rail import children,decode
from buckling_spectral_budget import CAP, MASKS, NOISE, REF, independent_bank, path


def fine(plan):
    jobs=[]
    for n,g in plan.groupby("case"):
        keys=sorted(set(g.terminal)|set(g["first"])|{REF})
        jobs.extend((n,h,4,keys,"_tier") for h in MASKS)
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(independent_bank,jobs))


def audit():
    plan=pd.read_csv(path("tier_frozen_bins"))
    stats=pd.read_csv(path("tier_costs_2x"))
    assert stats.gap.le(.00150001).all()
    log=pd.read_csv(path("tier_actions"))
    for key,steps in log.groupby(["case","method"]):
        a=steps.sort_values("step")
        assert not a.duplicated(["state","h","fidelity"]).any()
        assert all(g.fidelity.is_monotonic_increasing for _,g in a.groupby(["state","h"]))
        assert (a.gap_after<=a.gap_before+1.e-9).all()
    fine(plan)
    out=[]
    for n,g in plan.groupby("case"):
        raw=[pd.read_csv(path(f"{n}_{h}_4x_observations_tier")).set_index("state") for h in MASKS]
        for m,s in g.groupby("method"):
            s=s.sort_values("bin")
            f=s["first"].iloc[0]
            x=decode(f)
            assert set(map(decode,s.terminal))<=set((x,*children(x)))
            keys=s.terminal.to_list()
            edges=np.r_[s.lo,s.hi.iloc[-1]]
            means=np.array([np.log(r.loc[f,"lateral_c"]/r.loc[REF,"lateral_c"]) for r in raw])
            L=.5*probability(means,edges,NOISE)
            ratio=np.array([r.loc[keys,"compliance"].to_numpy()/r.loc[REF,"compliance"] for r in raw])
            eig=np.array([r.loc[keys,"eigenload"].to_numpy()/r.loc[REF,"eigenload"]-1. for r in raw])
            y=(np.where(ratio<=CAP,eig,0.)*L).sum()
            u=((ratio>CAP)*L).sum()
            out.append(dict(case=n,method=m,fine_gain=y,violation=u))
    stage=pd.DataFrame(out).merge(stats,on=["case","method"],validate="one_to_one")
    stage.to_csv(path("tier_verified_4x"),index=False)
    print(stage.groupby("method")[["cost","refine","exact","lower","fine_gain","violation"]].mean().round(6))
    wide=stage.pivot(index="case",columns="method",values=["cost","fine_gain"])
    rng=np.random.default_rng(277)
    a=[]
    for key in ("cost","fine_gain"):
        for method in ("learn_two_step","learn_immediate"):
            for base in ("model_greedy","exact_only","enrich_all"):
                t=wide[key][method]-wide[key][base]
                lo,hi=np.quantile(rng.choice(t,(20000,len(t))).mean(axis=1),[.025,.975])
                a.append(dict(score=key,method=method,baseline=base,mean=t.mean(),low=lo,high=hi))
    table=pd.DataFrame(a)
    table.to_csv(path("tier_paired"),index=False)
    print(table.round(7).to_string(index=False))


if __name__=="__main__":
    audit()