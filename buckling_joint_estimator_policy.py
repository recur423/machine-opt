"""Exploratory paired-estimator minimax return on common nonlinear observations."""
import argparse
from itertools import product

import numpy as np
import pandas as pd

from buckling_consistent_service import TEST, TRAIN, path
from buckling_interface_policy import ALLOWANCE, Bank, GEOMETRY, choose, train
from buckling_service_cohort import FORECASTS
from buckling_single_rail import ZERO, decode, encode, level


ROOT=encode(ZERO)


def raw_data(n,d,extra=()):
    old=pd.read_csv(path(f"{n}_{d}x"))
    paths=[path(f"{n}_{d}x{suffix}") for suffix in ("_joint",*extra)]
    available=[pd.read_csv(p) for p in paths if p.exists()]
    if available:
        j=pd.concat([old,*available],ignore_index=True)
        root=j[j.state.eq(ROOT)]
        for field in ("service_load","initial_c","capacity_1_1","capacity_1_2_face"):
            np.testing.assert_allclose(root[field],root[field].iloc[0],rtol=1e-10,atol=1e-13)
        return j.drop_duplicates("state",keep="first")
    return old


def bank(n,d,k,extra=()):
    return normalized_bank(n,d,k,raw_data(n,d,extra=extra))


def normalized_bank(n,d,k,raw,*,partial=False):
    column=f"capacity_1_{k}"
    root=raw[raw.state.eq(ROOT)].iloc[0]
    q=root[column]
    f=root[column+"_face"]
    scale=max(q,f)
    raw=raw.copy()
    raw["service_load"]/=scale
    for key in FORECASTS:
        raw[key]/=scale
    raw["pred_bond1"]=np.minimum(raw.pred_bond1/q,raw.pred_bond1_face/f)
    raw[column]=np.minimum(raw[column]/q,raw[column+"_face"]/f)
    return Bank(n,d,k,raw=raw,partial=partial)


def freeze():
    models,terminal=train(training=TRAIN,label_path=path("joint_learning_labels"))
    out,ceilings=[],[]
    for n,k in product(TEST,(1,2)):
        b=bank(n,1,k)
        decisions,upper=choose(b,models,terminal)
        base=dict(case=n,geometry=n[:-1],phase=b.phase,allowance=ALLOWANCE[k])
        ceilings.append(dict(base,**upper))
        for method,pair in decisions:
            for j,s in enumerate((ZERO,*pair)):
                out.append(dict(base,policy=method,state=encode(s),step=j,gain=b.truth(s)))
    rows=pd.DataFrame(out)
    rows.to_csv(path("joint_paths"),index=False)
    pd.DataFrame(ceilings).to_csv(path("joint_ceilings"),index=False)
    print(rows.groupby(["allowance","policy","case"]).gain.max().groupby(level=(0,1)).mean().mul(
        100.).round(5).to_string())
    missing(rows[["case","state"]],2)


def missing(q,division):
    required=q.drop_duplicates()
    rows=[]
    for n,p in required.groupby("case"):
        known=set(raw_data(n,division).state)
        x=sorted(set(p.state)-known)
        if x:
            rows.extend(dict(case=n,state=s) for s in [ROOT,*x])
    pd.DataFrame(rows,columns=["case","state"]).to_csv(path(f"joint_missing_{division}x"),index=False)
    print(f"{division}x missing incl references",len(rows),flush=True)


def audit(d):
    p=pd.read_csv(path("joint_paths" if d==2 else "joint_selected_2x"))
    result=[]
    banks={(n,cap):bank(n,d,ALLOWANCE.index(cap)) for n,cap in product(TEST,(1.,1.25))}
    for key,v in p.groupby(GEOMETRY):
        n=key[0]
        cap=key[3]
        b=banks[n,cap]
        state=max(map(decode,v.state),key=lambda s:(b.truth(s),-level(s)))
        records=raw_data(n,d).set_index("state")
        c=records.loc[encode(state)]
        root=records.loc[ROOT]
        k=ALLOWANCE.index(cap)
        ratios=[c[f"capacity_1_{k}{s}"]/root[f"capacity_1_{k}{s}"]
                for s in ("","_face")]
        row=dict(zip(GEOMETRY,key),state=encode(state),gain=b.truth(state),eligible=b.allowed(state))
        if d==4:
            col=f"capacity_1_{k}_linear_edge"
            ratios.append(c[col]/root[col])
            row["gain_3"]=max(0.,min(ratios)-1.) if b.allowed(state) else 0.
        assert abs(b.truth(state)-(max(0.,min(ratios[:2])-1.) if b.allowed(state) else 0.))<1.e-10
        result.append(row)
    out=pd.DataFrame(result)
    if d==2:
        out.to_csv(path("joint_selected_2x"),index=False)
        missing(out[["case","state"]],4)
    else:
        out.to_csv(path("joint_final_4x"),index=False)
    values=["gain","gain_3"] if d==4 else ["gain"]
    print(out.groupby(["allowance","policy"])[values].mean().mul(100.).round(5).to_string())
    rng=np.random.default_rng(419)
    stats=[]
    for value in values:
        for cap,grp in out.groupby("allowance"):
            w=grp.pivot_table(index="geometry",columns="policy",values=value)
            for method in ("learn_return","guarded_return","learn_full"):
                for base in ("bond_two","learn_immediate","bulk_only"):
                    t=100.*(w[method]-w[base]).to_numpy()
                    ci=np.quantile(rng.choice(t,(20000,len(t))).mean(axis=1),[.025,.975])
                    stats.append(dict(allowance=cap,estimators=3 if value=="gain_3" else 2,
                                      policy=method,baseline=base,mean_pp=t.mean(),low=ci[0],high=ci[1],
                                      wins=sum(t>1.e-7),losses=sum(t<-1.e-7)))
    q=pd.DataFrame(stats)
    q.to_csv(path(f"joint_paired_{d}x"),index=False)
    print(q[q.baseline.eq("bond_two")].round(5).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--stage",choices=("freeze","2","4"),required=True)
    a=cli.parse_args()
    if a.stage=="freeze":
        freeze()
    else:
        audit(int(a.stage))
