"""Audit budget use and physical scenario effects on frozen robust layouts."""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd

from buckling_robust_service_bank import CAP, TEST, path
from buckling_robust_service_policy import Bank, output
from buckling_single_rail import ZERO, encode


ROOT=encode(ZERO)
EXPERIMENTS=(("main",8,False),("tight",5,False),("committed",8,True))


def mechanical_pairs():
    records=[]
    for name in TEST:
        b=Bank(name)
        y=np.expm1(b.load)
        for i,j in combinations(range(len(b.states)),2):
            delta=y[i]-y[j]
            for which,pairs in (("shape",((0,1),(2,3))),("modulus",((0,2),(1,3)))):
                for a,c in pairs:
                    d1,d2=delta[a],delta[c]
                    records.append(dict(case=name,geometry=name[:-1],phase=b.phase,changed=which,
                                        layout_a=b.states[i],layout_b=b.states[j],
                                        condition_0=a,condition_1=c,delta_a_pp=100*d1,delta_b_pp=100*d2,
                                        changed_rank=d1*d2<0.,
                                        strong_reversal=d1*d2<0. and min(abs(d1),abs(d2))>.01))
    out=pd.DataFrame(records)
    assert len(out)==1792
    out.to_csv(path("mechanical_rank_reversals"),index=False)
    print(out.groupby(["changed","phase"])[["changed_rank","strong_reversal"]].sum().to_string())
    print(out[out.strong_reversal].groupby("changed").case.nunique().to_string())
    out["crossing_pp"]=(out.delta_a_pp-out.delta_b_pp).abs()
    print(out[out.strong_reversal].nlargest(6,"crossing_pp").round(4).to_string(index=False))


def query_audit():
    data=[]
    for variant,budget,committed in EXPERIMENTS:
        trial=pd.read_csv(output("policy_paths",budget,committed))
        queries=pd.read_csv(output("queries",budget,committed))
        assert not queries.duplicated(["case","policy","state","scenario"]).any()
        assert queries.groupby(["case","policy"]).size().le(budget).all()
        for r in trial.itertuples(index=False):
            group=queries[queries.case.eq(r.case)&queries.policy.eq(r.policy)]
            completed=group.groupby("state").scenario.nunique().eq(4)
            assert len(group)==r.queries
            if committed and r.policy not in {"shortlist_oracle"}:
                blocks=group.state.ne(group.state.shift()).cumsum()
                assert group.groupby("state").size().size==blocks.nunique()
            if r.policy!="shortlist_oracle" and r.state!=ROOT:
                assert completed.get(r.state,False)
            data.append(dict(variant=variant,budget=budget,case=r.case,policy=r.policy,
                             final=r.state,queries=r.queries,completed=int(completed.sum()),
                             root_fallback=r.state==ROOT))
    rows=pd.DataFrame(data)
    rows.to_csv(path("query_audit"),index=False)
    print(rows.groupby(["variant","policy"])[["queries","completed","root_fallback"]].mean().round(4).to_string())
    print(rows[rows.root_fallback][["variant","case","policy","queries","completed"]].to_string(index=False))


def normalized(raw):
    assert raw.service_load.gt(0.).all() and raw.max_residual.lt(5e-8).all() and raw.min_det.gt(0.).all()
    assert raw.hard_cells.nunique()==1 and not raw.duplicated(["state","scenario"]).any()
    by=["service_load","initial_c"]
    root=raw[raw.state.eq(ROOT)][["scenario",*by]]
    n=raw.merge(root,on="scenario",suffixes=("","_root"),validate="many_to_one")
    return n.assign(load_ratio=n.service_load/n.service_load_root,
                    compliance_ratio=n.initial_c/n.initial_c_root)


def interior():
    rows=[]
    for name in TEST:
        corners=normalized(pd.read_csv(path(f"{name}_2x")))
        inner=normalized(pd.read_csv(path(f"{name}_2x_interior")))
        assert set(corners.state)==set(inner.state)
        for state in corners.state.unique():
            a=corners[corners.state.eq(state)]
            b=inner[inner.state.eq(state)]
            worst=a.load_ratio.idxmin()
            lost=b.load_ratio.idxmin()
            rows.append(dict(case=name,state=state,phase=a.phase.iloc[0],
                             corner_min=a.load_ratio.min(),interior_min=b.load_ratio.min(),
                             corner_worst=a.loc[worst,"scenario"],interior_worst=b.loc[lost,"scenario"],
                             corner_compliance=a.compliance_ratio.max(),interior_compliance=b.compliance_ratio.max()))
    values=pd.DataFrame(rows)
    values.to_csv(path("interior_response"),index=False)
    losses=values.assign(reduction=100*(values.corner_min-values.interior_min)).query('state!=@ROOT')
    print("true minimum missed",sum(losses.reduction>1.e-8),"larger than 1 pp",sum(losses.reduction>1),
          "new cap failures",sum((losses.corner_compliance<=CAP)&(losses.interior_compliance>CAP)))
    print(losses.nlargest(10,"reduction").round(5).to_string(index=False))
    var=[]
    for variant,budget,committed in EXPERIMENTS:
        p=pd.read_csv(output("policy_paths",budget,committed))
        joined=p.merge(values,on=["case","state","phase"],validate="many_to_one")
        joined["combined_gain"]=np.where(
            joined[["corner_compliance","interior_compliance"]].max(axis=1)<=CAP+1.e-10,
            np.maximum(joined[["corner_min","interior_min"]].min(axis=1)-1.,0.),0.)
        joined["variant"]=variant
        var.append(joined)
    res=pd.concat(var,ignore_index=True)
    res.to_csv(path("interior_policy_audit"),index=False)
    print(res.groupby(["variant","policy"]).combined_gain.mean().mul(100.).round(4).to_string())


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--stage",choices=("coarse","interior"),required=True)
    a=cmd.parse_args()
    if a.stage=="coarse":
        mechanical_pairs()
        query_audit()
    else:
        interior()
