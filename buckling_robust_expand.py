"""Audit near-shortlist designs on the same robust nonlinear response task."""
import argparse

import numpy as np
import pandas as pd

from buckling_robust_service_bank import CAP, SCENARIOS, TEST, path
from buckling_robust_service_policy import Bank
from buckling_service_cohort import FORECASTS
from buckling_single_rail import ZERO, decode, encode


ROOT=encode(ZERO)


def covariance(left,right):
    d=np.count_nonzero(left[:,None,:6]!=right[None,:,:6],axis=-1)
    diff=left[:,None,6:]!=right[None,:,6:]
    return .63**d * .78**diff[...,0] * .55**diff[...,1]


def labels(states):
    moves=np.repeat(np.array([decode(s) for s in states]),4,axis=0)
    scenario=np.tile(np.array(SCENARIOS),(len(states),1))
    return np.c_[moves,scenario]


def freeze_expansion():
    out=[]
    for name in TEST:
        b=Bank(name)
        p=pd.read_csv(path(f"{name}_preview"))
        p["proxy"]=p[list(FORECASTS)].min(axis=1)
        levels=p.pivot(index="state",columns="scenario",values="proxy")
        cc=p.pivot(index="state",columns="scenario",values="initial_c")
        ratio=np.log(levels.div(levels.loc[ROOT]))
        best_eligible=cc.div(cc.loc[ROOT]).max(axis=1)<=CAP+1.e-10
        outside=ratio[best_eligible&~ratio.index.isin([ROOT,*b.states])]
        known=labels(b.states)
        src=covariance(known,known)+1.e-7*np.eye(len(known))
        error=(b.load-b.preview).ravel()
        delta=covariance(labels(outside.index),known)@np.linalg.solve(src,error)
        predicted=outside.to_numpy()+delta.reshape(-1,4)
        direct=outside.min(axis=1).idxmax()
        updated=outside.index[int(predicted.min(axis=1).argmax())]
        for policy,state in (("direct",direct),("updated",updated),("baseline",ROOT)):
            out.append(dict(case=name,design_rule=policy,state=state))
    raw=pd.DataFrame(out)
    raw.to_csv(path("expansion_methods"),index=False)
    selected=raw[["case","state"]].drop_duplicates()
    selected.to_csv(path("expansion_selection"),index=False)
    print("supplementary layouts",len(selected),flush=True)


def audit_expansion():
    outcomes=[]
    for t in pd.read_csv(path("expansion_methods")).itertuples(index=False):
        if t.state==ROOT:
            continue
        b=Bank(t.case)
        raw=pd.read_csv(path(f"{t.case}_1x_witness"))
        assert raw.service_load.gt(0.).all()
        candidates=raw.pivot(index="state",columns="scenario",values="service_load")
        c=raw.pivot(index="state",columns="scenario",values="initial_c")
        assert np.all(c.loc[t.state]/c.loc[ROOT]<=CAP+1.e-10)
        robust=np.min(candidates.loc[t.state]/candidates.loc[ROOT])-1.
        cap=max(0.,b.value.max())
        outcomes.append(dict(case=t.case,phase=b.phase,state=t.state,rule=t.design_rule,
                             expanded_score=robust,existing_oracle=cap,change_pp=100.*(robust-cap)))
    out=pd.DataFrame(outcomes)
    out.to_csv(path("expansion_evidence"),index=False)
    print(out.groupby("rule").change_pp.agg(["mean","max",lambda a:sum(a>.01)]).round(5).to_string())
    print(out.nlargest(8,"change_pp").round(5).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--stage",choices=("freeze","audit"),required=True)
    (freeze_expansion if cli.parse_args().stage=="freeze" else audit_expansion)()
