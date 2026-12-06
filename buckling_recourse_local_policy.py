"""Test local modal and compliance sensitivities in the post-reveal policy."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_recourse_cohort import GROUPS
from buckling_recourse_cohort_policy import Recourse
from buckling_recourse_postreveal import features
from buckling_single_rail import ZERO, children, decode, encode, level
from buckling_single_rail_adaptive import FIRST
from buckling_single_rail_policy import CAPS, best, utility


FIELDS=("d_lambda1","d_lambda2","d_compliance","linear_lambda1","linear_lambda2","linear_compliance")


class Context:
    def __init__(self,p,c,other):
        self.bank=Recourse(p,c,other)
        d=pd.read_csv(p/f"buckling_recourse_local_actions_{c.name}.csv")
        key=["scenario","state","action"]
        assert not d.duplicated(key).any() and len(d)==1224
        self.local={(r.scenario,decode(r.state),decode(r.action)):np.array([getattr(r,k) for k in FIELDS])
                    for r in d.itertuples(index=False)}

    def x(self,j,s,options,cap):
        global_=features(self.bank,j,s,options,cap)
        return np.c_[global_,[self.local[j,s,t] for t in options]]


def train(banks):
    x,y0,y1=[],[],[]
    for c in banks:
        for j in (0,1):
            truth=c.bank.problem.truth[j]
            for cap in CAPS:
                for s in truth:
                    if level(s) not in (1,2):
                        continue
                    nxt=list(children(s))
                    x.extend(c.x(j,s,nxt,cap))
                    for t in nxt:
                        y0.append(utility(truth[t],cap))
                        y1.append(max([y0[-1],*(utility(truth[u],cap) for u in children(t))]))
    assert len(x)==43200
    return [ExtraTreesRegressor(n_estimators=100,max_depth=10,min_samples_leaf=8,random_state=452,
                                n_jobs=1).fit(x,y) for y in (y0,y1)]


def physical_rule(c,j,s,t,cap):
    first,second,comp=c.local[j,s,t][3:]
    value=min(first,second)
    return (1,value,-comp) if comp<=cap else (0,-comp,value)


def rollout(c,j,s,cap,model):
    visited=[s]
    for _ in range(2):
        moves=list(children(s))
        if model is None:
            s=max(moves,key=lambda t:physical_rule(c,j,s,t,cap))
        else:
            pick=model.predict(c.x(j,s,moves,cap)).argmax()
            s=moves[int(pick)]
        visited.append(s)
    return visited


def main():
    p=Path("results")
    train_cases=[Context(p,c,v) for c,v in GROUPS.values() if c.split=="train"]
    test_cases=[Context(p,c,v) for c,v in GROUPS.values() if c.split=="external"]
    models=train(train_cases)
    evidence,paths=[],[]
    for b in test_cases:
        case=b.bank.name
        first=FIRST[int(b.bank.problem.modal().argmax())]
        for cap in CAPS:
            for j in (0,1):
                truth=b.bank.problem.truth[j]
                for name,model in zip(("local_immediate","local_fitted_q","local_derivative"),[*models,None]):
                    visited=rollout(b,j,first,cap,model)
                    saved=best(truth,[ZERO,*visited],cap)
                    evidence.append(dict(case=case,scenario=j,cap=cap,policy=name,first=encode(first),
                                         state=encode(saved),gain_2x=utility(truth[saved],cap)))
                    paths.extend(dict(case=case,scenario=j,cap=cap,policy=name,state=encode(t))
                                 for t in (ZERO,*visited))
    table=pd.DataFrame(evidence)
    table.to_csv(p/"buckling_recourse_local_policy_2x.csv",index=False)
    pd.DataFrame(paths).to_csv(p/"buckling_recourse_local_policy_paths.csv",index=False)
    print(table.groupby(["cap","policy"]).gain_2x.mean().round(6).to_string())


if __name__=="__main__":
    main()

