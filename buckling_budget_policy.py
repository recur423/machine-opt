"""Evaluate learned and mechanical probes with identical measured candidate budgets."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_asymmetric_rail_loocv import Problem
from buckling_budget_cohort import TEST
from buckling_recourse_cohort import GROUPS, file
from buckling_recourse_cohort_policy import rows
from buckling_recourse_postreveal import features, response, templates
from buckling_recourse_projection import Projection
from buckling_single_rail import ZERO, children, encode, level, states
from buckling_single_rail_adaptive import FIRST
from buckling_single_rail_policy import CAPS, merit, utility


WIDTHS=(2,3)
KEY=["case","scenario","cap","policy","width"]


def geometry(path,c,other,training=False):
    low=[rows(file(path,c.name,1,j)) for j in (0,1)]
    truth=[rows(file(path,c.name,2,j)) for j in (0,1)] if training else low
    return SimpleNamespace(problem=Problem(c,low,truth,(c.bias,other)))


def with_measurements(x,low,actions):
    return np.c_[x,[response(low[a]) for a in actions]]


def train(contexts,*,centered=False):
    plain,measured,targets={}, {}, {}
    for depth in (1,2):
        plain[depth],measured[depth],targets[depth]=[],[],[]
    for bank in contexts:
        for j,truth in enumerate(bank.problem.truth):
            for cap in CAPS:
                for s in truth:
                    depth=level(s)
                    if depth not in plain:
                        continue
                    moves=list(children(s))
                    x=features(bank,j,s,moves,cap)
                    plain[depth].extend(x)
                    measured[depth].extend(with_measurements(x,bank.problem.coarse[j],moves))
                    block=[]
                    for a in moves:
                        first=utility(truth[a],cap)
                        block.append([first,max([first,*(utility(truth[t],cap) for t in children(a))])])
                    if centered:
                        block=np.asarray(block)
                        block=block-block.mean(axis=0)
                    targets[depth].extend(block)
    models={}
    for depth in (1,2):
        for observed,group in ((False,plain[depth]),(True,measured[depth])):
            for i,horizon in enumerate(("one","q")):
                # The final decision has no subsequent action, so both labels coincide.
                if depth==2 and horizon=="q":
                    models[depth,observed,horizon]=models[depth,observed,"one"]
                    continue
                models[depth,observed,horizon]=ExtraTreesRegressor(
                    n_estimators=100,max_depth=10,min_samples_leaf=8,n_jobs=1,random_state=510
                ).fit(group,np.asarray(targets[depth])[:,i])
    assert sum(map(len,plain.values()))==43200
    return models


def added(s,t):
    return next(i for i,v in enumerate(t) if v!=s[i])


def structural_order(s,options,bank,j):
    p=bank.problem
    reference=p.coarse[j][s]
    arm=int(reference.mode1_upper_share>.5)
    first=next(i for i,x in enumerate(s) if x)
    coherent=s[first]
    mirror=(first+3)%6
    def priority(t):
        i=added(s,t)
        return (i//3==first//3 and t[i]==coherent,
                i//3==arm,t[i]==2,-abs(i%3-1))
    ordered=sorted(options,key=priority,reverse=True)
    opposite=[a for a in options if added(s,a)==mirror and a[mirror]==coherent]
    if opposite and opposite[0]!=ordered[0]:
        alternative=opposite[0]
        ordered.remove(alternative)
        ordered.insert(1,alternative)
    return ordered


def reduced_table(c,other):
    p=Projection(c,other)
    result=({}, {})
    for s in states():
        for j,(loads,compliance,_) in enumerate(p.values(s)):
            result[j][s]=SimpleNamespace(critical_ratio=loads[0]/p.root_lam[j,0],
                                          compliance_ratio=compliance/p.root_c[j])
    return result


def route(bank,j,first,cap,width,method,models,projected):
    low=bank.problem.coarse[j]
    queried={first}
    chosen=[first]
    for i in (1,2):
        s=chosen[-1]
        options=list(children(s))
        x=features(bank,j,s,options,cap)
        if method=="greedy_all":
            allowed=options
        elif method=="physical":
            allowed=structural_order(s,options,bank,j)[:width]
        elif method=="projection":
            allowed=sorted(options,key=lambda a:merit(projected[j][a],cap),reverse=True)[:width]
        else:
            horizon="q" if method.startswith("q_") else "one"
            score=models[i,False,horizon].predict(x)
            ranking=np.argsort(-score,kind="stable")
            allowed=[options[m] for m in ranking[:width]]
        queried.update(allowed)
        if method.endswith("_rescore"):
            indices=[options.index(a) for a in allowed]
            observed=with_measurements([x[k] for k in indices],low,allowed)
            selection=models[i,True,horizon].predict(observed).argmax()
            successor=allowed[int(selection)]
        else:
            successor=max(allowed,key=lambda a:merit(low[a],cap))
        chosen.append(successor)
    expected=19 if method=="greedy_all" else 1+2*width
    assert len(queried)==expected and list(map(level,chosen))==[1,2,3]
    return chosen,queried


def main():
    p=Path("results")
    training=[geometry(p,c,b,True) for c,b in GROUPS.values() if c.split=="train"]
    assert {c.problem.case.length for c in training}.isdisjoint({c.length for c,_ in TEST.values()})
    models=train(training)
    portfolio=[]
    audit=[]
    controls=("physical","projection","one_probe","q_probe","one_rescore","q_rescore")
    for name,(c,b) in TEST.items():
        bank=geometry(p,c,b)
        first=FIRST[int(bank.problem.modal().argmax())]
        approximate=reduced_table(c,b)
        for j in (0,1):
            for cap in CAPS:
                policies=[(m,k) for m in controls for k in WIDTHS]+[("greedy_all",0)]
                for method,k in policies:
                    path,queries=route(bank,j,first,cap,k,method,models,approximate)
                    row=dict(case=name,scenario=j,cap=cap,policy=method,width=k)
                    audit.append(dict(row,coarse_queries=len(queries),
                                      queried_states=" ".join(map(encode,sorted(queries)))))
                    portfolio.extend(dict(row,state=encode(s),stage=level(s)) for s in (ZERO,*path))
                portfolio.extend(dict(case=name,scenario=j,cap=cap,policy="templates",width=0,
                                      state=encode(s),stage=level(s)) for s in (ZERO,*templates(first)))
                audit.append(dict(case=name,scenario=j,cap=cap,policy="templates",width=0,
                                  coarse_queries=0,queried_states=""))
    plans=pd.DataFrame(portfolio)
    costs=pd.DataFrame(audit)
    assert plans.groupby(KEY).state.nunique().eq(4).all()
    assert not costs.duplicated(KEY).any()
    keys=["case","scenario","state"]
    candidates=plans[keys].drop_duplicates()
    plans.to_csv(p/"buckling_budget_frozen_paths.csv",index=False)
    costs.to_csv(p/"buckling_budget_frozen_queries.csv",index=False)
    candidates.to_csv(p/"buckling_budget_4x_selection.csv",index=False)
    print("designs",len(candidates),"scenario policies",len(costs),flush=True)


if __name__=="__main__":
    main()


