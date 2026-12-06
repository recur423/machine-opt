"""Compare post-reveal material choices under an equal endpoint verification budget."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_recourse_cohort import GROUPS
from buckling_recourse_cohort_policy import Recourse
from buckling_single_rail import ZERO, children, encode, level
from buckling_single_rail_policy import CAPS, best, merit, utility
from buckling_single_rail_adaptive import FIRST


def response(r):
    return [r.critical_ratio,r.compliance_ratio,r.mode2/r.mode1,r.mode1_upper_share,
            r.mode2_upper_share,r.spanning_arms,r.spanning_cells/r.hard_cells]


def features(context,j,s,options,cap):
    bank=context.problem
    c=bank.case
    a=bank.coarse[j][s]
    root=bank.coarse[j][ZERO]
    base=(c.length,c.tie_start/c.length,c.link_width,c.reserve_lower,c.reserve_x_lower,c.reserve_x_upper,
          c.tag=="Shore70",bank.biases[j],cap)
    physical=np.r_[base,response(root),response(a)]
    features=[]
    for nxt in options:
        ix=next(k for k,v in enumerate(nxt) if v!=s[k])
        arm,site=divmod(ix,3)
        segments=s[3*arm:3*arm+3]
        agree=sum(v==nxt[ix] for v in segments)
        features.append(np.r_[physical,s,nxt,arm,site,nxt[ix],agree,level(s)])
    return features


def train(contexts):
    data,instant,returns=[],[],[]
    for b in contexts:
        for j in (0,1):
            truth=b.problem.truth[j]
            for cap in CAPS:
                for s in truth:
                    if level(s) not in (1,2):
                        continue
                    pool=list(children(s))
                    data.extend(features(b,j,s,pool,cap))
                    instant.extend(utility(truth[t],cap) for t in pool)
                    returns.extend(max([utility(truth[t],cap),*
                         (utility(truth[u],cap) for u in children(t))]) for t in pool)
    models=[ExtraTreesRegressor(n_estimators=100,max_depth=10,min_samples_leaf=8,
                                random_state=452,n_jobs=1).fit(data,y) for y in (instant,returns)]
    return models,len(data)


def templates(s):
    idx=next(i for i,value in enumerate(s) if value)
    arm,segment=divmod(idx,3)
    direction=s[idx]
    complete=list(s)
    complete[3*arm:3*arm+3]=[direction]*3
    mirror=list(s)
    mirror[3*(1-arm)+segment]=direction
    return [s,tuple(complete),tuple(mirror)]


def rollout(b,j,s,cap,model=None):
    chosen=[s]
    for _ in range(2):
        options=list(children(chosen[-1]))
        if model is None:
            selected=max(options,key=lambda state:merit(b.problem.coarse[j][state],cap))
        else:
            score=model.predict(features(b,j,chosen[-1],options,cap))
            selected=options[int(score.argmax())]
        chosen.append(selected)
    return chosen,18 if model is None else 2


def candidates(b,j,s,cap,models):
    branch=b.problem.descendants[s]
    low=b.problem.coarse[j]
    bs=b.projection[False][j]
    rich=b.projection[True][j]
    feasible=lambda arr,source:sorted(arr,key=lambda t:merit(source[t],cap),reverse=True)
    yield "templates_3",templates(s),0,0
    yield "projection_3",[s,*feasible((t for t in branch if t!=s),bs)[:2]],0,0
    yield "enriched_3",[s,*feasible((t for t in branch if t!=s),rich)[:2]],0,12
    yield "coarse_exhaustive",feasible(branch,low)[:3],len(branch),0
    chosen,cost=rollout(b,j,s,cap)
    yield "greedy",chosen,cost,0
    for name,model in zip(("immediate","fitted_q"),models):
        chosen,cost=rollout(b,j,s,cap,model)
        yield name,chosen,cost,0


def main():
    p=Path("results")
    banks={role:[Recourse(p,c,v) for c,v in GROUPS.values() if c.split==role]
           for role in ("train","external")}
    models,count=train(banks["train"])
    summary,paths=[],[]
    for b in banks["external"]:
        first=FIRST[int(b.problem.modal().argmax())]
        for cap in CAPS:
            for j in (0,1):
                target=b.problem.truth[j]
                for name,query,cost,statics in candidates(b,j,first,cap,models):
                    final=best(target,[ZERO,*query],cap)
                    summary.append(dict(case=b.name,cap=cap,scenario=j,policy=name,first=encode(first),
                                        state=encode(final),gain_2x=utility(target[final],cap),
                                        post_reveal_queries=cost,extra_static_before=statics))
                    paths.extend(dict(case=b.name,cap=cap,scenario=j,policy=name,state=encode(t))
                                 for t in (ZERO,*query))
    v=pd.DataFrame(summary)
    plans=pd.DataFrame(paths)
    v.to_csv(p/"buckling_recourse_postreveal_2x.csv",index=False)
    plans.to_csv(p/"buckling_recourse_postreveal_paths.csv",index=False)
    print(count)
    print(v.groupby(["cap","policy"])[["gain_2x","post_reveal_queries","extra_static_before"]]
          .mean().round(6).to_string())


if __name__=="__main__":
    main()


