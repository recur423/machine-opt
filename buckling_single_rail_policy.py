"""Matched immediate and multistep action values on one-rail topology moves."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_single_rail import BUDGET, CASES, ZERO, children, decode, encode, level, states


CAPS = (1.02, 1.05, 1.10)
EPS = 1e-9
QUERY_COUNT = 30
FINE_CHECKS = 3
STATE_FIELDS = ("critical_ratio","compliance_ratio","mode1_upper_share",
                "mode2_upper_share","spanning_arms","spanning_cells")


def merit(row, cap):
    return (1,row.critical_ratio,-row.compliance_ratio) if row.compliance_ratio<=cap+EPS else (
        0,-row.compliance_ratio,row.critical_ratio
    )


def utility(row, cap):
    return max(0., row.critical_ratio-1.) if row.compliance_ratio<=cap+EPS else 0.


def vectors(row):
    return np.r_[[getattr(row,v) for v in STATE_FIELDS],row.mode2/row.mode1]


class Bank:
    def __init__(self,case,path):
        self.case=case
        self.low=self.load(path,1)
        self.truth=self.load(path,2)
        assert self.low.keys()==self.truth.keys()==set(states())
        self.vec={s:vectors(row) for s,row in self.low.items()}

    def load(self,path,scale):
        file=path/f"buckling_single_rail_{scale}x_{self.case.name}.csv"
        data=pd.read_csv(file)
        assert data.state.is_unique and data.case.eq(self.case.name).all()
        return {decode(r.state):r for r in data.itertuples(index=False)}

    def features(self,s,outs,cap,*,observe_targets=True):
        a=self.low[ZERO]
        info=(a.length,a.link_x,a.link_width,a.load_bias,a.material=="Shore70",cap)
        v=self.vec[s]
        array=[]
        for nxt in outs:
            action=next(i for i in range(6) if s[i]!=nxt[i])
            arm,part=divmod(action,3)
            before=s[3*arm:3*arm+3]
            dir_=nxt[action]
            meta=(level(s),arm,part,dir_,before.count(dir_),before.count(3-dir_),
                  before.count(0),(1 if arm==0 else -1)*a.load_bias)
            target=self.vec[nxt]
            array.append(np.r_[info,meta,s,nxt,self.vec[ZERO],v,target,target-v])
        return np.asarray(array)


def backup(rows,cap):
    expected={}
    for s in sorted(rows,key=lambda z:-level(z)):
        expected[s]=max([utility(rows[s],cap),*(expected[nxt] for nxt in children(s))])
    return expected


def fit(banks,*,observe_targets=True):
    x,y,metadata = [],[],[]
    for b in banks:
        for cap in CAPS:
            horizon=backup(b.truth,cap)
            for s in b.low:
                nxt=list(children(s))
                if not nxt:
                    continue
                x.extend(b.features(s,nxt,cap,observe_targets=observe_targets))
                for v in nxt:
                    step=utility(b.truth[v],cap)
                    y.append([step,horizon[v]])
                    metadata.append(dict(case=b.case.name,cap=cap,source=encode(s),target=encode(v),
                                         immediate_return=step,multistep_return=horizon[v]))
    mat=np.asarray(x)
    y=np.asarray(y)
    supervisors=[
            ExtraTreesRegressor(n_estimators=100,max_depth=11,min_samples_leaf=10,
                                random_state=73,n_jobs=1).fit(mat,y[:,j])
            for j in range(y.shape[1])
        ]
    return supervisors,pd.DataFrame(metadata)


def rollout(b,cap,method,model=None):
    state=ZERO
    visited=[]
    coarse_seen=set()
    for _ in range(BUDGET):
        nxt=list(children(state))
        coarse_seen.update(nxt)
        if model is not None:
            values=model.predict(b.features(state,nxt,cap))
            state=max(zip(values,nxt),key=lambda z:(z[0],merit(b.low[z[1]],cap)))[1]
        elif method=="penalty":
            state=max(nxt,key=lambda s:b.low[s].critical_ratio-2*max(0,b.low[s].compliance_ratio-cap))
        else:
            state=max(nxt,key=lambda s:merit(b.low[s],cap))
        visited.append(state)
    return visited,len(coarse_seen)


def coherent_rank(s):
    segments=(s[:3],s[3:])
    same=max(part.count(1) for part in segments)
    same=max(same,max(part.count(2) for part in segments))
    conflicting=any(1 in part and 2 in part for part in segments)
    return same,int(not conflicting)


def templates(b,cap,symmetric_moves=False):
    probes=set()
    for arm in (0,1):
        direction_slots=range(3*arm,3*arm+3)
        for direction in (1,2):
            s=list(ZERO)
            for i in direction_slots:
                s[i]=direction
                if not symmetric_moves or i==3*arm+2:
                    probes.add(tuple(s))
    if symmetric_moves:
        probes.update(children(ZERO))
        for i in range(3):
            for low in (1,2):
                for high in (1,2):
                    mirrored=list(ZERO)
                    mirrored[i]=low
                    mirrored[i+3]=high
                    probes.add(tuple(mirrored))
        assert len(probes)<=QUERY_COUNT
    finalists=sorted(probes,key=lambda s:merit(b.low[s],cap),reverse=True)[:FINE_CHECKS]
    return finalists,len(probes)


def beam(b,cap):
    root=list(children(ZERO))
    score=lambda s:merit(b.low[s],cap)
    evaluated=set(root)
    stage2={}
    for prefix in root:
        for dst in children(prefix):
            rank=(coherent_rank(dst),score(prefix))
            stage2[dst]=max(rank,stage2.get(dst,rank))
    two=sorted(stage2,key=lambda s:stage2[s],reverse=True)[:11]
    evaluated.update(two)
    stage3={}
    for prefix in two:
        for dst in children(prefix):
            rank=(coherent_rank(dst),score(prefix))
            stage3[dst]=max(rank,stage3.get(dst,rank))
    slot=QUERY_COUNT-len(evaluated)
    evaluated.update(sorted(stage3,key=lambda s:stage3[s],reverse=True)[:slot])
    assert len(evaluated)==QUERY_COUNT
    return sorted(evaluated,key=lambda s:score(s),reverse=True)[:FINE_CHECKS],len(evaluated)


def best(rows,candidates,cap):
    allowed=[s for s in candidates if rows[s].compliance_ratio<=cap+EPS]
    return max(allowed,key=lambda s:merit(rows[s],cap))


def evaluate(banks, models):
    result,path=[],[]
    policies=("greedy","penalty","complete_rail","rail_pairs","beam_30","fitted_immediate","fitted_return",
              "all_1x","truth")
    for b in banks:
        for cap in CAPS:
            for policy in policies:
                if policy in ("complete_rail","rail_pairs"):
                    chosen,cost=templates(b,cap,symmetric_moves=policy=="rail_pairs")
                elif policy=="beam_30":
                    chosen,cost=beam(b,cap)
                elif policy=="all_1x":
                    chosen=sorted(b.low,key=lambda s:merit(b.low[s],cap),reverse=True)[:FINE_CHECKS]
                    cost=len(b.low)-1
                elif policy=="truth":
                    chosen=[best(b.truth,list(b.truth),cap)]
                    cost=0
                else:
                    model=models[("fitted_immediate","fitted_return").index(policy)] if policy.startswith("fitted") else None
                    chosen,cost=rollout(b,cap,policy,model)
                final=best(b.truth,[ZERO,*chosen],cap)
                record=b.truth[final]
                result.append(dict(case=b.case.name,cap=cap,policy=policy,state=encode(final),
                                   critical_ratio=record.critical_ratio,
                                   compliance_ratio=record.compliance_ratio,coarse_evaluations=cost,
                                   fine_evaluations=(len(b.truth)-1 if policy=="truth" else len({s for s in chosen if s!=ZERO}))))
                for i,s in enumerate(chosen):
                    path.append(dict(case=b.case.name,cap=cap,policy=policy,selection_order=i+1,state=encode(s)))
    return pd.DataFrame(result),pd.DataFrame(path)


def main():
    p=Path("results")
    args=argparse.ArgumentParser()
    args.add_argument("--train",default="train")
    args.add_argument("--test",default="external")
    args.add_argument("--pilot",action="store_true")
    options=args.parse_args()
    def load(tag):
        names=[c.name for c in CASES.values() if c.split==tag] or tag.split(",")
        return [Bank(CASES[n],p) for n in names]
    train,hold=load(options.train),load(options.test)
    assert {b.case.name for b in train}.isdisjoint({b.case.name for b in hold})
    classifiers,labels=fit(train)
    results,paths=evaluate(hold,classifiers)
    suffix="_pilot" if options.pilot else ""
    labels.to_csv(p/f"buckling_single_rail_action_values{suffix}.csv",index=False)
    results.to_csv(p/f"buckling_single_rail_policies{suffix}.csv",index=False)
    paths.to_csv(p/f"buckling_single_rail_policy_paths{suffix}.csv",index=False)
    print("train",len(train),"holdout",len(hold),"labels",len(labels),flush=True)
    print(results.groupby(["cap","policy"])[["critical_ratio","compliance_ratio","coarse_evaluations",
                                             "fine_evaluations"]].mean().round(5).to_string())


if __name__=="__main__":
    main()




