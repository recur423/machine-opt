"""Finite-horizon fitted Q prioritization of certified material-layout candidates."""
import argparse
import csv
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from material import MATERIALS, TensorMesh, generate, phase_matrices
from multistart import STARTS
from bending import STARTS as NEW_STARTS


HORIZON=3
COARSE_FEATURES=np.array([0,1,2,6,7,8,9,10,11])
METHODS=("coarse","lower","upper","greedy","fitted-q","greedy-coarse","fitted-q-coarse")
PROBLEMS={
    "cantilever": ((.25,0.),(.40,-.12),(.56,.12),(.73,-.20),(.33,.09),(.65,-.16)),
    "mbb": ((.10,0.),(.17,.12),(.23,-.12),(.30,.10),(.13,-.07),(.27,.17)),
    "bracket": ((.62,0.),(.70,.12),(.76,-.12),(.88,.15),(.67,.17),(.82,-.06)),
    "threepoint": ((.44,0.),(.50,0.),(.56,0.)),
}


@dataclass
class Episode:
    features: np.ndarray
    truth: np.ndarray
    initial: int
    tag: dict

    def incumbent(self,done):
        return min((self.initial,*done),key=lambda i:self.truth[i])

    def observe(self, done):
        a=self.incumbent(done)
        actions=[i for i in range(len(self.truth)) if i!=self.initial and i not in done
                 and self.features[a,i,3] <= 5e-7]
        out=self.features[a,actions].copy()
        if len(actions):
            out[:,1]=out[:,0]-out[:,0].min()
            out[:,2]=len(actions)/10
            out[:,11]=len(done)/HORIZON
            if done:
                # Most recent result is observable because that candidate
                # has already consumed one fine-mesh verification.
                j=done[-1]
                out[:,10]=(self.truth[j]-self.truth[a])/self.truth[self.initial]
        return a,np.asarray(actions,dtype=int),out


def task(family,case,material,split,factor):
    e1,nu1=MATERIALS[material][0]
    e0,nu0=MATERIALS[material][1]
    law=phase_matrices(((e1,nu1),(e0,nu0)))
    nx,ny= (22,12) if family not in ("bracket","threepoint") else (
           (18,16) if family=="bracket" else (24,12))
    load=PROBLEMS[family][case]
    coarse=TensorMesh(nx,ny,family,load,1,law)
    fine=TensorMesh(nx,ny,family,load,factor,law)
    starts=STARTS if split=="train" else NEW_STARTS
    tracks=[generate(coarse,fine,factor,*p) for p in starts]
    states=[]
    index={}
    trace_indices=[]
    for trace in tracks:
        ids=[]
        for state in trace:
            key=np.packbits(state["phase"]).tobytes()
            if key not in index:
                index[key]=len(states)
                states.append(state)
            ids.append(index[key])
        trace_indices.append(ids)
    c=np.array([d["c"] for d in states])
    sampled=[]
    for stage in (1,2,3):
        anchors=sorted(set(ids[stage] for ids in trace_indices),key=lambda i:c[i])
        selectable=set(i for ids in trace_indices for i in ids[stage+1:])
        for anchor in {anchors[0],anchors[-1]}:
            pool=sorted(selectable-{anchor},key=lambda i:c[i])
            if len(pool)>=4:
                sampled.append((anchor,tuple(pool[:8])))
    if not sampled:
        return []
    needed=sorted(set(i for anchor,pool in sampled for i in (anchor,*pool)))
    verified={i:fine.solve(states[i]["e"]) for i in needed}
    h0,h1=law[2:]
    ih0,ih1=np.linalg.inv(h0),np.linalg.inv(h1)
    n=len(states)
    feats=np.zeros((n,n,12))
    for i in needed:
        a=states[i]
        ca,_,ga=verified[i]
        e_a=np.where(a["e"],np.einsum("bi,ij,bj->b",ga,h1,ga),
                                    np.einsum("bi,ij,bj->b",ga,h0,ga))
        eval0=np.einsum("bi,ij,bj->b",ga,h0,ga)
        eval1=np.einsum("bi,ij,bj->b",ga,h1,ga)
        stress=np.where(a["e"][:,None],ga@h1.T,ga@h0.T)
        div0=np.einsum("bi,ij,bj->b",stress,ih0,stress)
        div1=np.einsum("bi,ij,bj->b",stress,ih1,stress)
        assert abs(e_a.sum()/ca-1) < 1e-7
        for j in needed:
            b=states[j]
            changed=a["e"]!=b["e"]
            lower=max(c[j],2*ca-np.where(b["e"],eval1,eval0).sum())
            upper=np.where(b["e"],div1,div0).sum()
            cb=verified[j][0]
            eps=5e-7*max(ca,cb)
            assert lower <= cb+eps and upper+eps >= cb
            feats[i,j]=[c[j]/c[i]-1,0,0,lower/ca-1,upper/ca-1,
                        e_a[changed].sum()/ca,changed.mean(),
                        (a["e"]&~b["e"]).mean(),np.log10(e1/e0),
                        (ca-c[i])/ca,0,0]
    result=[]
    for k,(initial,negotiable) in enumerate(dict.fromkeys(sampled)):
        ids=[initial,*negotiable]
        data=feats[np.ix_(ids,ids)]
        truth=np.array([verified[i][0] for i in ids])
        label=dict(split=split,family=family,case=case,material=material,episode=k,factor=factor)
        result.append(Episode(data,truth,0,label))
    return result


def regressor():
    return HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=12,
                 min_samples_leaf=14,l2_regularization=.02,learning_rate=.08,random_state=19)


def training_examples(episodes):
    xs=[]; rewards=[]; successors=[]
    for ep in episodes:
        possibilities=[i for i in range(len(ep.truth)) if i!=ep.initial]
        for depth in range(HORIZON):
            for ordered in combinations(possibilities,depth):
                states=(ordered,) if depth<2 else (ordered,ordered[::-1])
                for done in states:
                    a, actions, values=ep.observe(done)
                    for k,j in enumerate(actions):
                        _,_,next_features=ep.observe((*done,int(j)))
                        xs.append(values[k])
                        rewards.append(100*(ep.truth[a]-min(ep.truth[a],ep.truth[j]))/ep.truth[ep.initial])
                        successors.append(next_features)
    return np.stack(xs),np.asarray(rewards),successors


def train(episodes,width):
    samples,reward,following=training_examples(episodes)
    features=samples[:,width]
    elements=np.array([len(x) for x in following])
    indices=np.repeat(np.arange(len(elements)),elements)
    flattened=np.concatenate([a[:,width] for a in following],axis=0)
    models=[]
    target=reward
    for _ in range(HORIZON):
        model=regressor().fit(features,target)
        models.append(model)
        maximum=np.zeros(len(elements))
        np.maximum.at(maximum,indices,model.predict(flattened))
        target=reward+maximum
    return models,len(features)


def test(ep,budget,mode,models,coarse_models,random_seed=0):
    done=()
    rng=np.random.default_rng(random_seed)
    lookup_s=0.
    initial_c=ep.truth[ep.initial]
    for remaining in range(budget,0,-1):
        start=perf_counter()
        _,actions,x=ep.observe(done)
        if not len(actions):
            break
        if mode=="coarse":
            priority=-x[:,0]
        elif mode=="lower":
            priority=-x[:,3]
        elif mode=="upper":
            priority=-x[:,4]
        elif mode=="random":
            priority=rng.random(len(actions))
        else:
            index=remaining-1 if mode.startswith("fitted-q") else 0
            if mode.endswith("-coarse"):
                priority=coarse_models[index].predict(x[:,COARSE_FEATURES])
            else:
                priority=models[index].predict(x)
            # Lower coarse compliance breaks ties among equal predictions.
            priority=priority-1e-9*x[:,0]
        done=(*done,int(actions[np.argmax(priority)]))
        lookup_s+=perf_counter()-start
    c=ep.truth[ep.incumbent(done)]
    minimum=ep.truth.min()
    return dict(**ep.tag,mode=mode,budget=budget,uses=len(done),rank=ep.incumbent(done),
               relative_regret=c/minimum-1.,oracle_gain=(initial_c-minimum)/initial_c,
               decision_s=lookup_s)


def main(quick=False):
    held=[]; training=[]
    start=perf_counter()
    for family,cases in PROBLEMS.items():
        for i,_ in enumerate(cases):
            if quick and family!="threepoint" and i in (1,3,5):
                continue
            split="unseen-family" if family=="threepoint" else "train" if i<4 else "unseen-load"
            for mat in MATERIALS:
                result=task(family,i,mat,split,2 if split=="train" or quick else 4)
                dest=training if split=="train" else held
                dest.extend(result)
                print(split,family,i,mat,len(result),flush=True)
    prep_s=perf_counter()-start
    start=perf_counter()
    models,n=train(training,np.arange(12))
    coarse_models,_=train(training,COARSE_FEATURES)
    fit_s=perf_counter()-start
    rows=[]
    for ep in held:
        for budget in (1,2,3):
            for mode in METHODS:
                rows.append(test(ep,budget,mode,models,coarse_models))
            random=[test(ep,budget,"random",models,coarse_models,seed) for seed in range(12)]
            average=dict(random[0])
            average["rank"]=-1
            for field in ("uses","relative_regret","decision_s"):
                average[field]=np.mean([r[field] for r in random])
            rows.append(average)
    output=Path("results")
    with (output/"rl_priority.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (output/"rl_training.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("train_episodes","held_episodes","transitions","mixed_generation_s","fit_s","quick"))
        writer.writerow((len(training),len(held),n,prep_s,fit_s,quick))
    print("train",len(training),"held",len(held),"transitions",n,"generation",prep_s,"fit",fit_s,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--quick",action="store_true")
    main(cli.parse_args().quick)

