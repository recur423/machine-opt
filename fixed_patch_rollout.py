"""Evaluate a frozen two-step action-value model over a four-exchange episode."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import FRESH,FRESH_SHAPES,MATERIALS_FRESH,save_rows
from multiload_planning import action_fields,layout_key
from patch_policy import LINEAR
from rl_redesign import BASE_LOAD
from rl_topology import Problem
from strain_exchange import (
    CAP, EXTERNAL_LOAD, EXTERNAL_SHAPE, EXTERNAL_STARTS, FEASIBILITY_TOL, FEATURES, ID,
    PATCH_CENTER, ElasticStrain, expand, features, holder, step_choice,
)
from strain_policy import train_models


METHODS=("greedy","additive","fitted_two","fitted_tangent","two_branch")
HORIZON=4
PREDICTORS={}


def init():
    train=pd.read_csv(Path("results")/"strain_exchange_train_2x_fixedpatch_adjoint.csv")
    for name,columns in (("fitted_two",FEATURES),("fitted_tangent",[*FEATURES,*LINEAR])):
        PREDICTORS[name]=train_models(train,columns)[1]


def ready(family,material,warm,seed,division, *, initial_training=False, specification=None):
    loads,shape=((FRESH[family],FRESH_SHAPES[family]) if initial_training
                 else (EXTERNAL_LOAD[family],EXTERNAL_SHAPE[family]))
    if specification is not None:
        loads,shape=specification
    phase=MATERIALS_FRESH[material]
    envs=[Problem(family,load,phase,1,shape=shape) for load in loads]
    reference=Problem(family,BASE_LOAD[family],phase,1,shape=shape)
    _,raw=reference.initial(warm,seed)
    cx,cy=np.floor(np.array(PATCH_CENTER[family])*shape).astype(int)
    patch=(abs(reference.coarse.x-cx)<=1)&(abs(reference.coarse.y-cy)<=1)
    assert patch.sum()==9
    layout=reference.binarize(np.where(patch,-np.inf,reference.filter@raw))
    fine_envs=[Problem(family,load,phase,division,shape=shape) for load in loads]
    return layout,loads,phase,patch,envs,fine_envs


def available(model, layout, step, initial, previous):
    current,patch,actions,layouts,values,_=expand(model,layout,step,initial)
    keep=np.flatnonzero([layout_key(z) not in previous for z in layouts])
    return current,patch,[actions[i] for i in keep],[layouts[i] for i in keep],values[keep]


def first_choice(name, model, c0, c, strain, candidates, layouts, responses, loads, prev, step):
    if name=="greedy" or step==HORIZON-1:
        return step_choice(responses,c0)
    x=features(model,candidates,responses,c0,strain,loads,current=c)
    if name in PREDICTORS:
        if name=="fitted_tangent":
            x=np.c_[x,np.stack([a[-1] for a in candidates])/c0]
        return int(PREDICTORS[name].predict(x).argmin())
    prior=np.lexsort((x[:,FEATURES.index("coarse_g")],
                      x[:,FEATURES.index("additive_s")],x[:,FEATURES.index("additive_cost")]))
    if name=="additive":
        return int(prior[0])
    end=[]
    for i in prior[:2]:
        trial=layouts[i]
        now,_,_,_,next_evaluations=available(model,trial,step+1,c0,prev)
        if len(next_evaluations):
            now=next_evaluations[step_choice(next_evaluations,c0)]
        end.append(holder(responses[i:i+1],now[None,:],c0)[0])
    return int(prior[np.argmin(end)])


def run(job):
    family,material,warm,seed,division=job
    z,loads,phase,patch,coarse_envs,fine_envs=ready(*job)
    fine=ElasticStrain(fine_envs,division,phase,patch,protected=patch)
    f0=fine.solve(z,verify=True)
    results,paths=[],[]
    observed={layout_key(z):f0}
    for name in METHODS:
        candidate=ElasticStrain(coarse_envs,1,phase,patch,protected=patch,adjoint=True)
        initial=candidate.solve(z)
        current=z
        visited={layout_key(z)}
        measured=[f0]
        for step in range(HORIZON):
            c,strain,acts,layouts,estimated=available(candidate,current,step,initial,visited)
            if not acts:
                break
            j=first_choice(name,candidate,initial,c,strain,acts,layouts,estimated,loads,visited,step)
            act=acts[j]
            current=layouts[j]
            key=layout_key(current)
            assert key not in visited and current.sum()==z.sum() and (~current[patch]).all()
            visited.add(key)
            if key not in observed:
                observed[key]=fine.solve(current)
            response=observed[key]
            measured.append(response)
            relative=response/f0
            paths.append(dict(family=family,material=material,warm=warm,method=name,step=step+1,
                              **action_fields(act,"move"),compliance_a=relative[0],compliance_b=relative[1],
                              strain_a=relative[2],strain_b=relative[3],coarse_calls=candidate.calls))
        states=np.asarray(measured)/f0
        reg=states[:,:2].max(axis=1)
        maximum=states[:,2:].max(axis=1)
        feasible=maximum<=CAP+FEASIBILITY_TOL
        keep=int(np.argmin(np.where(feasible,reg,np.inf)))
        results.append(dict(family=family,material=material,warm=warm,division=division,method=name,
                            final_ratio=reg[keep],retained_risk=maximum[keep],retained_step=keep,
                            exchanges=len(measured)-1,coarse_calls=candidate.calls,
                            fine_verifications=len(measured)-1))
    return results,paths


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--division",type=int,default=2)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    jobs=[(f,m,w,s,args.division) for f,m,(w,s) in product(FRESH,MATERIALS_FRESH,EXTERNAL_STARTS)]
    if args.pilot:
        jobs=[j for j in jobs if j[1]=="VeroWhite–Shore70" and j[2]==EXTERNAL_STARTS[0][0]]
    summaries,moves=[],[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
        for job,(final,trajectory) in zip(jobs,pool.map(run,jobs)):
            summaries.extend(final)
            moves.extend(trajectory)
            delta=100*(final[1]["final_ratio"]-final[2]["final_ratio"])
            print(job[:3],"fitted without tangents vs additive gain pp",round(delta,5),flush=True)
    root=Path("results")
    tag=f"{args.division}x"+("_pilot" if args.pilot else "")
    save_rows(root/f"fixed_patch_rollout_{tag}.csv",summaries)
    save_rows(root/f"fixed_patch_rollout_steps_{tag}.csv",moves)
    outcomes=pd.DataFrame(summaries)
    print(outcomes.groupby("method")[["final_ratio","retained_risk","coarse_calls"]].mean().round(4))


if __name__=="__main__":
    main()

