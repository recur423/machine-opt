"""Collect multistep physical transitions and fit action values on a sampled tree."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import FRESH,MATERIALS_FRESH,STARTS,save_rows
from exchange_interaction_expanded import modified
from fixed_patch_rollout import available,ready
from multiload_planning import action_fields,layout_key
from multiload_value import fit
from patch_policy import LINEAR
from strain_exchange import (
    CAP,EXTERNAL_STARTS,FEASIBILITY_TOL,FEATURES,ID,ElasticStrain,features,step_choice,
)


WIDTH=(3,2,2,4)
DEPTH=len(WIDTH)
STATE_COLUMNS=["current_c_a","current_c_b","current_s_a","current_s_b","remaining"]
INPUTS=[*FEATURES,*LINEAR,*STATE_COLUMNS]
TRAINED={}


def score(value,start):
    ratio=value/start
    return min(1.,ratio[:2].max()) if ratio[2:].max()<=CAP+FEASIBILITY_TOL else 1.


def current_input(model, actions, measured, initial, field, loads, current, depth):
    x=features(model,actions,measured,initial,field,loads,current=current)
    gradient=np.stack([a[-1] for a in actions])/initial
    state=np.tile(np.r_[current/initial,DEPTH-depth],(len(actions),1))
    return np.c_[x,gradient,state]


def shortlist(x, measured, initial, depth, rng):
    coarse=np.asarray(measured)/initial
    prior=np.lexsort((coarse[:,:2].max(axis=1),x[:,FEATURES.index("additive_s")],
                      x[:,FEATURES.index("additive_cost")]))
    sample=int(rng.integers(len(x)))
    rules=(step_choice(measured,initial),int(prior[0]),sample,int(np.argmin(coarse[:,2:].max(axis=1))),
           int(np.argmin(coarse[:,0])),int(np.argmin(coarse[:,1])),*prior)
    return list(dict.fromkeys(rules))[:WIDTH[depth]]


def encoded(layout):
    return layout_key(layout).hex()


def collect(job):
    family,material,warm,seed=job
    layout,loads,phase,patch,coarse_envs,fine_envs=ready(*job,2,initial_training=True)
    coarse=ElasticStrain(coarse_envs,1,phase,patch,protected=patch,adjoint=True)
    fine=ElasticStrain(fine_envs,2,phase,patch,protected=patch)
    c0=coarse.solve(layout)
    f0=fine.solve(layout,verify=True)
    cache={encoded(layout):f0}
    stats=dict(family=family,material=material,warm=warm,seed=seed)
    rows=[]
    rng=np.random.default_rng(seed)

    def tree(z,visited,depth):
        c,field,acts,layouts,measured=available(coarse,z,depth,c0,visited)
        if not acts:
            return 1.,1.
        x=current_input(coarse,acts,measured,c0,field,loads,c,depth)
        within=(1.,1.)
        for k in shortlist(x,measured,c0,depth,rng):
            child=layouts[k]
            key=encoded(child)
            if key not in cache:
                cache[key]=fine.solve(child)
            f1=cache[key]
            single=score(f1,f0)
            if depth<DEPTH-1:
                immediate,delayed=tree(child,visited|{layout_key(child)},depth+1)
            else:
                immediate=delayed=1.
            both=min(single,immediate)
            final=min(single,delayed)
            rows.append(dict(**stats,depth=depth,state=encoded(z),successor=key,
                             **action_fields(acts[k],"move"),**dict(zip(INPUTS,x[k])),
                             fine_next_g=(f1/f0)[:2].max(),fine_next_r=(f1/f0)[2:].max(),
                             fitted_one_target=single,fitted_two_target=both,fitted_four_target=final))
            within=(min(within[0],single),min(within[1],final))
        return within

    tree(layout,{layout_key(layout)},0)
    for row in rows:
        row.update(coarse_factorizations=coarse.calls,fine_factorizations=fine.calls)
    return rows


def initialize(train):
    columns=[name+"_target" for name in ("fitted_one","fitted_two","fitted_four")]
    data=train[INPUTS].to_numpy()
    for y in columns:
        TRAINED[y.removesuffix("_target")]=fit(data,train[y])


def physics_selection(name,model,init,c,value,x,designs,visited,depth):
    if name=="greedy":
        return step_choice(value,init)
    prior=np.lexsort((x[:,FEATURES.index("coarse_g")],x[:,FEATURES.index("additive_s")],
                      x[:,FEATURES.index("additive_cost")]))
    if name=="additive" or depth==DEPTH-1:
        return step_choice(value,init) if depth==DEPTH-1 else int(prior[0])
    expected=[]
    for i in prior[:2]:
        z=designs[i]
        _,_,_,_,responses=available(model,z,depth+1,init,visited|{layout_key(z)})
        future=score(responses[step_choice(responses,init)],init) if len(responses) else 1.
        expected.append(min(score(value[i],init),future))
    return int(prior[np.argmin(expected)])


def verify(job):
    z,loads,phase,patch,coarse_envs,fine_envs=ready(*job,2)
    family,material,warm,seed=job
    fine=ElasticStrain(fine_envs,2,phase,patch,protected=patch)
    f0=fine.solve(z,verify=True)
    cache={encoded(z):f0}
    results,moves=[],[]
    for method in ("greedy","additive","two_branch",*TRAINED):
        model=ElasticStrain(coarse_envs,1,phase,patch,protected=patch,adjoint=True)
        init=model.solve(z)
        visited={layout_key(z)}
        current=z
        retain=1.
        for depth in range(DEPTH):
            c,field,acts,designs,value=available(model,current,depth,init,visited)
            assert len(acts)>0
            x=current_input(model,acts,value,init,field,loads,c,depth)
            if method in TRAINED:
                pick=int(TRAINED[method].predict(x).argmin())
            else:
                pick=physics_selection(method,model,init,c,value,x,designs,visited,depth)
            current=designs[pick]
            key=encoded(current)
            if key not in cache:
                cache[key]=fine.solve(current)
            visited.add(layout_key(current))
            assert current.sum()==z.sum() and (~current[patch]).all()
            metric=cache[key]/f0
            retain=min(retain,score(cache[key],f0))
            moves.append(dict(family=family,material=material,warm=warm,method=method,step=depth+1,
                              **action_fields(acts[pick],"move"),g=metric[:2].max(),r=metric[2:].max(),
                              retained=retain,coarse_calls=model.calls))
        results.append(dict(family=family,material=material,warm=warm,method=method,final_ratio=retain,
                            coarse_calls=model.calls,additional_fine_factorizations=DEPTH))
    return results,moves


def replay_case(item):
    job,trace=item
    family,material,warm,seed=job
    z,_,phase,patch,_,fine_envs=ready(*job,4)
    fine=ElasticStrain(fine_envs,4,phase,patch,protected=patch)
    f0=fine.solve(z,verify=True)
    cache={encoded(z):f0}
    records,paths=[],[]
    for name,group in trace.groupby("method",sort=False):
        current=z
        retained=1.
        for row in group.sort_values("step").itertuples(index=False):
            action=tuple(np.array(list(map(int,cells.split())),dtype=int)
                         for cells in (row.move_hard,row.move_soft))+(None,)
            current=modified(current,action)
            key=encoded(current)
            if key not in cache:
                cache[key]=fine.solve(current)
            true=cache[key]/f0
            retained=min(retained,score(cache[key],f0))
            paths.append(dict(family=family,material=material,warm=warm,method=name,step=row.step,
                              **action_fields(action,"move"),g=true[:2].max(),r=true[2:].max(),
                              retained=retained,coarse_calls=row.coarse_calls))
        records.append(dict(family=family,material=material,warm=warm,method=name,final_ratio=retained,
                            coarse_calls=row.coarse_calls,additional_fine_factorizations=DEPTH))
    return records,paths


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("train","test","replay"))
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    train=args.stage=="train"
    starts=STARTS["fresh"] if train else EXTERNAL_STARTS
    jobs=[(f,m,w,s) for f,m,(w,s) in product(FRESH,MATERIALS_FRESH,starts)]
    if args.pilot:
        jobs=[j for j in jobs if j[1]=="VeroWhite–Shore70" and j[2]==starts[0][0]]
    root=Path("results")
    tag="_pilot" if args.pilot else ""
    path=root/"fixed_patch_tree_training_2x.csv"
    records,steps=[],[]
    if train:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for job,data in zip(jobs,pool.map(collect,jobs)):
                records.extend(data)
                print(job[:3],"actions",len(data),"fine solves",data[0]["fine_factorizations"],flush=True)
        save_rows(root/f"fixed_patch_tree_training_2x{tag}.csv",records)
    elif args.stage=="test":
        cached=pd.read_csv(path)
        with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(cached,)) as pool:
            for job,(summary,trace) in zip(jobs,pool.map(verify,jobs)):
                records.extend(summary)
                steps.extend(trace)
                print(job[:3],"evaluated",flush=True)
        save_rows(root/f"fixed_patch_tree_policy_2x{tag}.csv",records)
        save_rows(root/f"fixed_patch_tree_policy_steps_2x{tag}.csv",steps)
        print(pd.DataFrame(records).groupby("method")[["final_ratio","coarse_calls"]].mean())
    else:
        recorded=pd.read_csv(root/"fixed_patch_tree_policy_steps_2x.csv")
        grouped=dict(list(recorded.groupby(ID,sort=False)))
        tasks=[(job,grouped[job[:3]]) for job in jobs]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for job,(summary,trace) in zip(jobs,pool.map(replay_case,tasks)):
                records.extend(summary)
                steps.extend(trace)
                print(job[:3],"verified at 4x",flush=True)
        save_rows(root/f"fixed_patch_tree_policy_4x{tag}.csv",records)
        save_rows(root/f"fixed_patch_tree_policy_steps_4x{tag}.csv",steps)
        print(pd.DataFrame(records).groupby("method")[["final_ratio","coarse_calls"]].mean())


if __name__=="__main__":
    main()

