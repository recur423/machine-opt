"""Monte Carlo action-value learning for two-material structural redesign after a load shift."""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from rl_topology import FEATURES, WITHOUT, Problem, MATERIALS, get_training, regressor, rollout


BASE_LOAD={"cantilever":(.50,0.),"mbb":(.11,0.),"bracket":(.77,0.),"threepoint":(.50,0.)}
TRAIN={
    "cantilever": ((.24,-.16),(.39,.19),(.74,.18)),
    "mbb": ((.15,.19),(.24,.20),(.29,-.20)),
    "bracket": ((.63,-.17),(.74,.15),(.86,.12)),
}
TEST={
    "cantilever": ((.28,-.26),(.69,.24)),
    "mbb": ((.17,-.25),(.30,.18)),
    "bracket": ((.65,-.22),(.82,.21)),
    "threepoint": ((.41,0.),(.59,0.)),
}
BUDGETS=(2,4,6)


def start_case(family, material, factor, steps, seed=None):
    phases=MATERIALS[material]
    base=Problem(family,BASE_LOAD[family],phases,factor)
    return base.initial(steps,seed)


def candidates(env,state,i,model):
    action=env.actions(state,i)
    if not action:
        return action,np.empty((0,len(FEATURES))),np.empty(0)
    data=np.stack([a[2] for a in action])
    return action,data,model.predict(data)


def branch_rollouts(base_model, include_groups=False, *, include_immediate=False, features_callback=None):
    xx=[]; returns=[]; group_ids=[]; immediate=[]
    group_id=0
    calls=0
    for family,loads in TRAIN.items():
        for load in loads:
            for name,phases in MATERIALS.items():
                env=Problem(family,load,phases,2)
                for start_step,seed in ((18,None),(40,107)):
                    initial,_=start_case(family,name,2,start_step,seed)
                    memo={}
                    def move(s,action):
                        a,r,_=action
                        key=s["layout"].copy()
                        key[a]=True
                        key[r]=False
                        packed=np.packbits(key).tobytes()
                        if packed not in memo:
                            memo[packed]=env.state(key)
                        return memo[packed]
                    s=env.state(initial)
                    for step in (0,1,2,3):
                        actions,x,base=candidates(env,s,step,base_model)
                        if not actions:
                            break
                        group_id+=1
                        order=np.argsort(-base,kind="stable")[:4]
                        pick=tuple(dict.fromkeys((*order,np.argmax(x[:,0]),np.argmax(x[:,1]),
                                                 np.argmin(x[:,3]))))
                        branch_features = (x[list(pick)] if features_callback is None else
                                           features_callback(env,s,[actions[k] for k in pick]))
                        for row,k in zip(branch_features,pick):
                            trial=move(s,actions[k])
                            immediate.append(100*np.log(s["cf"]/trial["cf"]))
                            best=min(trial["cf"],s["cf"])
                            performance=[100*np.log(s["cf"]/best)]
                            for depth in (1,2):
                                a,_,returns_pred=candidates(env,trial,step+depth,base_model)
                                if a:
                                    trial=move(trial,a[int(np.argmax(returns_pred))])
                                    best=min(best,trial["cf"])
                                performance.append(100*np.log(s["cf"]/best))
                            xx.append(row)
                            group_ids.append(group_id)
                            returns.append(np.minimum(performance,40.))
                        s=move(s,actions[order[0]])
                calls+=env.f_calls
                print("branch",family,load,name,len(xx),"calls",calls,flush=True)
    dataset=(np.stack(xx),np.asarray(returns),calls)
    if include_groups:
        dataset=(*dataset,np.asarray(group_ids))
    if include_immediate:
        dataset=(*dataset,np.asarray(immediate))
    return dataset


def train_models(features,returns,dimensions):
    return [regressor().fit(features[:,dimensions],returns[:,j]) for j in range(3)]


def run_method(env,initial,raw,method,budget,base,policies,without):
    if method in ("coarse-sensitivity","fine-sensitivity","fine-simp","random"):
        return rollout(env,raw,initial,method,budget,[],[],91)
    calls0=env.f_calls
    tick=perf_counter()
    retained=initial; s=initial; trace=[]
    for i in range(budget):
        all_actions,x,old=candidates(env,s,i,base)
        if not all_actions:
            break
        h=min(3,budget-i)-1
        next_score=policies[0].predict(x)
        if method=="fitted-mc":
            next_score=policies[h].predict(x)
        elif method=="fitted-mc-without-mesh-error":
            next_score=without[h].predict(x[:,WITHOUT])
        elif method=="fitted-mc-shortlist":
            cumulative=policies[h].predict(x)
            usable=next_score>=next_score.max()-1.0
            next_score=np.where(usable,cumulative,-np.inf)
        j=int(np.argmax(next_score))
        a,r,f=all_actions[j]
        next_state=env.apply(s,all_actions[j])
        trace.append(dict(step=i,c_old=s["cf"],c_new=next_state["cf"],
                          add=" ".join(map(str,a)),remove=" ".join(map(str,r)),
                          encoded_mesh_gain=f[8]-f[9]))
        if next_state["cf"] < retained["cf"]:
            retained=next_state
        s=next_state
    return retained,trace,env.f_calls-calls0,perf_counter()-tick


def main():
    start=perf_counter()
    x,y,_,base_calls=get_training(quick=True)
    base=regressor().fit(x,y)
    xs,rs,branch_calls=branch_rollouts(base)
    models=train_models(xs,rs,FEATURES)
    ablated=train_models(xs,rs,WITHOUT)
    total=perf_counter()-start
    results=[]; trajectories=[]; layouts=[]
    methods=("coarse-sensitivity","fine-sensitivity","one-step","fitted-mc",
             "fitted-mc-without-mesh-error","fitted-mc-shortlist","fine-simp","random")
    for family,loads in TEST.items():
        for i,load in enumerate(loads):
            for material,phases in MATERIALS.items():
                env=Problem(family,load,phases,4)
                for initial_stage,seed in ((24,None),(50,119)):
                    z,raw=start_case(family,material,4,initial_stage,seed)
                    start=env.state(z)
                    tag=dict(family=family,case=i,material=material,initial=initial_stage)
                    for b in BUDGETS:
                        for mode in methods:
                            state,trace,n,elapsed=run_method(env,start,raw,mode,b,base,models,ablated)
                            assert n<=b and state["layout"].sum()==z.sum()
                            gain=1-state["cf"]/start["cf"]
                            results.append(dict(**tag,budget=b,mode=mode,c0=start["cf"],final=state["cf"],
                                used=n,elapsed_s=elapsed,gain=gain,changed=int((z!=state["layout"]).sum())))
                            if mode in ("one-step","fitted-mc","fitted-mc-shortlist") and b==6:
                                trajectories.extend(dict(**tag,mode=mode,**v) for v in trace)
                            if b==6:
                                layouts.append(dict(**tag,mode=mode,nx=env.coarse.nx,ny=env.coarse.ny,
                                    x=" ".join(map(str,env.coarse.x)),y=" ".join(map(str,env.coarse.y)),
                                    initial_bits="".join("1" if p else "0" for p in z),
                                    final_bits="".join("1" if p else "0" for p in state["layout"])))
                    print("holdout",family,load,material,initial_stage,
                          {r["mode"]:round(100*r["gain"],3) for r in results[-len(methods):]},flush=True)
    for name,data in (("redesign",results),("redesign_steps",trajectories),("redesign_layouts",layouts)):
        with (Path("results")/f"{name}.csv").open("w",encoding="utf-8",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=data[0])
            wr.writeheader(); wr.writerows(data)
    with Path("results/redesign_training.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(("pilot_actions","branch_actions","pilot_fea","branch_fea","total_offline_s"))
        w.writerow((len(y),len(rs),base_calls,branch_calls,total))


if __name__=="__main__":
    main()

