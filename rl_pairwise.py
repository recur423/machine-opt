"""Relative multi-step action values and transfer to a held-out soft material."""
import csv
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from finite_variation import scores
from rl_topology import FEATURES, WITHOUT, MATERIALS, Problem, get_training, regressor
from rl_redesign import BASE_LOAD, branch_rollouts


TEST={
    "cantilever": ((.31,.23),(.72,-.19)),
    "mbb": ((.135,.19),(.255,-.22)),
    "bracket": ((.68,.22),(.84,-.19)),
    "threepoint": ((.46,0.),(.57,0.)),
}
NEW={"VeroWhite–Shore85": ((2085.,.340),(7.90,.471))}
MODES=("one-step","mc-value","relative-mc","relative-mc-without-mesh-error","finite-variation")


def join(x,y):
    return np.concatenate((x,y,x-y),axis=-1)


def classifiers(x,returns,groups,dimensions,*,spans=(1,2)):
    idx=[]
    for k in np.unique(groups):
        values=np.flatnonzero(groups==k)
        idx.extend(combinations(values,2))
    i,j=np.array(idx).T
    a,b=x[i][:,dimensions],x[j][:,dimensions]
    data=np.r_[join(a,b),join(b,a)]
    models=[]
    for span in spans:
        diff=returns[i,span]-returns[j,span]
        use=np.r_[abs(diff)>.015,abs(diff)>.015]
        labels=np.r_[diff>0,diff<0]
        weight=np.tile(np.clip(abs(diff),.05,3),2)
        model=HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=12,
                      learning_rate=.08,l2_regularization=.05,min_samples_leaf=12,random_state=133)
        models.append(model.fit(data[use],labels[use],sample_weight=weight[use]))
    return models


def relative_choice(x,score,h,models,dimensions):
    candidates=np.flatnonzero(score>=score.max()-2.0)
    if h<2 or len(candidates)<2:
        return int(np.argmax(score))
    candidates=candidates[np.argsort(-score[candidates],kind="stable")[:5]]
    states=x[candidates][:,dimensions]
    n=len(states)
    a,b=np.repeat(states,n,axis=0),np.tile(states,(n,1))
    p=models[min(h,3)-2].predict_proba(join(a,b))[:,1].reshape(n,n)
    matrix=(p+1-p.T)/2
    index=int(np.argmax(matrix.mean(axis=1)))
    return int(candidates[index] if matrix[index,0]>=.56 else candidates[0])


def rollout(env,start,mode,budget,one,q3,models,ablated):
    current=start; best=start
    before=env.f_calls
    tick=perf_counter()
    events=[]
    for step in range(budget):
        actions=env.actions(current,step)
        if not actions:
            break
        x=np.stack([z[2] for z in actions])
        h=budget-step
        score=one.predict(x)
        if mode=="one-step":
            i=int(np.argmax(score))
        elif mode=="mc-value":
            i=int(np.argmax(q3[min(h,3)-1].predict(x)))
        elif mode=="finite-variation":
            i=int(np.argmax(scores(env,current,actions)))
        elif mode=="relative-mc-without-mesh-error":
            i=relative_choice(x,score,h,ablated,WITHOUT)
        else:
            i=relative_choice(x,score,h,models,FEATURES)
        a,r,features=actions[i]
        next_state=env.apply(current,actions[i])
        events.append(dict(step=step,fine=current["cf"],fine_next=next_state["cf"],
                           coarse=current["cc"],coarse_next=next_state["cc"],
                           changed=len(a)+len(r),hard_count=int(next_state["layout"].sum()),
                           action_deviates=i!=int(np.argmax(score))))
        if next_state["cf"]<best["cf"]:
            best=next_state
        current=next_state
    return best,events,env.f_calls-before,perf_counter()-tick


def main():
    begin=perf_counter()
    xx,yy,_,_ = get_training(quick=True)
    base=regressor().fit(xx,yy)
    x,returns,calls,groups=branch_rollouts(base, include_groups=True)
    models=classifiers(x,returns,groups,FEATURES)
    ablation=classifiers(x,returns,groups,WITHOUT)
    q3=[regressor().fit(x,returns[:,j]) for j in range(3)]
    offline=perf_counter()-begin
    rows=[]; steps=[]
    for family,loads in TEST.items():
        for j,load in enumerate(loads):
            for mat,phases in {**MATERIALS,**NEW}.items():
                env=Problem(family,load,phases,4)
                previous=Problem(family,BASE_LOAD[family],phases,4)
                for warm,seed in ((24,None),(50,146)):
                    phase,raw=previous.initial(warm,seed)
                    reference=env.state(phase)
                    case=dict(family=family,case=j,material=mat,warm=warm,
                              unseen_material=mat in NEW)
                    for budget in (2,4,6):
                        for mode in MODES:
                            best,log,used,elapsed=rollout(env,reference,mode,budget,q3[0],q3,models,ablation)
                            assert used<=budget and best["layout"].sum()==phase.sum()
                            rows.append(dict(**case,mode=mode,budget=budget,used=used,elapsed_s=elapsed,
                                             c0=reference["cf"],final=best["cf"],
                                             gain=1-best["cf"]/reference["cf"]))
                            if budget==6:
                                steps.extend(dict(**case,mode=mode,**event) for event in log)
                print(family,j,mat,flush=True)
    root=Path("results")
    for name,data in (("relative_rl",rows),("relative_rl_steps",steps)):
        with (root/f"{name}.csv").open("w",newline="",encoding="utf-8") as f:
            wr=csv.DictWriter(f,fieldnames=data[0])
            wr.writeheader()
            wr.writerows(data)
    with (root/"relative_rl_training.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.writer(f)
        wr.writerow(("branch_actions","branch_fine_calls","offline_s"))
        wr.writerow((len(x),calls,offline))


if __name__=="__main__":
    main()

