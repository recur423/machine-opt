"""Explore full-budget opportunity-loss targets using the training response archives."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import joblib
import numpy as np
import pandas as pd

from buckling_latent_sensing_policy import probability
from buckling_service_policy import model_fit
from buckling_spectral_joint_data import CAP, FIT, HOLDOUT, MASKS, REF, calc, path
from buckling_spectral_joint_oracle import Ceiling
from buckling_spectral_joint_policy import BUDGETS, COST, NOISE, WEIGHTS, Tape, pick


GATE=.002
METHODS=("opportunity","guarded_opportunity")
WEIGHT=path("joint_full_budget_weights").with_suffix(".joblib")


def augment(opts,demand):
    asks={}
    for i,v,w in demand:
        for a in v:
            asks.setdefault(a,[]).append(w)
    return [np.r_[vec,min(asks[a]),max(asks[a]),np.mean(asks[a]), len(asks[a])]
            for a,_,_,vec in opts]


def train(reg):
    rng=np.random.default_rng(17451)
    x=[]
    y=[]
    delta=[]
    stats=[]
    for n in FIT:
        tape=Tape(n,reg)
        oracle=Ceiling(tape)
        cache={}
        def value(t,paid):
            key=t,paid
            if key not in cache:
                cache[key]=oracle.solve(t,paid)[0]
            return cache[key]
        feasible_routes=len(oracle.masks)
        requires_more=int(sum(m.bit_count()>4 for m in oracle.masks))
        stats.append(dict(case=n,valid_unique_routes=feasible_routes,over_four_queries=requires_more))
        for budget,mode in product(BUDGETS,("joint_ei","static_priority","eigen_priority")):
            c,e=tape.start()
            paid=0
            left=budget
            while left>0:
                opts,requirements,current=tape.actions(c,e,left)
                if not opts:
                    break
                features=augment(opts,requirements)
                full=value(left,paid)
                top=sorted(range(len(opts)),key=lambda j:(opts[j][1],opts[j][2]),reverse=True)
                chosen=list(dict.fromkeys(top[:9]+rng.choice(len(opts),min(3,len(opts)),replace=False).tolist()))
                for i in chosen:
                    a=opts[i][0]
                    p=oracle.paid_mask([a])
                    after=value(left-COST[a[0]],paid|p)
                    x.append(features[i])
                    y.append(max(0.,full-after))
                    delta.append(max(0.,after-current.sum()))
                j=pick(opts,mode)
                a=opts[j][0]
                tape.acquire(c,e,a)
                left-=COST[a[0]]
                paid|=oracle.paid_mask([a])
        print(n,"training oracle states",len(cache),flush=True)
    target=np.asarray(y)
    z=pd.DataFrame(stats)
    z.to_csv(path("joint_full_budget_training_complexity"),index=False)
    info=pd.DataFrame(dict(assumed_loss=y,attainable_increment=delta))
    info.to_csv(path("joint_full_budget_labels"),index=False)
    print("full budget labels",len(target),"nonzero regret",sum(target>1.e-10),flush=True)
    fit=model_fit(x,target)
    joblib.dump(fit,WEIGHT)
    return fit


def decision(tape,fit,method,budget):
    c,e=tape.start()
    history=[]
    left=budget
    while left>0:
        opts,demand,_=tape.actions(c,e,left)
        if not opts:
            break
        heuristic=pick(opts,"joint_ei")
        regret=fit.predict(augment(opts,demand))
        if method=="opportunity":
            candidates=range(len(opts))
        else:
            candidates=[j for j,opt in enumerate(opts) if opt[1]>=.65*opts[heuristic][1]]
        w=min(candidates,key=lambda j:(regret[j],-opts[j][1],-opts[j][2],j))
        if method=="guarded_opportunity" and regret[heuristic]-regret[w]<=GATE:
            w=heuristic
        a=opts[w][0]
        tape.acquire(c,e,a)
        left-=COST[a[0]]
        history.append((a,w!=heuristic))
    ending=tape.evaluate(c,e)[0]
    selected=ending.argmax(axis=0)
    assert len(set(a for a,_ in history))==len(history) and left>=0
    return selected,history,ending.max(axis=0).sum()


def freeze(reg,fit):
    result,logs,plans=[],[],[]
    for n,b,m in product(HOLDOUT,BUDGETS,METHODS):
        t=Tape(n,reg)
        selected,history,gain=decision(t,fit,m,b)
        result.append(dict(case=n,budget=b,policy=m,nominal_gain=gain,
                           paid_static=sum(a[0]==0 for a,_ in history),
                           paid_eigen=sum(a[0]==1 for a,_ in history),
                           units=sum(COST[a[0]] for a,_ in history),
                           deviations=sum(changed for _,changed in history)))
        for k,(a,changed) in enumerate(history,1):
            q,i,h=a
            logs.append(dict(case=n,budget=b,policy=m,step=k,kind=q,layout=t.codes[i],
                             hypothesis=MASKS[h],changed=changed))
        for j,i in enumerate(selected):
            plans.append(dict(case=n,budget=b,policy=m,bin=j,first=t.first_name,
                              mid=t.codes[t.mid[i]],terminal=t.codes[t.end[i]],lo=t.edges[j],hi=t.edges[j+1]))
    result=pd.DataFrame(result)
    d=pd.DataFrame(plans)
    pd.DataFrame(logs).to_csv(path("joint_full_budget_queries"),index=False)
    result.to_csv(path("joint_full_budget_coarse"),index=False)
    d.to_csv(path("joint_full_budget_bins"),index=False)
    print(result.groupby(["budget","policy"])[["nominal_gain","units","deviations"]].mean(),flush=True)
    return d,result


def fine(plans):
    jobs=[]
    for n,rows in plans.groupby("case"):
        a=sorted({REF}|set(rows["first"])|set(rows.mid)|set(rows.terminal))
        jobs.extend((n,h,4,a,"joint_full_budget") for h in MASKS)
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(calc,jobs))


def audit(plans,coarse):
    scores=[]
    for n,g in plans.groupby("case"):
        banks=[pd.read_csv(path(f"{n}_{h}_4x_joint_full_budget")).set_index("state") for h in MASKS]
        for (budget,m),p in g.groupby(["budget","policy"]):
            p=p.sort_values("bin")
            first=p["first"].iloc[0]
            real_y=[np.log(q.loc[first,"lateral_c"]/q.loc[REF,"lateral_c"]) for q in banks]
            law=.5*probability(np.asarray(real_y),np.r_[p.lo,p.hi.iloc[-1]],NOISE)
            ok=[]
            merit=[]
            for q in banks:
                residual=np.maximum(q.loc[p.terminal,"compliance"].to_numpy(),
                                    q.loc[p.mid,"compliance"].to_numpy())
                ok.append(np.maximum(residual,q.loc[first,"compliance"])<=CAP*q.loc[REF,"compliance"])
                merit.append(q.loc[p.terminal,"exact"].to_numpy()/q.loc[REF,"exact"]-1.)
            correct=np.asarray(ok)
            scores.append(dict(case=n,budget=budget,policy=m,gain=(np.where(correct,merit,0.)*law).sum(),
                               risk=((~correct)*law).sum()))
    q=pd.DataFrame(scores).merge(coarse,on=["case","budget","policy"],validate="one_to_one")
    q.to_csv(path("joint_full_budget_4x"),index=False)
    print(q.groupby(["budget","policy"])[["gain","risk","units","deviations"]].mean(),flush=True)
    old=pd.read_csv(path("joint_results_4x")).rename(columns={"method":"policy"})
    old=old[old.policy.isin(("joint_ei","learn_return","static_priority"))][["case","budget","policy","gain"]]
    all_s=pd.concat([old,q[["case","budget","policy","gain"]]],ignore_index=True)
    rows=[]
    rng=np.random.default_rng(645)
    for b,z in all_s.groupby("budget"):
        w=z.pivot(index="case",columns="policy",values="gain")
        for a,c in product(METHODS,("joint_ei","learn_return","static_priority")):
            d=100.*(w[a]-w[c]).to_numpy()
            lo,hi=np.quantile(rng.choice(d,(20000,len(d))).mean(axis=1),[.025,.975])
            rows.append(dict(budget=b,policy=a,baseline=c,mean_pp=d.mean(),low=lo,high=hi))
    data=pd.DataFrame(rows)
    data.to_csv(path("joint_full_budget_paired"),index=False)
    print(data.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    regressions,_=joblib.load(WEIGHTS)
    fit=train(regressions)
    plans,coarse=freeze(regressions,fit)
    fine(plans)
    audit(plans,coarse)