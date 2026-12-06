"""Learn continuation value from the measured single-cell reconfiguration graph."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_data import REF, path
from buckling_binary_rl_features import Model, quality
from buckling_service_policy import model_fit


QUOTAS=(12,28)
SAME_BEAM=6
MODES=("energy","continuity","immediate","fitted_q")
DISCOUNT=.93
BACKUPS=8


def load_training():
    manifest=pd.read_csv(path("binary_search_rl_training_summary"))
    features=[]
    pass_fea=[]
    src=[]
    dst=[]
    goal=[]
    next_group={}
    for n in manifest.case:
        with np.load(path(f"{n}_binary_rl_transitions").with_suffix(".npz")) as doc:
            seen,edges=doc["parent"],doc["child"]
            flags=doc["y"]
            if not len(flags):
                continue
            width=int(doc["required"])
            terminal=(1<<width)-1
            features.append(doc["x"])
            pass_fea.extend(flags)
            for a,b in zip(seen,edges):
                origin=(n,int(a[0]),int(a[1]))
                future=(n,int(b[0]),int(b[1]))
                src.append(next_group.setdefault(origin,len(next_group)))
                dst.append(next_group.setdefault(future,len(next_group)))
                goal.append(future[1:]==(terminal,terminal))
    X=np.concatenate(features)
    legal=np.asarray(pass_fea)
    src,dst=np.array(src),np.array(dst)
    goal=np.array(goal)
    assert not (goal&~legal).any()
    observed=np.bincount(src,minlength=len(next_group))>0
    censored=legal&~goal&~observed[dst]
    return X,legal,src,dst,goal,censored,len(next_group)


def fit():
    X,legal,src,dst,goal,censored,ns=load_training()
    present=~censored
    immediate=model_fit(X[present],legal[present].astype(float))
    reward=.08*legal+.35*goal
    value=np.where(legal,immediate.predict(X)*.08,0.)
    storage=[]
    model=immediate
    for k in range(1,BACKUPS+1):
        child=np.zeros(ns)
        # Only measured continuations participate. Their labels apply to the
        # actually solved child, including disallowed shapes.
        np.maximum.at(child,src[present],value[present])
        target=reward+DISCOUNT*np.where(legal&~goal,child[dst],0.)
        model=model_fit(X[present],target[present])
        value=np.where(legal,np.maximum(0.,model.predict(X)),0.)
        storage.append(dict(iteration=k,geometries=16,measured=len(X),fitted=int(present.sum()),
                            censored=int(censored.sum()),safe=int(legal.sum()),goal_actions=int(goal.sum()),
                            target_mean=target[present].mean(),target95=np.quantile(target[present],.95)))
    weights={"immediate":immediate,"fitted_q":model}
    pd.DataFrame(storage).to_csv(path("binary_search_rl_training_backup"),index=False)
    print(pd.DataFrame(storage).round(5).to_string(index=False),flush=True)
    return weights


def order(options,policy,models):
    if not options:
        return options
    if policy=="energy":
        scored=[r[1] for r in options]
    elif policy=="continuity":
        scored=[r[2] for r in options]
    else:
        scored=-models[policy].predict([r[-1] for r in options])
    i=np.lexsort((np.arange(len(options)),[a[1] for a in options],scored))
    return [options[j] for j in i]


def search(n,target,policy,quota,width,models,cap=1.05,floor=.95,*,beam_key=quality,start=(0,0),gate=None,candidate_filter=None):
    started=perf_counter()
    kernel=Model(n,REF,target,cap=cap,floor=floor)
    depth=start[0].bit_count()
    assert start[1].bit_count()==depth and all(0<=m<=kernel.required for m in start)
    initial=kernel.measure(start,full=True)
    assert initial["passed"]
    trace={start:(start,)}
    front=[start]
    attempted=0
    passed=0
    excluded=0
    last=start
    for stage in range(depth,kernel.width):
        queues=[]
        for father in front:
            decisions,pruned=kernel.edges(father)
            excluded+=pruned
            if candidate_filter is not None:
                decisions=[x for x in decisions if candidate_filter(kernel,father,x[0])]
            queues.append((father,iter(order(decisions,policy,models))))
        used=0
        settled={}
        live=[True]*len(queues)
        while used<quota and any(live):
            for p,(father,items) in enumerate(queues):
                if not live[p] or used>=quota:
                    continue
                proposal=next(items,None)
                while proposal is not None and proposal[0] in kernel.visited:
                    proposal=next(items,None)
                if proposal is None:
                    live[p]=False
                    continue
                k,lb,_,_=proposal
                exact=kernel.measure(k)
                used+=1
                attempted+=1
                np.testing.assert_array_less(lb-5.e-8,max(exact["axial"],exact["lateral"]))
                if exact["passed"] and (gate is None or gate(kernel,k,exact)):
                    passed+=1
                    settled[k]=father
        if not settled:
            break
        front=sorted(settled,key=lambda k:beam_key(kernel,k))[:width]
        for k in front:
            trace[k]=(*trace[settled[k]],k)
        last=front[0]
    winner=trace[last]
    assert attempted==len(kernel.visited)-1 and attempted<=quota*(kernel.width-depth)
    data=dict(case=n,target=target,method=policy,quota=quota,beam=width,steps=kernel.width,coarse_prefix=depth+len(winner)-1,
              complete_coarse=depth+len(winner)==kernel.width+1,trial_layouts=attempted,successful_layouts=passed,
              static_candidate_solves=kernel.static_solves-2,spectrum_candidate_solves=kernel.spectrum_solves-2,
              projection_factorizations=kernel.projection_checks,pruning_hits=excluded,
              elapsed=perf_counter()-started,projection_seconds=kernel.projection_seconds,
              soft_compliance_cap=cap,buckling_floor=floor)
    return data,winner


_policies=None
def initiate(file):
    global _policies
    _policies=joblib.load(file)


def run_coarse(job):
    name,dst,mode,quota,width,cap,floor=job
    q,p=search(name,dst,mode,quota,width,_policies,cap,floor)
    print("bounded binary path",name,mode,quota,q["coarse_prefix"],"/",q["steps"],q["trial_layouts"],flush=True)
    return q,p


def run_fine(item):
    n,target,episodes=item
    first=episodes[0][1]["soft_compliance_cap"]
    floor=episodes[0][1]["buckling_floor"]
    e=Model(n,REF,target,4,cap=first,floor=floor)
    combined=[]
    brief=[]
    for key,row,record in episodes:
        end=0
        failure=False
        last=None
        for step,code in enumerate(record):
            vals=e.measure(code,full=code not in e.visited)
            if not failure and vals["passed"]:
                end=step
                last=vals
            else:
                failure=True
            combined.append(dict(case=n,target=target,method=row["method"],quota=row["quota"],step=step,
                                 removed=code[0],added=code[1],**vals))
        assert last is not None
        brief.append(dict(**row,verified_prefix=end,progress_4x=end/row["steps"],first_failure=failure,
                          complete_4x=end==row["steps"],verified_gain=last["buckling"]-1.))
    return brief,combined


def evaluate(file,cases,tag,workers,*,quotas=QUOTAS,cap=1.05,floor=.95):
    names=pd.read_csv(path("binary_search_rl_holdout_targets"))
    manifest=names[names.regions.gt(0)&names.case.isin(cases)]
    grid=[(x.case,x.target,mode,q,SAME_BEAM,cap,floor)
          for x in manifest.itertuples() for mode,q in product(MODES,quotas)]
    with ProcessPoolExecutor(max_workers=workers,initializer=initiate,initargs=(file,)) as pool:
        outcomes=list(pool.map(run_coarse,grid))
    pd.DataFrame(r for r,p in outcomes).to_csv(path("binary_search_rl_coarse"+tag),index=False)
    pd.DataFrame(dict(case=r["case"],target=r["target"],method=r["method"],quota=r["quota"],
                      step=i,removed=bits[0],added=bits[1])
                 for r,p in outcomes for i,bits in enumerate(p)).to_csv(path("binary_search_rl_paths_1x"+tag),index=False)
    batches=[]
    for n,g in manifest.groupby("case"):
        selected=[(i,r,p) for i,(r,p) in enumerate(outcomes) if r["case"]==n]
        batches.append((n,g.target.item(),selected))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checked=list(pool.map(run_fine,batches))
    summary=pd.DataFrame(row for a,b in checked for row in a)
    paths=pd.DataFrame(row for a,b in checked for row in b)
    summary.to_csv(path("binary_search_rl_verified"+tag),index=False)
    paths.to_csv(path("binary_search_rl_paths_4x"+tag),index=False)
    print(summary.groupby(["quota","method"])[["complete_4x","progress_4x","complete_coarse","trial_layouts",
                  "verified_gain","projection_factorizations"]].mean().round(5).to_string(),flush=True)
    rng=np.random.default_rng(1799)
    differences=[]
    for q,a in summary.groupby("quota"):
        for key in ("complete_4x","progress_4x","verified_gain","trial_layouts"):
            w=a.pivot(index="case",columns="method",values=key)
            for b in ("energy","continuity","immediate"):
                effect=w.fitted_q.astype(float)-w[b].astype(float)
                lo,hi=np.quantile(rng.choice(effect,(20000,len(effect))).mean(axis=1),[.025,.975])
                differences.append(dict(quota=q,policy="fitted_q",control=b,metric=key,effect=effect.mean(),low=lo,high=hi))
    pd.DataFrame(differences).to_csv(path("binary_search_rl_paired"+tag),index=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("train","evaluate","pilot"))
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    file=path("binary_search_rl_weights").with_suffix(".joblib")
    if not file.exists():
        joblib.dump(fit(),file)
    if a.stage!="train":
        names=pd.read_csv(path("binary_search_rl_holdout_targets"))
        limited=("BT03","BT09") if a.stage=="pilot" else tuple(names.case)
        tag="_pilot" if a.stage=="pilot" else ""
        evaluate(file,limited,tag,a.workers)


if __name__=="__main__":
    main()
