"""BT09 diagnostic with equal candidate budgets and true fine-grid feedback."""
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_features import Model, quality
from buckling_binary_rl_policy import REF,order,path


CASE="BT09"
COARSE_QUOTA=24
FINE_QUOTA=4
WIDTH=2


def safety_margin(record):
    return min((1.05-record["axial"])/.016,(1.05-record["lateral"])/.016,(record["buckling"]-.95)/.045)


def search(method, *, beam_by_margin=False, checkpoint=None, case=CASE, target=None,
           weights=None, prefix=((0,0),), coarse_quota=COARSE_QUOTA, fine_quota=FINE_QUOTA, width=WIDTH):
    policy=method+"_margin_beam" if beam_by_margin else method
    if target is None:
        choices=pd.read_csv(path("binary_search_rl_holdout_targets")).set_index("case")
        target=choices.loc[case,"target"]
    t=target
    if weights is None:
        weights=path("binary_search_rl_weights").with_suffix(".joblib")
    models=joblib.load(weights)
    coarse=Model(case,REF,t)
    fine=Model(case,REF,t,4)
    for k in prefix:
        assert coarse.measure(k)["passed"] and fine.measure(k)["passed"]
    start=prefix[-1]
    frontier=[start]
    visited={start:prefix}
    selected=start
    report=[]
    offset=len(prefix)
    if checkpoint is not None and checkpoint.exists():
        saved=joblib.load(checkpoint)
        assert saved["policy"]==policy and saved["target"]==t
        frontier,visited,selected,report=saved["frontier"],saved["visited"],saved["selected"],saved["report"]
        coarse.visited,fine.visited=saved["coarse"],saved["fine"]
        offset=saved["step"]+1
    for step in range(offset,coarse.width+1):
        tested={}
        queues=[(s,iter(order(coarse.edges(s)[0],method,models))) for s in frontier]
        available=[True]*len(queues)
        attempts=0
        while attempts<coarse_quota and any(available):
            for k,(s,items) in enumerate(queues):
                if not available[k] or attempts>=coarse_quota:
                    continue
                candidate=next(items,None)
                while candidate is not None and candidate[0] in tested:
                    candidate=next(items,None)
                if candidate is None:
                    available[k]=False
                    continue
                target=candidate[0]
                if target not in coarse.visited:
                    attempts+=1
                child=coarse.measure(target)
                tested[target]=(s,child)
        candidates=[]
        for k,(s,child) in tested.items():
            if not child["passed"]:
                continue
            co=coarse.visited[s]
            hi=fine.visited[s]
            a=child["axial"]*hi["axial"]/co["axial"]
            l=child["lateral"]*hi["lateral"]/co["lateral"]
            e=child["buckling"]*hi["buckling"]/co["buckling"]
            estimates=np.array([(1.05-a)/.016,(1.05-l)/.016,(e-.95)/.045])
            candidates.append((float(estimates.min()),float(estimates.sum()),k,s,a,l,e))
        allowed={}
        checked=0
        for minimum,total,k,s,a,l,e in sorted(candidates,key=lambda x:(-x[0],-x[1],x[2])):
            if checked>=fine_quota:
                break
            if k not in fine.visited:
                checked+=1
            physical=fine.measure(k)
            report.append(dict(case=case,policy=policy,step=step,removed=k[0],installed=k[1],coarse_rank=minimum,
                               estimated_axial_4x=a,estimated_lateral_4x=l,estimated_buckling_4x=e,**physical))
            if physical["passed"]:
                allowed[k]=s
        if not allowed:
            break
        if beam_by_margin:
            frontier=sorted(allowed,key=lambda k:(-safety_margin(fine.visited[k]),quality(fine,k)))[:width]
        else:
            frontier=sorted(allowed,key=lambda k:quality(fine,k))[:width]
        for k in frontier:
            visited[k]=(*visited[allowed[k]],k)
        selected=frontier[0]
        if checkpoint is not None:
            draft=checkpoint.with_suffix(".tmp")
            joblib.dump(dict(policy=policy,target=t,step=step,frontier=frontier,visited=visited,
                             selected=selected,report=report,coarse=coarse.visited,fine=fine.visited),draft)
            draft.replace(checkpoint)
        if step%8==0:
            print("online fine guard",method,step,"coarse",len(coarse.visited)-1,
                  "fine",len(fine.visited)-1,flush=True)
    full=visited[selected]
    records=[dict(case=case,policy=policy,step=step,removed=k[0],installed=k[1],**fine.visited[k])
             for step,k in enumerate(full)]
    remaining=coarse.width-len(prefix)+1
    result=dict(case=case,target=t,policy=policy,steps=coarse.width,verified_steps=len(full)-1,
                complete=len(full)==coarse.width+1,coarse_checks=len(coarse.visited)-len(prefix),
                fine_checks=len(fine.visited)-len(prefix),gain=fine.visited[selected]["buckling"]-1.)
    assert result["coarse_checks"]<=remaining*coarse_quota
    assert result["fine_checks"]<=remaining*fine_quota
    return result,records,report


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(search,("energy","fitted_q")))
    summary=pd.DataFrame([x for x,q,a in results])
    summary.to_csv(path("binary_search_rl_BT09_online_guard"),index=False)
    pd.DataFrame([r for x,q,a in results for r in q]).to_csv(path("binary_search_rl_BT09_online_guard_path"),index=False)
    pd.DataFrame([r for x,q,a in results for r in a]).to_csv(path("binary_search_rl_BT09_online_guard_attempts"),index=False)
    print(summary.round(6).to_string(index=False),flush=True)
