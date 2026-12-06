"""Find and verify paths that need the fewest new actions on the measured training graph."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import REF
from buckling_binary_rl_relabel import STEM,path,save,training
from buckling_binary_rl_relabel_replay import CASES,archive


def shortest(arcs,finish,blocked,known):
    root=(0,0)
    memo={root:(0,0,0.,(root,))}
    for a,b,added in sorted(arcs,key=lambda e:(e[0][0].bit_count(),e)):
        if a not in memo or b in blocked:
            continue
        d1,d2,d3,trace=memo[a]
        risk=0.
        if b in known:
            p=known[b]
            risk=max(p["axial"],p["lateral"])-p["buckling"]
        objective=(d1+added,d2+(b not in known),d3+risk)
        if b not in memo or objective<memo[b][:3]:
            memo[b]=(*objective,(*trace,b))
    return memo.get(finish)


def test(case,pool):
    t=pool.target.unique().item()
    set_solver()
    p,q,y,_,width,kept,_,_=training(case)
    ref=(0,0)
    finish=((1<<width)-1,)*2
    original2=pd.read_csv(path(STEM+"mesh2_"+case))
    safe2={(int(x.removed),int(x.added)):x.passed for x in original2.itertuples(index=False)}
    original4=pd.read_csv(path(STEM+"mesh4_"+case))
    known_original={(int(x.removed),int(x.added)) for x in original4.itertuples(index=False)}
    verified=archive(case)
    old={(a,b) for a,b,ok,inside in zip(p,q,y,kept) if ok and inside
         and verified.get(a,{"passed":safe2[a]})["passed"] and verified.get(b,{"passed":safe2[b]})["passed"]}
    review={( (int(x.parent_removed),int(x.parent_added)), (int(x.removed),int(x.added)))
            for x in pool.itertuples(index=False)}
    marked={( (int(x.parent_removed),int(x.parent_added)), (int(x.removed),int(x.added)))
            for x in pool[pool.connected].itertuples(index=False)}
    blocked={k for k,z in verified.items() if not z["passed"]}
    initial=blocked.copy()
    model=Model(case,REF,t,4)
    new=0
    routes=[]
    details=[]
    for key,vset in (("connected_pool",marked),("all_exact_pool",review)):
        available={(a,b,False) for a,b in old}|{(a,b,True) for a,b in vset if (a,b) not in old}
        n=0
        while True:
            state=shortest(available,finish,blocked,verified)
            if state is None:
                break
            cost,gap,_,trace=state
            n+=1
            fault=False
            for node in trace:
                if node not in verified:
                    verified[node]=model.measure(node,full=True)
                    new+=1
                flags=verified[node]
                assert flags["force"]<1e-7 and flags["eigen"]<1e-6
                if not flags["passed"]:
                    blocked.add(node)
                    fault=True
                    break
            if fault:
                continue
            assert len(trace)==width+1 and cost==sum((a,b) not in old for a,b in zip(trace,trace[1:]))
            routes.append(dict(case=case,target=t,group=key,steps=width,fully_verified=True,min_new_actions=cost,
                               layouts_outside_original_4x_archive=sum(node not in known_original for node in trace),
                               actual_new_4x_rechecks=new,rejected_original_states=len(blocked-initial),
                               proposals=n,endpoint_gain=verified[finish]["buckling"]-1.))
            details.extend(dict(case=case,target=t,group=key,step=i,removed=r[0],added=r[1],
                                new_action=i>0 and (trace[i-1],r) not in old,**verified[r])
                           for i,r in enumerate(trace))
            break
        if n==0 or not routes or routes[-1]["group"]!=key:
            routes.append(dict(case=case,target=t,group=key,steps=width,fully_verified=False,
                               actual_new_4x_rechecks=new,rejected_original_states=len(blocked-initial),proposals=n))
    return routes,details


if __name__=="__main__":
    pool=pd.read_csv(path(STEM+"repair_training_selection"))
    with ProcessPoolExecutor(max_workers=2) as workers:
        tasks=[workers.submit(test,c,pool[pool.case.eq(c)]) for c in CASES]
        outcomes=[r.result() for r in tasks]
    s=pd.DataFrame([a for x,_ in outcomes for a in x])
    save(s,"repair_min_support")
    save(pd.DataFrame([r for _,y in outcomes for r in y]),"repair_min_support_paths")
    print(s.to_string(index=False),flush=True)
