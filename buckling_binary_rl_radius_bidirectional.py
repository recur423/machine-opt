"""Exact two-front search with direction selection by current unmeasured workload."""
from time import perf_counter

import pandas as pd

from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_radius_exact8 import Checker
from buckling_binary_rl_radius_pair import CASES
from buckling_binary_rl_relabel import STEM,path,save
from buckling_binary_rl_relabel_replay_locality import displacement
from buckling_binary_rl_relabel_radius_matching import reaches_geometric_target


def neighbors(env,front,radius,forward):
    available={}
    for a in sorted(front):
        i=[k for k in range(env.width) if bool(a[0]&(1<<k))!=forward]
        j=[k for k in range(env.width) if bool(a[1]&(1<<k))!=forward]
        for r in i:
            for s in j:
                b=a[0]^(1<<r),a[1]^(1<<s)
                p,q=(a,b) if forward else (b,a)
                if displacement(env,p,q)[0]>radius:
                    continue
                compare=b if forward else (env.required^b[0],env.required^b[1])
                if reaches_geometric_target(env,compare,radius):
                    available.setdefault(b,a)
    return available


def close(checker,radius):
    env=checker.exact
    start=(0,0)
    terminal=(env.required,env.required)
    assert checker.measure(start)["passed"] and checker.measure(terminal)["passed"]
    fronts=[{start},{terminal}]
    traces=[{start:(start,)},{terminal:(terminal,)}]
    levels=[0,env.width]
    clock=0
    reports=[]
    unique=set()
    route=()
    while all(fronts) and levels[0]!=levels[1]:
        near=[neighbors(env,fronts[k],radius,k==0) for k in range(2)]
        counts=[sum(s not in checker.raw for s in a) for a in near]
        direction=min((0,1),key=lambda k:(counts[k],len(near[k]),k))
        proposed=near[direction]
        both=tuple(levels)
        before=len(checker.raw)
        gone=[]
        for future,parent in sorted(proposed.items()):
            unique.add(future)
            lookup=checker.measure(future)
            if lookup["passed"]:
                gone.append(future)
                trace=traces[direction][parent]
                traces[direction][future]=(*trace,future) if direction==0 else (future,*trace)
        fronts[direction]=set(gone)
        levels[direction]+=1 if direction==0 else -1
        reports.append(dict(radius=radius,round=clock,from_side="root" if direction==0 else "goal",
                            initial_root_depth=both[0],initial_goal_depth=both[1],
                            next_candidates_root=len(near[0]),next_candidates_goal=len(near[1]),
                            new_root=counts[0],new_goal=counts[1],accepted=len(gone),new_layouts=len(checker.raw)-before))
        clock+=1
        if levels[0]==levels[1]:
            middle=fronts[0]&fronts[1]
            if middle:
                z=min(middle)
                route=(*traces[0][z],*traces[1][z][1:])
                assert len(route)==env.width+1
                break
    return route,dict(radius=radius,found=bool(route),complete_search=not route,meeting_depth=levels[0] if route else -1,
                      root_depth=levels[0],goal_depth=levels[1],root_frontier=len(fronts[0]),goal_frontier=len(fronts[1]),
                      checked_states=len(unique),rounds=clock),reports


def run(case,target,division,begin,last):
    set_solver()
    label=f"radius_bidir{division}_{case}_{target}"
    source=path(STEM+f"radius{division}_{case}_{target}_layouts")
    warm=pd.read_csv(source)
    save(warm,label+"_layouts")
    checker=Checker(case,target,label,division,projected=True)
    table=[]
    expansion=[]
    for radius in range(begin,last+1):
        timer=perf_counter()
        cached=len(checker.raw)
        route,stat,steps=close(checker,radius)
        checker.flush()
        current=dict(case=case,target=target,division=division,seconds=perf_counter()-timer,
                     new_layouts=len(checker.raw)-cached,**stat)
        table.append(current)
        expansion.extend(steps)
        save(pd.DataFrame(table),label+"_certificate")
        save(pd.DataFrame(expansion),label+"_rounds")
        print(current,flush=True)
        if route:
            p=pd.DataFrame([{"radius":radius,**checker.raw[state]} for state in route])
            assert p.passed.all() and (p.source!="lower_bound").all()
            save(p,label+"_path")
            break
    checker.audit()


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("target")
    p.add_argument("--division",type=int,choices=(4,8),default=8)
    p.add_argument("--begin",type=int,default=0)
    p.add_argument("--limit",type=int,default=3)
    a=p.parse_args()
    run(a.case,a.target,a.division,a.begin,a.limit)
