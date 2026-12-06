"""Bounded exhaustive binary reachability on three fourfold-grid transitions."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from buckling_paired_exchange_binary_search import Transition
from buckling_direct_stage_data import path


SELECTED=(("EF04","s002000","s112000"),("LM03","s000000","s000220"),
          ("LM01","s000000","s020000"))
LIMIT=440


def solve(job):
    n,s,t=job
    model=Transition(n,s,t,4)
    parent={}
    queue=deque()
    if model.measure(0)["passed"]:
        parent[0]=None
        queue.append(0)
    completed=False
    exhausted=True
    best=0
    while queue:
        front=queue.popleft()
        if front.bit_count()>best.bit_count():
            best=front
        if front==model.required:
            completed=True
            exhausted=False
            break
        for j,_ in enumerate(model.operations):
            bit=1<<j
            if front&bit:
                continue
            following=front|bit
            if following in parent:
                continue
            if following not in model.visited and len(model.visited)>=LIMIT:
                exhausted=False
                break
            if model.measure(following)["passed"]:
                parent[following]=front
                queue.append(following)
        if not exhausted:
            break
    summary=dict(case=n,source=s,target=t,all_switches=len(model.operations),
                 reachable_partial=len(parent),tested=len(model.visited),longest_prefix=best.bit_count(),
                 decision=("reached" if completed else ("unreachable" if exhausted else "budget_exhausted")))
    q=[]
    current=best
    while current is not None:
        q.append(current)
        current=parent.get(current)
    data=[dict(case=n,source=s,target=t,mask=k,step=k.bit_count(),
               final_witness=k in q,reachable=k in parent,**check)
          for k,check in model.visited.items()]
    print("fourfold binary graph",summary,flush=True)
    return summary,data


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        out=list(pool.map(solve,SELECTED))
    pd.DataFrame([s for s,d in out]).to_csv(path("paired_exchange_binary_reachable_4x"),index=False)
    pd.DataFrame([z for s,d in out for z in d]).to_csv(path("paired_exchange_binary_reachable_states_4x"),index=False)
