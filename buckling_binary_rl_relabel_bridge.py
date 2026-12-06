"""Try a two-action material exchange outside the recorded graph at verified cut states."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

import buckling_q4
from buckling_binary_rl_features import Model
from buckling_binary_rl_policy import REF
from buckling_binary_rl_relabel import STEM,path,save,training


MAX_EXACT_4X=96


def bits(x):
    while x:
        b=x&-x
        yield b
        x^=b


def accessible(edges,root,reverse=False):
    pair=((v,u) for u,v in edges) if reverse else edges
    known={root}
    for a,b in sorted(pair,key=lambda x:x[0][0].bit_count(),reverse=reverse):
        if a in known:
            known.add(b)
    return known


def best_route(edges,terminal,physical,blocked):
    start=(0,0)
    memo={start:(np.inf,(start,))}
    for a,b in sorted(edges,key=lambda pair:(pair[0][0].bit_count(),pair)):
        if a not in memo or b in blocked:
            continue
        z=physical[b]
        m=min((1.05-z["axial"])/.02,(1.05-z["lateral"])/.02,(z["buckling"]-.95)/.05)
        slack,history=memo[a]
        score=min(m,slack)
        if b not in memo or score>memo[b][0]:
            memo[b]=(score,(*history,b))
    return memo.get(terminal,(0.,()))[1]


def evaluate(item):
    case,target,stage,removed,added=item
    bad=(int(removed),int(added))
    p,c,y,_,width,use,_,_=training(case)
    root=(0,0)
    terminal=((1<<width)-1,)*2
    details=("axial","lateral","buckling","passed","force","eigen")
    z=pd.read_csv(path(STEM+"mesh2_"+case))
    fine2={(int(x.removed),int(x.added)):{k:getattr(x,k) for k in details} for x in z.itertuples(index=False)}
    z=pd.read_csv(path(STEM+"mesh4_"+case))
    fine4={(int(x.removed),int(x.added)):{k:getattr(x,k) for k in details} for x in z.itertuples(index=False)}
    blocked={n for n,x in fine4.items() if not x["passed"]}|{bad}
    blocked_initial=blocked.copy()
    edges=sorted({(a,b) for a,b,ok,selected in zip(p,c,y,use) if ok and selected
                  and fine2[a]["passed"] and fine2[b]["passed"] and a not in blocked and b not in blocked})
    r=accessible(edges,root)
    s=accessible(edges,terminal,reverse=True)
    assert terminal not in r
    incoming=sorted(x for x in r if x[0].bit_count()==stage-1)
    outgoing=sorted(x for x in s if x[0].bit_count()==stage+1)
    pairs={}
    for a in incoming:
        for b in outgoing:
            if a[0]&b[0]!=a[0] or a[1]&b[1]!=a[1]:
                continue
            for q in ((a[0]|u,a[1]|v) for u in bits(b[0]&~a[0]) for v in bits(b[1]&~a[1])):
                if q not in blocked:
                    pairs.setdefault(q,[]).append((a,b))
    buckling_q4.splu=partial(splu,permc_spec="MMD_AT_PLUS_A")
    model=Model(case,REF,target,4)
    measured=[]
    checked_routes=0
    attempted=0
    new_edges=set()
    def exact(state,kind):
        nonlocal attempted
        if state not in fine4:
            if attempted==MAX_EXACT_4X:
                return None
            fine4[state]=model.measure(state,full=True)
            attempted+=1
        v=fine4[state]
        assert v["force"]<1.e-7 and v["eigen"]<1.e-6
        if not v["passed"]:
            blocked.add(state)
        measured.append(dict(case=case,target=target,step=state[0].bit_count(),removed=state[0],added=state[1],
                             selected_as=kind,**v))
        return v

    for q,connections in sorted(pairs.items(),key=lambda x:((x[0][0]^bad[0]).bit_count()+
                                                             (x[0][1]^bad[1]).bit_count(),x[0])):
        response=exact(q,"bridge")
        if response is None:
            break
        if response["passed"]:
            for a,b in connections:
                new_edges.update(((a,q),(q,b)))
    winner=()
    physical={**fine2,**fine4}
    while attempted<MAX_EXACT_4X:
        provisional=best_route(set(edges)|new_edges,terminal,physical,blocked)
        if not provisional:
            break
        checked_routes+=1
        full=True
        for state in provisional:
            result=exact(state,"route")
            if result is None or not result["passed"]:
                full=False
                break
            physical[state]=result
        if full:
            winner=provisional
            break
    if winner:
        assert len(winner)==width+1
        assert all(fine4[state]["passed"] for state in winner)
        assert any(e in new_edges for e in zip(winner,winner[1:]))
    return (dict(case=case,target=target,steps=width,cut_step=stage,accessible_before=len(incoming),
                 accessible_after=len(outgoing),alternative_states=len(pairs),bridge_edges=len(new_edges),
                 tested_routes=checked_routes,full_route_found=bool(winner),new_layouts_4x=attempted,
                 failed_nodes_added=len(blocked-blocked_initial)),
            measured,[dict(case=case,target=target,step=i,removed=u[0],added=u[1],**fine4[u])
                     for i,u in enumerate(winner)])


if __name__=="__main__":
    m=pd.read_csv(path(STEM+"graph_cut_layouts_4x"))
    chosen=m[m.in_verified_cut][["case","target","step","removed","added"]]
    assert len(chosen)==3 and chosen.case.nunique()==3
    with ProcessPoolExecutor(max_workers=3) as pool:
        ret=list(pool.map(evaluate,chosen.itertuples(index=False,name=None)))
    table=pd.DataFrame([a for a,_,_ in ret])
    save(table,"graph_bridge")
    save(pd.DataFrame([x for _,b,_ in ret for x in b]),"graph_bridge_checked")
    save(pd.DataFrame([x for _,_,c in ret for x in c]),"graph_bridge_paths_4x")
    print(table.to_string(index=False),flush=True)
