"""Exact smallest column displacement needed for the eight-swap LM01 witness."""
from collections import defaultdict

import pandas as pd

from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import REF
from buckling_binary_rl_relabel import STEM,path,save
from buckling_binary_rl_relabel_replay_locality import displacement


def search(model,radius):
    root=(0,0)
    terminal=(model.required,model.required)
    proof={}
    checked=set()
    appeared=set()
    pruned=0
    def extend(a):
        nonlocal pruned
        if a in proof:
            return proof[a]
        if a==terminal:
            return (a,)
        appeared.add(a)
        options,_=model.edges(a)
        geometries=[]
        for b,soft,_,_ in options:
            dx,dy=displacement(model,a,b)
            if dx<=radius:
                geometries.append((soft,dx,dy,b))
        omitted=0
        full=set(b for _,_,_,b in geometries)
        pending=[i for i in range(model.width) if not a[0]&(1<<i)]
        vacant=[j for j in range(model.width) if not a[1]&(1<<j)]
        for i in pending:
            for j in vacant:
                b=a[0]|(1<<i),a[1]|(1<<j)
                if b not in full and displacement(model,a,b)[0]<=radius:
                    omitted+=1
        pruned+=omitted
        for _,dx,dy,b in sorted(geometries):
            response=model.measure(b,full=True) if b not in model.visited else model.visited[b]
            checked.add(b)
            if response["passed"]:
                suffix=extend(b)
                if suffix:
                    proof[a]=(a,*suffix)
                    return proof[a]
        proof[a]=()
        return ()
    route=extend(root)
    return route,dict(radius=radius,reachable_tested=len(appeared),examined_in_radius=len(checked),
                      certified_flex_exclusions=pruned,max_reachable_before_terminal=max(s[0].bit_count() for s in appeared),
                      found=bool(route),exhausted=not route)


if __name__=="__main__":
    set_solver()
    case="LM01"
    target="s020000"
    model=Model(case,REF,target,4)
    assert model.width==8 and model.measure((0,0),full=True)["passed"]
    report=[]
    for radius in range(model.length):
        used=len(model.visited)
        route,record=search(model,radius)
        record.update(case=case,target=target,new_exact_4x=len(model.visited)-used)
        report.append(record)
        save(pd.DataFrame(report),"repair_LM01_radius_certificate")
        print(record,flush=True)
        if route:
            entries=[]
            old=(0,0)
            for i,x in enumerate(route):
                if i:
                    dx,dy=displacement(model,old,x)
                else:
                    dx=dy=0
                entries.append(dict(case=case,target=target,step=i,removed=x[0],added=x[1],
                                    column_distance=dx,row_distance=dy,**model.visited[x]))
                old=x
            save(pd.DataFrame(entries),"repair_LM01_radius_path_4x")
            break
    assert route
