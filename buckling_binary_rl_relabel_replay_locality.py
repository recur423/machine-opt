"""Measure exchange locality of verified paths and optimize it on the recorded exact graph."""
from itertools import pairwise

import numpy as np
import pandas as pd

from buckling_binary_rl_features import Model
from buckling_binary_rl_policy import REF
from buckling_binary_rl_relabel import STEM,path,save
from buckling_binary_rl_relabel_replay import CASES,archive


def displacement(model,a,b):
    r=a[0]^b[0]
    q=a[1]^b[1]
    assert a[0]&b[0]==a[0] and a[1]&b[1]==a[1]
    assert r.bit_count()==q.bit_count()==1
    remove=model.operations[r.bit_length()-1][2]
    add=model.operations[q.bit_length()-1][3]
    row_r,col_r=divmod(remove,model.length)
    row_a,col_a=divmod(add,model.length)
    return abs(col_r-col_a),abs(row_r-row_a)


def local_best(model,nodes):
    by_depth=[[] for _ in range(model.width+1)]
    for x,v in nodes.items():
        if v["passed"]:
            by_depth[x[0].bit_count()].append(x)
    root=(0,0)
    goal=(model.required,model.required)
    arcs=[]
    radius={root:0}
    for before,after in pairwise(by_depth):
        for a in sorted(before):
            if a not in radius:
                continue
            for b in sorted(after):
                if a[0]&b[0]!=a[0] or a[1]&b[1]!=a[1]:
                    continue
                dx,dy=displacement(model,a,b)
                best=max(radius[a],dx)
                radius[b]=min(radius.get(b,model.length),best)
                arcs.append((a,b,dx,dy))
    cap=radius[goal]
    score={root:(0,0,(root,))}
    for a,b,dx,dy in arcs:
        if a not in score or dx>cap:
            continue
        s,v,trace=score[a]
        candidate=(s+dx,v+dy)
        if b not in score or candidate<score[b][:2]:
            score[b]=(*candidate,(*trace,b))
    return score[goal][-1]


def run():
    table=[]
    steps=[]
    original=pd.read_csv(path(STEM+"graph_online_mesh8_layouts"))
    small=pd.read_csv(path(STEM+"repair_min_support_mesh8_layouts"))
    targets=pd.read_csv(path("binary_search_rl_fit_targets")).set_index("case")
    sample=pd.read_csv(path(STEM+"repair_training_selection"))
    physical=[]
    for n in CASES:
        target=targets.loc[n,"target"]
        env=Model(n,REF,target)
        nodes=archive(n)
        opt=local_best(env,nodes)
        paths={}
        for key,s in original[original.case.eq(n)].groupby("policy"):
            paths[key]=[(int(x.removed),int(x.installed)) for x in s.sort_values("step").itertuples(index=False)]
        paths["repair_fewest_edges"]=[(int(x.removed),int(x.added))
                                      for x in small[small.case.eq(n)].sort_values("step").itertuples(index=False)]
        # The exact graph includes all fourfold-verified candidate states of the online run.
        paths["measured_graph_local_min"]=opt
        for name,trace in paths.items():
            px=[]
            py=[]
            for i,(a,b) in enumerate(pairwise(trace),1):
                dx,dy=displacement(env,a,b)
                px.append(dx)
                py.append(dy)
                v=nodes.get(b,{})
                steps.append(dict(case=n,target=target,policy=name,step=i,parent_removed=a[0],parent_added=a[1],
                                  removed=b[0],added=b[1],column_distance=dx,row_distance=dy,
                                  passed_4x=v.get("passed",np.nan)))
            table.append(dict(case=n,target=target,method=name,steps=len(px),max_columns=max(px),mean_columns=np.mean(px),
                              total_columns=sum(px),cross_row_total=sum(py),same_column=sum(x==0 for x in px)))
        for x in sample[sample.case.eq(n)].itertuples(index=False):
            a=(int(x.parent_removed),int(x.parent_added))
            b=(int(x.removed),int(x.added))
            dx,dy=displacement(env,a,b)
            physical.append(dict(case=n,step=x.step,connected=x.connected,matched=x.matched,
                                 column_distance=dx,row_distance=dy,removed=b[0],added=b[1]))
    stats=pd.DataFrame(table)
    save(stats,"repair_locality")
    save(pd.DataFrame(steps),"repair_locality_paths")
    save(pd.DataFrame(physical),"repair_locality_samples")
    print(stats.round(5).to_string(index=False),flush=True)
    a=pd.DataFrame(physical)
    print("connected",a.loc[a.connected,"column_distance"].mean(),
          "matched",a.loc[a.matched,"column_distance"].mean(),flush=True)


if __name__=="__main__":
    run()
