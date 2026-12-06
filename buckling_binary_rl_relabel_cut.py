"""Find physically failed layouts whose removal disconnects a recorded transition graph."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order,maximum_flow
from scipy.sparse.linalg import splu

import buckling_q4
from buckling_binary_rl_data import REF
from buckling_binary_rl_features import Model
from buckling_binary_rl_relabel import STEM,path,save,training


def min_cut(states,edges,terminal,bad):
    n=len(states)
    ids={state:j for j,state in enumerate(states)}
    inf=n+1
    start=2*ids[(0,0)]+1
    end=2*ids[terminal]+1
    idx=np.arange(n)
    arcs=[(2*ids[a]+1,2*ids[b]) for a,b in edges]
    rows,cols=zip(*arcs)
    mat=coo_matrix((np.array([1 if x in bad else inf for x in states]+[inf]*len(arcs)),
                   (np.r_[2*idx,rows],np.r_[2*idx+1,cols])),shape=(2*n,2*n),dtype=np.int64).tocsr()
    ans=maximum_flow(mat,start,end)
    if ans.flow_value>=inf:
        return ()
    graph=mat-ans.flow
    assert (graph.data>=0).all()
    graph.eliminate_zeros()
    accessible=set(breadth_first_order(graph,start,directed=True,return_predecessors=False))
    cut=tuple(x for j,x in enumerate(states) if 2*j in accessible and 2*j+1 not in accessible)
    assert len(cut)==ans.flow_value and set(cut)<=bad
    return cut


def reached(edges,terminal,exclude):
    known={(0,0)}
    levels={}
    for a,b in edges:
        levels.setdefault(a[0].bit_count(),[]).append((a,b))
    for d in sorted(levels):
        for a,b in levels[d]:
            if a in known and b not in exclude:
                known.add(b)
    return terminal in known


def run_case(case,target):
    p,c,y,_,width,retain,_,_=training(case)
    terminal=((1<<width)-1,)*2
    edges=sorted({(a,b) for a,b,ok,use in zip(p,c,y,retain) if ok and use})
    vertices=sorted({x for edge in edges for x in edge})
    z=pd.read_csv(path(STEM+"mesh2_"+case))
    x=pd.read_csv(path(STEM+"mesh4_"+case))
    exact={(int(v.removed),int(v.added)):v._asdict() for v in x.itertuples(index=False)}
    bad={(int(v.removed),int(v.added)) for v in z.itertuples(index=False) if v.coarse_passed and not v.passed}
    assert reached(edges,terminal,set()) and not reached(edges,terminal,bad)
    buckling_q4.splu=partial(splu,permc_spec="MMD_AT_PLUS_A")
    model=Model(case,REF,target,4)
    failures=[]
    tests=[]
    while True:
        cut=min_cut(vertices,edges,terminal,bad)
        if not cut:
            break
        assert not reached(edges,terminal,cut)
        alive=[]
        for state in cut:
            reused=state in exact
            vals=exact[state] if reused else model.measure(state,full=True)
            assert vals["force"]<1.e-7 and vals["eigen"]<1.e-6
            a,b=state
            tests.append(dict(case=case,target=target,step=a.bit_count(),removed=a,added=b,
                              axial=vals["axial"],lateral=vals["lateral"],buckling=vals["buckling"],
                              passed=vals["passed"],reused=reused))
            if vals["passed"]:
                alive.append(state)
        if not alive:
            failures=list(cut)
            break
        bad.difference_update(alive)
    prove=bool(failures)
    summary=dict(case=case,target=target,steps=width,known_vertices=len(vertices),known_edges=len(edges),
                 cut_observed_4x=len(failures),observed_support_blocked=prove,
                 tested=len(tests),extra_exact=sum(not x["reused"] for x in tests))
    for v in tests:
        v["in_verified_cut"]=(v["removed"],v["added"]) in set(failures)
    print(case,summary, [(x[0].bit_count(),x) for x in failures],flush=True)
    return summary,tests


if __name__=="__main__":
    d=pd.read_csv(path(STEM+"connected_support"))
    target=pd.read_csv(path("binary_search_rl_fit_targets")).set_index("case")
    lost=d[d.orig_completed&~d.refined_completed].case
    with ProcessPoolExecutor(max_workers=3) as pool:
        f=[pool.submit(run_case,c,target.loc[c,"target"]) for c in lost]
        checked=[x.result() for x in f]
    save(pd.DataFrame([summary for summary,_ in checked]),"graph_cut_4x")
    save(pd.DataFrame([record for _,records in checked for record in records]),"graph_cut_layouts_4x")
