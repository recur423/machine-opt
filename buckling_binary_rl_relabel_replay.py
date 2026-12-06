"""Build equal-size training additions from verified paths and exact same-layer branches."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

import buckling_q4
from buckling_binary_rl_data import REF
from buckling_binary_rl_features import Model
from buckling_binary_rl_relabel import STEM,path,save,training


CASES=("DS05","EF06")
LABELS=("axial","lateral","buckling","force","eigen","passed")


def archive(case):
    d={}
    primary=[STEM+"mesh4_"+case,STEM+"graph_online_paths_4x",STEM+"graph_online_queries"]
    for table in primary:
        a=pd.read_csv(path(table))
        a=a[a.case.eq(case)]
        added="added" if "added" in a else "installed"
        for p in a.to_dict("records"):
            key=(int(p["removed"]),int(p[added]))
            vals={x:p[x] for x in LABELS}
            if not np.isfinite([vals["axial"],vals["lateral"],vals["buckling"],vals["eigen"]]).all():
                continue
            old=d.setdefault(key,vals)
            np.testing.assert_allclose([old[k] for k in LABELS[:3]],[vals[k] for k in LABELS[:3]],
                                       rtol=5e-9,atol=1e-10)
            assert bool(old["passed"])==bool(vals["passed"])
    return d


def build(case):
    solver=partial(splu,permc_spec="MMD_AT_PLUS_A")
    buckling_q4.splu=solver
    t=pd.read_csv(path("binary_search_rl_fit_targets")).set_index("case").loc[case,"target"]
    merged=archive(case)
    end=pd.read_csv(path(STEM+"graph_online_mesh8")).query("case==@case and complete")
    a=pd.read_csv(path(STEM+"graph_online_paths_4x")).query("case==@case and policy in @end.policy")
    special=set()
    for label,z in a.groupby("policy"):
        route=[(int(x.removed),int(x.installed)) for x in z.sort_values("step").itertuples(index=False)]
        special.update(pairwise(route))
    before,after,_,_,width,kept,_,_=training(case)
    old={e for e,k in zip(zip(before,after),kept) if k}
    known_states=[set() for k in range(width+1)]
    for p,vals in merged.items():
        assert p[0].bit_count()==p[1].bit_count()
        if vals["passed"]:
            known_states[p[0].bit_count()].add(p)
    model=Model(case,REF,t)
    records=[]
    vectors=[]
    for step in range(width):
        for p in sorted(known_states[step]):
            qlist=[c for c in known_states[step+1] if c[0]&p[0]==p[0] and c[1]&p[1]==p[1] and (p,c) not in old]
            if not qlist or not model.measure(p,full=True)["passed"]:
                continue
            options={v:x for v,lb,c,x in model.edges(p)[0]}
            for child in sorted(qlist):
                if child not in options or not model.measure(child,full=True)["passed"]:
                    continue
                records.append(dict(case=case,target=t,step=step+1,parent_removed=p[0],parent_added=p[1],
                                    removed=child[0],added=child[1],known_route=(p,child) in special,
                                    axial_4x=merged[child]["axial"],lateral_4x=merged[child]["lateral"],
                                    buckling_4x=merged[child]["buckling"],ends=step+1==width))
                vectors.append(options[child])
    if not records:
        raise RuntimeError(f"No new candidate transitions in {case}")
    do=pd.DataFrame(records)
    print(case,"archived 4x states",len(merged),"new eligible edges",len(do),"route edges",do.known_route.sum(),flush=True)
    return do,np.array(vectors)


def sample(pool,seed,deterministic):
    chosen=[]
    rng=np.random.default_rng(seed)
    for _,g in pool.groupby(["case","step"]):
        n=int(g.known_route.sum())
        if n:
            if deterministic:
                chosen.extend(g.index[g.known_route])
            else:
                chosen.extend(rng.choice(g.index,size=n,replace=False).tolist())
    return sorted(chosen)


def run():
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=list(pool.map(build,CASES))
    tab=pd.concat([a for a,X in out],ignore_index=True)
    v=np.concatenate([X for _,X in out])
    assert len(v)==len(tab) and not tab.duplicated(
        ["case","parent_removed","parent_added","removed","added"]).any()
    tab["row"]=tab.index
    save(tab,"repair_training_pool")
    np.save(path(STEM+"repair_training_features").with_suffix(".npy"),v)
    masks=pd.DataFrame(dict(connected=tab.index.isin(sample(tab,0,True)),
                            matched=tab.index.isin(sample(tab,39667,False))))
    save(tab.join(masks),"repair_training_selection")
    summary=tab.join(masks).groupby("case").agg(new_actions=("row","size"),
                route_actions=("connected","sum"),ordinary_actions=("matched","sum"))
    print(summary.to_string(),flush=True)
    print("shared actions",int((masks.connected&masks.matched).sum()),flush=True)


if __name__=="__main__":
    run()
