"""Measured trajectories of bound refinement and optimized direct finite-element checks."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import combinations,product
from hashlib import blake2s
from time import perf_counter

import numpy as np
import pandas as pd

from buckling_binary_rl_features import Model,CONFIG
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import REF
from buckling_binary_rl_radius_exact8 import Checker
from buckling_binary_rl_radius_pair import CASES,TAG
from buckling_binary_rl_relabel import STEM,path,save
from buckling_binary_rl_relabel_radius_matching import reaches_geometric_target


def states(width,depth):
    return [sum(1<<i for i in p) for p in combinations(range(width),depth)]


def observed_support(env,state,radius=3):
    if not reaches_geometric_target(env,state,radius):
        return False
    a=sorted(op[2]%env.length for i,op in enumerate(env.operations) if state[0]&(1<<i))
    b=sorted(op[3]%env.length for i,op in enumerate(env.operations) if state[1]&(1<<i))
    return all(abs(x-y)<=radius for x,y in zip(a,b))


def select(e,case):
    seed=int.from_bytes(blake2s(case.encode(),digest_size=4).digest(),"big")
    rng=np.random.default_rng(seed)
    out=[]
    for depth in sorted({1,e.width//2,e.width-2}):
        bits=states(e.width,depth)
        all_states=[p for p in product(bits,repeat=2) if observed_support(e,p)]
        sampled=rng.choice(len(all_states),size=min(len(all_states),36),replace=False)
        ready=[]
        for i in sampled:
            p=all_states[i]
            m=e.measure(p,full=True)
            distance=min(abs(m["axial"]-1.05)/.02,abs(m["lateral"]-1.05)/.02,abs(m["buckling"]-.95)/.05)
            ready.append((float(distance),p,m))
        near=sorted(ready,key=lambda q:(q[0],q[1]))[:4]
        remaining=[q for q in ready if q[1] not in {p for d,p,record in near}]
        uniform=[remaining[j] for j in rng.choice(len(remaining),size=min(3,len(remaining)),replace=False)]
        out.extend((p,"near_2x" if j<len(near) else "other_2x",m) for j,(d,p,m) in enumerate(near+uniform))
    return out


def measure(task):
    case,target,geom=task
    set_solver()
    dest=path(STEM+"certify_runtime_"+case)
    if dest.exists():
        return pd.read_csv(dest)
    coarse=Model(case,REF,target,2)
    fine=Checker(case,target,"runtime_only_"+case)
    selected=select(coarse,case)
    save(pd.DataFrame([dict(case=case,target=target,geometry=geom,
                            removed=p[0],added=p[1],stage=p[0].bit_count(),sampling=cat) for p,cat,_ in selected]),
         "certify_sample_"+case)
    material=coarse.models[0][0].phase
    shape=CONFIG[case]
    experiments=[]
    for state,tag,v in selected:
        a=fine.compute_bounds(state)
        start=perf_counter()
        observed=fine.exact.measure(state,full=False)
        full=perf_counter()-start
        assert observed["force"]<1.e-7
        assert observed["axial"]+2.e-8>=a["ax_16"] and observed["lateral"]+2.e-8>=a["lat_16"]
        if max(a["ax_16"],a["lat_16"])>1.05+2.e-8:
            assert not observed["passed"]
        experiments.append(dict(geometry=geom,case=case,target=target,sampling=tag,stage=state[0].bit_count(),
                             removed=state[0],added=state[1],required=coarse.width,length=shape.length,
                             bias=shape.bias,link=shape.link_position,modulus_ratio=material[0][0]/material[1][0],
                             axial_2x=v["axial"],lateral_2x=v["lateral"],buckling_2x=v["buckling"],
                             direct_seconds=full,passed=observed["passed"],axial_8x=observed["axial"],
                             lateral_8x=observed["lateral"],buckling_8x=observed["buckling"],**a))
    d=pd.DataFrame(experiments)
    save(d,"certify_runtime_"+case)
    print(case,len(d),"8x invalid",int((~d.passed).sum()),"reject with 8 iterations",
          int((d[["ax_8","lat_8"]].max(axis=1)>1.05+2.e-8).sum()),flush=True)
    return d


if __name__=="__main__":
    a=pd.read_csv(path(STEM+TAG+"targets")).set_index("geometry")
    tasks=[("LM01","s020000","LM01")]
    for g,cases in CASES.items():
        t=a.loc[g,"target"]
        if t!=REF:
            tasks.extend((n,t,g) for n in cases)
    with ProcessPoolExecutor(max_workers=2) as pool:
        slabs=[f.result() for f in as_completed(pool.submit(measure,j) for j in tasks)]
    data=pd.concat(slabs,ignore_index=True).sort_values(["geometry","case","stage","removed","added"])
    save(data,"certify_runtime")
