"""Paired-material replication of exact local exchange radii on separate geometries."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product

import numpy as np
import pandas as pd

from buckling_binary_rl_data import COLS,CONFIG,CODES,MASKS,REF,lock,path
from buckling_binary_rl_paired_material import endpoint,set_solver
from buckling_binary_rl_radius_exact8 import run as radius_search
from buckling_binary_rl_relabel import STEM,save
from buckling_direct_stage_data import calc
from buckling_latent_sensing import calibrate
from buckling_single_rail import Case,decode,level


SHAPES=(
    (18,.37,1,.074,.57,.24,.70,8,7),
    (21,.57,2,-.067,.46,.68,.33,7,8),
    (24,.40,2,.085,.60,.31,.72,8,7),
)
MATERIALS=("Shore70","Shore95")
CASES={}
for i,(span,tie,width,bias,reserve,xl,xu,hl,hu) in enumerate(SHAPES,1):
    label=f"BY{i:02d}"
    names=[]
    for material in MATERIALS:
        name=label+"_"+material
        assert name not in CONFIG
        CONFIG[name]=Case(name,"binary_radius_pair",span,tie,width,bias,material,reserve,xl,xu,hl,hu)
        names.append(name)
    CASES[label]=tuple(names)

CANDIDATES=tuple(c for c in CODES if level(decode(c))<=1)
TAG="radius_pair_"
COHORT_SET={name for group in CASES.values() for name in group}


def bank(task):
    set_solver()
    n,h=task
    return calc((n,h,1,CANDIDATES,"radius_pair"))


def choose(pair,names):
    bank=[]
    for n,h in product(names,MASKS):
        r=pd.read_csv(path(f"{n}_{h}_1x_radius_pair")).set_index("state").loc[list(CANDIDATES),list(COLS)]
        bank.append((r/r.loc[REF]).to_numpy())
    u=np.stack(bank,axis=1)
    gain=u[:,:,2].min(axis=1)-1.
    admissible=(u[:,:,:2]<=1.05*(1.+1.e-10)).all(axis=(1,2))&(u[:,:,2]>=.95).all(axis=1)
    candidates=admissible&(gain>0.)
    j=int(np.argmax(np.where(candidates,gain,-np.inf)))
    return dict(geometry=pair,target=CANDIDATES[j] if candidates.any() else REF,
                positive_admissible=int(candidates.sum()),expected_gain=gain[j] if candidates.any() else 0.)


def endpoint_mesh(task):
    geom,case,target,division=task
    set_solver()
    if target==REF:
        return dict(geometry=geom,case=case,target=target,division=division,axial=1.,lateral=1.,buckling=1.,
                    passed=True)
    from buckling_binary_rl_features import Model
    m=Model(case,REF,target,division)
    r=m.measure((m.required,m.required),full=True)
    return dict(geometry=geom,case=case,target=target,division=division,**r)


def freeze(workers):
    order=[n for group in CASES.values() for n in group]
    lock(pd.DataFrame(calibrate(CONFIG[n],validation_rtol=1.e-9) for n in order),path(STEM+TAG+"cohorts"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(bank,product(order,MASKS)))
    targets=pd.DataFrame(choose(pair,values) for pair,values in CASES.items())
    lock(targets,path(STEM+TAG+"targets"))
    jobs=[(r.geometry,n,r.target,k) for r in targets.itertuples(index=False) for n in CASES[r.geometry] for k in (4,8)]
    with ProcessPoolExecutor(max_workers=min(workers,3)) as pool:
        measured=list(pool.map(endpoint_mesh,jobs))
    out=pd.DataFrame(measured)
    save(out,TAG+"endpoints")
    print(targets.round(6).to_string(index=False),flush=True)
    print(out[["geometry","case","target","division","axial","lateral","buckling","passed"]].round(6).to_string(index=False),flush=True)


def go(task):
    n,t,mesh=task
    return radius_search(n,t,3,mesh,projected=True)


def assess(workers):
    table=pd.read_csv(path(STEM+TAG+"endpoints"))
    ok=table[table.target.ne(REF)&table.passed]
    tasks=list(ok[["case","target","division"]].itertuples(index=False,name=None))
    verified=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        submitted={pool.submit(go,t):t for t in tasks}
        for f in as_completed(submitted):
            record=f.result()
            record["division"]=submitted[f][2]
            verified.append(record)
            save(pd.DataFrame(verified),TAG+"summary")
    out=pd.DataFrame(verified).sort_values(["case","division"])
    save(out,TAG+"summary")
    print(out[["case","target","division","found","radius","max_depth","checked_states","new_bound","new_complete"]]
          .to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","assess"))
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    (freeze if a.stage=="freeze" else assess)(a.workers)
