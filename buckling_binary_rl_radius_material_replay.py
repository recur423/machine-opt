"""Cross-replay the zero-span layout sequence and separate soft E from Poisson ratio."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product

import numpy as np
import pandas as pd

from buckling_binary_rl_features import Model,CONFIG
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import REF
from buckling_binary_rl_radius_pair import CASES,TAG
from buckling_binary_rl_relabel import STEM,path,save
from buckling_latent_sensing import probe_load
from buckling_q4 import Buckling
from buckling_single_rail import HEIGHT,force


def field(engine,f,q,w,z):
    K,G,F,u,r,_=engine.assemble(z,f,soft_scale=w)
    result,err,_=engine.spectrum(K,G,F,1)
    assert r<1e-7 and err[0]<1e-6
    return np.array([f@u,q@F.solve(q),result[0]])


def replay(item):
    group,pair,target=item
    low,high=pair
    set_solver()
    chosen=pd.read_csv(path(STEM+f"radius8_{high}_{target}_path")).sort_values("step")
    assert chosen.radius.eq(0).all()
    model=Model(low,REF,target,8)
    records=[]
    first=None
    for v in chosen.itertuples(index=False):
        state=int(v.removed),int(v.added)
        res=model.measure(state,full=True)
        records.append(dict(geometry=group,source_case=high,case=low,target=target,step=int(v.step),
                            removed=state[0],added=state[1],present_high=axial_label(v),**res))
        if not res["passed"] and first is None:
            first=state
    details=[]
    if first is not None:
        base=model.layout((0,0))
        cand=model.layout(first)
        c=CONFIG[low]
        formulation=model.models[0][0].phase
        low_E,low_nu=formulation[1]
        sweep=((low_E,low_nu),(10.,low_nu),(20.,low_nu),(32.,low_nu),(46.,low_nu),
               (low_E,.44),(46.,.44))
        for (E,nu),j in product(sweep,range(len(model.models))):
            _,_,weak,_,_=model.models[j]
            engine=Buckling(c.length,HEIGHT,8,(formulation[0],(E,nu)),domain=c.region)
            load=force(engine,c.bias,c.heights)
            side=probe_load(engine,c)[engine.free]
            result=field(engine,load,side,weak,cand)/field(engine,load,side,weak,base)
            details.append(dict(geometry=group,case=low,target=target,step=first[0].bit_count(),
                                removed=first[0],added=first[1],soft_E=E,soft_nu=nu,softening=j,
                                axial=result[0],lateral=result[1],buckling=result[2]))
    print(group,"first violating step in softer phase",first[0].bit_count() if first else None,flush=True)
    return records,details


def axial_label(row):
    return float(row.axial)


if __name__=="__main__":
    chosen=pd.read_csv(path(STEM+TAG+"targets")).set_index("geometry")
    jobs=[(g,CASES[g],chosen.loc[g,"target"]) for g in ("BY01","BY03")]
    assert all(path(STEM+f"radius8_{pair[1]}_{target}_path").exists() for _,pair,target in jobs)
    with ProcessPoolExecutor(max_workers=2) as pool:
        result=[x.result() for x in as_completed(pool.submit(replay,j) for j in jobs)]
    q=pd.DataFrame([x for a,b in result for x in a])
    p=pd.DataFrame([x for a,b in result for x in b])
    save(q,TAG+"same_column_material_replay")
    save(p,TAG+"same_column_modulus_sweep")
    if len(p):
        print(p.groupby(["case","step","soft_E","soft_nu"]).agg(axial=("axial","max"),lateral=("lateral","max"),
                    buckling=("buckling","min")).round(6).to_string(),flush=True)
