"""Check the most parsimonious recovered paths on the eightfold mesh."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import numpy as np

from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import REF
from buckling_binary_rl_relabel import STEM,path,save


def check(job):
    case,target,raw=job
    set_solver()
    m=Model(case,REF,target,8)
    prior=pd.read_csv(path(STEM+"graph_online_mesh8_layouts")).query("case==@case")
    for row in prior.itertuples(index=False):
        key=int(row.removed),int(row.installed)
        values={k:getattr(row,k) for k in ("axial","lateral","buckling","passed","force","eigen")}
        m.visited[key]=values
    examined=0
    table=[]
    for row in raw.sort_values("step").itertuples(index=False):
        key=int(row.removed),int(row.added)
        fresh=key not in m.visited
        val=m.measure(key,full=fresh)
        examined+=fresh
        assert val["force"]<1e-7 and val["eigen"]<1e-6
        table.append(dict(case=case,target=target,step=int(row.step),removed=key[0],added=key[1],
                          new_action=bool(row.new_action),fine_reference_reused=not fresh,**val))
        if len(table)%8==0:
            save(pd.DataFrame(table),"repair_min_support_mesh8_"+case)
    stats=pd.DataFrame(table)
    save(stats,"repair_min_support_mesh8_"+case)
    first=stats.loc[~stats.passed,"step"]
    result=dict(case=case,target=target,steps=int(stats.step.max()),complete=stats.passed.all(),
                prefix=int(first.iloc[0]-1 if len(first) else stats.step.max()),new_8x=examined,
                min_buckling=stats.buckling.min(),max_axial=stats.axial.max(),
                max_lateral=stats.lateral.max(),end_gain=stats.iloc[-1].buckling-1.)
    print(result,flush=True)
    return result,stats


if __name__=="__main__":
    p=pd.read_csv(path(STEM+"repair_min_support_paths")).query("group=='all_exact_pool'")
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(check,(n,z.target.unique().item(),z)) for n,z in p.groupby("case")]
        out=[a.result() for a in futures]
    save(pd.DataFrame([a for a,_ in out]),"repair_min_support_mesh8")
    save(pd.concat([z for _,z in out],ignore_index=True),"repair_min_support_mesh8_layouts")
