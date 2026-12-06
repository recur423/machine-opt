"""Re-evaluate complete paths that escaped the recorded training cuts on the eightfold mesh."""
from concurrent.futures import ProcessPoolExecutor,as_completed

import pandas as pd

from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import REF
from buckling_binary_rl_relabel import STEM,path,save


def verify(job):
    name,target,routes=job
    set_solver()
    model=Model(name,REF,target,8)
    table=[]
    for label,g in routes.groupby("policy"):
        for row in g.sort_values("step").itertuples(index=False):
            key=int(row.removed),int(row.installed)
            physical=model.measure(key,full=key not in model.visited)
            assert physical["force"]<1.e-7 and physical["eigen"]<1.e-6
            table.append(dict(case=name,target=target,policy=label,step=int(row.step),
                              removed=key[0],installed=key[1],axial_4x=row.axial,lateral_4x=row.lateral,
                              buckling_4x=row.buckling,**physical))
            if len(table)%16==0:
                save(pd.DataFrame(table),"graph_online_mesh8_progress_"+name)
    rows=pd.DataFrame(table)
    save(rows,"graph_online_mesh8_layouts_"+name)
    print(name,"validated",len(model.visited),flush=True)
    results=[]
    for label,g in rows.groupby("policy"):
        broken=g.loc[~g.passed,"step"]
        count=int(broken.iloc[0]-1 if len(broken) else g.step.max())
        results.append(dict(case=name,target=target,policy=label,steps=int(g.step.max()),verified_prefix=count,
                            complete=count==g.step.max(),min_buckling=g.buckling.min(),max_axial=g.axial.max(),
                            max_lateral=g.lateral.max(),endpoint_gain=g.iloc[-1].buckling-1.))
    return results,rows


if __name__=="__main__":
    a=pd.read_csv(path(STEM+"graph_online"))
    successful=a[a.complete&a.policy.isin(["energy","relabel_q"])]
    raw=pd.read_csv(path(STEM+"graph_online_paths_4x"))
    jobs=[(n,g.target.unique().item(),raw[raw.case.eq(n)&raw.policy.isin(g.policy)])
          for n,g in successful.groupby("case")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(verify,j) for j in jobs]
        outcomes=[x.result() for x in as_completed(futures)]
    table=pd.DataFrame([y for x,_ in outcomes for y in x])
    save(table,"graph_online_mesh8")
    save(pd.concat([x for _,x in outcomes],ignore_index=True),"graph_online_mesh8_layouts")
    print(table.round(6).to_string(index=False),flush=True)
