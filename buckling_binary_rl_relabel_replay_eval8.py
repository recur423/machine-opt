"""Check one deterministic favorable and one unfavorable complete route on the eightfold mesh."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import REF
from buckling_binary_rl_relabel import STEM,path,save
from buckling_binary_rl_relabel_replay_eval import TAG


REFERENCE=("energy_margin","archive_immediate","archive_q","archive_graph_q",
           "matched_immediate","matched_q","matched_graph_q","repair_immediate")


def check(item):
    kind,case,method,rows=item
    target=rows.target.unique().item()
    set_solver()
    env=Model(case,REF,target,8)
    p=[]
    for row in rows.sort_values("step").itertuples(index=False):
        state=(int(row.removed),int(row.added))
        val=env.measure(state,full=True)
        assert val["force"]<1.e-7 and val["eigen"]<1.e-6
        p.append(dict(kind=kind,case=case,target=target,method=method,step=int(row.step),
                      removed=state[0],added=state[1],**val))
        if len(p)%12==0:
            save(pd.DataFrame(p),TAG+"mesh8_progress_"+kind)
    tab=pd.DataFrame(p)
    first=tab.loc[~tab.passed,"step"]
    result=dict(kind=kind,case=case,target=target,method=method,steps=int(tab.step.max()),
                verified_prefix=int(first.iloc[0]-1 if len(first) else tab.step.max()),complete=tab.passed.all(),
                max_axial=tab.axial.max(),max_lateral=tab.lateral.max(),min_buckling=tab.buckling.min(),
                target_gain=tab.iloc[-1].buckling-1.)
    return result,tab


if __name__=="__main__":
    s=pd.read_csv(path(STEM+TAG+"verified"))
    raw=pd.read_csv(path(STEM+TAG+"paths_4x"))
    first={}
    for case,g in s.groupby("case",sort=True):
        t=g.set_index("method").complete_4x
        base=t.loc[list(REFERENCE)]
        repaired=t.loc[["repair_q","repair_graph_q"]]
        if repaired.any() and not base.any():
            first.setdefault("repair_only",(case,next(k for k in repaired.index if repaired.loc[k])))
        if not repaired.any() and base.any():
            first.setdefault("control_only",(case,next(k for k in base.index if base.loc[k])))
    columns=["kind","case","method"]
    save(pd.DataFrame([dict(kind=k,case=c,method=m) for k,(c,m) in first.items()],columns=columns),TAG+"mesh8_selection")
    jobs=[(k,c,m,raw[raw.case.eq(c)&raw.method.eq(m)]) for k,(c,m) in first.items()]
    if jobs:
        with ProcessPoolExecutor(max_workers=2) as pool:
            found=list(pool.map(check,jobs))
        tab=pd.DataFrame([a for a,_ in found])
        save(tab,TAG+"mesh8")
        save(pd.concat([a for _,a in found],ignore_index=True),TAG+"mesh8_layouts")
        print(tab.round(6).to_string(index=False),flush=True)
    else:
        print("No unique fourfold comparison met the frozen conditions",flush=True)
