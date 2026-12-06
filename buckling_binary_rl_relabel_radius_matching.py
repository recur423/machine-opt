"""Compare local exchange policies after certifying future material-pair eligibility."""
import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_features import Model,quality
from buckling_binary_rl_paired_material import rank_margin,set_solver
from buckling_binary_rl_policy import REF,run_fine,search
from buckling_binary_rl_relabel import STEM,path,save
from buckling_binary_rl_relabel_replay_fit import WEIGHTS
from buckling_binary_rl_relabel_replay_locality import displacement


def reaches_geometric_target(env,node,radius):
    left=sorted(op[2]%env.length for i,op in enumerate(env.operations) if not node[0]&(1<<i))
    right=sorted(op[3]%env.length for i,op in enumerate(env.operations) if not node[1]&(1<<i))
    assert len(left)==len(right)
    return all(abs(x-y)<=radius for x,y in zip(left,right))


def run():
    set_solver()
    fine=pd.read_csv(path(STEM+"repair_LM01_radius_path_4x"))
    case=fine.case.unique().item()
    target=fine.target.unique().item()
    radius=int(fine.column_distance.max())
    c=Model(case,REF,target)
    prior=pd.read_csv(path(STEM+"repair_LM01_local_paths_4x"))
    dead=[]
    for (m,q),z in prior.groupby(["method","quota"]):
        row=z.loc[z.step.idxmax()]
        node=int(row.removed),int(row.added)
        dead.append(dict(method=m,quota=q,step=int(row.step),
                         geometric_continuation=reaches_geometric_target(c,node,radius)))
    save(pd.DataFrame(dead),"repair_LM01_prior_geometric_support")
    models=joblib.load(WEIGHTS)
    methods=list(pd.read_csv(path(STEM+"repair_LM01_local_policies")).method.unique())
    def candidate(env,a,b):
        return displacement(env,a,b)[0]<=radius and reaches_geometric_target(env,b,radius)
    episodes=[]
    for q in (2,4,8):
        for m in methods:
            physics=m=="energy_margin"
            a,b=search(case,target,"energy" if physics else m,q,6,models,
                       beam_key=rank_margin if physics else quality,candidate_filter=candidate)
            a.update(method=m,column_radius=radius)
            episodes.append((None,a,b))
    rows,steps=run_fine((case,target,episodes))
    tab=pd.DataFrame(rows)
    p=pd.DataFrame(steps)
    save(tab,"repair_LM01_local_matching")
    save(p,"repair_LM01_local_matching_paths_4x")
    print("number of stalled geometrically unmatchable",sum(not x["geometric_continuation"] for x in dead),flush=True)
    print(tab.pivot(index="method",columns="quota",values="verified_prefix").to_string(),flush=True)
    winners=tab[tab.complete_4x]
    if not len(winners):
        return
    e=Model(case,REF,target,8)
    high=pd.read_csv(path(STEM+"repair_LM01_radius_path_8x"))
    if path(STEM+"repair_LM01_mesh8_local_attempts").exists():
        high=pd.concat([high,pd.read_csv(path(STEM+"repair_LM01_mesh8_local_attempts"))],ignore_index=True)
    for z in high.to_dict("records"):
        state=(int(z["removed"]),int(z["added"]))
        e.visited[state]={k:z[k] for k in ("axial","lateral","buckling","passed","force","eigen")}
    traces=[]
    scores=[]
    for a in winners.itertuples(index=False):
        selected=p[p.quota.eq(a.quota)&p.method.eq(a.method)].sort_values("step")
        good=0
        stopped=False
        fresh=0
        for b in selected.itertuples(index=False):
            state=int(b.removed),int(b.added)
            new=state not in e.visited
            fresh+=new
            z=e.measure(state,full=new)
            if not stopped and z["passed"]:
                good=int(b.step)
            else:
                stopped=True
            traces.append(dict(case=case,target=target,quota=a.quota,method=a.method,step=int(b.step),
                               removed=state[0],added=state[1],**z))
        scores.append(dict(case=case,target=target,quota=a.quota,method=a.method,verified_prefix_8x=good,
                           completed_8x=good==a.steps,fresh_8x_layouts=fresh))
    stats=pd.DataFrame(scores)
    save(stats,"repair_LM01_local_matching_8x")
    save(pd.DataFrame(traces),"repair_LM01_local_matching_paths_8x")
    print(stats.to_string(index=False),flush=True)


if __name__=="__main__":
    run()
