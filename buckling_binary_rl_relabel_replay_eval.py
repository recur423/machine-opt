"""Fresh near-limit material layouts and matched replay-policy comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product

import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_data import COLS,CONFIG,CODES,MASKS,REF,VERSION,lock,path
from buckling_binary_rl_features import quality
from buckling_binary_rl_paired_material import bank_job,check_case,endpoint,rank_margin
from buckling_binary_rl_policy import SAME_BEAM,search
from buckling_binary_rl_relabel import STEM,save
from buckling_binary_rl_relabel_replay_fit import WEIGHTS
from buckling_latent_sensing import calibrate
from buckling_single_rail import Case,decode,level


SHAPES=(
    (39,.59,3,.080,.58,.32,.73,7,8,"Shore70"),
    (42,.66,3,.075,.62,.36,.67,7,8,"Shore70"),
    (45,.57,4,-.084,.48,.67,.28,8,7,"Shore70"),
    (36,.37,2,-.090,.42,.72,.34,8,7,"Shore95"),
    (39,.64,3,.094,.62,.24,.64,7,8,"Shore95"),
    (48,.36,1,-.072,.48,.63,.30,8,7,"Shore95"),
)
CASES=tuple(f"BX{i:02d}" for i in range(1,len(SHAPES)+1))
for n,(span,tie,width,bias,reserve,xl,xu,hl,hu,material) in zip(CASES,SHAPES):
    assert n not in CONFIG
    CONFIG[n]=Case(n,"binary_replay_test",span,tie,width,bias,material,reserve,xl,xu,hl,hu)

QUOTA=4
METHODS=("energy_margin","archive_immediate","archive_q","archive_graph_q",
         "matched_immediate","matched_q","matched_graph_q","repair_immediate","repair_q","repair_graph_q")
TAG="repair_holdout_"
MODELS=None


def choose(n):
    measures=[]
    for h in MASKS:
        t=pd.read_csv(path(f"{n}_{h}_1x_{VERSION}")).set_index("state").loc[list(CODES),COLS]
        measures.append((t/t.loc[REF]).to_numpy())
    values=np.stack(measures,axis=1)
    flex=values[:,:,:2].max(axis=(1,2))
    load=values[:,:,2].min(axis=1)
    across=np.array([any(decode(s)[:3]) and any(decode(s)[3:]) and level(decode(s))==3 for s in CODES])
    candidates=across&(flex<=1.05*(1.+1.e-10))&(load>1.)
    near=candidates&(flex>=1.015)
    selection=near if near.any() else candidates
    index=int(np.argmax(np.where(selection,load,-np.inf)))
    return dict(case=n,target=CODES[index] if selection.any() else REF,eligible=selection.any(),
                options=int(candidates.sum()),tight_options=int(near.sum()),
                axial_or_lateral=flex[index] if selection.any() else 1.,gain=load[index]-1. if selection.any() else 0.)


def freeze(workers):
    lock(pd.DataFrame(calibrate(CONFIG[n],validation_rtol=1.e-9) for n in CASES),path(STEM+TAG+"cohorts"))
    lock(pd.DataFrame([dict(quota=QUOTA,beam=SAME_BEAM,cases=len(CASES),methods="|".join(METHODS),
                            min_preferred_coarse_flex=1.015)]),path(STEM+TAG+"protocol"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(bank_job,product(CASES,MASKS,(1,))))
    targets=pd.DataFrame(choose(n) for n in CASES)
    lock(targets,path(STEM+TAG+"targets"))
    with ProcessPoolExecutor(max_workers=min(workers,3)) as pool:
        checked=list(pool.map(endpoint,((n,n,t) for n,t in targets[["case","target"]].itertuples(index=False,name=None))))
    save(pd.DataFrame(checked),TAG+"endpoints_4x")
    print(targets.round(5).to_string(index=False),flush=True)
    print(pd.DataFrame(checked).round(6).to_string(index=False),flush=True)


def initialize():
    global MODELS
    MODELS=joblib.load(WEIGHTS)


def coarse(task):
    case,target,method=task
    slug=case+"_"+method
    prev=path(STEM+TAG+"coarse_"+slug)
    route=path(STEM+TAG+"route_"+slug)
    if prev.exists() and route.exists():
        return pd.read_csv(prev).iloc[0].to_dict(),pd.read_csv(route)
    mechanical=method=="energy_margin"
    row,trace=search(case,target,"energy" if mechanical else method,QUOTA,SAME_BEAM,MODELS,
                     beam_key=rank_margin if mechanical else quality)
    row["method"]=method
    results=pd.DataFrame(dict(case=case,target=target,method=method,step=i,removed=a,added=b)
                         for i,(a,b) in enumerate(trace))
    save(results,TAG+"route_"+slug)
    save(pd.DataFrame([row]),TAG+"coarse_"+slug)
    print(case,method,row["coarse_prefix"],"/",row["steps"],flush=True)
    return row,results


def fine(item):
    import buckling_binary_rl_paired_material as a
    a.STEM=STEM+TAG
    return check_case(item)


def evaluate(workers):
    t=pd.read_csv(path(STEM+TAG+"targets"))
    e=pd.read_csv(path(STEM+TAG+"endpoints_4x"))
    batch=t.merge(e[["case","target","passed_4x"]],on=["case","target"],validate="one_to_one")
    jobs=[(x.case,x.target,m) for x in batch.itertuples(index=False) if x.eligible and x.passed_4x for m in METHODS]
    if not jobs:
        raise RuntimeError("No endpoint passed the predeclared acceptance test")
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        out=list(pool.map(coarse,jobs))
    summary=pd.DataFrame([r for r,_ in out])
    raw=pd.concat([q for _,q in out],ignore_index=True)
    save(summary,TAG+"coarse")
    save(raw,TAG+"paths_1x")
    items=[(n,g.target.unique().item(),g,raw[raw.case.eq(n)]) for n,g in summary.groupby("case")]
    with ProcessPoolExecutor(max_workers=min(workers,3)) as pool:
        checked=[f.result() for f in as_completed(pool.submit(fine,it) for it in items)]
    tab=pd.concat([s for s,_ in checked],ignore_index=True).sort_values(["case","method"])
    save(tab,TAG+"verified")
    save(pd.concat([s for _,s in checked],ignore_index=True),TAG+"paths_4x")
    print(tab.groupby("method")[["complete_4x","progress_4x","gain_4x","trial_layouts"]].mean().round(6).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","evaluate"))
    p.add_argument("--workers",type=int,default=4)
    options=p.parse_args()
    (freeze if options.stage=="freeze" else evaluate)(options.workers)
