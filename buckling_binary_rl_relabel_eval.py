"""Independent, frozen validation of coarse-label versus refined-label policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product

import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_data import COLS,CONFIG,CODES,MASKS,REF,VERSION,lock,path
from buckling_binary_rl_features import quality
from buckling_binary_rl_paired_material import bank_job,check_case,endpoint,rank_margin
from buckling_binary_rl_policy import SAME_BEAM, search
from buckling_binary_rl_relabel import STEM,save
from buckling_binary_rl_relabel_fit import WEIGHT_FILE
from buckling_latent_sensing import calibrate
from buckling_single_rail import Case,decode,level


SHAPES = (
    (30,.57,3,.068,.59,.30,.67,7,8,"Shore70"),
    (33,.61,2,-.081,.48,.68,.31,8,7,"Shore95"),
    (36,.63,4,.083,.62,.36,.70,6,8,"Shore70"),
    (39,.38,3,-.066,.45,.71,.29,8,6,"Shore95"),
    (42,.55,2,.074,.51,.33,.64,7,8,"Shore95"),
    (48,.68,3,-.090,.47,.65,.27,8,7,"Shore70"),
)
CASES = tuple(f"BW{i:02d}" for i in range(1,len(SHAPES)+1))
for n,(span,tie,width,bias,reserve,xl,xu,hl,hu,material) in zip(CASES,SHAPES):
    assert n not in CONFIG
    CONFIG[n]=Case(n,"binary_relabel_test",span,tie,width,bias,material,reserve,xl,xu,hl,hu)

METHODS = ("energy_margin","coarse_immediate","coarse_q","relabel_immediate","relabel_q")
SUPPLEMENT=("margin_immediate","margin_q")
LIMIT=12
MODELS=None


def choose(n):
    values=[]
    for h in MASKS:
        t=pd.read_csv(path(f"{n}_{h}_1x_{VERSION}")).set_index("state").loc[list(CODES),COLS]
        values.append((t/t.loc[REF]).to_numpy())
    q=np.stack(values,axis=1)
    admissible=(q[:,:,:2]<=1.05*(1+1.e-10)).all(axis=(1,2)) & (q[:,:,2]>=.95).all(axis=1)
    across=np.array([any(decode(s)[:3]) and any(decode(s)[3:]) for s in CODES])
    gain=q[:,:,2].min(axis=1)-1.
    accepted=admissible&across&(gain>0)
    if not accepted.any():
        return dict(case=n,target=REF,coarse_gain=0.,objective_eligible=False,options=0)
    r=int(np.argmax(np.where(accepted,gain,-np.inf)))
    return dict(case=n,target=CODES[r],coarse_gain=gain[r],objective_eligible=True,options=int(accepted.sum()))


def freeze(workers):
    lock(pd.DataFrame(calibrate(CONFIG[n],validation_rtol=1.e-9) for n in CASES),path(STEM+"holdout_cohorts"))
    lock(pd.DataFrame([dict(quota=LIMIT,beam=SAME_BEAM,cases=len(CASES),
                            methods="|".join(METHODS),reshuffle=False)]),path(STEM+"holdout_protocol"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(bank_job,product(CASES,MASKS,(1,))))
    targets=pd.DataFrame(choose(n) for n in CASES)
    assert targets.case.nunique()==len(CASES)
    lock(targets,path(STEM+"holdout_targets"))
    with ProcessPoolExecutor(max_workers=min(workers,3)) as pool:
        a=list(pool.map(endpoint,((n,n,t) for n,t in targets[["case","target"]].itertuples(index=False,name=None))))
    save(pd.DataFrame(a),"holdout_endpoints_4x")
    lock(pd.DataFrame([dict(methods="|".join(SUPPLEMENT),flexibility_scale=.02,buckling_scale=.05,
                            reward_floor=.5)]),path(STEM+"holdout_margin_protocol"))
    print(pd.DataFrame(a).round(6).to_string(index=False),flush=True)


def load():
    global MODELS
    MODELS=joblib.load(WEIGHT_FILE)


def simulate(row):
    name,target,label,quota,tag=row
    finished=path(STEM+tag+"coarse_"+name+"_"+label)
    recorded=path(STEM+tag+"route_"+name+"_"+label)
    if finished.exists() and recorded.exists():
        return pd.read_csv(finished).iloc[0].to_dict(),pd.read_csv(recorded)
    mechanical=label=="energy_margin"
    policy="energy" if mechanical else label
    score=rank_margin if mechanical else quality
    a,b=search(name,target,policy,quota,SAME_BEAM,MODELS,beam_key=score)
    a["method"]=label
    z=pd.DataFrame(dict(case=name,target=target,method=label,step=k,removed=r,added=g) for k,(r,g) in enumerate(b))
    save(z,tag+"route_"+name+"_"+label)
    save(pd.DataFrame([a]),tag+"coarse_"+name+"_"+label)
    print(name,label,a["coarse_prefix"],"/",a["steps"],a["trial_layouts"],flush=True)
    return a,z


def fine(task):
    import buckling_binary_rl_paired_material as operation
    tag,arguments=task
    operation.STEM=STEM+tag
    return check_case(arguments)


def evaluate(workers,quota):
    tag="holdout_" if quota==LIMIT else f"holdout_q{quota}_"
    frozen=pd.read_csv(path(STEM+"holdout_targets"))
    a=[(r.case,r.target,k,quota,tag) for r in frozen.itertuples(index=False) if r.objective_eligible for k in (*METHODS,*SUPPLEMENT)]
    with ProcessPoolExecutor(max_workers=workers,initializer=load) as pool:
        result=list(pool.map(simulate,a))
    c=pd.DataFrame([y for y,_ in result])
    q=pd.concat([z for _,z in result],ignore_index=True)
    save(c,tag+"coarse")
    save(q,tag+"paths_1x")
    batches=[]
    for n,g in c.groupby("case"):
        if tag!="holdout_" and not path(STEM+tag+"memo_4x_"+n).exists():
            same=path(STEM+"holdout_memo_4x_"+n)
            if same.exists():
                save(pd.read_csv(same),tag+"memo_4x_"+n)
        batches.append((tag,(n,g.target.unique().item(),g,q[q.case.eq(n)])))
    with ProcessPoolExecutor(max_workers=min(workers,3)) as pool:
        outcomes=[f.result() for f in as_completed(pool.submit(fine,batch) for batch in batches)]
    s=pd.concat([y for y,z in outcomes],ignore_index=True).sort_values(["case","method"])
    raw=pd.concat([z for y,z in outcomes],ignore_index=True).sort_values(["case","method","step"])
    save(s,tag+"verified")
    save(raw,tag+"paths_4x")
    print(s.groupby("method")[["complete_coarse","complete_4x","progress_4x","gain_4x","trial_layouts"]]
          .mean().round(6).to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("freeze","evaluate"))
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--quota",type=int,choices=(4,12),default=LIMIT)
    options=parser.parse_args()
    if options.phase=="freeze":
        freeze(options.workers)
    else:
        evaluate(options.workers,options.quota)
