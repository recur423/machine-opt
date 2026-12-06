"""Exploratory joint terminal topology selection and budgeted two-phase transfer."""
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtr

from buckling_binary_rl_data import CODES, MASKS, REF, VERSION, path
from buckling_binary_rl_features import Model
from buckling_binary_rl_policy import BACKUPS, DISCOUNT, search, run_fine

SELECTED=("BT03","BT06","BT09","BT12")
CHOICES=("max_end_gain","margin","immediate","continuation")
NOMINEES=6
QUOTA=28


def menu(name):
    grids=[]
    for h in MASKS:
        t=pd.read_csv(path(f"{name}_{h}_1x_{VERSION}")).set_index("state").loc[list(CODES)]
        fields=t.loc[:,["compliance","lateral_c","exact"]]
        grids.append((fields/fields.loc[REF]).to_numpy())
    v=np.stack(grids,axis=1)
    acceptable=(v[:,:,:2]<=1.05*(1.+1.e-10)).all(axis=(1,2))&(v[:,:,2]>=.95).all(axis=1)
    merit=v[:,:,2].min(axis=1)-1.
    ranked=np.argsort(-merit,kind="stable")
    out=[]
    for i in ranked:
        if acceptable[i] and merit[i]>1.e-10:
            digits=CODES[i]
            if not out or all(sum(a!=b for a,b in zip(digits,g))>=2 for g,_,_ in out):
                out.append((digits,float(merit[i]),v[i,:,:2]))
        if len(out)==NOMINEES:
            break
    assert out
    return out


def pick(name,models):
    ready=[]
    normalize=.08*sum(DISCOUNT**k for k in range(BACKUPS))+ .35*DISCOUNT**(BACKUPS-1)
    for target,value,goal_margin in menu(name):
        plan=Model(name,REF,target)
        plan.measure((0,0))
        moves,_=plan.edges((0,0))
        x=[o[-1] for o in moves]
        if moves:
            certified=np.asarray([a[1] for a in moves])
            margin=float(np.mean(np.sort(ndtr((1.05-certified)/.016))[-5:]))
            score=models["immediate"].predict(x)
            instant=float(np.mean(np.sort(np.clip(score,0.,1.))[-5:]))
            score=models["fitted_q"].predict(x)
            content=float(np.mean(np.sort(np.clip(score/normalize,0.,1.))[-5:]))
        else:
            margin=instant=content=0.
        ready.append(dict(case=name,target=target,predicted_gain=value,valid_first_branches=len(moves),
                          robust_terminal_margin=float(1.05-goal_margin.max()),
                          max_end_gain=value,margin=(.35+.65*margin)*value,
                          immediate=(.35+.65*instant)*value,continuation=(.35+.65*content)*value))
    return ready


def score(job):
    n,t=job
    file=path("binary_search_rl_weights").with_suffix(".joblib")
    model=joblib.load(file)
    info,trace=search(n,t,"fitted_q",QUOTA,6,model)
    info,q=run_fine((n,t,[(0,info,trace)]))
    print("joint topology and path",n,t,info[0]["verified_prefix"],info[0]["steps"],flush=True)
    return info[0],q


if __name__=="__main__":
    models=joblib.load(path("binary_search_rl_weights").with_suffix(".joblib"))
    trials=pd.DataFrame([r for n in SELECTED for r in pick(n,models)])
    trials.to_csv(path("binary_search_rl_topology_menu"),index=False)
    plans=pd.DataFrame(dict(case=n,design_rule=mode,target=rows.loc[rows[mode].idxmax(),"target"],
                            predicted_gain=rows.loc[rows[mode].idxmax(),"predicted_gain"])
                       for n,rows in trials.groupby("case") for mode in CHOICES)
    plans.to_csv(path("binary_search_rl_topology_freeze"),index=False)
    jobs=list(plans[["case","target"]].drop_duplicates().itertuples(index=False,name=None))
    with ProcessPoolExecutor(max_workers=3) as pool:
        history=list(pool.map(score,jobs))
    outcomes=pd.DataFrame([p for p,q in history])
    outputs=pd.DataFrame([r for p,q in history for r in q])
    outcomes=outcomes.merge(plans,on=["case","target"],validate="one_to_many")
    outcomes.to_csv(path("binary_search_rl_topology_results_4x"),index=False)
    outputs.to_csv(path("binary_search_rl_topology_paths_4x"),index=False)
    print(outcomes.groupby("design_rule")[["verified_gain","progress_4x","complete_4x","trial_layouts"]]
          .mean().round(5).to_string())
