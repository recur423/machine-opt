"""Matched one-step and fitted-Q policies for certified fine-mesh verification cost."""
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_binary_rl_relabel import STEM,path,save


LEVELS=(0,2,4,8,16)
EPS=2.e-8
BASE=("length","bias","link","modulus_ratio","stage","required","axial_2x","lateral_2x","buckling_2x")
MODELS=path(STEM+"certify_runtime_models").with_suffix(".joblib")
FIXED=("direct",*(f"fixed_{k}" for k in LEVELS))
POLICIES=(*FIXED,"physics","training_best_fixed","one_step","fitted_q","oracle")


def values(table,j):
    base=table.loc[:,BASE].to_numpy()
    if j==0:
        return base
    k=LEVELS[j-1]
    a=table[[f"ax_{k}",f"lat_{k}"]].to_numpy()
    if j==1:
        change=a-table[["axial_2x","lateral_2x"]].to_numpy()
    else:
        prev=LEVELS[j-2]
        change=a-table[[f"ax_{prev}",f"lat_{prev}"]].to_numpy()
    return np.column_stack((base,a,change))


def get_arrays(data):
    lower=np.maximum(data[[f"ax_{k}" for k in LEVELS]].to_numpy(),data[[f"lat_{k}" for k in LEVELS]].to_numpy())
    cumulative=data[[f"wall_{k}" for k in LEVELS]].to_numpy()
    assert (np.diff(cumulative,axis=1)>=0.).all() and (cumulative>0.).all()
    diffs=np.diff(np.column_stack((np.zeros(len(data)),cumulative)),axis=1)
    checked=lower>1.05+EPS
    full=data.direct_seconds.to_numpy()
    assert np.isfinite(full).all() and (full>0.).all()
    assert not np.any(checked.any(axis=1)&data.passed.to_numpy())
    return checked,diffs,cumulative,full


def regressor(x,y):
    m=ExtraTreesRegressor(n_estimators=150,min_samples_leaf=5,max_depth=5,n_jobs=1,random_state=867)
    return m.fit(x,y)


def learn(data,kind):
    cert,stage_cost,_,direct=get_arrays(data)
    models={}
    next_prediction=direct.copy()
    for j in range(len(LEVELS)-1,-1,-1):
        keep=~cert[:,:j].any(axis=1) if j else np.ones(len(data),dtype=bool)
        if not keep.any():
            continue
        x=values(data,j)
        alternative=stage_cost[:,j]+np.where(cert[:,j],0.0,next_prediction if kind=="fitted_q" else direct)
        q_refine=regressor(x[keep],alternative[keep])
        q_direct=regressor(x[keep],direct[keep])
        models[j]=(q_direct,q_refine)
        next_prediction=np.minimum(q_direct.predict(x),q_refine.predict(x))
    return models


def coupled(table,kind,models=None,best=None):
    cert,inc,walls,direct=get_arrays(table)
    count=len(LEVELS)
    if kind=="training_best_fixed":
        kind=best
    estimates={}
    if kind in ("one_step","fitted_q"):
        for j,(a,b) in models.items():
            z=values(table,j)
            estimates[j]=b.predict(z)<a.predict(z)
    costs=[]
    terminals=[]
    visits=[]
    for i in range(len(table)):
        last=-1
        if kind=="oracle":
            eligible=np.flatnonzero(cert[i])
            if len(eligible) and walls[i,eligible[0]]<direct[i]:
                last=int(eligible[0])
                verified=True
            else:
                verified=False
        else:
            if kind=="direct":
                allowed=0
            elif kind=="physics":
                c=max(table.iloc[i].axial_2x,table.iloc[i].lateral_2x)
                allowed=LEVELS.index(8)+1 if c>=1.02 else 0
            elif kind.startswith("fixed_"):
                allowed=LEVELS.index(int(kind.replace("fixed_","")))+1
            else:
                allowed=count
            verified=False
            for j in range(allowed):
                if estimates and (j not in estimates or not estimates[j][i]):
                    break
                last=j
                if cert[i,j]:
                    verified=True
                    break
        cost=(0. if last<0 else walls[i,last])+(0. if verified else direct[i])
        costs.append(cost)
        terminals.append("lower_bound" if verified else "full")
        visits.append(LEVELS[last] if last>=0 else -1)
    return costs,terminals,visits


def run():
    tr=pd.read_csv(path(STEM+"certify_runtime"))
    output=[]
    policies=[]
    for geometry in sorted(tr.geometry.unique()):
        train=tr[tr.geometry.ne(geometry)].reset_index(drop=True)
        hold=tr[tr.geometry.eq(geometry)].reset_index(drop=True)
        assert set(train.case).isdisjoint(hold.case)
        w={k:learn(train,k) for k in ("one_step","fitted_q")}
        fastest=min(FIXED,key=lambda k:sum(coupled(train,k)[0]))
        for method in POLICIES:
            s,t,i=coupled(hold,method,w.get(method),fastest)
            output.append(hold[["geometry","case","target","stage","removed","added","sampling","passed","direct_seconds"]]
                          .assign(method=method,seconds=s,exit_mode=t,last_iteration=i,best_training_fixed=fastest))
        policies.append(dict(holdout_geometry=geometry,train_n=len(train),validation_n=len(hold),best_training_fixed=fastest))
    z=pd.concat(output,ignore_index=True)
    save(z,"certify_runtime_policy_replay")
    save(pd.DataFrame(policies),"certify_runtime_folds")
    summary=z.groupby("method",as_index=False).agg(layouts=("seconds","size"),seconds=("seconds","sum"),
                    total_full_calls=("exit_mode",lambda x:int(x.eq("full").sum())),
                    refused_by_bound=("exit_mode",lambda x:int(x.eq("lower_bound").sum())))
    baseline=summary.loc[summary.method.eq("direct"),"seconds"].item()
    summary["percent_saved"]=100*(1.-summary.seconds/baseline)
    save(summary,"certify_runtime_policy_summary")
    print(summary.sort_values("seconds").round(6).to_string(index=False),flush=True)
    # A prospective test can load policies fitted on all original geometries.
    final=dict(one_step=learn(tr,"one_step"),fitted_q=learn(tr,"fitted_q"),
               best=min(FIXED,key=lambda k:sum(coupled(tr,k)[0])))
    joblib.dump(final,MODELS)


if __name__=="__main__":
    run()
