"""Compare constrained action-value learning with exact and approximate mechanics baselines."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from multiload_value import fit
from strain_exchange import CAP, FEASIBILITY_TOL, FEATURES, ID


METHODS = (
    "coarse_feasible_greedy", "coarse_penalty_greedy", "coarse_additive",
    "coarse_full_rollout", "fine_feasible_greedy", "fitted_one",
    "fitted_two", "fitted_additive_residual", "fine_search_reference",
)


def feasible_choice(c, risk):
    ok=risk<=CAP+FEASIBILITY_TOL
    return int(np.lexsort((c,np.where(ok,c,risk),~ok))[0])


def train_models(train, columns=FEATURES):
    assert not train.empty
    x=train[columns].to_numpy()
    labels=(train.fine_now,train.fine_end,train.fine_end-train.additive_cost)
    return tuple(fit(x,y) for y in labels)


def benchmark(train,test,division, columns=FEATURES):
    folds={}
    output=[]
    for key,g in test.groupby(ID,sort=False):
        family,material,_=key
        assert np.array_equal(g["index"],np.arange(len(g)))
        batch=g[columns].to_numpy()
        fine1,risk1=(g[name].to_numpy() for name in ("fine_g1","fine_s1"))
        coarse1,coarse_risk=(g[name].to_numpy() for name in ("coarse_g","coarse_s"))
        true_one=feasible_choice(fine1,risk1)
        coarse_greedy=feasible_choice(coarse1,coarse_risk)
        coarse_penalty=np.argmin(coarse1+np.maximum(0.,coarse_risk-CAP))
        coarse_additive=np.lexsort((coarse1,g.additive_s,g.additive_cost))[0]
        coarse_full=np.lexsort((coarse1,coarse_risk,g.coarse_end))[0]
        fine_true=np.argmin(g.fine_end)
        base=g.iloc[coarse_greedy].fine_end
        fine_limit=g.iloc[fine_true].fine_end
        for split,label,training in (
            ("new_load_and_mesh","",train),
            ("new_load_mesh_and_family",family,train[train.family.ne(family)]),
            ("new_load_mesh_and_material",material,train[train.material.ne(material)]),
        ):
            fold=(split,label)
            if fold not in folds:
                folds[fold]=train_models(training, columns)
            one,two,residual=(model.predict(batch) for model in folds[fold])
            ids=(coarse_greedy,coarse_penalty,coarse_additive,coarse_full,true_one,
                 np.argmin(one),np.argmin(two),np.argmin(g.additive_cost+residual),fine_true)
            for name,j in zip(METHODS,ids):
                trial=g.iloc[j]
                rat=np.array([1.,trial.fine_g1,trial.fine_g2])
                sev=np.array([1.,trial.fine_s1,trial.fine_s2])
                obey=sev<=CAP+FEASIBILITY_TOL
                idx=int(np.argmin(np.where(obey,rat,np.inf)))
                np.testing.assert_allclose(rat[idx],trial.fine_end,atol=1e-12,rtol=0)
                output.append(dict(zip(ID,key),division=division,holdout=split,method=name,
                                   action=int(j),baseline=base,final_ratio=trial.fine_end,
                                   improvement_pp=100*(base-trial.fine_end),
                                   regret_pp=100*(trial.fine_end-fine_limit),
                                   fine_risk_1=sev[1],fine_risk_2=sev[2],retained=idx,
                                   hotspot_extra=bool(trial.hotspot_extra),states_train=training.groupby(ID).ngroups,
                                   actions_train=len(training)))
    return pd.DataFrame(output)


def tolerance_stats(test):
    raw=test.assign(
        coarse_safe=test.coarse_s<=CAP+FEASIBILITY_TOL,
        fine_safe=test.fine_s1<=CAP+FEASIBILITY_TOL,
        fine_improves=test.fine_g1<1-1e-4,
        close_to_cap=np.abs(test.fine_s1-CAP)<.01,
    )
    rows=[]
    for case,g in raw.groupby(ID,sort=False):
        immediate=feasible_choice(g.fine_g1.to_numpy(),g.fine_s1.to_numpy())
        best=g.loc[g.fine_end.idxmin()]
        greedy=g.iloc[immediate]
        unc=g.loc[g.coarse_g.idxmin()]
        rows.append(dict(zip(ID,case),coarse_disagreements=(g.coarse_safe!=g.fine_safe).sum(),
                         coarse_false_safe=(g.coarse_safe&~g.fine_safe).sum(),
                         near_cap=g.close_to_cap.sum(),actions=len(g),
                         improves_but_violates=(g.fine_improves&~g.fine_safe).sum(),
                         additional_hotspot_moves=g.hotspot_extra.sum(),
                         chosen_hotspot=bool(best.hotspot_extra) and best.fine_end<1-1e-4,
                         both_steps_feasible=(best.fine_s1<=CAP+FEASIBILITY_TOL and best.fine_s2<=CAP+FEASIBILITY_TOL),
                         best_first_s=best.fine_s1,best_second_s=best.fine_s2,
                         delayed_feasibility=(best.fine_s1>CAP+FEASIBILITY_TOL
                                              and best.fine_s2<=CAP+FEASIBILITY_TOL
                                              and best.fine_end<1-1e-4),
                         unconstrained_end_s=unc.fine_free_s2,
                         oracle_vs_true_greedy_pp=100*(greedy.fine_end-best.fine_end)))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--division",type=int,default=2)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--external",action="store_true")
    args=parser.parse_args()
    d=Path("results")
    suffix=f"{args.division}x"+("_pilot" if args.pilot else "")
    train=pd.read_csv(d/"strain_exchange_train_2x.csv")
    group="external" if args.external else "test"
    test=pd.read_csv(d/f"strain_exchange_{group}_{suffix}.csv")
    assert train.split.eq("train").all() and test.split.eq(group).all()
    suffix += "_external" if args.external else ""
    raw=tolerance_stats(test)
    raw.to_csv(d/f"strain_exchange_feasibility_{suffix}.csv",index=False)
    result=benchmark(train,test,args.division)
    result.to_csv(d/f"strain_exchange_policy_{suffix}.csv",index=False)
    result["win"]=result.improvement_pp>.01
    result["loss"]=result.improvement_pp<-.01
    print(result.groupby(["holdout","method"],sort=False).agg(
        gain=("improvement_pp","mean"),regret=("regret_pp","mean"),wins=("win","sum"),
        losses=("loss","sum"),terminal_strain=("fine_risk_2","mean")).round(4).to_string())
    print(raw.drop(columns=ID).sum(numeric_only=True).round(3).to_string())


if __name__=="__main__":
    main()

