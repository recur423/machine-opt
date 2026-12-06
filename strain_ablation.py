"""Isolate the learned soft-phase strain inputs and the constraint in the return."""
from pathlib import Path

import numpy as np
import pandas as pd

from multiload_value import fit, phase_ids
from strain_exchange import CAP, FEATURES, ID


STRAIN_ONLY = {
    "coarse_s_a", "coarse_s_b", "coarse_s", "additive_cost", "additive_s",
    "attenuation_a", "attenuation_b", "log_s_b_over_a",
}


def augment(data):
    groups=[]
    for _,g in data.groupby(ID,sort=False):
        g=g.copy()
        res=g[["coarse_g_a","coarse_g_b"]].to_numpy()
        moves=[set(phase_ids(a)+phase_ids(b)) for a,b in zip(g.step1_hard,g.step1_soft)]
        valid=np.array([[a.isdisjoint(b) for b in moves] for a in moves])
        pair=(res[:,None,:]+res[None,:,:]-1).max(axis=2)
        predicted=np.where(valid,pair,np.inf).min(axis=1)
        g["additive_g"]=np.maximum(0,np.minimum(1,np.minimum(predicted,g.coarse_g)))
        g["unconstrained_end"]=np.minimum(1,np.minimum(g.fine_g1,g.fine_g2))
        groups.append(g)
    return pd.concat(groups,ignore_index=True)


def grouped_interval(values):
    group=values.groupby(level=["family","material"]).mean().to_numpy()
    rng=np.random.default_rng(480)
    indices=rng.integers(len(group),size=(10_000,len(group)))
    return np.quantile(group[indices].mean(axis=1),[.025,.975])


def main():
    root=Path("results")
    train=augment(pd.read_csv(root/"strain_exchange_train_2x.csv"))
    data=[]
    base=[name for name in FEATURES if name not in STRAIN_ONLY]+["additive_g"]
    full=base+sorted(STRAIN_ONLY)
    ablations=[
        ("without_strain_inputs",base,"fine_end"),
        ("all_inputs_constrained",full,"fine_end"),
        ("same_inputs_unconstrained",full,"unconstrained_end"),
    ]
    learners=[fit(train[cols].to_numpy(),train[target]) for _,cols,target in ablations]
    for div in (2,4):
        test=augment(pd.read_csv(root/f"strain_exchange_test_{div}x.csv"))
        for label,group in test.groupby(ID,sort=False):
            for (method,cols,_),predictor in zip(ablations,learners):
                prediction=predictor.predict(group[cols].to_numpy())
                selected=group.iloc[np.argmin(prediction)]
                data.append(dict(zip(ID,label),division=div,method=method,action=int(selected["index"]),
                                 final_ratio=selected.fine_end, regret_pp=100*(selected.fine_end-group.fine_end.min())))
    output=pd.DataFrame(data)
    output.to_csv(root/"strain_learning_ablation.csv",index=False)
    wide=output.pivot(index=[*ID,"division"],columns="method",values="final_ratio")
    for division,g in wide.groupby(level="division"):
        for reference in ("without_strain_inputs","same_inputs_unconstrained"):
            difference=100*(g[reference]-g.all_inputs_constrained)
            print(division,reference,"gain",round(difference.mean(),5),"CI",grouped_interval(difference),
                  "wins",(difference>.01).sum(),"losses",(difference<-.01).sum())
        print(g.mean().round(5).to_dict())

    for division in (2,4):
        values=pd.read_csv(root/f"strain_exchange_test_{division}x.csv")
        stats=pd.read_csv(root/f"strain_exchange_policy_{division}x.csv").query(
            'holdout=="new_load_and_mesh" and method in ["coarse_additive","fitted_two"]')
        paths=stats.merge(values,left_on=[*ID,"action"],right_on=[*ID,"index"],validate="many_to_one")
        for cap in (1.,1.005,1.01,1.05):
            retained=np.minimum(1,np.minimum(np.where(paths.fine_s1<=cap,paths.fine_g1,np.inf),
                                               np.where(paths.fine_s2<=cap,paths.fine_g2,np.inf)))
            p=paths.assign(ratio=retained).pivot(index=ID,columns="method",values="ratio")
            print(division,"cap",cap,"fitted minus additive in compliance reduction pp",
                  round(100*(p.coarse_additive-p.fitted_two).mean(),5))


if __name__ == "__main__":
    main()

