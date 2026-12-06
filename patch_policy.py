"""Compare frozen action-value policies for a fixed soft region and adjoint candidate pool."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from compare_strain_search import compare_cached
from strain_ablation import grouped_interval
from strain_exchange import FEATURES, ID, CAP, FEASIBILITY_TOL
from strain_policy import benchmark, tolerance_stats


LINEAR=["linear_c_a","linear_c_b","linear_s_a","linear_s_b"]


def validate(raw):
    assert not raw.duplicated([*ID,"index"]).any()
    assert raw.derivative_error.max()<2e-5
    np.testing.assert_allclose(
        raw.fine_s2, np.maximum(raw.fine_s2_a/raw.s0_a,raw.fine_s2_b/raw.s0_b), rtol=5e-13
    )
    for (_,g) in raw.groupby(ID,sort=False):
        mask=set(g.protected_cells.iloc[0].split())
        assert len(mask)==9 and g.protected_cells.nunique()==1
        for step in ("step1","step2"):
            for phase in ("hard","soft"):
                for sites in g[f"{step}_{phase}"]:
                    entries=set(sites.split())
                    assert len(entries)==2 and not entries&mask


def finite_change_check(raw):
    results=[]
    for key,g in raw.groupby(ID,sort=False):
        p=g[["linear_s_a","linear_s_b"]].to_numpy()
        c=g[["coarse_s_a","coarse_s_b"]].to_numpy()
        f=g[["fine_s1_a","fine_s1_b"]].to_numpy()/g[["s0_a","s0_b"]].to_numpy()
        for i in (0,1):
            near=lambda r: np.where(abs(r-1)<1e-4,0,np.sign(r-1))
            near_p,near_c,near_f=near(p[:,i]),near(c[:,i]),near(f[:,i])
            results.append(dict(zip(ID,key),load=i,candidates=len(g),
                                adjoint_sign_disagreements=(near_p!=near_c).sum(),
                                coarse_fine_sign_disagreements=(near_c!=near_f).sum(),
                                tangent_coarse_spearman=spearmanr(p[:,i],c[:,i]).statistic,
                                coarse_fine_spearman=spearmanr(c[:,i],f[:,i]).statistic,
                                new_actions=int(g.hotspot_extra.sum())))
    return pd.DataFrame(results)


def evaluate(root,train,group,division,pilot):
    token=f"{division}x"+("_pilot" if pilot else "")
    raw=pd.read_csv(root/f"strain_exchange_{group}_{token}_fixedpatch_adjoint.csv")
    validate(raw)
    branch=finite_change_check(raw)
    base=benchmark(train,raw,division)
    with_grad=benchmark(train,raw,division,[*FEATURES,*LINEAR])
    base["policy_input"]="finite_responses"
    with_grad["policy_input"]="finite_responses_and_derivatives"
    policies=pd.concat([base,with_grad],ignore_index=True)
    prefix=f"fixed_patch_{group}_{token}"
    policies.to_csv(root/f"{prefix}_policy.csv",index=False)
    feasibility=tolerance_stats(raw)
    feasibility.to_csv(root/f"{prefix}_feasibility.csv",index=False)
    branch.to_csv(root/f"{prefix}_tangent_fidelity.csv",index=False)
    costs=pd.DataFrame(compare_cached(raw,with_grad))
    costs.to_csv(root/f"{prefix}_search_budgets.csv",index=False)
    print(group,token,"rows",len(raw),"max derivative error",raw.derivative_error.max())
    print("fidelity",
          branch[["candidates","adjoint_sign_disagreements","coarse_fine_sign_disagreements"]].sum().to_dict())
    results=policies.query('holdout=="new_load_and_mesh"')
    out=results.groupby(["policy_input","method"]).agg(
        gain=("improvement_pp","mean"),regret=("regret_pp","mean"),count=("family","size"))
    print(out.round(4).to_string())
    g=costs.pivot(index=ID,columns="method",values="final_ratio")
    for reference in ("additive_top1","additive_top2","load_diversity6","full_search"):
        difference=100*(g[reference]-g.fitted_two)
        print(reference,round(difference.mean(),5),grouped_interval(difference),
              (difference>.01).sum(),(difference<-.01).sum())
    if not pilot:
        assert len(g)==24
    return policies


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("group",choices=("test","external"))
    arg.add_argument("--division",type=int,default=2)
    arg.add_argument("--pilot",action="store_true")
    args=arg.parse_args()
    root=Path("results")
    train=pd.read_csv(root/"strain_exchange_train_2x_fixedpatch_adjoint.csv")
    validate(train)
    evaluate(root,train,args.group,args.division,args.pilot)


if __name__=="__main__":
    main()

