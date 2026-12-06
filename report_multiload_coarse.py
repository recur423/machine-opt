"""Summarize coarse-only policy outcomes and audit the size of material exchanges."""
from pathlib import Path

import numpy as np
import pandas as pd

from multiload_coarse_policy import ID


BASELINES = ("coarse_greedy","coarse_additive","coarse_rollout","fitted_one","fine_immediate")


def report(root, tag):
    base = pd.read_csv(root/f"multiload_coarse_test_{tag}.csv")
    policies = pd.read_csv(root/f"multiload_coarse_policy_{tag}.csv")
    assert len(base.groupby(ID))==24
    assert len(policies)==24*3*7
    for step in (1,2):
        for phase in ("soft","hard"):
            base[f"step{step}_{phase}_count"] = base[f"step{step}_{phase}"].fillna("").str.split().str.len()
        assert base[f"step{step}_soft_count"].eq(base[f"step{step}_hard_count"]).all()
        if tag.endswith("size2"):
            assert base[f"step{step}_hard_count"].eq(2).all()
    base["changed_hard_total"] = base.step1_hard_count+base.step2_hard_count
    base["fine_now"] = np.maximum(base.c1_fine_a/base.c0_fine_a,base.c1_fine_b/base.c0_fine_b)
    idx = base.groupby(ID,sort=False).fine_now.idxmin()
    exact = base.loc[idx].set_index(ID).fine_two
    joined = policies.merge(base,on=[*ID,"action"],validate="many_to_one")
    np.testing.assert_allclose(joined.final_ratio,joined.fine_two,rtol=1e-12)
    np.testing.assert_allclose(base.fine_two,np.minimum(np.minimum(1.,base.fine_now),
         np.maximum(base.c2_fine_a/base.c0_fine_a,base.c2_fine_b/base.c0_fine_b)),rtol=1e-12)
    rows=[]
    for key,g in joined.groupby("restriction",sort=False):
        c = g.pivot(index=ID,columns="method",values="final_ratio")
        c["fine_immediate"]=exact
        budget = g.pivot(index=ID,columns="method",values="changed_hard_total")
        for method in BASELINES:
            improvements = 100*(c[method]-c.fitted_two)
            group_means = improvements.groupby(level=["family","material"]).mean().to_numpy()
            rng=np.random.default_rng(2155)
            sample=rng.integers(len(group_means),size=(10000,len(group_means)))
            bounds=np.quantile(group_means[sample].mean(axis=1),[.025,.975])
            rows.append(dict(experiment=tag,restriction=key,baseline=method,starts=len(c),
                             mean_pp=improvements.mean(),low_pp=bounds[0],high_pp=bounds[1],
                             wins=(improvements>.01).sum(),losses=(improvements<-.01).sum(),
                             matched_budget=(budget[method]==budget.fitted_two).sum() if method in budget else len(c) if tag.endswith("size2") else np.nan,
                             learned_mean_changed=budget.fitted_two.mean(),
                             baseline_mean_changed=budget[method].mean() if method in budget else 4 if tag.endswith("size2") else np.nan))
    print(tag,"unique candidate branches",len(base),"direct validation max error",
          base.max_relative_fine_error.max())
    return pd.DataFrame(rows)


def main():
    root=Path("results")
    configurations=["2x","4x","4x_size2"]
    result=pd.concat([report(root,tag) for tag in configurations],ignore_index=True)
    result.to_csv(root/"multiload_coarse_comparisons.csv",index=False)
    cols=["experiment","restriction","baseline","mean_pp","low_pp","high_pp","wins","losses","matched_budget"]
    print(result[result.baseline.isin(("coarse_additive","coarse_rollout","fitted_one"))][cols]
          .round(4).to_string(index=False))


if __name__=="__main__":
    main()

