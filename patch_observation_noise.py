"""Measure two-stage decisions under misidentification of the installed pad stiffness."""
from pathlib import Path

import numpy as np
import pandas as pd

from patch_recourse_policy import Case
from patch_uncertainty import key_order
from strain_exchange import ID


def choose(items):
    items=np.round(items,12)
    return int(np.lexsort((items[:,2],items[:,1],items[:,0]))[0])


def posterior(n,reliability):
    if np.isclose(reliability,1/n):
        return np.full((n,n),1/n)
    off=(1.-reliability)/(n-1)
    return np.full((n,n),off)+np.eye(n)*(reliability-off)


def expected(g,r,plan,belief):
    return np.array([(field[plan]*belief).sum(axis=1).mean() for field in key_order(g,r)])


def solve(g,r,case,belief):
    per_scenario=np.stack(key_order(g,r),axis=-1)
    expected_per_observation=np.einsum("esf,os->eof",per_scenario,belief)
    best=[]
    for options in case.blocks:
        best.append([options[choose(expected_per_observation[options,j,:])] for j in range(case.n)])
    plans=np.asarray(best)
    v=np.stack([expected(g,r,plan,belief) for plan in plans])
    return plans[choose(v)]


def main():
    root=Path("results")
    raw=pd.read_csv(root/"patch_uncertainty_external_2x_pads.csv")
    frozen=pd.read_csv(root/"patch_recourse_decisions_2x_pads_two.csv").set_index(ID).sort_index()
    rows=[]
    for label,g in raw.groupby(ID,sort=False):
        case=Case(g,exactly_two=True)
        bank=frozen.loc[label]
        pair={item:i for i,item in enumerate(case.index)}
        old=case.action_paths(None)
        learned=bank[bank.method.eq("fitted_recourse")].sort_values("scenario")
        frozen_plan=np.asarray([pair[a,b] for a,b in zip(learned["first"],learned.second)])
        for rate in (1.,.95,.85,.70,1/3):
            belief=posterior(case.n,rate)
            plans={
                "precommitted_fine":old["fine_shared"],
                "perfect_info_rule_fine":old["fine_adaptive"],
                "replanned_for_noise_fine":solve(case.g,case.r,case,belief),
                "replanned_for_noise_coarse":solve(case.cg,case.cr,case,belief),
                "frozen_fitted_rule":frozen_plan,
            }
            exact=expected(case.g,case.r,plans["replanned_for_noise_fine"],belief)
            if rate==1 or np.isclose(rate,1/case.n):
                ref=old["fine_adaptive"] if rate==1 else old["fine_shared"]
                np.testing.assert_allclose(exact,expected(case.g,case.r,ref,belief),rtol=1e-10,atol=1e-12)
            for key,policy in plans.items():
                failure,excess,cost=expected(case.g,case.r,policy,belief)
                rows.append(dict(zip(ID,label),method=key,classification_accuracy=rate,
                                 failure_probability=failure,mean_excess=excess,mean_compliance=cost,
                                 distinct_second=len(set(policy))))
    output=pd.DataFrame(rows)
    output.to_csv(root/"patch_recourse_observation_noise_2x_pads.csv",index=False)
    print(output.groupby(["classification_accuracy","method"])[
        ["failure_probability","mean_excess","mean_compliance"]].mean().round(5).to_string())


if __name__=="__main__":
    main()

