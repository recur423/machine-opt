"""Validate frozen post-reveal paths with identical fine-grid candidate counts."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_recourse_cohort import GROUPS, file
from buckling_single_rail import case_rows, decode
from credit_control import save_rows


IDENTITIES=["case","scenario","state"]
COST={"templates_3":0,"projection_3":0,"enriched_3":0,"coarse_exhaustive":51,
      "greedy":18,"immediate":2,"fitted_q":2}
TEST=[name for name,(case,_) in GROUPS.items() if case.split=="external"]


def baseline(path):
    return pd.concat([pd.read_csv(file(path,name,4,j,"_frozen")) for name in TEST
                     for j in (0,1)],ignore_index=True)


def verify(path,plans,names):
    requests=plans[IDENTITIES].drop_duplicates()
    used=baseline(path)
    missing=requests.merge(used[IDENTITIES],on=IDENTITIES,how="left",indicator=True)
    missing=missing[missing["_merge"].eq("left_only")]
    if not names:
        print("Requested",len(requests),"new",len(missing),flush=True)
        print(missing.groupby(["case","scenario"]).size().to_string(),flush=True)
        return
    for name in names:
        case,other=GROUPS[name]
        for j,c in enumerate((case,replace(case,bias=other))):
            variant=missing[(missing.case==name)&(missing.scenario==j)]
            if variant.empty:
                continue
            residual=[dict(r,scenario=j) for r in case_rows(c,4,map(decode,variant.state))]
            save_rows(file(path,name,4,j,"_postreveal"),residual)
            print(name,j,len(residual),flush=True)


def report(path,plans):
    original=pd.read_csv(path/"buckling_recourse_postreveal_2x.csv")
    new=list(path.glob("buckling_recourse_cohort_4x_V*_load?_postreveal.csv"))
    fine=pd.concat([baseline(path),*map(pd.read_csv,new)],ignore_index=True)
    duplicate=fine[fine.duplicated(IDENTITIES,False)]
    for _,g in duplicate.groupby(IDENTITIES):
        np.testing.assert_allclose(g[["critical_ratio","compliance_ratio"]].to_numpy(),
                                  np.broadcast_to(g[["critical_ratio","compliance_ratio"]].iloc[0],
                                                  (len(g),2)),rtol=1e-8)
    fine=fine.drop_duplicates(IDENTITIES)
    query=plans.merge(fine[IDENTITIES+["critical_ratio","compliance_ratio"]],
                      on=IDENTITIES,how="left",validate="many_to_one")
    assert query.critical_ratio.notna().all()
    key=["case","cap","scenario","policy"]
    assert query.groupby(key).state.nunique().eq(4).all()
    accepted=query[query.compliance_ratio<=query.cap+1e-9].sort_values(
        ["critical_ratio","compliance_ratio"],ascending=[False,True]
    ).groupby(key,sort=False).head(1)
    a=accepted.rename(columns={"state":"state_4x"}).merge(original,on=key,validate="one_to_one")
    a["gain_4x"]=a.critical_ratio-1
    a["verified_candidates"]=3
    a["post_reveal_queries"]=a.policy.map(COST)
    assert len(a)==8*2*3*len(COST)
    a.to_csv(path/"buckling_recourse_postreveal_4x.csv",index=False)
    summary=a.groupby(["cap","policy"])[["gain_4x","gain_2x","post_reveal_queries","verified_candidates",
                                       "extra_static_before"]].mean()
    print(summary.round(5).to_string())
    check=a[a.cap.eq(1.05)].groupby(["case","policy"]).gain_4x.mean().unstack()
    print(check.round(6).to_string())
    rng=np.random.default_rng(67)
    comparison=[]
    for other in sorted(set(check.columns)-{"fitted_q"}):
        delta=check.fitted_q-check[other]
        groups=delta.groupby([GROUPS[name][0].length for name in delta.index])
        value=groups.sum().to_numpy()
        n=groups.size().to_numpy()
        choose=rng.integers(0,len(n),size=(12000,len(n)))
        samples=value[choose].sum(axis=1)/n[choose].sum(axis=1)
        lo,hi=np.quantile(samples,[.025,.975])
        comparison.append(dict(reference=other,mean_difference=delta.mean(),interval_low=lo,
                               interval_high=hi,wins=(delta>1e-6).sum(),losses=(delta< -1e-6).sum()))
    pd.DataFrame(comparison).to_csv(path/"buckling_recourse_postreveal_paired_4x.csv",index=False)
    print(pd.DataFrame(comparison).round(6).to_string(index=False))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=("inspect","verify","report"),required=True)
    p.add_argument("--cases",default="")
    args=p.parse_args()
    root=Path("results")
    plans=pd.read_csv(root/"buckling_recourse_postreveal_paths.csv")
    if args.stage=="report":
        report(root,plans)
    else:
        verify(root,plans,args.cases.split(",") if args.stage=="verify" else [])


if __name__=="__main__":
    main()

