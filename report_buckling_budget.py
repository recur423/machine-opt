"""Fine-grid acceptance and paired holdout contrasts for fixed query budgets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_budget_cohort import TEST
from buckling_budget_policy import KEY, WIDTHS
from buckling_recourse_cohort import file


ID=["case","scenario","state"]


def report_4x(path):
    estimates=pd.read_csv(path/"buckling_budget_frozen_paths.csv")
    counts=pd.read_csv(path/"buckling_budget_frozen_queries.csv")
    for row in counts.itertuples(index=False):
        if row.policy=="templates":
            assert row.coarse_queries==0
        else:
            assert row.coarse_queries==len(set(row.queried_states.split()))
            assert row.coarse_queries==(19 if row.policy=="greedy_all" else 1+2*row.width)
    fine=pd.concat([pd.read_csv(file(path,name,4,j,"_budget")) for name in TEST for j in (0,1)])
    merged=estimates.merge(fine[ID+["critical_ratio","compliance_ratio"]],
                           on=ID,validate="many_to_one",how="left")
    assert merged.critical_ratio.notna().all()
    assert merged.groupby(KEY).state.nunique().eq(4).all()
    keep=merged[merged.compliance_ratio<=merged.cap+1e-9].sort_values(
        ["critical_ratio","compliance_ratio"],ascending=[False,True]
    ).groupby(KEY,sort=False).head(1)
    result=keep.merge(counts,on=KEY,validate="one_to_one")
    result["accepted_gain"]=result.critical_ratio-1.
    assert len(result)==len(counts)
    result.to_csv(path/"buckling_budget_4x.csv",index=False)
    print("Fine unique",len(fine))
    print(result.groupby(["cap","width","policy"])[["accepted_gain","coarse_queries"]]
          .mean().round(6).to_string())
    return result


def inference(table,path):
    main=table[table.cap.eq(1.05)]
    groups=main.groupby(["case","width","policy"]).accepted_gain.mean().unstack("policy")
    rng=np.random.default_rng(1710)
    rows=[]
    for width in WIDTHS:
        p=groups.xs(width,level="width")
        for lhs,rhs in (("q_probe","one_probe"),("q_rescore","one_rescore"),("q_rescore","physical"),
                        ("q_rescore","projection"),("q_rescore","q_probe")):
            y=(p[lhs]-p[rhs]).to_numpy()
            samples=rng.choice(y,size=(16000,len(y)),replace=True).mean(axis=1)
            l,h=np.quantile(samples,[.025,.975])
            rows.append(dict(width=width,policy=lhs,reference=rhs,delta=y.mean(),interval_low=l,
                             interval_high=h,wins=sum(y>1e-6),losses=sum(y< -1e-6)))
        print("Width",width,p.round(6).to_string())
    result=pd.DataFrame(rows)
    result.to_csv(path/"buckling_budget_4x_contrasts.csv",index=False)
    print(result.round(6).to_string(index=False))


def report_8x(path):
    original=pd.read_csv(path/"buckling_budget_4x.csv")
    selected=pd.read_csv(path/"buckling_budget_8x_manifest.csv")
    orig=selected.merge(original,on=KEY+["state"],validate="one_to_one")
    raw=pd.concat([pd.read_csv(file(path,name,8,j,"_budget")) for name in TEST for j in (0,1)])
    fine=raw[ID+["critical_ratio","compliance_ratio"]].rename(
        columns={"critical_ratio":"critical_8x","compliance_ratio":"compliance_8x"})
    check=orig.merge(fine,on=ID,validate="many_to_one",how="left")
    assert len(check)==len(selected) and check.critical_8x.notna().all()
    check["gain_8x"]=np.where(check.compliance_8x<=check.cap+1e-9,
                             np.maximum(check.critical_8x-1.,0.),0.)
    check["back_to_initial"]=check.compliance_8x>check.cap+1e-9
    check.to_csv(path/"buckling_budget_8x.csv",index=False)
    print("Fine loops:",len(raw))
    print(check.groupby(["width","policy"]).agg(
        gain_4x=("accepted_gain","mean"),gain_8x=("gain_8x","mean"),
        fallback=("back_to_initial","sum")
    ).round(6).to_string())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--division",type=int,choices=(4,8),required=True)
    args=p.parse_args()
    path=Path("results")
    if args.division==4:
        inference(report_4x(path),path)
    else:
        report_8x(path)


if __name__=="__main__":
    main()

