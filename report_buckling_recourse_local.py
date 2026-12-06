"""Fine-grid check and binary-swap error audit for local sensitivities."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_recourse_cohort import GROUPS, file
from buckling_single_rail import case_rows, decode
from credit_control import save_rows


ID=["case","scenario","state"]
KEY=["case","cap","scenario","policy"]
NAMES=[k for k,(c,_) in GROUPS.items() if c.split=="external"]


def fine_bank(path):
    tables=[pd.read_csv(file(path,name,4,j,"_frozen")) for name in NAMES for j in (0,1)]
    tables.extend(pd.read_csv(q) for label in ("postreveal","local")
                  for q in path.glob(f"buckling_recourse_cohort_4x_V*_load?_{label}.csv"))
    return pd.concat(tables,ignore_index=True).drop_duplicates(ID)


def extra(path,plans,known,names):
    request=plans[ID].drop_duplicates().merge(known[ID],on=ID,how="left",indicator=True)
    request=request[request["_merge"].eq("left_only")]
    print("Additional layouts",len(request),flush=True)
    if not names:
        print(request.groupby(["case","scenario"]).size().to_string(),flush=True)
    for name in names:
        case,other=GROUPS[name]
        for j,v in enumerate((case,replace(case,bias=other))):
            chosen=request[(request.case==name)&(request.scenario==j)].state
            if len(chosen):
                rows=[dict(r,scenario=j) for r in case_rows(v,4,map(decode,chosen))]
                save_rows(file(path,name,4,j,"_local"),rows)
                print(name,j,len(rows),flush=True)


def linear_audit(path):
    tests=[]
    cols=["scenario","state","critical_ratio","compliance_ratio"]
    for name in NAMES:
        proposals=pd.read_csv(path/f"buckling_recourse_local_actions_{name}.csv")
        bank=pd.concat([pd.read_csv(file(path,name,1,j)) for j in (0,1)])
        joined=proposals.merge(bank[cols+["depth"]],on=["scenario","state"],validate="many_to_one").merge(
            bank[cols].rename(columns={"state":"action"}),on=["scenario","action"],
            suffixes=("_before","_after"),validate="many_to_one"
        )
        truth=joined.critical_ratio_after-joined.critical_ratio_before
        estimate=np.minimum(joined.linear_lambda1,joined.linear_lambda2)-joined.critical_ratio_before
        comp=joined.compliance_ratio_after-joined.compliance_ratio_before
        rows=joined.assign(lambda_sign=(estimate>0)==(truth>0),c_sign=(joined.d_compliance>0)==(comp>0),
                           c_false_pass=(joined.linear_compliance<=1.05)&(joined.compliance_ratio_after>1.05))
        for depth,d in rows.groupby("depth"):
            tests.append(dict(case=name,depth=depth,count=len(d),lambda_sign=d.lambda_sign.sum(),
                              c_sign=d.c_sign.sum(),c_false_pass=d.c_false_pass.sum()))
    out=pd.DataFrame(tests)
    out.to_csv(path/"buckling_recourse_local_binary_error.csv",index=False)
    print(out.groupby("depth").sum(numeric_only=True).to_string())


def report(path,plans,known):
    a=plans.merge(known[ID+["critical_ratio","compliance_ratio"]],on=ID,validate="many_to_one")
    assert len(a)==len(plans) and a.groupby(KEY).state.nunique().eq(4).all()
    best=a[a.compliance_ratio<=a.cap+1e-9].sort_values("critical_ratio",ascending=False).groupby(
        KEY,sort=False
    ).head(1).assign(gain_4x=lambda z:z.critical_ratio-1)
    best.to_csv(path/"buckling_recourse_local_policy_4x.csv",index=False)
    base=pd.read_csv(path/"buckling_recourse_postreveal_4x.csv")
    comparators=("fitted_q","immediate","templates_3","greedy")
    combined=pd.concat([best,base[base.policy.isin(comparators)]],ignore_index=True)
    print(combined.groupby(["cap","policy"]).gain_4x.mean().round(6).to_string())
    p=combined[combined.cap.eq(1.05)].groupby(["case","policy"]).gain_4x.mean().unstack()
    print(p.round(6).to_string())
    linear_audit(path)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--stage",choices=("audit","inspect","verify","report"),required=True)
    cli.add_argument("--cases",default="")
    args=cli.parse_args()
    p=Path("results")
    if args.stage=="audit":
        linear_audit(p)
        return
    data=pd.read_csv(p/"buckling_recourse_local_policy_paths.csv")
    known=fine_bank(p)
    if args.stage=="report":
        report(p,data,known)
    else:
        extra(p,data,known,args.cases.split(",") if args.stage=="verify" else [])


if __name__=="__main__":
    main()

