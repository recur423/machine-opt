"""Fine-grid evaluation of the frozen independent recourse cohort."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_recourse_cohort import GROUPS, file


PRIMARY = 1.05


def errors(path, names):
    table=[]
    for name in names:
        direct=pd.concat([pd.read_csv(file(path,name,1,j)) for j in (0,1)],ignore_index=True)
        for suffix in ("","_enriched"):
            p=pd.read_csv(path/f"buckling_recourse_projection_{name}{suffix}.csv")
            paired=direct.merge(p,on=["case","scenario","state"],suffixes=("_fe","_rom"),validate="one_to_one")
            assert len(paired)==466
            assert (paired.compliance_rom<=paired.compliance_fe+1e-7*paired.compliance_fe).all()
            for d,q in paired.groupby("depth"):
                table.append(dict(case=name,projector=suffix.removeprefix("_") or "root",
                                  depth=d,records=len(q),
                                  mae_lam=abs(q.critical_ratio_rom-q.critical_ratio_fe).mean(),
                                  mean_compliance_shortfall=(q.compliance_ratio_fe-q.compliance_ratio_rom).mean(),
                                  false_pass=sum((q.compliance_ratio_rom<=PRIMARY)&(q.compliance_ratio_fe>PRIMARY))))
    return pd.DataFrame(table)


def main():
    p=Path("results")
    parser=argparse.ArgumentParser()
    parser.add_argument("--projection-only",action="store_true")
    args=parser.parse_args()
    names=[name for name,(case,_) in GROUPS.items() if case.split=="external"]
    probe=errors(p,names)
    probe.to_csv(p/"buckling_recourse_projection_error.csv",index=False)
    print("Projection errors:")
    print(probe.groupby(["projector","depth"]).agg(
        mae_lam=("mae_lam","mean"),under_C=("mean_compliance_shortfall","mean"),
        false_pass=("false_pass","sum"),records=("records","sum")).round(5).to_string())
    if args.projection_only:
        return
    low=pd.read_csv(p/"buckling_recourse_cohort_predicted.csv")
    planned=pd.read_csv(p/"buckling_recourse_cohort_paths.csv")
    high=pd.concat([pd.read_csv(file(p,name,4,j,"_frozen"))
                    for name in names for j in (0,1)],ignore_index=True)
    identities=["case","scenario","state"]
    data=planned.merge(high[identities+["critical_ratio","compliance_ratio"]],
                       on=identities,how="left",validate="many_to_one")
    assert data.critical_ratio.notna().all()
    key=["case","cap","policy","scenario"]
    exact=data[data.compliance_ratio<=data.cap+1e-9].sort_values(
        ["critical_ratio","compliance_ratio"],ascending=[False,True]
    ).groupby(key,sort=False).head(1)
    assert len(exact)==2*len(low)
    exact=exact.assign(gain_4x=exact.critical_ratio-1.)
    exact.to_csv(p/"buckling_recourse_cohort_4x_states.csv",index=False)
    by_case=exact.groupby(key[:3],as_index=False).agg(gain_4x=("gain_4x","mean"),
                  compliance_4x=("compliance_ratio","mean"),nontrivial=("state",lambda x:(x!="s000000").sum()))
    out=by_case.merge(low,on=key[:3],validate="one_to_one")
    out.to_csv(p/"buckling_recourse_cohort_4x.csv",index=False)
    print("Recomputed distinct layouts",len(high))
    print(out.groupby(["cap","policy"])[["gain_4x","compliance_4x","total_candidate_fe","static_before"]]
          .mean().round(5).to_string())
    values=out[out.cap.eq(PRIMARY)].pivot(index="case",columns="policy",values="gain_4x")
    print(values[["root_return","projection_residual","enriched_residual","root_immediate","modal_rule",
                  "modal_projection","enriched_projection","template_12","conditional_truth"]]
          .round(5).to_string())
    rng=np.random.default_rng(15571)
    contrasts=[]
    for policy in ("root_return","projection_return","projection_residual","enriched_residual"):
        for reference in ("root_immediate","fixed_training","modal_rule","modal_projection",
                          "enriched_projection","template_12"):
            diff=values[policy]-values[reference]
            series=diff.groupby([GROUPS[name][0].length for name in diff.index])
            means=series.mean().to_numpy()
            sizes=series.size().to_numpy()
            picks=rng.integers(0,len(means),size=(12000,len(means)))
            draw=(means[picks]*sizes[picks]).sum(axis=1)/sizes[picks].sum(axis=1)
            lo,hi=np.quantile(draw,[.025,.975])
            contrasts.append(dict(cap=PRIMARY,policy=policy,reference=reference,average=diff.mean(),
                                  interval_low=lo,interval_high=hi,wins=int((diff>1e-6).sum()),
                                  losses=int((diff< -1e-6).sum())))
    pd.DataFrame(contrasts).to_csv(p/"buckling_recourse_cohort_paired_4x.csv",index=False)


if __name__=="__main__":
    main()

