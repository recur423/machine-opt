"""Reanalyze frozen load-revealed paths before applying placement constraints."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_single_rail import CASES, ZERO, case_rows, decode


def main():
    p=Path("results")
    decisions=pd.read_csv(p/"buckling_single_rail_adaptive_policies.csv")
    paths=pd.read_csv(p/"buckling_single_rail_adaptive_paths.csv")
    known=set(paths.case)
    curves=list(p.glob("buckling_single_rail_4x_E*_selected.csv")) + list(
        p.glob("buckling_single_rail_4x_E*_adaptive.csv")
    )
    high=pd.concat([pd.read_csv(f) for f in curves],ignore_index=True)
    high=high[high.case.isin(known)].drop_duplicates(["case","state"])
    data=paths.merge(high[["case","state","critical_ratio","compliance_ratio"]],
                     left_on=["case","simulation_state"],right_on=["case","state"],
                     validate="many_to_one",how="left")
    assert data.critical_ratio.notna().all()
    root=data[["case","cap","policy","reveal"]].drop_duplicates().assign(
        physical_state="s000000",simulation_state="s000000",state="s000000",critical_ratio=1.,
        compliance_ratio=1.
    )
    data=pd.concat([data,root],ignore_index=True)
    viable=data[data.compliance_ratio<=data.cap+1e-9]
    key=["case","cap","policy","reveal"]
    keep=viable.sort_values(["critical_ratio","compliance_ratio"],ascending=[False,True]).groupby(
        key,as_index=False,sort=False
    ).head(1)
    assert len(keep)==2*len(decisions)
    for name,g in keep[keep.cap.eq(1.10)&keep.policy.eq("light_return")&keep.reveal.eq(1)].groupby("case"):
        old=g.iloc[0]
        mirrored=replace(CASES[name],bias=-CASES[name].bias)
        check=list(case_rows(mirrored,4,[ZERO,decode(old.physical_state)]))[-1]
        np.testing.assert_allclose((check["critical_ratio"],check["compliance_ratio"]),
                                   (old.critical_ratio,old.compliance_ratio),rtol=1e-6,atol=1e-8)
    keep.to_csv(p/"buckling_single_rail_adaptive_replay_4x_states.csv",index=False)
    group=["case","cap","policy"]
    expected=keep.groupby(group,as_index=False).agg(improvement=("critical_ratio",lambda r:r.mean()-1),
                    compliance=("compliance_ratio","mean"))
    expected=expected.merge(decisions,on=group,validate="one_to_one")
    expected.to_csv(p/"buckling_single_rail_adaptive_replay_4x.csv",index=False)
    print("distinct finite element records",len(high))
    print(expected.groupby(["cap","policy"])[["improvement","compliance","coarse_before","total_coarse"]]
          .mean().round(5).to_string())
    for cap,test in expected.groupby("cap"):
        q=test.pivot(index="case",columns="policy",values="improvement")
        cols=["light_return","link_first","fixed_from_training","nearest_training",
              "mixed_templates_12","coarse_templates"]
        print(cap,q[cols].round(5).to_string())


if __name__=="__main__":
    main()

