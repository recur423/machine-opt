"""Independent 4x replay of candidate paths selected from 1x calculations."""
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_single_rail_policy import EPS


def main():
    path=Path("results")
    methods=pd.concat([pd.read_csv(path/f"buckling_single_rail_{name}.csv")
                       for name in ("policies","light_policies")],ignore_index=True)
    picks=pd.concat([pd.read_csv(path/f"buckling_single_rail_{name}_paths.csv")
                     for name in ("policy","light")],ignore_index=True)
    base_cols=["case","critical_ratio","compliance_ratio","state"]
    high=pd.concat([
        pd.read_csv(path/f"buckling_single_rail_4x_{c}_selected.csv")
        for c in methods.case.unique()
    ],ignore_index=True)
    low=pd.concat([
        pd.read_csv(path/f"buckling_single_rail_2x_{c}.csv")
        for c in methods.case.unique()
    ],ignore_index=True)
    joined=high.merge(low,on=["case","state"],suffixes=("4","2"),validate="one_to_one")
    assert len(joined)==len(high)
    assert (joined.spanning_arms4==joined.spanning_arms2).all()
    assert set(pd.MultiIndex.from_frame(picks[["case","state"]])) <= set(
        pd.MultiIndex.from_frame(high[["case","state"]])
    )
    merge=picks.merge(high[base_cols],on=["case","state"],validate="many_to_one")
    root=methods[["case","cap","policy"]].assign(state="s000000",critical_ratio=1.,
                                                 compliance_ratio=1.,selection_order=0)
    detail=pd.concat([merge,root],ignore_index=True)
    rows=detail[detail.compliance_ratio<=detail.cap+EPS].sort_values(
        ["critical_ratio","compliance_ratio"],ascending=[False,True]
    ).groupby(["case","cap","policy"],as_index=False,sort=False).head(1)
    out=rows.merge(methods[["case","cap","policy","coarse_evaluations","fine_evaluations"]],
                   on=["case","cap","policy"],validate="one_to_one")
    assert len(out)==len(methods)
    out.to_csv(path/"buckling_single_rail_replay_4x.csv",index=False)
    detail.to_csv(path/"buckling_single_rail_all_candidates_4x.csv",index=False)
    print("held-out response records",len(high),"mean ratio diffs",np.mean(abs(joined.critical_ratio4-joined.critical_ratio2)),
          np.mean(abs(joined.compliance_ratio4-joined.compliance_ratio2)))
    print(out.groupby(["cap","policy"])[["critical_ratio","compliance_ratio"]].mean().round(5).to_string())
    for cap,g in out.groupby("cap"):
        val=g.pivot(index="case",columns="policy",values="critical_ratio")
        df=val[["fitted_return","fitted_immediate","complete_rail","rail_pairs","beam_30",
                "light_return","light_immediate","inward_templates","truth"]]
        print(cap,df.round(6).to_string())
        print("multistep differences mean", (df.fitted_return-df.complete_rail).mean(),
              (df.fitted_return-df.fitted_immediate).mean())


if __name__=="__main__":
    main()


