"""Check the frozen 4x winners at the 8x displacement and buckling resolution."""
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p=Path("results")
    base=pd.read_csv(p/"buckling_recourse_postreveal_4x.csv")
    keep=base[base.cap.eq(1.05)&base.policy.isin(("fitted_q","immediate","templates_3","greedy"))]
    fine=pd.concat([pd.read_csv(x) for x in p.glob("buckling_recourse_cohort_8x_V*_load?_frozen.csv")])
    cols=["case","scenario","state","critical_ratio","compliance_ratio"]
    outcomes=fine[cols].rename(columns={"state":"state_4x","critical_ratio":"critical_ratio_8x",
                                       "compliance_ratio":"compliance_ratio_8x"})
    check=keep.merge(outcomes,on=["case","scenario","state_4x"],how="left",validate="many_to_one")
    assert len(check)==64 and not check.critical_ratio_8x.isna().any()
    valid=check.compliance_ratio_8x<=1.05+1e-9
    check["changed_feasibility"]=~valid
    check["gain_8x"]=np.where(valid,np.maximum(0.,check.critical_ratio_8x-1),0.)
    check.to_csv(p/"buckling_recourse_postreveal_8x.csv",index=False)
    print("records",len(fine),"unique",len(fine.drop_duplicates(cols[:3])))
    print(check.groupby("policy")[["gain_4x","gain_8x","changed_feasibility"]].agg(
          {"gain_4x":"mean","gain_8x":"mean","changed_feasibility":"sum"}).round(6).to_string())
    print(check.groupby(["case","policy"]).gain_8x.mean().unstack().round(5).to_string())


if __name__=="__main__":
    main()


