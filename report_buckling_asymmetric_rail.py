"""Quantify the value of case-specific first moves without any mirror assumption."""
import argparse
from pathlib import Path

import pandas as pd

from buckling_asymmetric_rail import TRIALS
from buckling_single_rail import ZERO, decode, encode
from buckling_single_rail_adaptive import FIRST, extends
from buckling_single_rail_policy import CAPS, merit, utility


def data(path,name,division=2):
    selected="_selected" if division==4 else ""
    mats=[pd.read_csv(path/f"buckling_asymmetric_rail_{division}x_{name}_load{k}{selected}.csv")
          for k in (0,1)]
    if division==2:
        assert (mats[0].state==mats[1].state).all() and len(mats[0])==233
    assert all(m.state.is_unique for m in mats)
    assert mats[0].hard_cells.nunique()==1 and mats[0].hard_cells.iloc[0]==mats[1].hard_cells.iloc[0]
    return [{decode(r.state):r for r in mat.itertuples(index=False)} for mat in mats]


def choices(rows,cap):
    b0,b1=rows
    def gain(b,s):
        return utility(b[s],cap)
    for s in FIRST:
        pools=[[ZERO]+[t for t in b if extends(s,t)] for b in rows]
        y0,y1=(max(pool,key=lambda t:(gain(b,t),merit(b[t],cap))) for b,pool in zip(rows,pools))
        c0,c1=gain(b0,y0),gain(b1,y1)
        yield dict(first=encode(s),response0=encode(y0),response1=encode(y1),
                   gain0=c0,gain1=c1,mean_gain=(c0+c1)/2.)


def main():
    args=argparse.ArgumentParser()
    args.add_argument("--division",type=int,choices=(2,4),default=2)
    run=args.parse_args()
    suffix="_4x_selected" if run.division==4 else ""
    path=Path("results")
    old=pd.read_csv(path/"buckling_single_rail_adaptive_policies.csv")
    fixed=old[old.policy.eq("fixed_from_training")].groupby("cap")["first"].first()
    metrics=[]
    for name in TRIALS:
        rows=data(path,name,run.division)
        for cap in CAPS:
            for record in choices(rows,cap):
                metrics.append(dict(case=name,cap=cap,**record))
    model=pd.DataFrame(metrics)
    model.to_csv(path/f"buckling_asymmetric_rail_first_values{suffix}.csv",index=False)
    summaries=[]
    for cap,test in model.groupby("cap"):
        view=test.pivot(index="case",columns="first",values="mean_gain")
        optimum=view.max(axis=1)
        col=view.mean().idxmax()
        transferred=fixed.loc[cap]
        print(cap,"oracle",optimum.round(5).to_dict(),
              "symmetric transfer", view[transferred].round(5).to_dict(),
              "best const",col,"avg",view[col].mean())
        for name in view.index:
            best_code=sorted(view.columns[view.loc[name]>=optimum.loc[name]-1e-5])
            summaries.append(dict(case=name,cap=cap,oracle_gain=optimum.loc[name],
                                  chosen_time_optimum=" ".join(best_code),
                                  best_constant_first=col,best_constant_gain=view.loc[name,col],
                                  transfer_first=transferred,transfer_gain=view.loc[name,transferred]))
    out=pd.DataFrame(summaries)
    out.to_csv(path/f"buckling_asymmetric_rail_bounds{suffix}.csv",index=False)
    print(out.groupby("cap")[["oracle_gain","best_constant_gain","transfer_gain"]].mean().round(6).to_string())
    print(out.to_string(index=False))


if __name__=="__main__":
    main()


