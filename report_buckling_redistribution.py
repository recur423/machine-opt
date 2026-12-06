"""Compare first and second material moves using resolved buckling modes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["material","division","offset"]
TOL = 1e-8


def normalize(raw):
    base = raw[raw.trial.eq("initial")][KEY + ["mode1","compliance","mode1_upper_share"]]
    base = base.rename(columns={"mode1":"reference_mode1","compliance":"reference_compliance",
                                "mode1_upper_share":"reference_share"})
    data = raw.merge(base,on=KEY,validate="many_to_one")
    data["lambda_ratio"] = data.mode1/data.reference_mode1
    data["compliance_ratio"] = data.compliance/data.reference_compliance
    return data


def best(d, cap):
    feasible = d[d.C <= cap+TOL]
    assert not feasible.empty
    return feasible.sort_values(["lam","C","trial"],ascending=[False,True,True]).iloc[0]


def main():
    path=Path("results")
    cli = argparse.ArgumentParser()
    cli.add_argument("--free-tips", action="store_true")
    cli.add_argument("--middle-stock", action="store_true")
    args = cli.parse_args()
    name = "free_tip_arms" if args.free_tips else "joined_arms"
    if args.middle_stock:
        name += "_middle_stock"
    raw=pd.read_csv(path/f"buckling_{name}.csv")
    d=normalize(raw)
    assert not d.duplicated(KEY+["trial"]).any()
    mirror=d.copy()
    mirror.offset=-mirror.offset
    mirror.trial=mirror.trial.str.replace("bottom","PLACEHOLDER",regex=False).str.replace(
        "top","bottom",regex=False
    ).str.replace("PLACEHOLDER","top",regex=False)
    # Only first moves and the symmetric initial design have trivial reflected names.
    left=d[~d.trial.str.contains("__")]
    right=mirror[~mirror.trial.str.contains("__")]
    symmetric=left.merge(right,on=KEY+["trial"],validate="one_to_one")
    assert len(symmetric)==len(left)
    np.testing.assert_allclose(symmetric.mode1_x,symmetric.mode1_y,rtol=5e-7)
    np.testing.assert_allclose(symmetric.compliance_x,symmetric.compliance_y,rtol=5e-7)
    labels=pd.concat((
        d.rename(columns={"lambda_ratio":"lam","compliance_ratio":"C"})[
            KEY+["trial","lam","C"]
        ].assign(load_goal=lambda q:q.offset.astype(str)).drop(columns="offset"),
        d.groupby(["material","division","trial"],as_index=False).agg(
            lam=("lambda_ratio","min"),C=("compliance_ratio","max")
        ).assign(load_goal="all_offsets"),
    ),ignore_index=True)
    records=[]
    for key,g in labels.groupby(["material","division","load_goal"]):
        is_two = g.trial.str.contains("__")
        for cap in (1.,1.02,1.05):
            one=best(g[~is_two],cap)
            follow=(g.trial.str.split("__").map(lambda path: one.trial in path) if one.trial!="initial"
                    else ~is_two)
            after_one=best(g[follow],cap)
            all_paths=best(g,cap)
            starts = g.set_index("trial")
            for _,r in g.iterrows():
                if "__" in r.trial:
                    a,b=r.trial.split("__")
                    candidate_score=starts.loc[a,"lam"]+starts.loc[b,"lam"]-1.
                    records.append(dict(material=key[0],division=key[1],load_goal=key[2],cap=cap,
                                        best_one=one.trial,best_one_lam=one.lam,greedy_end=after_one.trial,
                                        greedy_end_lam=after_one.lam,exhaustive_end=all_paths.trial,
                                        exhaustive_end_lam=all_paths.lam,trial=r.trial,
                                        trial_lambda_ratio=r.lam,trial_compliance_ratio=r.C,
                                        additive_lambda_ratio=candidate_score))
    out=pd.DataFrame(records)
    out.to_csv(path/f"buckling_{name}_decisions.csv",index=False)
    view=out[(out.division==4)&(out.cap==1.02)].drop_duplicates(
        ["material","division","load_goal"]
    )
    print(view[["material","load_goal","best_one_lam","greedy_end_lam","exhaustive_end_lam",
                "best_one","exhaustive_end"]].round(6).to_string(index=False))
    n2=d[d.division.eq(2)]
    n4=d[d.division.eq(4)]
    fine=n4.merge(n2,on=["material","offset","trial"],suffixes=("4","2"),validate="one_to_one")
    print("root 4x")
    print(n4[n4.trial.eq("initial")][["material","offset","mode1","mode2_over_1","mode1_upper_share"]].round(6).to_string(index=False))
    for source, frame in (("same geometry 4x",n4),("merged fine",fine)):
        print(source,len(frame))
    changed = (fine.mode1_upper_share4-fine.reference_share4)*(fine.mode1_upper_share2-fine.reference_share2)>0
    major = (fine.mode1_upper_share4-fine.reference_share4).abs()>.25
    majority_switch = ((fine.mode1_upper_share4>=.5)!=(fine.reference_share4>=.5)) & major
    print("signed mode share changes > .25 at 4x", major.sum(), "matching also on 2x",(changed&major).sum(),
          "majority switches",majority_switch.sum())
    print(fine.loc[majority_switch,["material","offset","trial","mode2_over_14","mode1_upper_share4",
                                    "reference_share4","mode1_upper_share2","reference_share2"]].head(12).to_string(index=False))


if __name__=="__main__":
    main()



