"""Exploratory check of within-state action centering and mixed shortlists."""
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_budget_cohort import TEST
from buckling_budget_policy import geometry, route, train, WIDTHS
from buckling_recourse_cohort import GROUPS, file
from buckling_recourse_cohort_policy import rows
from buckling_recourse_postreveal import features
from buckling_single_rail import ZERO, children, encode
from buckling_single_rail_adaptive import FIRST
from buckling_single_rail_policy import CAPS, best, merit, utility


def mixed(bank,j,s,cap,width,model):
    chosen=[s]
    for depth in (1,2):
        options=list(children(chosen[-1]))
        x=features(bank,j,chosen[-1],options,cap)
        orders=[np.argsort(-model[depth,False,h].predict(x),kind="stable") for h in ("one","q")]
        long=[]
        for pair in zip(*orders):
            for index in pair:
                if index not in long:
                    long.append(index)
        chosen.append(max((options[i] for i in long[:width]),
                          key=lambda a:merit(bank.problem.coarse[j][a],cap)))
    return chosen


def main():
    root=Path("results")
    training=[geometry(root,c,b,True) for c,b in GROUPS.values() if c.split=="train"]
    base=train(training)
    centered=train(training,centered=True)
    results=[]
    for name,(c,b) in TEST.items():
        sample=geometry(root,c,b)
        first=FIRST[int(sample.problem.modal().argmax())]
        for j in (0,1):
            oracle=rows(file(root,name,2,j,"_budget"))
            for cap in CAPS:
                for k in WIDTHS:
                    values={
                        "mixed":mixed(sample,j,first,cap,k,base),
                        "centered_one":route(sample,j,first,cap,k,"one_probe",centered,None)[0],
                        "centered_q":route(sample,j,first,cap,k,"q_probe",centered,None)[0],
                    }
                    for method,path in values.items():
                        keep=best(oracle,[ZERO,*path],cap)
                        results.append(dict(case=name,scenario=j,cap=cap,width=k,policy=method,
                                            first=encode(first),state=encode(keep),
                                            gain_2x=utility(oracle[keep],cap)))
    d=pd.DataFrame(results)
    d.to_csv(root/"buckling_budget_centered_2x.csv",index=False)
    print(d.groupby(["cap","width","policy"]).gain_2x.mean().round(6).to_string())


if __name__=="__main__":
    main()

