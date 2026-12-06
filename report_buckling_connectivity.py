"""Audit stiffness and modal improvement along fixed-volume hard-strip paths."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label

from buckling_strip_path import ARM, design, geometry
from report_buckling_strip_path import CAP, ORIGIN, best, bits, following, history, paths, scores


def minimum_barrier(table):
    scores_ = {ORIGIN:1.}
    order = sorted(table,key=lambda s:(bits(s),s))
    for old in order:
        for new in following(old):
            new_cost=max(scores_[old],table[new][1])
            scores_[new]=min(scores_.get(new,np.inf),new_cost)
    return scores_


def spanning_count(link,state):
    z=design(geometry(link),state)
    count=0
    for strip in (z[:ARM],z[-ARM:]):
        lab,_ = label(strip)
        common=set(lab[:,0]) & set(lab[:,-1])
        count += bool(common-{0})
    return count


def main():
    path=Path("results")
    aud,exp=[],[]
    for material,division in product(("Shore70","Shore95"),(2,4)):
        suffix="_full" if division==4 else ""
        data=pd.read_csv(path/f"buckling_reinforcement_paths_{division}x_{material}{suffix}.csv")
        for link,group in data.groupby("mid_link"):
            table=scores(group)
            assert len(table)==64 and group.hard_fraction.nunique()==1
            greedy,physical=history(table)
            bottleneck,route=paths(table)
            barrier=minimum_barrier(table)
            for state,(lam,c) in table.items():
                aud.append(dict(material=material,division=division,mid_link=link,
                                a=state[0],b=state[1],lambda_ratio=lam,compliance_ratio=c,
                                min_compliance_barrier=barrier[state],
                                path_maximin_lambda=bottleneck[state],
                                spanning_hard_arms=spanning_count(link,state)))
            for budget in range(7):
                considered=[s for s in table if bits(s)<=budget]
                choices={
                    "myopic":best(table,greedy[:budget+1]),
                    "complete_arm":best(table,physical[:budget+1]),
                    "oracle":best(table,considered),
                    "oracle_every_step_feasible":best(table,[s for s in considered if barrier[s]<=CAP]),
                }
                for name,state in choices.items():
                    lam,c=table[state]
                    exp.append(dict(material=material,division=division,mid_link=link,
                                    budget=budget,policy=name,a=state[0],b=state[1],
                                    lambda_ratio=lam,compliance_ratio=c,
                                    min_compliance_barrier=barrier[state],
                                    path_maximin_lambda=bottleneck[state],route=str(route[state])))
    audit=pd.DataFrame(aud)
    outcomes=pd.DataFrame(exp)
    audit.to_csv(path/"buckling_reinforcement_connectivity.csv",index=False)
    outcomes.to_csv(path/"buckling_reinforcement_budgets_all.csv",index=False)
    print(outcomes.query("division == 4 and budget in [3,6]").to_string(index=False))
    print("Single-action compliance ratio by case:")
    for (material,link),rows in audit.query("division == 4").groupby(["material","mid_link"]):
        samples=rows[[bits((a,b))==1 for a,b in zip(rows.a,rows.b)]]
        print(material,link,samples.compliance_ratio.min(),samples.compliance_ratio.max())
    print(audit.query("division == 4").groupby(["material","mid_link","spanning_hard_arms"])
          .compliance_ratio.agg(["size","min","max"]).round(5).to_string())


if __name__=="__main__":
    main()

