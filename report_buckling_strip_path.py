"""Measure real exploratory gaps between greedy and full finite-element path decisions."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


ORIGIN = (0,0)
CAP = 1.02


def bits(state):
    return state[0].bit_count()+state[1].bit_count()


def following(state):
    for j,k in product((0,1),range(3)):
        if not state[j]&(1<<k):
            s=list(state)
            s[j] |= 1<<k
            yield tuple(s)


def scores(frame):
    table=frame.set_index(["a","b"])
    assert not table.index.duplicated().any() and ORIGIN in table.index
    ref=table.loc[ORIGIN]
    return {key:(row.mode1/ref.mode1,row.compliance/ref.compliance) for key,row in table.iterrows()}


def history(table):
    greedy=[ORIGIN]
    while bits(greedy[-1])<6:
        target=max(following(greedy[-1]),key=lambda s:(table[s][1]<=CAP,table[s][0],-table[s][1]))
        greedy.append(target)
    physical=[ORIGIN]
    # Fill a complete strip within the arm containing the dominant displacement first.
    # For the equal reference case this starts with the lower arm.
    for state in ((1,0),(3,0),(7,0),(7,1),(7,3),(7,7)):
        physical.append(state)
    return greedy,physical


def paths(table):
    reachable={ORIGIN:1.}
    trail={ORIGIN:()}
    for state in sorted(table,key=lambda s:(bits(s),s)):
        for nxt in following(state):
            critical=table[nxt][0]
            lower_value=min(reachable.get(state,-np.inf),critical)
            if lower_value>reachable.get(nxt,-np.inf):
                reachable[nxt]=lower_value
                trail[nxt]=(*trail[state],nxt)
    return reachable,trail


def best(table, states):
    eligible=[s for s in states if table[s][1] <= CAP]
    return max(eligible,key=lambda s:(table[s][0],-table[s][1]))


def main():
    p=Path("results")
    coarse=pd.read_csv(p/"buckling_reinforcement_paths_2x_Shore95.csv")
    fine=pd.read_csv(p/"buckling_reinforcement_paths_4x_Shore95.csv")
    records=[]
    for linked,rows in coarse.groupby("mid_link"):
        table=scores(rows)
        assert len(table)==64
        assert rows.hard_fraction.nunique()==1
        greedy,physical=history(table)
        allowance,route=paths(table)
        for k in range(7):
            references={name:best(table, options) for name,options in (
                ("myopic_retained",greedy[:k+1]),("continuous_strip_first",physical[:k+1]),
                ("enumerated", [s for s in table if bits(s)<=k])
            )}
            for label,state in references.items():
                records.append(dict(division=2,mid_link=linked,budget=k,policy=label,
                                    a=state[0],b=state[1],lam=table[state][0],compliance=table[state][1],
                                    best_path_min_lam=allowance[state],route=str(route[state])))
        print(linked, "2x completed", table[(7,7)], "complete path maximin",allowance[(7,7)])
    results=pd.DataFrame(records)
    results.to_csv(p/"buckling_reinforcement_path_budget.csv",index=False)
    print(results[results.policy.ne("continuous_strip_first")][
          ["mid_link","budget","policy","a","b","lam","compliance","best_path_min_lam"]].round(5).to_string(index=False))
    for (linked,bias),rows in fine.groupby(["mid_link","offset"]):
        table=scores(rows)
        stage=[(0,0),(1,0),(3,0),(7,0),(7,7)]
        print(linked,bias,"4x strip controls",np.round([table[s] for s in stage],6))


if __name__=="__main__":
    main()

