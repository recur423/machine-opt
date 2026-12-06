"""Locate losses from shortlisting, reranking, and the final material choice."""
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_budget_cohort import TEST
from buckling_budget_policy import KEY
from buckling_recourse_cohort import file
from buckling_single_rail import ZERO, decode, children, level
from buckling_single_rail_policy import utility


def diagnose(plans,probes,bank):
    keyed={key:subset for key,subset in plans.groupby(KEY)}
    data=[]
    for entry in probes.itertuples(index=False):
        if entry.policy=="templates":
            continue
        match=tuple(getattr(entry,k) for k in KEY)
        trace=keyed[match].sort_values("stage").state.map(decode).tolist()
        assert list(map(level,trace))==[0,1,2,3] and trace[0]==ZERO
        truth=bank[entry.case,entry.scenario]
        first,selected,final=trace[1:]
        def gain(s):
            return utility(truth[s],entry.cap)
        def attainable(s):
            return max(gain(t) for t in [first,s,*children(s)])
        choices=list(children(first))
        actual=max(map(attainable,choices))
        visited=list(map(decode,entry.queried_states.split()))
        shortlist=[s for s in visited if level(s)==2]
        shortlisted=max(map(attainable,shortlist))
        retained=attainable(selected)
        observed=max(gain(t) for t in trace)
        losses=np.array([actual-shortlisted,shortlisted-retained,retained-observed])
        assert losses.min()>=-1e-12 and abs(losses.sum()-(actual-observed))<1e-12
        data.append(dict(zip(KEY,match),oracle=actual,observed=observed,
                         shortlist_loss=losses[0],ranking_loss=losses[1],last_step_loss=losses[2]))
    return pd.DataFrame(data)


def main():
    p=Path("results")
    plans=pd.read_csv(p/"buckling_budget_frozen_paths.csv")
    probes=pd.read_csv(p/"buckling_budget_frozen_queries.csv")
    bank={(name,j):{decode(r.state):r for r in
          pd.read_csv(file(p,name,2,j,"_budget")).itertuples(index=False)}
          for name in TEST for j in (0,1)}
    d=diagnose(plans,probes,bank)
    d.to_csv(p/"buckling_budget_2x_regret.csv",index=False)
    print(d[d.cap.eq(1.05)].groupby(["width","policy"])[
        ["shortlist_loss","ranking_loss","last_step_loss","observed","oracle"]
    ].mean().round(6).to_string())


if __name__=="__main__":
    main()

