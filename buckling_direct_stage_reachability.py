"""Compare terminal-only, monotone, and reversible dual-load feasibility."""

from collections import deque

import numpy as np
import pandas as pd

from buckling_direct_stage_policy import CHILDREN, CODES, FIT, HOLDOUT, ROOT, Tape, path


PARENTS=tuple(tuple(i for i,row in enumerate(CHILDREN) if j in row) for j in range(len(CODES)))


def reachable(t,with_undo,max_steps):
    current={ROOT:()}
    fifo=deque([ROOT])
    while fifo:
        i=fifo.popleft()
        if len(current[i])==max_steps:
            continue
        allowed=(*CHILDREN[i],*PARENTS[i]) if with_undo else CHILDREN[i]
        for j in allowed:
            if t.safe[j] and j not in current:
                current[j]=(*current[i],j)
                fifo.append(j)
    return current


def main():
    rows=[]
    for group,names in (("fit",FIT),("holdout",HOLDOUT)):
        for name in names:
            t=Tape(name)
            one=reachable(t,False,3)
            rev=reachable(t,True,5)
            best_terminal=int(np.nanargmax(t.merit))
            best_path=max(one,key=t.merit.__getitem__)
            best_reversible=max(rev,key=t.merit.__getitem__)
            assert len(rev)>=len(one)
            assert t.merit[best_terminal]>=t.merit[best_reversible]-1.e-10
            rows.append(dict(case=name,cohort=group,safe_terminal=int(t.safe.sum()),
                             monotone_reachable=len(one),reversible_reachable=len(rev),
                             optimal_terminal=CODES[best_terminal],optimal_terminal_gain=t.merit[best_terminal],
                             monotone_gain=t.merit[best_path],reversible_gain=t.merit[best_reversible],
                             no_path_gap=t.merit[best_terminal]-t.merit[best_path],
                             undo_gain=t.merit[best_reversible]-t.merit[best_path],
                             monotone_route="|".join(CODES[k] for k in one[best_path]),
                             reversible_route="|".join(CODES[k] for k in rev[best_reversible])))
    out=pd.DataFrame(rows)
    out.to_csv(path("direct_stage_reachability"),index=False)
    print(out[["case","cohort","safe_terminal","monotone_reachable","reversible_reachable","no_path_gap","undo_gain"]]
          .round(5).to_string(index=False),flush=True)
    print(out.groupby("cohort")[["optimal_terminal_gain","monotone_gain","reversible_gain"]].mean().round(5).to_string())

if __name__=="__main__":
    main()
