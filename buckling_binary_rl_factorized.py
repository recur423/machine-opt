"""Distinguish a failed finite-element trial from a feasible but unexpanded branch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_policy import (BACKUPS, DISCOUNT, REF, SAME_BEAM, initiate, load_training, path,
                                       run_coarse, run_fine)
from buckling_service_policy import model_fit


CASES=("BT01","BT03","BT05","BT07","BT09","BT11")
MODES=("immediate_all","factorized_q")
QUOTA=28


class ConditionalReturn:
    def __init__(self,guard,continuation):
        self.guard=guard
        self.continuation=continuation

    def predict(self,A):
        return np.clip(self.guard.predict(A),0.,1.)*np.maximum(0.,self.continuation.predict(A))


def fit():
    X,safe,src,dst,goal,censored,ns=load_training()
    follow=safe&~censored
    guard=model_fit(X,safe.astype(float))
    probabilities=np.clip(guard.predict(X),0.,1.)
    value=np.where(safe,.08*probabilities,0.)
    stages=[]
    for n in range(1,BACKUPS+1):
        q=np.zeros(ns)
        np.maximum.at(q,src[follow],value[follow])
        y=.08+.35*goal[follow]+DISCOUNT*np.where(goal[follow],0.,q[dst[follow]])
        continuation=model_fit(X[follow],y)
        value=np.where(safe,probabilities*continuation.predict(X),0.)
        stages.append(dict(iteration=n,feasibility_examples=len(X),rollout_examples=int(follow.sum()),
                           censored_positive=int(censored.sum()),mean_safe_target=y.mean()))
    p=path("binary_search_rl_factorized_training")
    pd.DataFrame(stages).to_csv(p,index=False)
    return {"immediate_all":guard,"factorized_q":ConditionalReturn(guard,continuation)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("train","evaluate"))
    args=p.parse_args()
    file=path("binary_search_rl_factorized_weights").with_suffix(".joblib")
    if not file.exists():
        joblib.dump(fit(),file)
    if args.stage=="train":
        return
    menu=pd.read_csv(path("binary_search_rl_holdout_targets")).set_index("case")
    tasks=[(n,menu.loc[n,"target"],m,QUOTA,SAME_BEAM,1.05,.95) for n,m in product(CASES,MODES)]
    with ProcessPoolExecutor(max_workers=4,initializer=initiate,initargs=(file,)) as pool:
        outcomes=list(pool.map(run_coarse,tasks))
    sessions=[]
    for n in CASES:
        matching=[(i,s,r) for i,(s,r) in enumerate(outcomes) if s["case"]==n]
        sessions.append((n,menu.loc[n,"target"],matching))
    with ProcessPoolExecutor(max_workers=4) as pool:
        checked=list(pool.map(run_fine,sessions))
    tab=pd.DataFrame([x for a,b in checked for x in a])
    visits=pd.DataFrame([x for a,b in checked for x in b])
    tab.to_csv(path("binary_search_rl_factorized_4x"),index=False)
    visits.to_csv(path("binary_search_rl_factorized_paths_4x"),index=False)
    print(tab.groupby("method")[["complete_4x","progress_4x","verified_gain","trial_layouts","complete_coarse"]]
          .mean().round(5).to_string(),flush=True)


if __name__=="__main__":
    main()
