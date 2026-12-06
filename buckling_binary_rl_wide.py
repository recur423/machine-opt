"""Larger-budget mechanical reference on the two predesignated holdout geometries."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from buckling_binary_rl_policy import search,run_fine,path


def run(job):
    name,t=job
    row,seq=search(name,t,"energy",160,8,None)
    print("wide physical reference",name,row["coarse_prefix"],row["steps"],row["trial_layouts"],flush=True)
    return run_fine((name,t,[(0,row,seq)]))


if __name__=="__main__":
    targets=pd.read_csv(path("binary_search_rl_holdout_targets")).set_index("case")
    names=("BT03","BT09")
    jobs=[(n,targets.loc[n,"target"]) for n in names]
    with ProcessPoolExecutor(max_workers=2) as pool:
        outcomes=list(pool.map(run,jobs))
    detail=pd.DataFrame([a for h,t in outcomes for a in h])
    fine=pd.DataFrame([a for h,t in outcomes for a in t])
    detail.to_csv(path("binary_search_rl_wide_reference"),index=False)
    fine.to_csv(path("binary_search_rl_wide_reference_path_4x"),index=False)
    print(detail.round(5).to_string(index=False),flush=True)
