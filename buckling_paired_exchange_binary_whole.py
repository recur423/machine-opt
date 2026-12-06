"""Test the whole binary route without forcing a complete regional move in between."""
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from buckling_paired_exchange_cross_column import path, search, verify

TARGETS=(("LM01","s000000","s020220",3),("LM05","s000000","s220020",3),
         ("EF04","s000000","s112000",3))
if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        outcomes=list(pool.map(search,TARGETS))
        jobs=[(g["case"],g["source"],g["target"],q,3) for g,q in outcomes]
        records=pd.DataFrame([x for sample in pool.map(verify,jobs) for x in sample])
    records.to_csv(path("paired_exchange_binary_whole_path_4x"),index=False)
    ratios=records.groupby(["case","source","target"],as_index=False).agg(
        max_axial=("axial","max"),max_lateral=("lateral","max"),min_buckling=("buckling","min"),
        all_steps_passed=("passed","all"))
    result=pd.DataFrame([g for g,q in outcomes]).merge(ratios,validate="one_to_one")
    result.to_csv(path("paired_exchange_binary_whole_4x"),index=False)
    print(result.round(5).to_string(index=False),flush=True)
