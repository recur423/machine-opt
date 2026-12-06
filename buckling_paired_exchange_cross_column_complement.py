from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from buckling_paired_exchange_cross_column import path, search, verify

EDGES=(("LM01","s020000","s020220"),("LM05","s000000","s000020"))
if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as p:
        results=list(p.map(search,EDGES))
        jobs=[(d["case"],d["source"],d["target"],r) for d,r in results]
        check=pd.DataFrame([q for part in p.map(verify,jobs) for q in part])
    check.to_csv(path("paired_exchange_cross_column_complement_path_4x"),index=False)
    summary=pd.DataFrame([d for d,r in results])
    audit=check.groupby(["case","source","target"],as_index=False).agg(
        maximum_axial=("axial","max"),maximum_lateral=("lateral","max"),
        minimum_buckling=("buckling","min"),whole_path_passed=("passed","all"))
    out=summary.merge(audit,validate="one_to_one")
    out.to_csv(path("paired_exchange_cross_column_complement_4x"),index=False)
    print(out.round(5).to_string(index=False),flush=True)
