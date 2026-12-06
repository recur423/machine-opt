"""Exchange fitted-Q and immediate continuation under a common frozen quarter-route prefix."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import joblib
import pandas as pd

from buckling_binary_rl_paired_material import LIMIT, STEM, WEIGHTS, check_case, save
from buckling_binary_rl_policy import SAME_BEAM, path, search


WITNESSES = ("BV02_Shore70","BV03_Shore70")
POLICIES = ("immediate","fitted_q")


def probe(item):
    name,target,prefix_method,policy,seed = item
    weights = joblib.load(WEIGHTS)
    initial = seed[-1]
    row,suffix = search(name,target,policy,LIMIT,SAME_BEAM,weights,start=initial)
    row.update(prefix_method=prefix_method,continuation=policy,split_step=len(seed)-1,
               method=prefix_method+"__"+policy)
    all_states = (*seed[:-1],*suffix)
    assert len(all_states)==row["coarse_prefix"]+1
    points = [dict(case=name,target=target,method=row["method"],step=i,removed=x[0],added=x[1])
              for i,x in enumerate(all_states)]
    print(name,prefix_method,policy,row["coarse_prefix"],"/",row["steps"],row["trial_layouts"],flush=True)
    return row,points


def check_new(item):
    # The verification code caches by case and target; use a separate prefix for reports.
    import buckling_binary_rl_paired_material as tables
    tables.STEM = STEM+"fork_"
    return check_case(item)


def run():
    runs = []
    for n,prefix,policy in product(WITNESSES,POLICIES,POLICIES):
        co = pd.read_csv(path(STEM+"coarse_"+n+"_"+prefix)).iloc[0]
        raw = pd.read_csv(path(STEM+"route_"+n+"_"+prefix)).sort_values("step")
        quarter = int(co.steps)//4
        assert int(co.coarse_prefix)>=quarter
        seed = tuple((int(x.removed),int(x.added)) for x in raw[raw.step.le(quarter)].itertuples())
        assert len(seed)==quarter+1
        runs.append((n,co.target,prefix,policy,seed))
    with ProcessPoolExecutor(max_workers=2) as pool:
        out = list(pool.map(probe,runs))
    tab = pd.DataFrame([a for a,_ in out])
    raw = pd.DataFrame([r for _,b in out for r in b])
    save(tab,"fork_coarse")
    save(raw,"fork_paths_1x")
    jobs = [(n,g.target.unique().item(),g,raw[raw.case.eq(n)]) for n,g in tab.groupby("case")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        verified = list(pool.map(check_new,jobs))
    summary = pd.concat([a for a,_ in verified],ignore_index=True)
    points = pd.concat([b for _,b in verified],ignore_index=True)
    save(summary,"fork_verified")
    save(points,"fork_paths_4x")
    print(summary[["case","prefix_method","continuation","split_step","coarse_prefix","verified_prefix"]]
          .to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
