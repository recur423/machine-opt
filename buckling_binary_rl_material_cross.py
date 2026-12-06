"""Replay each low-budget fitted-Q path under the other soft-phase material."""
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import DESIGNS, STEM, save, set_solver
from buckling_binary_rl_policy import REF, path


def replay(task):
    geometry, source, recipient, target, steps, route = task
    set_solver()
    env = Model(recipient,REF,target,4)
    memo = pd.read_csv(path(STEM+"memo_4x_"+recipient))
    metrics = ["axial","lateral","buckling","force","eigen","passed"]
    for x in memo.to_dict("records"):
        env.visited[(int(x["removed"]),int(x["added"]))] = {k:x[k] for k in metrics}
    measures = []
    prefix = 0
    failed = False
    fresh = 0
    first_limit = ""
    first_step = None
    for row in route.sort_values("step").itertuples():
        code = int(row.removed),int(row.added)
        known = code in env.visited
        physical = env.measure(code,full=not known)
        assert physical["force"]<1.e-7 and physical["eigen"]<1.e-6
        fresh += not known
        if not failed:
            if physical["passed"]:
                prefix = int(row.step)
            else:
                failed = True
                first_step = int(row.step)
                first_limit = "+".join(k for k,z in (
                    ("axial",physical["axial"]>1.05*(1.+1.e-10)),
                    ("lateral",physical["lateral"]>1.05*(1.+1.e-10)),
                    ("buckling",physical["buckling"]<.95),
                ) if z)
        measures.append(dict(geometry=geometry,source=source,recipient=recipient,target=target,
                             step=int(row.step),removed=code[0],added=code[1],own_passed=bool(row.passed),
                             own_buckling=row.buckling,own_axial=row.axial,own_lateral=row.lateral,**physical))
    a = pd.DataFrame(measures)
    own_failed = a.loc[~a.own_passed,"step"]
    first_own = int(own_failed.iloc[0]) if len(own_failed) else None
    result = dict(geometry=geometry,source=source,recipient=recipient,target=target,steps=steps,
                  proposed_steps=int(a.step.max()),own_prefix=first_own-1 if first_own is not None else int(a.step.max()),
                  cross_prefix=prefix,first_cross_failure=first_step,first_cross_limit=first_limit,
                  fresh_fine_layouts=fresh,own_min_buckling=float(a.own_buckling.min()),
                  cross_min_buckling=float(a.buckling.min()))
    save(pd.DataFrame([result]),"swap_"+source)
    save(a,"swap_layouts_"+source)
    print(source,"->",recipient,"own",result["own_prefix"],"cross",prefix,first_step,first_limit,flush=True)
    return result,a


def run():
    h = pd.read_csv(path(STEM+"verified")).query("method=='fitted_q'").set_index("case")
    routes = pd.read_csv(path(STEM+"paths_4x")).query("method=='fitted_q'")
    jobs = []
    for geometry,names in DESIGNS.items():
        members = [n for n in names if n in h.index]
        if not members:
            continue
        lo,hi = members
        for source,recipient in ((lo,hi),(hi,lo)):
            x = h.loc[source]
            assert x.target == h.loc[recipient,"target"]
            jobs.append((geometry,source,recipient,x.target,int(x.steps),routes[routes.case.eq(source)]))
    results = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for future in as_completed(pool.submit(replay,j) for j in jobs):
            results.append(future.result())
    summary = pd.DataFrame([x for x,_ in results]).sort_values("source")
    points = pd.concat([x for _,x in results],ignore_index=True).sort_values(["source","step"])
    save(summary,"cross_material")
    save(points,"cross_material_paths_4x")
    print(summary.round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
