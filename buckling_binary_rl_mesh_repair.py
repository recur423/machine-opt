"""Diagnose and repair local mesh-transfer failures in frozen complete binary schedules."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import pandas as pd

from buckling_binary_rl_features import Model
from buckling_direct_stage_data import REF,path

MAX_NEW=12
MAX_INTERVAL=3


def bits(mask):
    while mask:
        bit=mask&-mask
        yield bit
        mask^=bit


def connect(env,begin,finish,available):
    pending=deque([begin])
    seen={begin:(begin,)}
    tries=0
    while pending:
        state=pending.popleft()
        if state==finish:
            return seen[state],tries
        for r in bits(finish[0]&~state[0]):
            for a in bits(finish[1]&~state[1]):
                neighbor=state[0]|r,state[1]|a
                if neighbor in seen:
                    continue
                if neighbor not in env.visited:
                    if tries>=available:
                        continue
                    env.measure(neighbor)
                    tries+=1
                if env.visited[neighbor]["passed"]:
                    seen[neighbor]=(*seen[state],neighbor)
                    pending.append(neighbor)
    return None,tries


def inspect(group):
    record,points=group
    row=SimpleNamespace(**record)
    prefix=int(row.verified_prefix)
    attempts=0
    changes=0
    done=row.complete_4x
    if not row.complete_coarse or (row.complete_4x and not row.first_failure):
        return dict(case=row.case,method=row.method,quota=row.quota,initial_prefix=prefix,
                    repaired_prefix=prefix,initially_complete=done,repaired_complete=done,
                    attempts=0,windows=0,verify_gain=row.verified_gain),[]
    env=Model(row.case,REF,row.target,4)
    for q in points.itertuples():
        key=int(q.removed),int(q.added)
        env.visited[key]=dict(axial=q.axial,lateral=q.lateral,buckling=q.buckling,
                              force=q.force,eigen=q.eigen,passed=q.passed)
    trajectory=[(int(u),int(v)) for u,v in points[["removed","added"]].itertuples(index=False,name=None)]
    k=1
    while k<len(trajectory):
        if env.visited[trajectory[k]]["passed"]:
            k+=1
            continue
        last=k+1
        while last<len(trajectory) and not env.visited[trajectory[last]]["passed"]:
            last+=1
        if last>=len(trajectory) or last-k+1>MAX_INTERVAL:
            break
        middle,queried=connect(env,trajectory[k-1],trajectory[last],MAX_NEW-attempts)
        attempts+=queried
        if middle is None:
            break
        assert len(middle)==last-k+2
        trajectory[k:last]=list(middle[1:-1])
        changes+=1
        k=last+1
    fixed=k-1
    good=trajectory[:k]
    assert (row.verified_prefix<=fixed<=row.steps) and attempts<=MAX_NEW
    for i,key in enumerate(good):
        assert key[0].bit_count()==key[1].bit_count()==i and env.visited[key]["passed"]
    summary=dict(case=row.case,method=row.method,quota=row.quota,initial_prefix=prefix,
                 repaired_prefix=fixed,initially_complete=done,repaired_complete=fixed==row.steps,
                 attempts=attempts,windows=changes,verify_gain=env.visited[good[-1]]["buckling"]-1.)
    path_points=[dict(case=row.case,target=row.target,method=row.method,quota=row.quota,step=i,
                      removed=key[0],added=key[1],**env.visited[key]) for i,key in enumerate(good)]
    return summary,path_points


if __name__=="__main__":
    base=pd.read_csv(path("binary_search_rl_verified"))
    raw=pd.read_csv(path("binary_search_rl_paths_4x"))
    tasks=[]
    for row in base.itertuples():
        t=raw[raw.case.eq(row.case)&raw.method.eq(row.method)&raw.quota.eq(row.quota)].sort_values("step")
        tasks.append((row._asdict(),t))
    with ProcessPoolExecutor(max_workers=5) as pool:
        values=list(pool.map(inspect,tasks))
    v=pd.DataFrame([x for x,y in values])
    v.to_csv(path("binary_search_rl_mesh_repair_summary"),index=False)
    pd.DataFrame([q for x,y in values for q in y]).to_csv(path("binary_search_rl_mesh_repair_steps"),index=False)
    print(v.groupby(["quota","method"])[["initially_complete","repaired_complete","attempts","windows"]]
          .mean().round(5).to_string(),flush=True)
