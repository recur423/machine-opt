"""Sensitivity of the Y08 material crossing to the numerical strain fence."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from buckling_interface_service import ROOT
from buckling_joint_prospective import CASES
from buckling_material_branch import path, tape
from buckling_material_crossing import frozen
from buckling_service_cohort import LIMITS


def run(fence):
    original=LIMITS["max_green_strain"]
    LIMITS["max_green_strain"]=fence
    try:
        runner=tape(CASES["Y08a"],4,5.02,.48)
        chosen=frozen()["Y08"]
        for s in (ROOT,*chosen):
            runner.observe(s)
        result=pd.DataFrame(runner.observed.values()).assign(strain_fence=fence)
        return result
    finally:
        LIMITS["max_green_strain"]=original


if __name__=="__main__":
    fences=(.12,.15,.18,.21)
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=pd.concat(pool.map(run,fences),ignore_index=True)
    data.to_csv(path("Y08_local_fence_observed_4x"),index=False)
    a,b=frozen()["Y08"]
    cap=[f"capacity_1_2{label}" for label in ("","_face","_linear_edge")]
    rows=[]
    for f,g in data.groupby("strain_fence"):
        w=g.set_index("state")
        root=w.loc[ROOT]
        t=[w.loc[s] for s in (a,b)]
        diffs=(w[cap]/root[cap].astype(float)).min(axis=1)
        row=dict(fence=f,relative_three_pp=100.*(diffs.loc[a]-diffs.loc[b]),
                 bulk_pp=100.*(t[0].service_load-t[1].service_load)/root.service_load,
                 a_limit=t[0].governing,b_limit=t[1].governing,ref_limit=root.governing,
                 a_max_strain=t[0].final_max_strain,b_max_strain=t[1].final_max_strain)
        rows.append(row)
    d=pd.DataFrame(rows)
    d.to_csv(path("Y08_local_fence_paired_4x"),index=False)
    print(d.round(5).to_string(index=False),flush=True)