"""New continuum geometries and support settings for joint guard verification."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fixed_patch_rollout import ready
from patch_uncertainty import Scenario, run
from patch_verification import edits


ROOT=Path("results")
SPECS=(
    ("U01","cantilever",(28,16),((.219,-.235),(.765,.292)),((1.17,.83),(2.24,.09),(.07,1.76)),31,806),
    ("U02","cantilever",(34,18),((.326,-.168),(.821,.181)),((.96,1.18),(1.72,.05),(.15,2.17)),42,978),
    ("U03","cantilever",(30,20),((.191,.173),(.712,-.205)),((.92,1.07),(2.11,.13),(.05,2.28)),52,1380),
    ("U04","mbb",(28,16),((.137,-.205),(.396,.190)),((1.11,.92),(2.02,.16),(.09,2.20)),33,1673),
    ("U05","mbb",(34,18),((.212,.142),(.438,-.179)),((.89,1.19),(1.84,.10),(.08,1.76)),46,1001),
    ("U06","mbb",(34,16),((.112,-.170),(.366,.229)),((1.16,.99),(2.28,.07),(.15,2.03)),55,852),
    ("U07","threepoint",(28,14),((.383,-.122),(.683,.148)),((1.12,.97),(1.88,.15),(.12,2.17)),34,2427),
    ("U08","threepoint",(34,16),((.352,.195),(.711,-.132)),((.92,1.14),(2.19,.12),(.03,1.83)),45,672),
    ("U09","threepoint",(36,14),((.453,.135),(.602,-.179)),((1.04,.93),(2.32,.11),(.09,2.27)),54,1961),
)
CASES={tag+suffix:(row,material) for row in SPECS for tag in [row[0]]
       for suffix,material in (("a","VeroWhite–Shore95"),("b","VeroWhite–Shore70"))}


def path(case, division):
    return ROOT/f"patch_joint_guard_fresh_{division}x_{case}.csv"


def build(case):
    (tag,family,shape,loads,pads,warm,seed),material=CASES[case]
    job=("joint",family,material,warm,seed,2,False,False,False,False,True)
    result=run(job,specification=(loads,shape),support_pairs=pads)
    table=pd.DataFrame(result).assign(case=case,geometry=tag,nx=shape[0],ny=shape[1])
    table.to_csv(path(case,2),index=False)
    return len(table)


def refine(case, selection, division):
    (tag,family,shape,loads,pads,warm,seed),material=CASES[case]
    raw=pd.read_csv(path(case,2))
    chosen=set(selection[selection.case.eq(case)][["first","second"]].itertuples(index=False,name=None))
    assert (0,0) in chosen
    start,_,phase,patch,_,envs=ready(family,material,warm,seed,division,specification=(loads,shape))
    solvers=[Scenario(envs,division,phase,patch,1.,pad_pair=pair) for pair in pads]
    initial=[solver.solve(start,verify=True) for solver in solvers]
    references=initial[0]
    roots=[v/references for v in initial]
    cols=("ga","gb","ra","rb")
    result=[]
    for r in raw.to_dict("records"):
        if (r["first"],r["second"]) not in chosen:
            continue
        j=r["scenario"]
        a,b=edits(r)
        z=start.copy()
        z[list(a)]=True
        z[list(b)]=False
        assert z.sum()==r["hard_count"] and not z[patch].any()
        new=roots[j] if (r["first"],r["second"])==(0,0) else solvers[j].solve(z,verify=True)/references
        r.update({f"fine_{k}":v for k,v in zip(cols,new)})
        r.update(fine_g=max(new[:2]),fine_r=max(new[2:]),start_fine_g=max(roots[j][:2]),
                 start_fine_r=max(roots[j][2:]),division=division,nominal_c_a=references[0],
                 nominal_c_b=references[1],nominal_s_a=references[2],nominal_s_b=references[3])
        result.append(r)
    count=sum(s.calls for s in solvers)
    assert len(result)==count==len(chosen)*3
    for row in result:
        row['fine_factorizations']=count
    pd.DataFrame(result).to_csv(path(case,division),index=False)
    return len(result)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--cases",required=True)
    cli.add_argument("--division",type=int,choices=(2,4,8),required=True)
    cli.add_argument("--selection",type=Path)
    args=cli.parse_args()
    if args.division>2:
        selections=pd.read_csv(args.selection)
    for case in args.cases.split(","):
        count=build(case) if args.division==2 else refine(case,selections,args.division)
        print(case,args.division,count,flush=True)

