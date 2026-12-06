"""Measure pad-averaged displacement for each legal first material exchange."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import save_rows
from exchange_interaction_expanded import modified
from fixed_patch_rollout import ready
from patch_recourse_policy import parse_cells
from patch_uncertainty import PADS, pad_operator, risk_and_cost
from strain_exchange import ElasticStrain, ID


CHANNELS = ("left_load_a", "left_load_b", "right_load_a", "right_load_b")


def measure(item):
    bank, kind, division = item
    first = bank[bank.second.eq(0)].sort_values(["first", "scenario"])
    prototype = first.iloc[0]
    family, material, warm, seed = (prototype[k] for k in (*ID,"seed"))
    z,_,phase,patch,_,environments=ready(family,material,int(warm),int(seed),division,
                                        initial_training=kind=="train")
    mesh=environments[0].fine
    models=[ElasticStrain(environments,division,phase,patch,protected=patch,
                           boundary_operator=pad_operator(mesh,division,pair)) for pair in PADS]
    gauges=np.stack([np.asarray(pad_operator(mesh,division,q).sum(axis=0)).ravel()
                     for q in ((1.,0.),(0.,1.))])
    np.testing.assert_allclose(gauges.sum(axis=1),1,rtol=1e-13)
    assert np.all(gauges[:,~mesh.free]==0)
    ref = models[0].solve(z,verify=True)
    rows=[]
    for i,g in first.groupby("first",sort=False):
        base=g.iloc[0]
        a,r=[np.array(parse_cells(base[f"stage1_{phase_name}"]),dtype=int) for phase_name in ("hard","soft")]
        layout=modified(z,(a,r,None)) if i else z
        assert not layout[patch].any() and layout.sum()==z.sum()
        for row in g.itertuples(index=False):
            scenario=int(row.scenario)
            metrics,u=models[scenario].solve(layout,displacements=True)
            g_hat,r_hat=risk_and_cost(metrics,ref)
            truth = (row.coarse_g,row.coarse_r) if division==1 else (row.fine_g,row.fine_r)
            np.testing.assert_allclose([g_hat,r_hat],truth,rtol=3e-8,atol=1e-10)
            d=-gauges@u
            reaction=-np.sum(models[scenario].boundary_operator@u,axis=0)
            np.testing.assert_allclose(d.T@np.asarray(PADS[scenario]),reaction,rtol=1e-9,atol=1e-10)
            rows.append(dict(family=family,material=material,warm=int(warm),seed=int(seed),
                             first=int(i),scenario=scenario,division=division,
                             **dict(zip(CHANNELS,d.ravel()))))
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("train","external"))
    p.add_argument("--division",type=int,choices=(2,4),default=2)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    root=Path("results")
    source=pd.read_csv(root/f"patch_uncertainty_{args.split}_{args.division}x_pads.csv")
    tasks=[(g,args.split,div) for div in (1,args.division) for _,g in source.groupby(ID,sort=False)]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for results in pool.map(measure,tasks):
            rows.extend(results)
    save_rows(root/f"patch_sensor_{args.split}_{args.division}x.csv",rows)
    print(args.split,args.division,len(rows),"two-load displacement solutions",flush=True)


if __name__=="__main__":
    main()

