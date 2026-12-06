"""Read soft patch strain from a local update of an exact condensed model."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from credit_control import save_rows
from exchange_condensed import Condensed,phase_interfaces
from exchange_interaction_expanded import modified
from fixed_patch_rollout import ready
from patch_uncertainty import EXTERNAL_STARTS,PADS,pad_operator
from patch_verification import Menu,edits
from strain_exchange import ElasticStrain,ID,distortional_squared,gauss_gradients


def candidate_bank(source,pilot):
    for key,g in source.groupby([*ID,"scenario"],sort=False):
        menu=Menu(g)
        if pilot:
            selection=np.linspace(0,len(menu.rows)-1,min(pilot,len(menu.rows)),dtype=int)
            yield key,menu.rows.iloc[selection]
        else:
            yield key,menu.rows


def verify(key,rows,division):
    family,material,warm,scenario=key
    z,_,phase,patch,_,envs=ready(family,material,int(warm),dict(EXTERNAL_STARTS)[int(warm)],division)
    mesh=envs[0].fine
    pads=pad_operator(mesh,division,PADS[scenario])
    forces=np.column_stack([env.fine.f for env in envs])
    cells=np.flatnonzero(patch)
    moves=[tuple(np.asarray(v,dtype=int) for v in edits(row))+(None,) for _,row in rows.iterrows()]
    start=perf_counter()
    model=Condensed(envs[0],z,division,loads=forces,boundary_operator=pads)
    model.build_transfer(moves,readout_cells=cells)
    _,_,_,lift,dof=phase_interfaces(mesh,division,with_lift=True)
    gradients=gauss_gradients(division)
    ref_time=perf_counter()-start
    _,nu_soft=phase[1]
    nu=np.full(len(cells)*division**2,nu_soft)
    full=ElasticStrain(envs,division,phase,patch,protected=patch,boundary_operator=pads)
    results=[]
    for (_,row),action in zip(rows.iterrows(),moves):
        start=perf_counter()
        c,u=model.evaluate(action,readout_cells=cells)
        interior=lift[0]@u
        local=interior[:,dof,:].reshape(-1,8,2)
        strains=np.einsum("gkd,edl->egkl",gradients,local,optimize=True)
        squares=distortional_squared(strains,nu).mean(axis=1)
        metric=np.sqrt(squares.reshape(len(cells),division**2,2).mean(axis=1)).mean(axis=0)
        condensed_seconds=perf_counter()-start
        start=perf_counter()
        truth=full.solve(modified(z,action))
        full_seconds=perf_counter()-start
        approx=np.r_[c,metric]
        np.testing.assert_allclose(approx,truth,rtol=2e-7,atol=1e-10)
        max_rel=np.max(np.abs(approx/truth-1))
        results.append(dict(zip([*ID,"scenario"],key),division=division,first=row["first"],second=row.second,
                            changed_cells=len(action[0])+len(action[1]),using_transfer_dofs=model.transfer.shape[0],
                            factor_seconds=ref_time,reanalysis_seconds=condensed_seconds,full_seconds=full_seconds,
                            max_relative_error=max_rel,direct_c_a=truth[0],direct_c_b=truth[1],
                            direct_s_a=truth[2],direct_s_b=truth[3],reanalysis_c_a=c[0],reanalysis_c_b=c[1],
                            reanalysis_s_a=metric[0],reanalysis_s_b=metric[1]))
    return results


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--division",type=int,choices=(4,8),default=4)
    ap.add_argument("--sample",type=int,default=0)
    ap.add_argument("--material",default="VeroWhite–Shore70")
    args=ap.parse_args()
    root=Path("results")
    raw=pd.read_csv(root/"patch_uncertainty_external_4x_pads.csv")
    use=raw[raw.material.eq(args.material)&raw.warm.eq(35)]
    ret=[]
    for key,rows in candidate_bank(use,args.sample):
        ret.extend(verify(key,rows,args.division))
        print(key,"layouts",len(ret),flush=True)
    tag=f"{args.division}x" + (f"_sample{args.sample}" if args.sample else "")
    if args.material!="VeroWhite–Shore70":
        tag+="_"+args.material.rsplit("–",1)[-1]
    save_rows(root/f"patch_local_reanalysis_{tag}.csv",ret)
    outputs=pd.DataFrame(ret)
    for key,g in outputs.groupby([*ID,"scenario"],sort=False):
        cond=g.factor_seconds.iloc[0]+g.reanalysis_seconds.sum()
        direct=g.full_seconds.sum()
        print(key,"ratio",cond/direct,"max error",g.max_relative_error.max())


if __name__=="__main__":
    main()

