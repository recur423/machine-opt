"""Perform selected early and late decisions with no fine-grid lookahead."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from credit_control import MATERIALS_FRESH,save_rows
from fixed_patch_rollout import ready
from multiload_planning import action_fields
from patch_recourse_policy import additive_root, first_features,models
from patch_uncertainty import (
    EXTERNAL_STARTS,NO_MOVE,PADS,Scenario,choose_multi,choose_single,endpoint_candidates,
    measure,pool,risk_and_cost,shortlist,
)
from strain_exchange import FEASIBILITY_TOL,ID


METHODS=("coarse_additive_then_adaptive","fitted_immediate","fitted_recourse","coarse_adaptive_search")


def state_rows(job,patch,start,current,choices):
    family,material,warm=job
    g0,r0=risk_and_cost(start,np.ones(4))
    values=[]
    for i,((a,_),cs) in enumerate(zip(choices,current)):
        for s,response in enumerate(cs):
            values.append(dict(family=family,material=material,warm=warm,split="external",first=i,scenario=s,
                               **action_fields(a,"stage1"),coarse_ga=response[0],coarse_gb=response[1],
                               coarse_ra=response[2],coarse_rb=response[3],start_coarse_g=g0[s],start_coarse_r=r0[s],
                               patch_scale=1.,protected=" ".join(map(str,np.flatnonzero(patch)))))
    return pd.DataFrame(values)


def simulate(job, estimators, selected):
    family,material,warm=job
    seed=dict(EXTERNAL_STARTS)[warm]
    z,_,phase,patch,ce,fe=ready(family,material,warm,seed,2)
    good=[]
    for method in METHODS:
        start=perf_counter()
        coarse=[Scenario(ce,1,phase,patch,1.,pad_pair=k) for k in PADS]
        c0=coarse[0].solve(z)
        alternatives=pool(coarse,z,0,c0)
        active=shortlist(measure(coarse,alternatives),c0)
        roots=[(NO_MOVE,z)]+[alternatives[i] for i in active]
        values=measure(coarse,roots)/c0
        frame=state_rows(job,patch,values[0],values,roots)
        before=frame[frame["first"].gt(0)]
        origin=frame[frame["first"].eq(0)]
        n=len(PADS)

        def consider(i):
            a,layout=roots[i]
            plans,_=endpoint_candidates(coarse,a,layout,z,c0)
            g,r=risk_and_cost(measure(coarse,plans[1:]),c0)
            chosen=np.array([choose_single(g[:,k],r[:,k]) for k in range(n)])
            return g[chosen,np.arange(n)],r[chosen,np.arange(n)],chosen+1,plans

        if method=="coarse_adaptive_search":
            parts=[consider(i) for i in range(1,len(roots))]
            selected_i=choose_multi(np.array([g for g,_,_,_ in parts]),
                                    np.array([r for _,r,_,_ in parts]))+1
            _,_,decisions,plans=parts[selected_i-1]
        else:
            if method=="coarse_additive_then_adaptive":
                selected_i=additive_root(before,origin,n,True)+1
            else:
                index=0 if method=="fitted_immediate" else 1
                selected_i=estimators[index].predict(first_features(before,n)).argmin()+1
            _,_,decisions,plans=consider(selected_i)
        seconds=perf_counter()-start
        calls=sum(m.calls for m in coarse)
        fine=[Scenario(fe,2,phase,patch,1.,pad_pair=k) for k in PADS]
        reference=fine[0].solve(z)
        expected=selected.loc[method]
        for k,j in enumerate(decisions):
            layout=plans[j][1]
            g,r=risk_and_cost(fine[k].solve(layout),reference)
            exact=expected.loc[k]
            assert int(exact["first"])==selected_i and int(exact.second)==j
            np.testing.assert_allclose([g,r],[exact.fine_g,exact.fine_r],rtol=1e-9)
            good.append(dict(zip(ID,job),method=method,scenario=k,first=selected_i,second=j,
                             fine_g=g,fine_r=r,pass_strain=r<=1+FEASIBILITY_TOL,
                             coarse_calls_for_all_scenarios=calls,coarse_seconds=seconds))
    return good


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--all",action="store_true")
    args=p.parse_args()
    root=Path("results")
    train=pd.read_csv(root/"patch_uncertainty_train_2x_pads.csv")
    estimators=models(train,exactly_two=True)
    stored=pd.read_csv(root/"patch_recourse_decisions_2x_pads_two.csv")
    rows=[]
    for job,g in stored.groupby(ID,sort=False):
        if args.all or (job[1]=="VeroWhite–Shore70" and job[2]==EXTERNAL_STARTS[0][0]):
            rows.extend(simulate(job,estimators,g.set_index(["method","scenario"])))
            print(job,"verified",flush=True)
    suffix="" if args.all else "_pilot"
    save_rows(root/f"patch_recourse_online_replay_pads{suffix}.csv",rows)
    data=pd.DataFrame(rows).drop_duplicates([*ID,"method"])
    print(data.groupby("method")[["coarse_calls_for_all_scenarios","coarse_seconds"]].mean().round(4))


if __name__=="__main__":
    main()

