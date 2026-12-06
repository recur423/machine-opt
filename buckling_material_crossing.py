"""Factorial E/nu sweep; compare relative and fixed absolute traction limits."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from buckling_interface_service import ROOT, first_bond
from buckling_joint_prospective import CASES, path as archived
from buckling_material_branch import path, tape


GEOMETRIES=("Y08","Y10")
METHODS=("learn_return","learn_immediate")
ES=(5.02,7.,10.,14.,20.,28.,38.,46.)
NUS=(.44,.48)
ETA=1.25
TOL=.005


def frozen():
    out={}
    for g in GEOMETRIES:
        key=g+"a"
        frame=pd.read_csv(archived(f"{key}_selection_4x"))
        w=frame[frame.allowance.eq(ETA)].set_index("policy")
        out[g]=tuple(w.loc[m,"state"] for m in METHODS)
        assert out[g][0]!=out[g][1]
    return out


def run_one(item):
    g,d,e,nu,selected=item
    b=tape(CASES[g+"a"],d,e,nu,keep_curve=True)
    curves=[]
    for key in dict.fromkeys((ROOT,*selected)):
        row=b.observe(key)
        load,q,bulk=b.curves[key]
        for p,values in zip(load,q):
            curves.append(dict(geometry=g,division=d,young=e,nu=nu,state=key,load=p,
                               projected=values[0],face=values[1],
                               edge=values[2] if d==4 else np.nan,
                               bulk=bulk,initial_c=row["initial_c"],governing=row["governing"],
                               max_residual=row["max_residual"]))
    return pd.DataFrame(curves)


def analyze(observed,selection,save):
    outputs=[]
    for (g,d),values in observed.groupby(["geometry","division"]):
        read=["projected","face"]+(["edge"] if d==4 else [])
        root=values[values.state.eq(ROOT)]
        threshold={
            "fixed_low":root[root.young.eq(5.02)&root.nu.eq(.48)][read].max().to_numpy()*ETA,
            "fixed_high":root[root.young.eq(46.)&root.nu.eq(.44)][read].max().to_numpy()*ETA,
        }
        assert all(x.min()>0 for x in threshold.values())
        for (e,nu),point in values.groupby(["young","nu"]):
            local=point[point.state.eq(ROOT)]
            threshold["relative"]=local[read].max().to_numpy()*ETA
            root_c=local.initial_c.iloc[0]
            for label,limit in threshold.items():
                capacities={}
                for key,layout in point.groupby("state"):
                    data=layout.sort_values("load")
                    load=data.load.to_numpy()
                    q=data[read].to_numpy()
                    bulk=data.bulk.iloc[0]
                    per=[first_bond(load,q[:,i],l,bulk) for i,l in enumerate(limit)]
                    capacities[key]=(np.array([bulk,*per]),data.initial_c.iloc[0]/root_c,data.governing.iloc[0])
                a,b=selection[g]
                ref=capacities[ROOT][0]
                pa,ra,mode_a=capacities[a]
                pb,rb,mode_b=capacities[b]
                for kind,size in (("bulk",1),("two",3)) if d==2 else (("bulk",1),("two",3),("three",4)):
                    i=np.argmin(pa[:size])
                    j=np.argmin(pb[:size])
                    norm=ref[:size].min()
                    runners=["bulk",*read]
                    outputs.append(dict(geometry=g,division=d,young=e,nu=nu,allowable=label,
                                        evaluation=kind,delta_pp=100.*(pa[i]-pb[j])/norm,
                                        a_pp=100.*(pa[i]/norm-1.),b_pp=100.*(pb[j]/norm-1.),
                                        a_state=a,b_state=b,a_c=ra,b_c=rb,
                                        a_limit=mode_a if i==0 else runners[i],
                                        b_limit=mode_b if j==0 else runners[j]))
    w=pd.DataFrame(outputs)
    if save:
        w.to_csv(path(save),index=False)
    return w


def stages():
    chosen=frozen()
    tasks=[(g,2,e,nu,chosen[g]) for g,e,nu in product(GEOMETRIES,ES,NUS)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        raw=pd.concat(pool.map(run_one,tasks),ignore_index=True)
    raw.to_csv(path("sweep_observed_2x"),index=False)
    runs=analyze(raw,chosen,"sweep_paired_2x")
    later=set((g,4,e,nu,chosen[g]) for g in GEOMETRIES for e,nu in ((5.02,.48),(46.,.44)))
    for (g,nu,label),w in runs[runs.evaluation.eq("two")].groupby(["geometry","nu","allowable"]):
        w=w.sort_values("young")
        roots=list(w.itertuples())
        for a,b in zip(roots,roots[1:]):
            if a.delta_pp*b.delta_pp<0:
                later.update((g,4,e,nu,chosen[g]) for e in (a.young,b.young))
    sites=pd.DataFrame([(g,d,e,nu,*a) for g,d,e,nu,a in sorted(later)],
                       columns=["g","d","e","nu","a","b"])
    sites.to_csv(path("sweep_fine_selection"),index=False)
    print("coarse cases",len(tasks),"fine cases",len(later),flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        exact=pd.concat(pool.map(run_one,sorted(later)),ignore_index=True)
    exact.to_csv(path("sweep_observed_4x"),index=False)
    answer=analyze(exact,chosen,"sweep_paired_4x")
    print(answer[(answer.nu.eq(.44))&answer.evaluation.eq("three")].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    stages()