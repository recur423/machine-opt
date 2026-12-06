"""Prospective wall-clock validation of a learned compliance verification schedule."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

import buckling_q4
from buckling_binary_rl_compliance_bound import estimates,static_matrix,symmetric_cycle
from buckling_binary_rl_data import CONFIG,MASKS,REF,lock
from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_radius_exact8 import Checker
from buckling_binary_rl_radius_learn_verify import EPS,LEVELS,MODELS,values
from buckling_binary_rl_radius_pair import bank,choose
from buckling_binary_rl_radius_runtime import select
from buckling_binary_rl_relabel import STEM,path,save
from buckling_latent_sensing import calibrate
from buckling_single_rail import Case


SHAPES=(
    (21,.36,2,.061,.52,.28,.69,7,8),
    (24,.61,2,-.082,.45,.68,.32,8,7),
)
MATERIALS=("Shore70","Shore95")
CASES={}
TAG="radius_live_"
METHODS=("direct","fixed_8","physics","training_best_fixed","one_step","fitted_q")
for i,args in enumerate(SHAPES,1):
    g=f"BZ{i:02d}"
    names=[]
    for material in MATERIALS:
        n=g+"_"+material
        assert n not in CONFIG
        span,tie,width,bias,reserve,xl,xu,hl,hu=args
        CONFIG[n]=Case(n,"binary_radius_live",span,tie,width,bias,material,reserve,xl,xu,hl,hu)
        names.append(n)
    CASES[g]=tuple(names)


class LazyBound:
    def __init__(self,pairs,shape):
        solvers=[]
        for low,high,P in pairs:
            e,f,weak,q,_=low
            hi,force,w,load,reference=high
            sparse=static_matrix(e,shape,weak)
            root=buckling_q4.splu(sparse)
            K=static_matrix(hi,shape,w)
            u=root.solve(np.column_stack((f[e.free],q)))
            precondition=symmetric_cycle(K,P,root)
            solvers.append([(estimates(K,b,P@u[:,k],LEVELS,precondition),reference[k])
                            for k,b in enumerate((force[hi.free],load))])
        self.solvers=solvers

    def step(self,k):
        result=[]
        for patches in self.solvers:
            bounds=[]
            for steps,reference in patches:
                step,lo,_,_=next(steps)
                assert step==k and np.isfinite(lo)
                bounds.append(lo/reference)
            result.append(bounds)
        return np.max(result,axis=0)


def measure(checker,node,method,info,weights):
    start=perf_counter()
    if method=="training_best_fixed":
        rule=weights["best"]
    else:
        rule=method
    if rule=="direct":
        cutoff=0
    elif rule=="physics":
        cutoff=LEVELS.index(8)+1 if max(info["axial_2x"],info["lateral_2x"])>=1.02 else 0
    elif rule.startswith("fixed_"):
        cutoff=LEVELS.index(int(rule.removeprefix("fixed_")))+1
    else:
        cutoff=len(LEVELS)
    trace=dict(info)
    bound=None
    checked=-1
    reject=False
    for stage in range(cutoff):
        if rule in ("one_step","fitted_q"):
            w=weights[rule].get(stage)
            if w is None:
                break
            features=values(pd.DataFrame([trace]),stage)
            direct,refine=w
            if refine.predict(features).item()>=direct.predict(features).item():
                break
        if bound is None:
            bound=LazyBound(checker.pairs,checker.exact.layout(node))
        checked=LEVELS[stage]
        ax,lat=bound.step(checked)
        trace[f"ax_{checked}"]=ax
        trace[f"lat_{checked}"]=lat
        if max(ax,lat)>1.05+EPS:
            reject=True
            break
    if reject:
        accepted=False
    else:
        checker.exact.visited.pop(node,None)
        accepted=checker.exact.measure(node,full=False)["passed"]
    return dict(method=method,passed=bool(accepted),last_iteration=checked,
                type="lower_bound" if reject else "full",wall=perf_counter()-start)


def live(item):
    geom,case,target=item
    set_solver()
    coarse=Model(case,REF,target,2)
    checker=Checker(case,target,"arbitrary_live_"+case)
    weights=joblib.load(MODELS)
    law=coarse.models[0][0].phase
    state=CONFIG[case]
    selected=select(coarse,case)
    draw=np.random.default_rng(30539+int(geom[-2:])+(100 if case.endswith("70") else 0))
    selected=[selected[i] for i in sorted(draw.choice(len(selected),size=min(len(selected),15),replace=False))]
    samples=[]
    outcomes=[]
    for node,stage,response in selected:
        entry=dict(case=case,geometry=geom,target=target,length=state.length,bias=state.bias,
                   link=state.link_position,modulus_ratio=law[0][0]/law[1][0],
                   stage=node[0].bit_count(),required=coarse.width,removed=node[0],added=node[1],
                   axial_2x=response["axial"],lateral_2x=response["lateral"],buckling_2x=response["buckling"],
                   sampling=stage)
        samples.append(entry)
    save(pd.DataFrame(samples),TAG+"samples_"+case)
    for row in samples:
        node=int(row["removed"]),int(row["added"])
        results=[]
        for mode in draw.permutation(METHODS):
            out=measure(checker,node,mode,row,weights)
            results.append(dict(**row,**out))
        assert len({x["passed"] for x in results})==1
        outcomes.extend(results)
    table=pd.DataFrame(outcomes)
    save(table,TAG+"verified_"+case)
    print(case,"sampled",len(samples),table.groupby("method").wall.sum().round(4).to_dict(),flush=True)
    return table


def freeze(workers):
    cases=[n for group in CASES.values() for n in group]
    lock(pd.DataFrame(calibrate(CONFIG[n],validation_rtol=1.e-9) for n in cases),path(STEM+TAG+"cohorts"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(bank,product(cases,MASKS)))
    allowed=pd.DataFrame(choose(g,p) for g,p in CASES.items())
    lock(allowed,path(STEM+TAG+"targets"))
    print(allowed.round(6).to_string(index=False),flush=True)


def run(workers):
    targets=pd.read_csv(path(STEM+TAG+"targets"))
    jobs=[(t.geometry,n,t.target) for t in targets.itertuples(index=False) if t.target!=REF for n in CASES[t.geometry]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        figures=[f.result() for f in as_completed(pool.submit(live,j) for j in jobs)]
    raw=pd.concat(figures,ignore_index=True)
    save(raw,TAG+"verified")
    stats=raw.groupby("method",as_index=False).agg(seconds=("wall","sum"),
             full_calls=("type",lambda t:int(t.eq("full").sum())),proved_reject=("type",lambda t:int(t.eq("lower_bound").sum())),
             layouts=("wall","size"))
    baseline=stats.loc[stats.method.eq("direct"),"seconds"].item()
    stats["percent_saved"]=100*(1-stats.seconds/baseline)
    save(stats,TAG+"summary")
    print(stats.sort_values("seconds").round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","compare"))
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    (freeze if a.stage=="freeze" else run)(a.workers)
