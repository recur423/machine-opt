"""Use a fourfold compliance lower bound to reject coarse-passing actions."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

import buckling_q4

from buckling_binary_rl_compliance_bound import estimates,lift,prolongation,static_matrix,symmetric_cycle
from buckling_binary_rl_paired_material import LIMIT,STEM,WEIGHTS,check_case,rank_margin,save,set_solver
from buckling_binary_rl_features import quality
from buckling_binary_rl_policy import SAME_BEAM,path,search
from buckling_direct_stage_data import MASKS,build
from buckling_latent_sensing import probe_load


CASES = ("BV02_Shore70","BV03_Shore95")
MODES = ("energy_margin","immediate","fitted_q")
TRIGGER = 1.02


class ComplianceGate:
    def __init__(self,case):
        self.case = case
        self.models = None
        self.reports = []
        self.precompute_s = 0.
        self.total_s = 0.

    def __call__(self,env,state,values):
        if max(values["axial"],values["lateral"])<TRIGGER:
            return True
        stamp = perf_counter()
        design = env.layout(state)
        if self.models is None:
            self.models = []
            for coarse_model,h in zip(env.models,MASKS):
                coarse,f0,w0,q0,_ = coarse_model
                geometry,fine,_,f,w = build(self.case,h,4)
                q = probe_load(fine,geometry)
                reference = static_matrix(fine,env.base,w)
                factor = buckling_q4.splu(reference)
                loads = (f,q)
                norms = tuple(x[fine.free]@factor.solve(x[fine.free]) for x in loads)
                P = prolongation(coarse,fine)
                self.models.append((coarse,f0,w0,q0,fine,w,loads,norms,P))
            self.precompute_s = perf_counter()-stamp
        bounds = []
        for coarse,f0,w0,q0,fine,w,loads,norms,P in self.models:
            k0 = static_matrix(coarse,design,w0)
            factor = buckling_q4.splu(k0)
            k = static_matrix(fine,design,w)
            precondition = symmetric_cycle(k,P,factor)
            outputs = []
            for source,load,denom in zip((f0[coarse.free],q0),loads,norms):
                trial = np.zeros(coarse.mesh.n)
                trial[coarse.free] = factor.solve(source)
                lower = next(estimates(k,load[fine.free],lift(coarse,fine,trial),(8,),precondition))[1]
                outputs.append(lower/denom)
            bounds.append(outputs)
        axial,lateral = np.max(bounds,axis=0)
        accepted = max(axial,lateral)<=1.05*(1.+1.e-10)
        elapsed = perf_counter()-stamp
        self.total_s += elapsed
        self.reports.append(dict(case=self.case,removed=state[0],added=state[1],step=state[0].bit_count(),
                                 axial_1x=values["axial"],lateral_1x=values["lateral"],
                                 lower_axial_4x=axial,lower_lateral_4x=lateral,
                                 accepted=accepted,elapsed_s=elapsed))
        return accepted


def job(item):
    case,target,method = item
    set_solver()
    weights = joblib.load(WEIGHTS)
    chooser = rank_margin if method=="energy_margin" else quality
    policy = "energy" if method=="energy_margin" else method
    guard = ComplianceGate(case)
    row,route = search(case,target,policy,LIMIT,SAME_BEAM,weights,beam_key=chooser,gate=guard)
    row.update(method=method,guard_calls=len(guard.reports),guard_rejected=sum(not x["accepted"] for x in guard.reports),
               guard_elapsed=guard.total_s,guard_precompute=guard.precompute_s)
    states = [dict(case=case,target=target,method=method,step=i,removed=s[0],added=s[1])
              for i,s in enumerate(route)]
    probes = [dict(method=method,**s) for s in guard.reports]
    print(case,method,row["coarse_prefix"],"/",row["steps"],row["guard_rejected"],flush=True)
    return row,states,probes


def check_new(task):
    import buckling_binary_rl_paired_material as paired
    paired.STEM = STEM+"sieve_"
    return check_case(task)


def run():
    targets = pd.read_csv(path(STEM+"targets")).set_index("geometry")
    runs = [(case,targets.loc[case.split("_")[0],"target"],method) for case,method in product(CASES,MODES)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(job,runs))
    stats = pd.DataFrame([r for r,_,_ in outcomes])
    trace = pd.DataFrame([q for _,states,_ in outcomes for q in states])
    save(stats,"sieve_coarse")
    save(trace,"sieve_paths_1x")
    save(pd.DataFrame([p for _,_,checks in outcomes for p in checks]),"sieve_checks")
    jobs = [(case,p.target.unique().item(),p,trace[trace.case.eq(case)]) for case,p in stats.groupby("case")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        fine = list(pool.map(check_new,jobs))
    summary = pd.concat([x for x,_ in fine],ignore_index=True)
    save(summary,"sieve_verified")
    save(pd.concat([p for _,p in fine],ignore_index=True),"sieve_paths_4x")
    print(summary[["case","method","coarse_prefix","verified_prefix","trial_layouts","guard_calls",
                   "guard_rejected","guard_elapsed"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
