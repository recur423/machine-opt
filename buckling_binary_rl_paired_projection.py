"""Blind material-paired audit of enriched buckling projection on new states."""
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import DESIGNS,STEM,save,set_solver
from buckling_binary_rl_policy import REF,path
from buckling_binary_rl_reanalysis import Projection


def run():
    set_solver()
    rng = np.random.default_rng(550619)
    targets = pd.read_csv(path(STEM+"targets")).set_index("geometry")
    sample = []
    tasks = []
    for group,names in DESIGNS.items():
        target = targets.loc[group,"target"]
        for n in names:
            q = pd.read_csv(path(STEM+"route_"+n+"_fitted_q")).sort_values("step")
            sample_idx = min(len(q)-1,(len(q)+2)//3)
            row = q.iloc[sample_idx]
            state = int(row.removed),int(row.added)
            env = Model(n,REF,target)
            assert env.measure(state)["passed"]
            options,_ = env.edges(state)
            chosen = rng.choice(len(options),min(len(options),16),replace=False)
            tuples = []
            for i in sorted(chosen):
                key = options[i][0]
                a = (key[0]^state[0]).bit_length()-1
                b = (key[1]^state[1]).bit_length()-1
                removed,added = env.operations[a][2],env.operations[b][3]
                tuples.append((key,removed,added))
                sample.append(dict(geometry=group,case=n,target=target,step=int(row.step),
                                   parent_removed=state[0],parent_added=state[1],removed=key[0],added=key[1]))
            tasks.append((group,n,target,int(row.step),state,tuples))
    save(pd.DataFrame(sample),"projection_actions_frozen")
    all_points = []
    summaries = []
    for group,n,target,step,state,actions in tasks:
        env = Model(n,REF,target)
        origin = env.layout(state)
        edits = sorted({x for _,a,b in actions for x in (a,b)})
        start = perf_counter()
        proj = [Projection(e,f,l,weak,origin,edits) for e,f,weak,l,_ in env.models]
        setup = perf_counter()-start
        points = []
        for key,a,b in actions:
            start = perf_counter()
            ratios = []
            for projection,(_,_,_,_,reference) in zip(proj,env.models):
                flexibility,bound = projection.enriched(a,b)
                ratios.append(np.r_[flexibility/reference[:2],bound/reference[2]])
            predicted = np.stack(ratios)
            quick = perf_counter()-start
            start = perf_counter()
            exact = env.measure(key,full=True)
            compute = perf_counter()-start
            maxima = predicted[:,:2].max(axis=0)
            bound = predicted[:,2].min()
            np.testing.assert_allclose(maxima,[exact["axial"],exact["lateral"]],rtol=2.e-9,atol=1.e-10)
            assert bound>=exact["buckling"]*(1.-4e-9)
            points.append(dict(geometry=group,case=n,target=target,step=step,removed=key[0],added=key[1],
                               buckling_bound=bound,quick_s=quick,exact_s=compute,**exact))
        x = pd.DataFrame(points)
        all_points.append(x)
        summaries.append(dict(geometry=group,case=n,step=step,n=len(x),setup_s=setup,
                              bound_median_error=np.median(abs(x.buckling_bound/x.buckling-1.)),
                              bound_max_error=max(abs(x.buckling_bound/x.buckling-1.)),
                              true_below=int((x.buckling<.95).sum()),bound_below=int((x.buckling_bound<.95).sum()),
                              median_quick_s=x.quick_s.median(),median_exact_s=x.exact_s.median(),
                              spearman=spearmanr(x.buckling_bound,x.buckling).statistic))
        print(n,summaries[-1],flush=True)
    save(pd.concat(all_points,ignore_index=True),"projection_audit_layouts")
    save(pd.DataFrame(summaries),"projection_audit")


if __name__ == "__main__":
    run()
