"""Compare fitted action values with progressively wider mechanics-only search."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from credit_control import MATERIALS_FRESH, save_rows
from multiload_coarse_policy import TEST_LOAD, TEST_SHAPE, TEST_STARTS
from multiload_planning import layout_key
from rl_redesign import BASE_LOAD
from rl_topology import Problem
from strain_exchange import FEATURES, ID, ElasticStrain, expand, features, holder, step_choice
from strain_policy import train_models


def selection(g, available):
    h=g.iloc[available]
    j=np.lexsort((h.coarse_g,h.coarse_s,h.coarse_end))[0]
    return int(h.iloc[j]["index"])


def compare_cached(test, policy):
    lookup=policy.query('holdout=="new_load_and_mesh" and method=="fitted_two"').set_index(ID).action
    result=[]
    for label,g in test.groupby(ID,sort=False):
        assert np.array_equal(g["index"],np.arange(len(g)))
        n=len(g)
        root_calls=1+n
        branch_cost=1+g.second_candidates.to_numpy()
        prior=np.lexsort((g.coarse_g,g.additive_s,g.additive_cost))
        learned=int(lookup.loc[label])
        oracle=g.fine_end.min()
        methods=[("fitted_two",np.array([learned]),learned)]
        for k in (1,2,4,8,16):
            keep=prior[:k]
            methods.append((f"additive_top{k}",keep,selection(g,keep)))
        # Give each load's compliance and strain a representative, along with both aggregate criteria.
        representatives=np.array(list(dict.fromkeys([
            int(prior[0]), int(np.argmin(g.coarse_g_a)), int(np.argmin(g.coarse_g_b)),
            int(np.argmin(g.coarse_s_a)), int(np.argmin(g.coarse_s_b)), int(np.argmin(g.coarse_g)),
        ])))
        for size in (3,6):
            keep=representatives[:size]
            methods.append((f"load_diversity{size}",keep,selection(g,keep)))
        all_indices=np.arange(n)
        methods.append(("full_search",all_indices,selection(g,all_indices)))
        assert root_calls+branch_cost.sum()==g.coarse_factorizations.iloc[0]
        base=g.fine_end.iloc[prior[0]]
        for name,subset,j in methods:
            ratio=g.fine_end.iloc[j]
            result.append(dict(zip(ID,label),method=name,found=j,first_count=n,branches=len(subset),
                               uncached_factorizations=int(root_calls+branch_cost[subset].sum()),
                               final_ratio=ratio,gain_vs_additive_pp=100*(base-ratio),regret_pp=100*(ratio-oracle)))
    return result


class MemoStrain(ElasticStrain):
    def __init__(self, envs, phase, eligible):
        super().__init__(envs,1,phase,eligible)
        self.memo={}

    def solve(self, layout, *, states=False, verify=False):
        key=layout_key(layout)
        if key not in self.memo:
            self.memo[key]=super().solve(layout,states=True,verify=verify)
        return self.memo[key] if states else self.memo[key][0]


def replay(family, material, warm, lookup, model):
    shape=TEST_SHAPE[family]
    paired=TEST_LOAD[family]
    phase=MATERIALS_FRESH[material]
    seed=dict(TEST_STARTS)[warm]
    start,_=Problem(family,BASE_LOAD[family],phase,1,shape=shape).initial(warm,seed)
    coarse_envs=[Problem(family,load,phase,1,shape=shape) for load in paired]
    ref=coarse_envs[0].fine
    support=ref.fixed|np.logical_or.reduce([env.fine.f!=0 for env in coarse_envs])
    eligible=~support[ref.dof].any(axis=1)
    fine_envs=[Problem(family,load,phase,2,shape=shape) for load in paired]
    fine=ElasticStrain(fine_envs,2,phase,eligible)
    initial_fine=fine.solve(start)
    rows=[]
    for method in ("fitted_two","additive_top1","additive_top4","full_search"):
        start_time=perf_counter()
        solver=MemoStrain(coarse_envs,phase,eligible)
        c0,patch,actions,layouts,c1,_=expand(solver,start,0,None)
        x=features(solver,actions,c1,c0,patch,paired)
        frame=pd.DataFrame(x,columns=FEATURES)
        prior=np.lexsort((frame.coarse_g,frame.additive_s,frame.additive_cost))
        k={"fitted_two":1,"additive_top1":1,"additive_top4":4,"full_search":len(actions)}[method]
        eligible_first=(np.array([model.predict(x).argmin()]) if method=="fitted_two" else prior[:k])
        planned=[]
        for j in eligible_first:
            current,_,_,children,after,_=expand(solver,layouts[j],1,c0,layout_key(start))
            if children:
                p=step_choice(after,c0)
                endpoint, measured=children[p],after[p]
            else:
                endpoint, measured=layouts[j],current
            score=holder(c1[j:j+1],measured[None,:],c0)[0]
            planned.append((score,frame.coarse_s.iloc[j],frame.coarse_g.iloc[j],int(j),endpoint))
        j,final=min(planned,key=lambda item:item[:3])[3:]
        elapsed=perf_counter()-start_time
        best=holder(fine.solve(layouts[j])[None,:],fine.solve(final)[None,:],initial_fine)[0]
        expected=lookup.loc[method]
        assert j==int(expected.found)
        np.testing.assert_allclose(best,expected.final_ratio,atol=1e-8,rtol=0)
        rows.append(dict(family=family,material=material,warm=warm,method=method,first=j,terminal=best,
                         unique_coarse_factorizations=solver.calls,additional_fine_factorizations=2,
                         coarse_seconds=elapsed))
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--replay",action="store_true")
    p.add_argument("--external",action="store_true")
    args=p.parse_args()
    path=Path("results")
    group="external" if args.external else "test"
    tag="_external" if args.external else ""
    if args.replay and args.external:
        p.error("independent cases use offline path counting")
    for div in ((2,) if args.external else (2,4)):
        test=pd.read_csv(path/f"strain_exchange_{group}_{div}x.csv")
        policy=pd.read_csv(path/f"strain_exchange_policy_{div}x{tag}.csv")
        data=pd.DataFrame(compare_cached(test,policy))
        data.to_csv(path/f"strain_search_budget_{div}x{tag}.csv",index=False)
        print(div,data.groupby("method").agg(
            gain=("gain_vs_additive_pp","mean"), regret=("regret_pp","mean"),
            mean_factorizations=("uncached_factorizations","mean")).round(4).to_string())
        if div==2:
            lookup=data
    if args.replay:
        train=pd.read_csv(path/"strain_exchange_train_2x.csv")
        model=train_models(train)[1]
        shore=lookup[lookup.material.eq("VeroWhite–Shore70") & lookup.warm.eq(31)]
        records=[]
        for label,g in shore.groupby(ID,sort=False):
            records.extend(replay(*label,g.set_index("method"),model))
            print(label,"replayed",flush=True)
        save_rows(path/"strain_search_budget_replay.csv",records)
        print(pd.DataFrame(records).groupby("method")[["unique_coarse_factorizations","coarse_seconds"]].mean())


if __name__=="__main__":
    main()

