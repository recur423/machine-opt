"""Evaluate additive choices outside the first-step shortlist with the same second-step rules."""
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import FRESH, FRESH_SHAPES, MATERIALS_FRESH
from exchange_interaction_expanded import modified
from multiload_planning import OBJECTIVES, expand, layout_key, objective
from multiload_value import CASE, phase_ids
from rl_redesign import BASE_LOAD
from rl_topology import Problem


def exact_scores(available, base):
    scores = objective(available,base).min(axis=0)
    reveal = (available/base).min(axis=0)
    return dict(zip((*OBJECTIVES,"reveal_mean_relative","reveal_max_relative"),
                    (*scores,reveal.mean(),reveal.max())))


def extend(first, unverified):
    first = first.set_index("first")
    family, material, warm, seed, division = first[CASE+["seed","division"]].iloc[0]
    phases, shape = MATERIALS_FRESH[material], FRESH_SHAPES[family]
    envs = [Problem(family, load, phases, int(division), shape=shape) for load in FRESH[family]]
    loads = np.column_stack([env.fine.f for env in envs])
    initial, _ = Problem(family, BASE_LOAD[family], phases, int(division), shape=shape).initial(int(warm), int(seed))
    base = first[["initial_a","initial_b"]].iloc[0].to_numpy(dtype=float)
    rows = []
    for index, group in unverified.groupby("additive_full_pool_first"):
        move = first.loc[index]
        action = tuple(np.array(phase_ids(move[name]),dtype=int) for name in ("step1_hard","step1_soft"))+(None,)
        child = modified(initial, action)
        c1, _, _, c2 = expand(envs, int(division), loads, child, 1, layout_key(initial))
        np.testing.assert_allclose(c1, move[["compliance_a","compliance_b"]].to_numpy(dtype=float),rtol=2e-8,atol=0)
        scores = exact_scores(np.vstack((base,c1,c2)),base)
        for _, row in group.iterrows():
            rows.append(dict(**row.to_dict(), extended_ending_ratio=scores[row.objective],
                             extra_branch=True, second_candidates=len(c2)))
    return rows


def main():
    root=Path("results")
    diagnostics=pd.read_csv(root/"multiload_physics_controls.csv")
    extra=[]
    for file_tag, selection in diagnostics.groupby("selection"):
        first=pd.read_csv(root/f"multiload_first_{file_tag}.csv")
        cached=dict(list(first.groupby(CASE,sort=False)))
        missing=selection[~selection.full_pool_first_verified]
        for key, group in missing.groupby(CASE,sort=False):
            extra.extend(extend(cached[key],group))
        known=selection[selection.full_pool_first_verified]
        extra.extend(known.assign(extended_ending_ratio=known.additive_full_pool_ratio,
                                  extra_branch=False,second_candidates=0).to_dict("records"))
    extended=pd.DataFrame(extra)
    assert len(extended)==len(diagnostics)
    extended["global_additive_gain_pp"]=100*(extended.greedy_ratio-extended.extended_ending_ratio)
    extended["search_minus_global_additive_pp"]=100*(extended.extended_ending_ratio-extended.best_ratio)
    extended.to_csv(root/"multiload_additive_full_pool.csv",index=False)
    print(extended.groupby(["selection","objective"]).agg(
        replayed=("extra_branch","sum"), global_gain=("global_additive_gain_pp","mean"),
        search_minus_global_additive=("search_minus_global_additive_pp","mean")).round(5).to_string())


if __name__=="__main__":
    main()

