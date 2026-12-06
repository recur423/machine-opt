"""Audit physics-only rankings and two-stage load reveal on the same action trees."""
from pathlib import Path

import numpy as np
import pandas as pd

from multiload_planning import OBJECTIVES, objective
from multiload_value import CASE, phase_ids


def choices(first, second):
    base = first[["initial_a","initial_b"]].iloc[0].to_numpy(dtype=float)
    c_first = first[["compliance_a","compliance_b"]].to_numpy()
    actions = first["first"].to_numpy()
    assert np.array_equal(np.arange(len(actions)), actions)
    changed = [set(phase_ids(a)+phase_ids(b)) for a,b in zip(first.step1_hard, first.step1_soft)]
    pair_c = c_first[:,None,:]+c_first[None,:,:]-base
    valid = np.array([[a.isdisjoint(b) for b in changed] for a in changed])
    scored = objective(c_first, base)
    estimates = objective(pair_c.reshape(-1,2),base).reshape(len(actions),len(actions),len(OBJECTIVES))
    pair_estimates = np.where(valid[:,:,None], estimates, np.inf)
    approximate = np.maximum(0, np.minimum(np.minimum(1,scored),pair_estimates.min(axis=1)))
    searched = first.searched.to_numpy()
    selected = actions[searched]
    logs = dict(list(second.groupby("first",sort=False)))
    terminal = np.empty_like(scored[searched])
    revealed = np.empty((len(selected),2))
    for row,k in enumerate(selected):
        values = logs[k][["compliance_a","compliance_b"]].to_numpy()
        available = np.vstack((base,c_first[k],values))
        terminal[row] = objective(available,base).min(axis=0)
        revealed[row] = (available/base).min(axis=0)
    predicted_reveal = approximate[:, :2]
    names = (*OBJECTIVES, "reveal_mean_relative", "reveal_max_relative")
    approx_with_reveal = np.column_stack((approximate,predicted_reveal.mean(axis=1),predicted_reveal.max(axis=1)))
    completed = np.column_stack((terminal,revealed.mean(axis=1),revealed.max(axis=1)))
    immediate = np.column_stack((scored,scored[:,2:4]))
    rows = []
    for j,name in enumerate(names):
        i = np.argmin(immediate[searched,j])
        tied = np.isclose(immediate[searched,j],immediate[searched,j].min(),rtol=1e-9,atol=0)
        i_add = np.argmin(approx_with_reveal[searched,j])
        all_add = np.argmin(approx_with_reveal[:,j])
        i_best = np.argmin(completed[:,j])
        scores = completed[:,j]
        rows.append(dict(
            objective=name, greedy_first=int(selected[i]), additive_first=int(selected[i_add]),
            best_first=int(selected[i_best]), additive_full_pool_first=int(all_add),
            full_pool_first_verified=bool(searched[all_add]),
            greedy_ratio=scores[i], tie_resolved_greedy_ratio=scores[tied].min(),
            additive_ratio=scores[i_add], best_ratio=scores[i_best],
            additive_full_pool_ratio=(scores[np.searchsorted(selected,all_add)] if searched[all_add] else np.nan),
            planning_pp=100*(scores[i]-scores[i_best]),
            additive_gain_pp=100*(scores[i]-scores[i_add]), additive_regret_pp=100*(scores[i_add]-scores[i_best]),
            tie_regret_pp=100*(scores[i]-scores[tied].min()),
        ))
    return rows


def main():
    root = Path("results")
    results = []
    for suffix in ("2x_width4", "4x_width4_pilot"):
        first = pd.read_csv(root/f"multiload_first_{suffix}.csv")
        second = pd.read_csv(root/f"multiload_second_{suffix}.csv")
        lookup = dict(list(second.groupby(CASE,sort=False)))
        records = [dict(zip(CASE,tag),selection=suffix,**row)
                   for tag, group in first.groupby(CASE,sort=False) for row in choices(group,lookup[tag])]
        results.extend(records)
    output = pd.DataFrame(results)
    output.to_csv(root/"multiload_physics_controls.csv",index=False)
    print(output.groupby(["selection","objective"]).agg(
        starts=("family","size"), planning_pp=("planning_pp","mean"),
        additive_gain_pp=("additive_gain_pp","mean"), additive_regret_pp=("additive_regret_pp","mean"),
        full_pool_first_verified=("full_pool_first_verified","sum"), max_tie_regret_pp=("tie_regret_pp","max"),
    ).round(5).to_string())


if __name__=="__main__":
    main()

