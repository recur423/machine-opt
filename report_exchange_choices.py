"""Quantify the opportunity for two-action planning in an enumerated exchange pool."""
from pathlib import Path

import numpy as np
import pandas as pd


GROUP = ["family", "case", "material", "warm"]
TRUE_GAIN_MARGIN = 1e-12


def compare(group):
    actions = pd.concat([
        group[["action_i", "first_gain"]].set_axis(["action", "gain"], axis=1),
        group[["action_j", "second_gain"]].set_axis(["action", "gain"], axis=1),
    ])
    levels = actions.groupby("action").gain.agg(["min", "max"])
    assert (levels["max"] - levels["min"]).max() < TRUE_GAIN_MARGIN
    best_gain = levels["max"].max()
    greedy_actions = levels.index[levels["max"] >= best_gain - TRUE_GAIN_MARGIN]
    partners = group[group.action_i.isin(greedy_actions) | group.action_j.isin(greedy_actions)]
    assert not partners.empty
    best_single = max(0., best_gain)
    best_pair = group.combined_gain.max()
    greedy = max(best_single, partners.combined_gain.max())
    optimum = max(best_single, best_pair)
    additive_order = group.assign(additive=group.first_gain+group.second_gain).sort_values(
        ["additive", "action_i", "action_j"], ascending=[False, True, True]
    )
    additive_pick = additive_order.iloc[0]
    additive_end = max(best_single, additive_pick.combined_gain)
    return dict(
        pairs=len(group), actions=len(levels), greedy_partners=len(partners),
        single_gain=best_single, greedy_gain=greedy, additive_gain=additive_end,
        best_gain=optimum, planning_pp=100*(optimum-greedy),
        additive_regret_pp=100*(optimum-additive_end),
        best_extra_vs_one_pp=100*(optimum-best_single),
    )


def main():
    root = Path("results")
    raw = pd.read_csv(root/"exchange_interaction_expanded.csv")
    records = [dict(zip(GROUP, key), **compare(group)) for key, group in raw.groupby(GROUP, sort=False)]
    results = pd.DataFrame(records)
    assert len(results) == 48 and results.pairs.sum() == len(raw) == 514
    results.to_csv(root/"exchange_planning_opportunity.csv", index=False)
    metrics = ["planning_pp", "additive_regret_pp", "best_extra_vs_one_pp"]
    print(results[metrics].agg(["mean", "max"]).to_string())
    print("starts greater than 0.01 pp", results[metrics].gt(.01).sum().to_dict())
    print(results.groupby("material")[metrics].mean().to_string())
    per_group = results.groupby(GROUP[:-1])[metrics].mean().to_numpy()
    draws = np.random.default_rng(2241).integers(len(per_group), size=(10_000, len(per_group)))
    print("group bootstrap lower and upper bounds", np.quantile(per_group[draws].mean(axis=1), [.025, .975], axis=0))


if __name__ == "__main__":
    main()

