"""Fit two-step action values and test them on held-out geometry or materials."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from credit_control import FRESH_SHAPES, MATERIALS_FRESH


CASE = ["family", "material", "warm"]
METHODS = ("exact_immediate", "additive_pair", "fitted_immediate", "fitted_two_step",
           "fitted_additive_residual", "two_step_search")


def phase_ids(cells):
    return tuple(int(v) for v in cells.split())


def geometry(family):
    nx, ny = FRESH_SHAPES[family]
    y, x = np.indices((ny, nx))
    active = (x < nx//2) | (y >= ny//2) if family == "bracket" else np.ones_like(x, dtype=bool)
    return np.c_[x[active]/(nx-1), y[active]/(ny-1)]


def values(first, second):
    family, material, _, = first[CASE].iloc[0]
    coords = geometry(family)
    base = first[["initial_a", "initial_b"]].iloc[0].to_numpy(dtype=float)
    endpoints = first[["compliance_a", "compliance_b"]].to_numpy() / base
    phase_changes = [(phase_ids(a), phase_ids(r))
                     for a, r in zip(first.step1_hard, first.step1_soft)]
    sites = [set(a+r) for a, r in phase_changes]
    pair_ratios = endpoints[:, None, :] + endpoints[None, :, :] - 1
    assert np.isfinite(pair_ratios).all()
    allowed = np.array([[a.isdisjoint(b) for b in sites] for a in sites])
    assert not allowed.diagonal().any()
    worst = endpoints.max(axis=1)
    one = np.minimum(1., worst)
    additive_end = np.where(allowed, pair_ratios.max(axis=2), np.inf).min(axis=1)
    additive = np.minimum(one, additive_end)
    # Keep unphysical linear extrapolations out of the predicted compliance range.
    additive = np.maximum(0., additive)
    adds = np.stack([coords[list(a)].mean(axis=0) for a, _ in phase_changes])
    drops = np.stack([coords[list(r)].mean(axis=0) for _, r in phase_changes])
    (hard, _), (soft, _) = MATERIALS_FRESH[material]
    sorted_response = np.sort(endpoints, axis=1)
    features = np.c_[endpoints, sorted_response, np.abs(np.diff(endpoints, axis=1)),
                     additive, allowed.sum(axis=1)/len(sites), adds, drops,
                     np.linalg.norm(adds-drops, axis=1),
                     [len(a) for a, _ in phase_changes],
                     np.full(len(adds), np.log(hard/soft)),
                     np.full(len(adds), np.log(base[1]/base[0]))]
    paths = {}
    for parent, g in second.groupby("first"):
        score = (g[["compliance_a", "compliance_b"]].to_numpy()/base).max(axis=1)
        best_row = int(np.argmin(score))
        paths[int(parent)] = (float(score[best_row]), int(g.iloc[best_row].second))
    mask = first.searched.to_numpy()
    actual = []
    seconds = []
    for j, retain in zip(first.loc[mask, "first"], one[mask]):
        child, child_id = paths.get(j, (np.inf, -2))
        actual.append(min(retain, child))
        seconds.append(child_id if child < retain else (-1 if retain<1 else -2))
    stats = first.loc[mask, CASE+["first"]].assign(
        raw_first=worst[mask],
        immediate=one[mask],
        additive=additive[mask],
        terminal=actual,
        second=seconds,
    ).reset_index(drop=True)
    return stats, features[mask]


def fit(x, y):
    return ExtraTreesRegressor(n_estimators=160, max_depth=5, min_samples_leaf=6,
                               max_features=1., random_state=1263, n_jobs=1).fit(x, y)


def evaluate_split(meta, features, dimension, holdout):
    train = meta[dimension].ne(holdout).to_numpy()
    keep = ~train
    train_meta = meta[train]
    x = features[train]
    models = [fit(x, train_meta.immediate), fit(x, train_meta.terminal),
              fit(x, train_meta.terminal-train_meta.additive)]
    scores = meta.loc[keep].copy()
    immediate, delayed, residual = [model.predict(features[keep]) for model in models]
    scores["exact_immediate"] = scores.raw_first
    scores["additive_pair"] = scores.additive
    scores["fitted_immediate"] = immediate
    scores["fitted_two_step"] = np.minimum(delayed, scores.immediate)
    scores["fitted_additive_residual"] = np.minimum(scores.additive+residual, scores.immediate)
    scores["two_step_search"] = scores.terminal
    records = []
    for tag, starts in scores.groupby(CASE, sort=False):
        baseline = starts.loc[starts.exact_immediate.idxmin()]
        top = starts.terminal.min()
        assert top <= baseline.terminal + 1e-12
        for name in METHODS:
            row = starts.loc[starts[name].idxmin()]
            records.append(dict(zip(CASE, tag), holdout_kind=dimension, holdout=holdout,
                                train_starts=train_meta.groupby(CASE).ngroups, train_actions=len(train_meta),
                                test_actions=len(starts), method=name,
                                first=int(row["first"]), second=int(row["second"]),
                                immediate=float(row.immediate), additive=float(row.additive),
                                terminal=float(row.terminal), optimum=float(top),
                                improvement_pp=100*(baseline.terminal-row.terminal),
                                search_regret_pp=100*(row.terminal-top)))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--division", type=int, default=2)
    parser.add_argument("--width", type=int, default=4)
    args = parser.parse_args()
    suffix = f"_{args.division}x_width{args.width}.csv"
    root = Path("results")
    first, second, summary = [pd.read_csv(root/(f"multiload_{tag}"+suffix))
                              for tag in ("first", "second", "planning")]
    data, mechanical = [], []
    paired = dict(list(second.groupby(CASE, sort=False)))
    truth = summary[summary.objective=="max_relative"].set_index(CASE)
    for tag, group in first.groupby(CASE, sort=False):
        stats, features = values(group, paired[tag])
        assert stats.shape[0]==truth.loc[tag,"searched_first"]
        np.testing.assert_allclose([stats.terminal.min(), stats.loc[stats.raw_first.idxmin(),"terminal"]],
                                   truth.loc[tag,["best_ratio","greedy_ratio"]].to_numpy(dtype=float),
                                   atol=2e-12, rtol=0)
        data.append(stats)
        mechanical.append(features)
    meta, features = pd.concat(data, ignore_index=True), np.vstack(mechanical)
    result = []
    for dimension in ("family", "material"):
        for holdout in meta[dimension].unique():
            result.extend(evaluate_split(meta, features, dimension, holdout))
    output = pd.DataFrame(result)
    assert len(output)==len(data)*2*len(METHODS)
    output.to_csv(root/("multiload_rl_holdout"+suffix), index=False)
    groups = output.groupby(["holdout_kind","method"], sort=False)
    print(groups.agg(final_ratio=("terminal","mean"), improvement_pp=("improvement_pp","mean"),
                     wins=("improvement_pp",lambda x:(x>.01).sum()),
                     losses=("improvement_pp",lambda x:(x<-.01).sum()),
                     regret_pp=("search_regret_pp","mean")).round(4).to_string())


if __name__ == "__main__":
    main()

