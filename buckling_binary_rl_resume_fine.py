"""Resume the primary fine-grid evaluation from frozen coarse paths and physical responses."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

import buckling_q4

from buckling_binary_rl_features import Model
from buckling_binary_rl_policy import REF, path


STEM = "binary_search_rl_"
METRICS = ("axial", "lateral", "buckling", "force", "eigen", "passed")
CACHED = ("topology_paths_4x", "factorized_paths_4x", "wide_reference_path_4x",
          "BT09_online_guard_path", "BT09_online_guard_attempts")


def save(frame, file):
    draft = file.with_suffix(".csv.tmp")
    frame.to_csv(draft, index=False)
    draft.replace(file)


def verify_case(job):
    name, target, runs, raw = job
    point_file = path(STEM + "checkpoint_4x_" + name)
    buckling_q4.splu = partial(splu, permc_spec="MMD_AT_PLUS_A")
    env = Model(name, REF, target, 4)
    cache = {}
    for source in (*CACHED, "checkpoint_4x_" + name):
        file = path(STEM + source)
        if not file.exists():
            continue
        table = pd.read_csv(file)
        rows = table[table.case.eq(name)]
        if "target" in rows:
            rows = rows[rows.target.eq(target)]
        elif not (name == "BT09" and target == "s100110"):
            continue
        key = "added" if "added" in rows else "installed"
        for row in rows.dropna(subset=["buckling", "eigen"]).to_dict("records"):
            mask = (int(row["removed"]), int(row[key]))
            vals = {k: row[k] for k in METRICS}
            if mask in cache:
                old = cache[mask]
                assert old["passed"] == vals["passed"]
                np.testing.assert_allclose([old[k] for k in METRICS[:3]],
                                           [vals[k] for k in METRICS[:3]], rtol=1.e-8, atol=1.e-10)
            cache[mask] = vals
    outcomes = []
    trajectories = []
    actually_solved = 0
    expected = len(raw.drop_duplicates(["removed", "added"]))
    records = {}

    def checkpoint():
        save(pd.DataFrame(dict(case=name, target=target, removed=state[0], added=state[1], **vals)
                          for state, vals in records.items()), point_file)

    for settings in runs.to_dict("records"):
        group = raw[raw.method.eq(settings["method"]) & raw.quota.eq(settings["quota"])].sort_values("step")
        prefix = 0
        failed = False
        last_gain = None
        for stage, r, a in group[["step", "removed", "added"]].itertuples(index=False, name=None):
            mask = (int(r), int(a))
            if mask not in cache:
                cache[mask] = env.measure(mask, full=True)
                assert cache[mask]["force"] < 1.e-7 and cache[mask]["eigen"] < 1.e-6
                actually_solved += 1
                records[mask] = cache[mask]
                if actually_solved % 16 == 0:
                    checkpoint()
            vals = records.setdefault(mask, cache[mask])
            if not failed and vals["passed"]:
                prefix = int(stage)
                last_gain = vals["buckling"] - 1.
            else:
                failed = True
            trajectories.append(dict(case=name, target=target, method=settings["method"],
                                     quota=settings["quota"], step=int(stage), removed=mask[0], added=mask[1], **vals))
        assert last_gain is not None
        outcomes.append(dict(**settings, verified_prefix=prefix, progress_4x=prefix/settings["steps"],
                             first_failure=failed, complete_4x=prefix == settings["steps"], verified_gain=last_gain))
    assert len(records) == expected
    checkpoint()
    save(pd.DataFrame(outcomes), path(STEM + "verified_checkpoint_" + name))
    print(name, "resolved", expected, "layouts; newly solved", actually_solved, flush=True)
    return outcomes, trajectories


def evaluate(workers):
    coarse = pd.read_csv(path(STEM + "coarse"))
    raw = pd.read_csv(path(STEM + "paths_1x"))
    assert len(coarse) == 96 and coarse.groupby("case").size().eq(8).all()
    order = ("BT09", "BT12", "BT11", "BT10", "BT08", "BT06", "BT05", "BT04", "BT03", "BT01", "BT02", "BT07")
    tasks = [(name, coarse[coarse.case.eq(name)].target.unique().item(),
              coarse[coarse.case.eq(name)], raw[raw.case.eq(name)]) for name in order]
    rows = []
    points = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed(pool.submit(verify_case, task) for task in tasks):
            per_case, per_step = future.result()
            rows.extend(per_case)
            points.extend(per_step)
    summary = pd.DataFrame(rows).sort_values(["case", "quota", "method"])
    trajectories = pd.DataFrame(points).sort_values(["case", "quota", "method", "step"])
    save(summary, path(STEM + "verified"))
    save(trajectories, path(STEM + "paths_4x"))
    print(summary.groupby(["quota","method"])[["complete_4x","progress_4x","complete_coarse",
          "trial_layouts","verified_gain","projection_factorizations"]].mean().round(5).to_string(), flush=True)
    rng = np.random.default_rng(1799)
    differences = []
    for q, a in summary.groupby("quota"):
        for key in ("complete_4x", "progress_4x", "verified_gain", "trial_layouts"):
            wide = a.pivot(index="case", columns="method", values=key)
            for baseline in ("energy", "continuity", "immediate"):
                effect = wide.fitted_q.astype(float) - wide[baseline].astype(float)
                lo, hi = np.quantile(rng.choice(effect, (20000, len(effect))).mean(axis=1), [.025, .975])
                differences.append(dict(quota=q, policy="fitted_q", control=baseline, metric=key,
                                        effect=effect.mean(), low=lo, high=hi))
    save(pd.DataFrame(differences), path(STEM + "paired"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    config = parser.parse_args()
    evaluate(config.workers)
