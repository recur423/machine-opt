"""Freeze exchange windows from coarse mechanics and score them on new fine-grid solves."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_data import CONFIG
from buckling_binary_rl_exchange_order_audit import intermediate_layouts
from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_reflection import Reflection, score_orientations
from buckling_binary_rl_reflection_experiment import WEIGHTS
from buckling_binary_rl_relabel import FIELDS, REF, STEM, path, save


TAG = "reflection_bt_"
LAYOUTS = ("start", "finish")
# Include the original thresholds and tighter stiffness or buckling requirements.
THRESHOLDS = ((1.05, .95), (1.02, .95), (1.05, .975), (1.05, 1.), (1.02, 1.))


def margin(record):
    return min(1.05 - record["axial"], 1.05 - record["lateral"], record["buckling"] - .95)


def freeze_case(item):
    case, target, trace = item
    set_solver()
    env = Model(case, REF, target)
    windows = []
    for index in np.unique(np.linspace(0, len(trace) - 3, min(7, len(trace) - 2), dtype=int)):
        base, goal = trace[index], trace[index + 2]
        between = intermediate_layouts(base, goal)
        answers = [env.measure(z, full=True) for z in (base, goal, *between)]
        if not (answers[0]["passed"] and answers[1]["passed"]):
            raise ValueError(f"{case}: the archived coarse trajectory no longer qualifies.")
        intermediate = answers[2:]
        split = 0 < sum(r["passed"] for r in intermediate) < 4
        nearest = min(abs(margin(r)) for r in intermediate)
        windows.append(dict(case=case, target=target, stage=index, near_coarse_threshold=nearest,
                            coarse_mixed=split, entry_removed=base[0], entry_added=base[1],
                            exit_removed=goal[0], exit_added=goal[1]))
    first = [item for item in windows if item["stage"] * 2 < len(trace) - 2]
    second = [item for item in windows if item not in first]
    order = lambda x: (not x["coarse_mixed"], x["near_coarse_threshold"], x["stage"])
    return [min(pool, key=order) for pool in (first, second) if pool]


def freeze(workers):
    table = pd.read_csv(path("binary_search_rl_paths_1x")).query("method == 'energy' and quota == 28")
    work = [(case, target, [(int(r.removed), int(r.added))
                            for r in group.sort_values("step").itertuples(index=False)])
            for (case, target), group in table.groupby(["case", "target"])
            if case.startswith("BT") and len(group) >= 3]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [row for batch in pool.map(freeze_case, work) for row in batch]
    manifest = pd.DataFrame(records).sort_values(["case", "stage"])
    file = path(STEM + TAG + "windows")
    if file.exists():
        pd.testing.assert_frame_equal(manifest.reset_index(drop=True),
                                      pd.read_csv(file), check_dtype=False)
    else:
        save(manifest, TAG + "windows")
    print(len(manifest), "coarse-selected windows across", manifest.case.nunique(), "geometries",
          flush=True)


def score_case(item):
    case, target, windows, prior, thresholds = item
    set_solver()
    low = Model(case, REF, target)
    fine = Model(case, REF, target, 4) if prior is None else None
    stored = None if prior is None else {
        (int(row.removed), int(row.added)): {key: getattr(row, key) for key in FIELDS}
        for row in prior.itertuples(index=False)
    }
    mirror = Reflection(CONFIG[case], REF, target)
    weights = joblib.load(WEIGHTS)
    rows, predictions = [], []
    for row in windows.itertuples(index=False):
        base = int(row.entry_removed), int(row.entry_added)
        goal = int(row.exit_removed), int(row.exit_added)
        around = intermediate_layouts(base, goal)
        if fine is None:
            states = {node: stored[node] for node in (base, goal, *around)}
        else:
            states = {node: fine.visited[node] if node in fine.visited else fine.measure(node, full=True)
                      for node in (base, goal, *around)}
        assert all(r["force"] < 1.e-7 and r["eigen"] < 1.e-6 for r in states.values())
        for role, node in zip((*LAYOUTS, *("intermediate",) * 4), states, strict=True):
            rows.append(dict(case=case, target=target, stage=row.stage, role=role,
                             removed=node[0], added=node[1], **states[node]))
        def acceptable(node, cap, floor):
            answer = states[node]
            return max(answer["axial"], answer["lateral"]) <= cap * (1. + 1.e-10) and answer["buckling"] >= floor

        feasible = [(cap, floor) for cap, floor in thresholds
                    if acceptable(base, cap, floor) and acceptable(goal, cap, floor)]
        if not feasible:
            continue
        assert low.measure(base)["passed"]
        candidates = {k: (p, x) for k, p, _, x in low.edges(base, include_all=True)[0] if k in around}
        assert len(around) == len(candidates) == 4
        x = np.stack([v[1] for v in candidates.values()])
        elastic = -np.array([v[0] for v in candidates.values()])
        rankings = {"energy": (elastic, elastic), **score_orientations(weights, x, mirror)}
        for (cap, floor), (name, (original, reflected)) in product(feasible, rankings.items()):
            labels = np.array([acceptable(node, cap, floor) for node in candidates])
            both = []
            for score in (original, reflected):
                # Preserve the solver's elastic tie break in both orientation views.
                order = np.lexsort((np.arange(len(elastic)), -elastic, -score))
                decisions = labels[order]
                first = np.flatnonzero(decisions)
                separation = score[labels, None] - score[None, ~labels]
                both.append(dict(first_same_action=int(order[0]), first_passed=bool(decisions[0]),
                                 checks=int(first[0] + 1) if len(first) else len(order),
                                 correct_pairs=float(np.sum(separation > 0.))
                                 + .5 * np.sum(separation == 0.)))
            predictions.append(dict(case=case, target=target, stage=row.stage, method=name,
                                    compliance_cap=cap, buckling_floor=floor,
                                    accepted=int(labels.sum()), comparisons=int(labels.sum() * (~labels).sum()),
                                    same_first=both[0]["first_same_action"] == both[1]["first_same_action"],
                                    mean_score_gap=abs(original - reflected).mean(),
                                    **{f"{k}_{view}": value for view, result in zip(("original", "reflected"), both)
                                       for k, value in result.items() if k != "first_same_action"}))
    print(case, "windows", len(windows), "4x layouts", len(fine.visited) if fine else len(stored), flush=True)
    return rows, predictions


def verify(workers, rescore=False, sensitivity=False):
    manifest = pd.read_csv(path(STEM + TAG + "windows"))
    previous = pd.read_csv(path(STEM + TAG + "physics")) if rescore or sensitivity else None
    thresholds = THRESHOLDS if sensitivity else THRESHOLDS[:1]
    work = [(case, target, group, None if previous is None else previous[previous.case.eq(case)], thresholds)
            for (case, target), group in manifest.groupby(["case", "target"])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        all_rows = list(pool.map(score_case, work))
    saved = pd.DataFrame(r for rows, _ in all_rows for r in rows)
    scores = pd.DataFrame(r for _, rows in all_rows for r in rows)
    if not sensitivity:
        save(saved, TAG + "physics")
    save(scores, TAG + ("threshold_sensitivity" if sensitivity else "scores"))
    print(scores.groupby(["compliance_cap", "buckling_floor", "method"])[[
          "same_first", "first_passed_original", "first_passed_reflected",
          "checks_original", "checks_reflected", "comparisons", "correct_pairs_original",
          "correct_pairs_reflected"]].sum().to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "verify"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--threshold-sensitivity", action="store_true")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.workers)
    else:
        verify(args.workers, args.rescore, args.threshold_sensitivity)


if __name__ == "__main__":
    main()
