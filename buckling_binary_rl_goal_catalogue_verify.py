"""Check all steps of frozen target-catalogue witnesses on an eightfold mesh."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_condition_transfer import LOAD_BIAS, SUPPORT_SPAN
from buckling_binary_rl_discrepancy_cohort import RADIUS, CalibratedModel, cases_from_manifest, direct
from buckling_binary_rl_goal_catalogue import TARGET_BUDGET, LayoutCache, endpoint_passes
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import order
from buckling_binary_rl_radius_bidirectional import neighbors
from buckling_binary_rl_reflection_experiment import WEIGHTS
from buckling_binary_rl_relabel import STEM, path, save


CHECKS = (("CB02_Shore70", "joint"), ("CB07_Shore95", "support"))
TAG = "goal_catalogue_cb_holdout_"


def evaluate(job, *, support_span=SUPPORT_SPAN):
    case, scales, scenario, witnesses = job
    set_solver()
    case = replace(case, bias=LOAD_BIAS) if scenario == "joint" else case
    exact = LayoutCache(case, scales, 8, support_span=support_span)
    scores, history = [], []
    for target, route in witnesses.groupby("target"):
        env = CalibratedModel(case, scales, 1, support_span=support_span, target=target)
        route = route.sort_values("step")
        assert np.array_equal(route.step.to_numpy(), np.arange(env.width + 1))
        stats = []
        for step in route.itertuples(index=False):
            layout = env.layout((int(step.removed), int(step.added)))
            record = exact.measure(layout.tobytes(), full=False)
            assert record["force"] < 1.e-7
            stats.append(dict(case=case.name, scenario=scenario, target=target, step=step.step,
                              removed=step.removed, added=step.added, **record))
        passed = all(row["passed"] for row in stats) and endpoint_passes(stats[-1])
        scores.append(dict(case=case.name, scenario=scenario, target=target, verified_8x=passed,
                           steps=env.width, max_axial=max(row["axial"] for row in stats),
                           max_lateral=max(row["lateral"] for row in stats),
                           min_buckling=float(pd.Series([row["buckling"] for row in stats]).min()),
                           final_buckling=stats[-1]["buckling"]))
        history.extend(stats)
        print(scores[-1], flush=True)
    return scores, history


def verify():
    frame = pd.read_csv(path(STEM + TAG + "routes")).query("portfolio == 'ranked' and policy == 'original_q'")
    cases = cases_from_manifest()
    cases_to_verify = [(name, scenario, frame[frame.case.eq(name) & frame.scenario.eq(scenario)])
                       for name, scenario in CHECKS]
    jobs = [(*cases[name], scenario, witnesses) for name, scenario, witnesses in cases_to_verify]
    with ProcessPoolExecutor(max_workers=1) as pool:
        out = list(pool.map(evaluate, jobs))
    for index, suffix in enumerate(("summary", "layouts")):
        save(pd.DataFrame(row for result in out for row in result[index]), TAG + "8x_" + suffix)


def repair():
    set_solver()
    weights = joblib.load(WEIGHTS)
    cases = cases_from_manifest()
    failures = pd.read_csv(path(STEM + TAG + "8x_summary")).query("not verified_8x")
    checked = pd.read_csv(path(STEM + TAG + "8x_layouts"))
    summary, paths = [], []
    for record in failures.itertuples(index=False):
        case, scales = cases[record.case]
        if record.scenario == "joint":
            case = replace(case, bias=LOAD_BIAS)
        fine = CalibratedModel(case, scales, 8, support_span=SUPPORT_SPAN, target=record.target)
        env = CalibratedModel(case, scales, 1, support_span=SUPPORT_SPAN, target=record.target)
        query = checked[checked.case.eq(record.case) & checked.scenario.eq(record.scenario)
                        & checked.target.eq(record.target)]
        for step in query.itertuples(index=False):
            fine.visited[(step.removed, step.added)] = {key: getattr(step, key)
                                                      for key in ("axial", "lateral", "buckling", "force", "eigen", "passed")}
        start, finish = (0, 0), (fine.required,) * 2
        if not (fine.measure(start)["passed"] and endpoint_passes(fine.measure(finish))):
            continue
        for policy in ("energy", "original_immediate", "original_q"):
            def ranked(node):
                env.visited[node] = fine.visited[node]
                allowed = neighbors(env, {node}, RADIUS, True)
                options = [item for item in env.edges(node, include_all=True)[0] if item[0] in allowed]
                return [item[0] for item in order(options, policy, weights)]

            route, queries, stopped = direct(start, finish, ranked, lambda node: fine.measure(node)["passed"],
                                              TARGET_BUDGET)
            key = dict(case=case.name, scenario=record.scenario, target=record.target, policy=policy)
            summary.append(dict(**key, repaired=bool(route), budget_exhausted=stopped, queries=len(queries)))
            for depth, node in enumerate(route or ()):
                paths.append(dict(**key, step=depth, removed=node[0], added=node[1], **fine.visited[node]))
            print(summary[-1], flush=True)
    save(pd.DataFrame(summary), TAG + "8x_repair_summary")
    save(pd.DataFrame(paths), TAG + "8x_repair_paths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    if args.repair:
        repair()
    else:
        verify()
