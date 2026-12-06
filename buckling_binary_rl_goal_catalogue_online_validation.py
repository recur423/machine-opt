"""Independently time and check the combined candidate and eigensolver modules."""
import argparse
import hashlib
from itertools import permutations, product
from time import perf_counter

import numpy as np
import pandas as pd

from buckling_binary_rl_discrepancy_cohort import FULL_BUDGET, MATERIALS, RADIUS
from buckling_binary_rl_goal_catalogue import endpoint_passes, evaluate
from buckling_binary_rl_goal_catalogue_confirmation import WebCase, checkpoint, validate_geometry
from buckling_binary_rl_reflection import operations
from buckling_binary_rl_goal_catalogue_suffix import prior_from_completed_groups
from buckling_binary_rl_goal_catalogue_warm_audit import WarmModes
from buckling_binary_rl_reflection_experiment import WEIGHTS
from buckling_binary_rl_relabel import REF, STEM, path, save
from buckling_latent_sensing import calibrate
from buckling_paired_exchange_transitions import BUCKLING_FLOOR, CAP


TAG = "goal_catalogue_ch_"
DESIGNS = (
    (21, .52, 0, .035, .48, .29, .58, 7, 6, ((8, 11, 2), (15, 15, 2))),
    (24, .58, 0, -.035, .55, .56, .35, 6, 7, ((10, 13, 3), (15, 12, 2))),
    (30, .77, 0, .042, .43, .35, .69, 8, 6, ((22, 25, 3),)),
    (36, .49, 0, -.025, .62, .61, .31, 7, 7, ((9, 13, 3), (19, 17, 2), (30, 30, 2))),
)
SCENARIOS = (("lower_clamp", .12, (1, 9)), ("upper_clamp", -.12, (8, 16)))
EIGHTFOLD_CASES = ("CH01_Shore70", "CH02_Shore95")
METHODS = ("history", "suffix", "suffix_warm")
ORDERS = tuple(permutations(METHODS))


def freeze():
    jobs, records = [], []
    prior = prior_from_completed_groups()
    weights = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    for (index, values), (material_id, material) in product(enumerate(DESIGNS, 1), enumerate(MATERIALS)):
        size, position, width, bias, reserve, lower, upper, low_height, high_height, webs = values
        case = WebCase(f"CH{index:02d}_{material}", "online_validation", size, position, width,
                       bias, material, reserve, lower, upper, low_height, high_height, webs)
        fitted = calibrate(case, validation_rtol=1.e-9)
        scales = fitted["scale_lower"], fitted["scale_upper"]
        scenario, applied_bias, span = SCENARIOS[(index + material_id + 1) % len(SCENARIOS)]
        domain = validate_geometry(case, span, applied_bias)
        order_index = (index - 1) * len(MATERIALS) + material_id
        divisions = (4, 8) if case.name in EIGHTFOLD_CASES else (4,)
        for division in divisions:
            order = ORDERS[(order_index + (3 if division == 8 else 0)) % len(ORDERS)]
            records.append(dict(**{**fitted, "webs": repr(webs)}, scenario=scenario, applied_bias=applied_bias,
                                support_lower=span[0], support_upper=span[1], division=division,
                                method_order="|".join(order), prior="|".join(prior[material]),
                                weights_sha256=weights, domain_sha256=domain, query_budget=FULL_BUDGET))
            jobs.append(((case, scales), scenario, applied_bias, span, prior[material], division, order))
    manifest = pd.DataFrame(records)
    destination = path(STEM + TAG + "manifest")
    if destination.exists():
        pd.testing.assert_frame_equal(manifest, pd.read_csv(destination), check_dtype=False)
    else:
        save(manifest, TAG + "manifest")
    return sorted(jobs, key=lambda job: job[-2])


def compare_online(job):
    physical, scenario, bias, span, prior, division, order = job
    outputs = {}
    combined = [[], [], [], []]
    for position, method in enumerate(order, 1):
        warm = WarmModes() if method == "suffix_warm" else None
        started = perf_counter()
        outcome = evaluate((physical, scenario, False, False), support_span=span, bias=bias,
                           method_filter=("adaptive_prior",), policies=("original_q",),
                           prior_targets=prior, adaptive_prior=True, widen_routes=True,
                           suffix_ranking=None if method == "history" else "original_q",
                           spectrum_solver=warm, fine_division=division)
        elapsed = perf_counter() - started
        outputs[method] = outcome
        warm_starts = warm.warm_starts if warm else 0
        cold_starts = warm.cold_starts if warm else 2 * (1 + sum(np.isfinite(row["eigen"]) for row in outcome[2]))
        fallbacks = warm.fallbacks if warm else 0
        for index, rows in enumerate(outcome):
            details = (dict(elapsed_seconds=elapsed, run_order=position, warm_starts=warm_starts,
                            cold_starts=cold_starts, fallbacks=fallbacks) if index == 1 else {})
            combined[index].extend(dict(**row, selector=method, traversal="widen", **details) for row in rows)
    return combined, check_outputs(outputs, physical[0].name, scenario, division)


def check_outputs(outputs, name, scenario, division):
    history, cold, warm = (outputs[method] for method in METHODS)
    query_fields = ("layout_sha256", "target", "role", "query", "passed")
    route_fields = ("target", "step", "removed", "added")

    def trace(rows, fields):
        return [tuple(row[field] for field in fields) for row in rows]

    history_first = history[1][0]["first_solution_queries"]
    suffix_first = cold[1][0]["first_solution_queries"]
    first_equal = (history_first == suffix_first and
                   trace(history[2][:history_first], query_fields) == trace(cold[2][:suffix_first], query_fields))
    query_equal = trace(cold[2], query_fields) == trace(warm[2], query_fields)
    route_equal = trace(cold[3], route_fields) == trace(warm[3], route_fields)
    values_equal = False
    relative_error = np.nan
    if query_equal:
        original = np.array([[row[k] for k in ("axial", "lateral", "buckling")] for row in cold[2]])
        reused = np.array([[row[k] for k in ("axial", "lateral", "buckling")] for row in warm[2]])
        values_equal = bool(np.allclose(original, reused, rtol=1.e-8, atol=0., equal_nan=True))
        present = np.isfinite(original) & np.isfinite(reused)
        if present.any():
            relative_error = np.max(np.abs(reused[present] / original[present] - 1.))
    return dict(case=name, scenario=scenario, division=division, first_query_prefix_equal=first_equal,
                warm_query_sequence_equal=query_equal, warm_route_equal=route_equal,
                physical_values_equal=values_equal, max_relative_error=relative_error)


def resume(jobs):
    scores = pd.read_csv(path(STEM + TAG + "scores"))
    checks = pd.read_csv(path(STEM + TAG + "checks"))
    fields = ["case", "scenario", "division"]
    counts = scores.groupby(fields).size()
    assert counts.eq(len(METHODS)).all() and not scores.duplicated(fields + ["selector"]).any()
    complete = set(counts.index)
    assert set(checks.set_index(fields).index) == complete
    previous = [pd.read_csv(path(STEM + TAG + label)).to_dict("records") if label != "endpoints" else []
                for label in ("endpoints", "scores", "queries", "routes")]
    pending = [job for job in jobs if (job[0][0].name, job[1], job[-2]) not in complete]
    assert len(complete) + len(pending) == len(jobs)
    return [previous], checks.to_dict("records"), pending


def audit_tables(jobs):
    scores, queries, routes, checks = [pd.read_csv(path(STEM + TAG + suffix))
                                      for suffix in ("scores", "queries", "routes", "checks")]
    keys = ["case", "scenario", "division", "selector"]
    assert not scores.duplicated(keys).any()
    assert len(checks) == len(jobs) and not checks.duplicated(keys[:3]).any()
    assert len(scores) == len(jobs) * len(METHODS) and scores.exact_queries.le(FULL_BUDGET).all()
    assert scores.set_index(keys).exact_queries.sort_index().equals(queries.groupby(keys).size().sort_index())
    cases = {case.name: case for (case, _), *_ in jobs}
    for (name, _, _, _, target), frame in routes.groupby(keys + ["target"]):
        _, _, moves = operations(cases[name], REF, target)
        frame = frame.sort_values("step")
        assert frame.step.tolist() == list(range(len(moves) + 1))
        assert frame.passed.all() and frame.force.lt(1.e-7).all() and frame.eigen.lt(1.e-6).all()
        assert frame[["axial", "lateral"]].le(CAP * (1. + 1.e-10)).all().all()
        assert frame.buckling.ge(BUCKLING_FLOOR).all() and endpoint_passes(frame.iloc[-1])
        masks = frame[["removed", "added"]].to_numpy(dtype=int).tolist()
        assert masks[0] == [0, 0] and masks[-1] == [(1 << len(moves)) - 1] * 2
        for previous, current in zip(masks, masks[1:]):
            drop, add = (before ^ after for before, after in zip(previous, current))
            assert drop.bit_count() == add.bit_count() == 1
            assert (drop & previous[0]) == (add & previous[1]) == 0
            assert abs(moves[drop.bit_length() - 1][1] - moves[add.bit_length() - 1][1]) <= RADIUS
    assert routes.groupby(keys + ["target"]).ngroups == scores.verified_routes.sum()
    print(f"Audited {len(scores)} matched runs and {int(scores.verified_routes.sum())} route records", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    jobs = freeze()
    print(f"Frozen online comparisons {len(jobs)}", flush=True)
    if args.audit_only:
        audit_tables(jobs)
    elif not args.freeze_only:
        data, checks = [], []
        if args.resume:
            data, checks, jobs = resume(jobs)
        for job in jobs:
            rows, audit = compare_online(job)
            data.append(rows)
            checks.append(audit)
            checkpoint(data, tag=TAG)
            save(pd.DataFrame(checks), TAG + "checks")
            print("Paired comparison", audit, flush=True)
