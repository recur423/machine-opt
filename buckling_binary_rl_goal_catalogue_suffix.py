"""Test post-incumbent goal ordering with paired, independently charged searches."""
import argparse
import hashlib
from dataclasses import replace
from itertools import product
from time import perf_counter

import pandas as pd

from buckling_binary_rl_discrepancy_cohort import FULL_BUDGET, MATERIALS
from buckling_binary_rl_goal_catalogue import endpoint_passes, evaluate
from buckling_binary_rl_goal_catalogue_confirmation import WebCase, checkpoint, validate_geometry
from buckling_binary_rl_goal_catalogue_verify import evaluate as verify_routes
from buckling_binary_rl_reflection_experiment import WEIGHTS
from buckling_binary_rl_relabel import STEM, path, save
from buckling_latent_sensing import calibrate


TAG = "goal_catalogue_cg_"
DESIGNS = (
    (21, .46, 0, .047, .50, .24, .64, 7, 7, ((7, 9, 3),)),
    (24, .60, 0, -.018, .53, .56, .31, 7, 6, ((9, 13, 3), (17, 14, 2))),
    (30, .62, 0, .064, .52, .30, .72, 6, 7, ((7, 10, 2), (21, 24, 3))),
    (33, .47, 0, -.071, .59, .69, .34, 6, 8, ((13, 17, 3), (17, 13, 2), (27, 27, 2))),
)
SCENARIOS = (("lower_clamp", -.21, (2, 10)), ("upper_clamp", -.14, (9, 17)))
AUDITS = (("CG02_Shore70", "lower_clamp"), ("CG03_Shore95", "upper_clamp"))
TIMING_CASES = (("CG02_Shore70", "upper_clamp"), ("CG03_Shore70", "upper_clamp"))


def prior_from_completed_groups():
    ce = pd.read_csv(path(STEM + "goal_catalogue_ce_endpoints")).query(
        "benchmark_method == 'fine_ranked' and benchmark_policy == 'original_q'")
    cf = pd.read_csv(path(STEM + "goal_catalogue_cf_endpoints")).query(
        "selector == 'fine_ranked' and traversal == 'serial'")
    samples = pd.concat([ce, cf], ignore_index=True)
    assert not samples.duplicated(["case", "scenario", "target"]).any()
    samples["qualified"] = samples.apply(endpoint_passes, axis=1)
    summary = samples.groupby(["material", "target"], as_index=False).agg(
        qualified=("qualified", "sum"), buckling=("buckling", "median"),
    ).sort_values(["material", "qualified", "buckling", "target"], ascending=[True, False, False, True])
    return {material: tuple(group.target) for material, group in summary.groupby("material")}


def freeze():
    priors = prior_from_completed_groups()
    fingerprint = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    jobs, records = [], []
    for (index, geometry), material in product(enumerate(DESIGNS, 1), MATERIALS):
        size, position, width, bias, reserve, lower, upper, low_height, high_height, webs = geometry
        case = WebCase(f"CG{index:02d}_{material}", "goal_catalogue_suffix", size, position, width,
                       bias, material, reserve, lower, upper, low_height, high_height, webs)
        fitted = calibrate(case, validation_rtol=1.e-9)
        scales = fitted["scale_lower"], fitted["scale_upper"]
        for scenario, bias, span in SCENARIOS:
            inputs = {**fitted, "webs": repr(webs), "applied_bias": bias}
            records.append(dict(**inputs, scenario=scenario, support_lower=span[0], support_upper=span[1],
                                domain_sha256=validate_geometry(case, span, bias), weights_sha256=fingerprint,
                                prior="|".join(priors[material]), query_budget=FULL_BUDGET,
                                variants="history|suffix_terminal|suffix_rollout"))
            jobs.append(((case, scales), scenario, bias, span, priors[material]))
    manifest = pd.DataFrame(records)
    file = path(STEM + TAG + "manifest")
    if file.exists():
        pd.testing.assert_frame_equal(manifest, pd.read_csv(file), check_dtype=False)
    else:
        save(manifest, TAG + "manifest")
    return jobs


def paired(job):
    case, scenario, bias, span, prior = job
    cache = {}
    combined = [[], [], [], []]
    baseline_prefix = None
    for selector, suffix in (("history", None), ("suffix_terminal", "terminal"), ("suffix_rollout", "original_q")):
        batch = evaluate((case, scenario, False, False), support_span=span, bias=bias,
                         method_filter=("adaptive_prior",), policies=("original_q",), prior_targets=prior,
                         adaptive_prior=True, widen_routes=True, physics_cache=cache, suffix_ranking=suffix)
        score = batch[1][0]
        number = score["first_solution_queries"]
        keys = tuple((row["layout_sha256"], row["target"], row["role"]) for row in batch[2][:number])
        first = score["verified_targets"].split("|")[0]
        prefix = number, first, keys
        if baseline_prefix is None:
            baseline_prefix = prefix
        else:
            assert prefix == baseline_prefix
        for outcome, rows in zip(combined, batch, strict=True):
            outcome.extend(dict(**row, selector=selector, traversal="widen") for row in rows)
    return combined


def verify(jobs):
    routes = pd.read_csv(path(STEM + TAG + "routes")).query("selector == 'suffix_rollout'")
    scores = pd.read_csv(path(STEM + TAG + "scores"))
    summary, layouts = [], []
    requests = [(name, scene, "fixed", None) for name, scene in AUDITS]
    paired_counts = scores.pivot(index=["case", "scenario"], columns="selector", values="verified_routes")
    gains = paired_counts.query("suffix_rollout > history").sort_index()
    if not gains.empty:
        name, scene = gains.index[0]
        row = scores.query("case == @name and scenario == @scene and selector == 'history'").iloc[0]
        requests.append((name, scene, "first_added_case", row.verified_targets.split("|")))
    available = {(case.name, scene): (case, scales, bias, span)
                 for (case, scales), scene, bias, span, _ in jobs}
    for name, scenario, role, excluded in requests:
        case, scales, bias, span = available[name, scenario]
        witness = routes[routes.case.eq(name) & routes.scenario.eq(scenario)]
        if excluded is not None:
            witness = witness[~witness.target.isin(excluded)]
        if witness.empty:
            summary.append(dict(case=name, scenario=scenario, audit_role=role, target="", verified_8x=None))
            continue
        checked, steps = verify_routes((replace(case, bias=bias), scales, scenario, witness), support_span=span)
        summary.extend(dict(**item, audit_role=role) for item in checked)
        layouts.extend(dict(**item, audit_role=role) for item in steps)
    save(pd.DataFrame(summary), TAG + "8x_summary")
    save(pd.DataFrame(layouts), TAG + "8x_layouts")


def time_searches(jobs):
    archived = pd.read_csv(path(STEM + TAG + "scores")).set_index(["case", "scenario", "selector"])
    available = {(case.name, scene): ((case, scales), scene, bias, span, prior)
                 for (case, scales), scene, bias, span, prior in jobs}
    records = []
    for index, key in enumerate(TIMING_CASES):
        case, scenario, bias, span, prior = available[key]
        methods = [("history", None), ("suffix_rollout", "original_q")]
        if index % 2:
            methods.reverse()
        for sequence, (selector, suffix) in enumerate(methods, 1):
            clock = perf_counter()
            batch = evaluate((case, scenario, False, False), support_span=span, bias=bias,
                             method_filter=("adaptive_prior",), policies=("original_q",), prior_targets=prior,
                             adaptive_prior=True, widen_routes=True, suffix_ranking=suffix)
            seconds = perf_counter() - clock
            row = batch[1][0]
            reference = archived.loc[(*key, selector)]
            assert row["exact_queries"] == reference.exact_queries
            assert row["verified_targets"] == reference.verified_targets
            records.append(dict(**row, selector=selector, sequence=sequence, elapsed_seconds=seconds))
    save(pd.DataFrame(records), TAG + "timing_audit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--freeze-only", action="store_true")
    stage.add_argument("--verify-only", action="store_true")
    stage.add_argument("--timing-only", action="store_true")
    options = parser.parse_args()
    jobs = freeze()
    print("Frozen prefix-protection test cases", len(jobs), flush=True)
    if options.verify_only:
        verify(jobs)
    elif options.timing_only:
        time_searches(jobs)
    elif not options.freeze_only:
        collected = []
        for job in jobs:
            collected.append(paired(job))
            checkpoint(collected, tag=TAG)
