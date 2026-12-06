"""Independent paired confirmation of terminal screening and route broadening."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import partial
from itertools import product

import numpy as np
import pandas as pd
from scipy.ndimage import label

from buckling_binary_rl_discrepancy_cohort import FULL_BUDGET, MATERIALS, restrict_support
from buckling_binary_rl_goal_catalogue import CATALOGUE, endpoint_passes, evaluate
from buckling_binary_rl_goal_catalogue_verify import evaluate as verify_routes
from buckling_binary_rl_reflection_experiment import WEIGHTS
from buckling_binary_rl_relabel import STEM, path, save
from buckling_latent_sensing import calibrate, model
from buckling_single_rail import HEIGHT, Case, Layout, decode, force


TAG = "goal_catalogue_cf_"
SCENARIOS = (("lower_clamp", .14, (1, 10)), ("upper_clamp", -.16, (8, 17)))
DESIGNS = (
    (24, .43, 0, .037, .49, .24, .61, 7, 7, ((8, 12, 3), (18, 17, 2))),
    (30, .87, 0, -.062, .51, .64, .34, 6, 7, ((26, 27, 3),)),
    (33, .45, 0, .069, .55, .31, .68, 7, 6, ((11, 15, 3), (17, 13, 2))),
    (36, .32, 0, -.043, .57, .58, .27, 8, 6, ((8, 8, 4), (24, 26, 2))),
)
POLICIES = ("energy", "original_immediate", "original_q")
AUDITS = (("CF01_Shore70", "lower_clamp"), ("CF03_Shore95", "upper_clamp"))
PRIOR_AUDIT = (("CF03_Shore70", "lower_clamp"),)
BUDGET_AUDITS = (("CF01_Shore70", "upper_clamp"), ("CF02_Shore95", "lower_clamp"),
                 ("CF03_Shore70", "upper_clamp"), ("CF04_Shore95", "lower_clamp"))


@dataclass(frozen=True)
class WebCase(Case):
    webs: tuple = ()

    def region(self, x, y, nx, ny):
        division = nx // self.length
        shape = super().region(x, y, nx, ny)
        row = y // division
        column = x // division + .5
        between_arms = HEIGHT - self.lower_height - self.upper_height
        height_fraction = (row + .5 - self.lower_height) / between_arms
        for floor, ceiling, width in self.webs:
            centre = floor + height_fraction * (ceiling - floor)
            shape |= (abs(column - centre) <= .5 * width) & (height_fraction > 0) & (height_fraction < 1)
        return shape


def prior_from_ce():
    samples = pd.read_csv(path(STEM + "goal_catalogue_ce_endpoints"))
    samples = samples.query("benchmark_method == 'fine_ranked' and benchmark_policy == 'original_q'").copy()
    samples["qualified"] = samples.apply(endpoint_passes, axis=1)
    summary = samples.groupby(["material", "target"], as_index=False).agg(
        passed=("qualified", "sum"), buckling=("buckling", "median"),
    ).sort_values(["material", "passed", "buckling", "target"], ascending=[True, False, False, True])
    return {material: tuple(group.target) for material, group in summary.groupby("material")}


def validate_geometry(case, span, bias):
    topology = Layout(case)
    assert label(topology.active)[1] == 1
    assert all(topology.design(decode(code)).sum() == topology.n for code in CATALOGUE)
    engine = model(case, 4)
    restrict_support(engine, span)
    mesh = engine.mesh
    left = 2 * np.arange(mesh.ny + 1) * (mesh.nx + 1)
    fixed = np.flatnonzero(~engine.free[left] & ~engine.free[left + 1])
    np.testing.assert_array_equal(fixed, np.arange(4 * span[0], 4 * span[1] + 1))
    loads = force(engine, bias, case.heights).reshape(mesh.ny + 1, mesh.nx + 1, 2)
    low, high = case.heights
    np.testing.assert_allclose([loads[:low*4+1, :, 0].sum(), loads[-high*4-1:, :, 0].sum()],
                               [-.5 + bias, -.5 - bias], atol=1.e-12)
    return hashlib.sha256(topology.active.tobytes()).hexdigest()


def freeze():
    priors = prior_from_ce()
    weights_fingerprint = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    jobs, records = [], []
    for (index, dimensions), material in product(enumerate(DESIGNS, 1), MATERIALS):
        size, position, width, bias, reserve, lower, upper, low_height, high_height, webs = dimensions
        case = WebCase(f"CF{index:02d}_{material}", "catalogue_confirmation", size, position, width,
                       bias, material, reserve, lower, upper, low_height, high_height, webs)
        fitted = calibrate(case, validation_rtol=1.e-9)
        scales = fitted["scale_lower"], fitted["scale_upper"]
        for scenario, applied_bias, span in SCENARIOS:
            digest = validate_geometry(case, span, applied_bias)
            inputs = {**fitted, "webs": repr(webs), "applied_bias": applied_bias}
            records.append(dict(**inputs, scenario=scenario, support_lower=span[0], support_upper=span[1],
                                weights_sha256=weights_fingerprint, domain_sha256=digest,
                                prior="|".join(priors[material]), query_budget=FULL_BUDGET, width_passes="1,all"))
            jobs.append(((case, scales), scenario, applied_bias, span, priors[material]))
    manifest = pd.DataFrame(records)
    destination = path(STEM + TAG + "manifest")
    if destination.exists():
        pd.testing.assert_frame_equal(manifest, pd.read_csv(destination), check_dtype=False)
    else:
        save(manifest, TAG + "manifest")
    return jobs


def compare(job, *, query_budget=FULL_BUDGET, action_policies=POLICIES):
    case, scenario, bias, span, prior = job
    trial_specs = (
        ("ranked", "serial", action_policies),
        ("ranked", "widen", action_policies),
        ("adaptive_prior", "serial", ("original_q",)),
        ("adaptive_prior", "widen", ("original_q",)),
        ("fine_ranked", "serial", ("original_q",)),
        ("fine_ranked", "widen", ("original_q",)),
    )
    cache = {}
    collected = [[], [], [], []]
    for method, traversal, policies in trial_specs:
        adaptive = method == "adaptive_prior"
        output = evaluate((case, scenario, method == "fine_ranked", False), support_span=span, bias=bias,
                          method_filter=(method,), policies=policies, prior_targets=prior if adaptive else None,
                          adaptive_prior=adaptive, widen_routes=traversal == "widen", physics_cache=cache,
                          query_budget=query_budget)
        for group, rows in zip(collected, output, strict=True):
            group.extend(dict(**row, selector=method, traversal=traversal) for row in rows)
    return collected


def compare_rollout(job):
    case, scenario, bias, span, _ = job
    cache = {}
    collected = [[], [], [], []]
    for probe_policy in ("energy", "original_q"):
        output = evaluate((case, scenario, False, False), support_span=span, bias=bias,
                          method_filter=("coarse_rollout",), policies=("original_q",),
                          widen_routes=True, physics_cache=cache, rollout_policy=probe_policy)
        for group, rows in zip(collected, output, strict=True):
            group.extend(dict(**row, selector="coarse_rollout", traversal="widen", probe_policy=probe_policy)
                         for row in rows)
    return collected


def compare_prior_policies(job):
    case, scenario, bias, span, prior = job
    output = evaluate((case, scenario, False, False), support_span=span, bias=bias,
                      method_filter=("adaptive_prior",), policies=("energy", "original_immediate"),
                      prior_targets=prior, adaptive_prior=True, widen_routes=True)
    return [[dict(**row, selector="adaptive_prior", traversal="widen") for row in rows] for rows in output]


def checkpoint(results, *, tag=TAG):
    for index, suffix in enumerate(("endpoints", "scores", "queries", "routes")):
        table = pd.DataFrame(row for block in results for row in block[index])
        order = [field for field in ("case", "scenario", "selector", "traversal", "policy", "target", "step", "query")
                 if field in table]
        if order:
            table = table.sort_values(order)
        save(table, tag + suffix)


def restore_confirmation(jobs, tag, expected_scores):
    prior = [pd.read_csv(path(STEM + tag + suffix)).to_dict("records")
             for suffix in ("endpoints", "scores", "queries", "routes")]
    scores = pd.DataFrame(prior[1])
    group = ["case", "scenario"]
    methods = ["selector", "traversal", "policy"]
    if "probe_policy" in scores:
        methods.append("probe_policy")
    counts = scores.groupby(group).size()
    assert counts.eq(expected_scores).all() and not scores.duplicated(group + methods).any()
    complete = set(counts.index)
    for table in prior:
        assert {(row["case"], row["scenario"]) for row in table} <= complete
    remaining = [job for job in jobs if (job[0][0].name, job[1]) not in complete]
    if len(complete) + len(remaining) != len(jobs):
        raise ValueError("Checkpoint contains cases outside the frozen comparison")
    print(f"Continuing with {len(remaining)} pending cases and {len(complete)} complete results", flush=True)
    return [prior], remaining


def verify(jobs, *, prior_witness=False):
    paths = pd.read_csv(path(STEM + TAG + "routes"))
    selector = "adaptive_prior" if prior_witness else "ranked"
    checks = PRIOR_AUDIT if prior_witness else AUDITS
    tag = TAG + ("prior_" if prior_witness else "")
    paths = paths.query("selector == @selector and traversal == 'widen' and policy == 'original_q'")
    summary, layouts = [], []
    for (case, scales), scenario, bias, span, _ in jobs:
        if (case.name, scenario) not in checks:
            continue
        group = paths[paths.case.eq(case.name) & paths.scenario.eq(scenario)]
        if group.empty:
            summary.append(dict(case=case.name, scenario=scenario, target="", verified_8x=None))
            continue
        reported, steps = verify_routes((replace(case, bias=bias), scales, scenario, group), support_span=span)
        summary.extend(reported)
        layouts.extend(steps)
    save(pd.DataFrame(summary), tag + "8x_summary")
    save(pd.DataFrame(layouts), tag + "8x_layouts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--freeze-only", action="store_true")
    stage.add_argument("--verify-only", action="store_true")
    stage.add_argument("--verify-prior-witness", action="store_true")
    stage.add_argument("--budget-36", action="store_true")
    stage.add_argument("--rollout-sample", action="store_true")
    stage.add_argument("--prior-controls", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    jobs = freeze()
    print("Frozen independent comparison cases", len(jobs), flush=True)
    if args.verify_only or args.verify_prior_witness:
        verify(jobs, prior_witness=args.verify_prior_witness)
    elif not args.freeze_only:
        run = compare
        tag = TAG
        expected_scores = 10
        results = []
        if args.budget_36:
            jobs = [job for job in jobs if (job[0][0].name, job[1]) in BUDGET_AUDITS]
            run = partial(compare, query_budget=36, action_policies=("original_q",))
            tag += "budget36_"
            expected_scores = 6
        if args.rollout_sample:
            jobs = [job for job in jobs if job[0][0].name.startswith("CF03_") or
                    (job[0][0].name.startswith("CF01_") and job[1] == "lower_clamp")]
            run = compare_rollout
            tag += "rollout_sample_"
            expected_scores = 2
        if args.prior_controls:
            run = compare_prior_policies
            tag += "prior_controls_"
            expected_scores = 2
        if args.resume:
            results, jobs = restore_confirmation(jobs, tag, expected_scores)
        if args.workers == 1:
            for job in jobs:
                results.append(run(job))
                checkpoint(results, tag=tag)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                pending = [pool.submit(run, job) for job in jobs]
                for future in as_completed(pending):
                    results.append(future.result())
                    checkpoint(results, tag=tag)
