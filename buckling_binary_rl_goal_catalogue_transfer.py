"""Test frozen goal selection in new load paths using independent paired timings."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from itertools import product
from time import perf_counter

import pandas as pd

from buckling_binary_rl_discrepancy_cohort import MATERIALS
from buckling_binary_rl_goal_catalogue import PORTFOLIO_SIZE, endpoint_passes, evaluate
from buckling_binary_rl_goal_catalogue_verify import evaluate as audit_routes
from buckling_binary_rl_reflection_experiment import WEIGHTS
from buckling_binary_rl_relabel import STEM, path, save
from buckling_latent_sensing import calibrate
from buckling_single_rail import Case


TAG = "goal_catalogue_ce_"
SCENARIOS = (("lower_load", -.18, (2, 11)), ("upper_load", .18, (7, 16)))
AUDIT = (("CE01_Shore70", "lower_load"), ("CE02_Shore95", "upper_load"))
WIDEN_AUDIT = (("CE04_Shore70", "lower_load"),)
DESIGNS = (
    (24, .62, 2, .040, .52, .22, .68, 6, 8, 6, 2),
    (27, .55, 0, -.050, .56, .63, .30, 8, 6, 0, 0),
    (33, .34, 5, .110, .49, .37, .59, 6, 7, 0, 0),
    (36, .75, 2, -.065, .60, .35, .64, 8, 6, 14, 3),
)


@dataclass(frozen=True)
class TransferCase(Case):
    secondary_start: int = 0
    secondary_width: int = 0

    def region(self, x, y, nx, ny):
        division = nx // self.length
        second = (x >= self.secondary_start * division) & (
            x < (self.secondary_start + self.secondary_width) * division
        )
        return super().region(x, y, nx, ny) | second


def frozen_inputs():
    pilot = pd.read_csv(path(STEM + "goal_catalogue_cb_coarse"))
    pilot["qualifies"] = pilot.apply(endpoint_passes, axis=1)
    priority = pilot.groupby(["material", "target"], as_index=False).agg(
        qualified=("qualifies", "sum"), median_buckling=("buckling", "median"),
    ).sort_values(["material", "qualified", "median_buckling", "target"],
                  ascending=[True, False, False, True])
    priors = {material: tuple(group.target) for material, group in priority.groupby("material")}
    fingerprint = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    jobs, manifest = [], []
    for (index, values), material in product(enumerate(DESIGNS, 1), MATERIALS):
        size, position, width, bias, reserve, lower, upper, low_height, high_height, second, second_width = values
        case = TransferCase(f"CE{index:02d}_{material}", "catalogue_holdout", size, position, width,
                            bias, material, reserve, lower, upper, low_height, high_height, second, second_width)
        row = calibrate(case, validation_rtol=1.e-9)
        scales = (row["scale_lower"], row["scale_upper"])
        for j, (scenario, shifted_bias, span) in enumerate(SCENARIOS):
            manifest.append(dict(**row, scenario=scenario, applied_bias=shifted_bias, support_lower=span[0],
                                 support_upper=span[1], pilot_prior="|".join(priors[material][:PORTFOLIO_SIZE]),
                                 weights_sha256=fingerprint))
            jobs.append(((case, scales), scenario, shifted_bias, span, priors[material], (index + j) % 2 == 0))
    registry = pd.DataFrame(manifest)
    destination = path(STEM + TAG + "manifest")
    if destination.exists():
        pd.testing.assert_frame_equal(registry, pd.read_csv(destination), check_dtype=False)
    else:
        save(registry, TAG + "manifest")
    return jobs


def paired_case(job):
    physical, scenario, bias, span, prior, reverse = job
    results = [[], [], [], []]
    configurations = [("ranked", False), ("fine_ranked", True)]
    if reverse:
        configurations.reverse()
    for method, fine in configurations + [("prior_ranked", False)]:
        for policy in ("original_q", "energy"):
            if method == "prior_ranked" and policy == "energy":
                continue
            started = perf_counter()
            batch = evaluate((physical, scenario, fine, False), support_span=span, bias=bias,
                             method_filter=(method,), policies=(policy,),
                             prior_targets=prior[:PORTFOLIO_SIZE] if method == "prior_ranked" else None)
            elapsed = perf_counter() - started
            label = dict(benchmark_method=method, benchmark_policy=policy, support_lower=span[0],
                         support_upper=span[1], solve_order_reversed=reverse)
            for i, rows in enumerate(batch):
                results[i].extend(dict(**label, **row, **({"elapsed_seconds": elapsed} if i == 1 else {}))
                                  for row in rows)
    return results


def write_results(results):
    for index, label in enumerate(("endpoints", "scores", "queries", "routes")):
        table = pd.DataFrame(row for case in results for row in case[index])
        if len(table):
            table = table.sort_values(["case", "scenario", "benchmark_method", "benchmark_policy"])
        save(table, TAG + label)


def verify(jobs, *, widened=False):
    prefix = TAG + ("widen_routes_" if widened else "")
    routes = pd.read_csv(path(STEM + prefix + "routes"))
    chosen = routes.query("portfolio == 'ranked' and policy == 'original_q'")
    selected = WIDEN_AUDIT if widened else AUDIT
    checks, pieces = [], []
    for (case, scales), scenario, bias, span, _, _ in jobs:
        if (case.name, scenario) not in selected:
            continue
        witnesses = chosen[chosen.case.eq(case.name) & chosen.scenario.eq(scenario)]
        if len(witnesses):
            summary, history = audit_routes((replace(case, bias=bias), scales, scenario, witnesses), support_span=span)
            pieces.extend(history)
        else:
            summary = []
        checks.extend(summary or [dict(case=case.name, scenario=scenario, target="", verified_8x=None)])
    save(pd.DataFrame(checks), prefix + "8x_summary")
    save(pd.DataFrame(pieces), prefix + "8x_layouts")


def adaptive_case(job):
    physical, scenario, bias, span, prior, _ = job
    return evaluate((physical, scenario, False, False), support_span=span, bias=bias,
                    method_filter=("adaptive_prior",), policies=("original_q",),
                    prior_targets=prior, adaptive_prior=True)


def widening_case(job):
    physical, scenario, bias, span, *_ = job
    return evaluate((physical, scenario, False, False), support_span=span, bias=bias,
                    method_filter=("ranked",), policies=("original_q",), widen_routes=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--freeze-only", action="store_true")
    stage.add_argument("--verify-only", action="store_true")
    stage.add_argument("--verify-widen", action="store_true")
    stage.add_argument("--adaptive-prior", action="store_true")
    stage.add_argument("--widen-routes", action="store_true")
    stage.add_argument("--widen-short", action="store_true")
    args = parser.parse_args()
    jobs = frozen_inputs()
    print("Frozen comparison cases", len(jobs), flush=True)
    if args.verify_only or args.verify_widen:
        verify(jobs, widened=args.verify_widen)
    elif args.adaptive_prior or args.widen_routes or args.widen_short:
        compare = adaptive_case if args.adaptive_prior else widening_case
        name = "adaptive_prior_"
        if not args.adaptive_prior:
            group = ("CE01_", "CE02_") if args.widen_short else ("CE03_", "CE04_")
            jobs = [job for job in jobs if job[0][0].name.startswith(group)]
            name = "widen_short_" if args.widen_short else "widen_routes_"
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(compare, jobs))
        for index, label in ((1, "scores"), (2, "queries"), (3, "routes")):
            save(pd.DataFrame(row for case in results for row in case[index]), TAG + name + label)
    elif not args.freeze_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = [pool.submit(paired_case, job) for job in jobs]
            results = []
            for future in as_completed(pending):
                results.append(future.result())
                write_results(results)
