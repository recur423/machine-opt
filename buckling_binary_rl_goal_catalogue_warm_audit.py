"""Measure exact buckling solves started from a previously verified mode."""
import argparse
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

from buckling_binary_rl_discrepancy_cohort import CalibratedModel
from buckling_binary_rl_goal_catalogue import FINAL_BUCKLING_FLOOR, evaluate as search_catalogue
from buckling_binary_rl_goal_catalogue_confirmation import freeze
from buckling_binary_rl_goal_catalogue_suffix import TIMING_CASES, freeze as freeze_search_cases
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_relabel import STEM, path, save
from buckling_paired_exchange_transitions import BUCKLING_FLOOR


TAG = "goal_catalogue_spectrum_warm_"
SAMPLES = (
    ("CF01_Shore70", "lower_clamp", "s000002", "goal_catalogue_cf_8x_layouts", 4, None),
    ("CF03_Shore70", "lower_clamp", "s000200", "goal_catalogue_cf_prior_8x_layouts", 4, None),
    ("CF03_Shore70", "lower_clamp", "s000200", "goal_catalogue_cf_prior_8x_layouts", 8, 6),
)


def solve(stiffness, compression, factor, start):
    calls = 0

    def inverse(x):
        nonlocal calls
        calls += 1
        return factor.solve(x)

    operator = LinearOperator(stiffness.shape, matvec=inverse, dtype=float)
    began = perf_counter()
    values, vectors = eigsh(compression, M=stiffness, Minv=operator, k=1, which="LA", tol=1.e-9, v0=start)
    elapsed = perf_counter() - began
    v = vectors[:, 0]
    elastic = values[0] * (stiffness @ v)
    residual = np.linalg.norm(compression @ v - elastic) / np.linalg.norm(elastic)
    assert values[0] > 0. and residual < 1.e-6
    return 1. / values[0], v, elapsed, calls, residual


def evaluate(physical, scenario, bias, span, target, rows, division):
    case, scales = physical
    env = CalibratedModel(replace(case, bias=bias), scales, division, support_span=span, target=target)
    previous = [None] * len(env.models)
    results = []
    for record in rows.itertuples(index=False):
        state = env.layout((int(record.removed), int(record.added)))
        for patch, (engine, force, soft, _, reference) in enumerate(env.models):
            start = perf_counter()
            k, g, factor, _, residual, _ = engine.assemble(state, force, soft_scale=soft)
            assert residual < 1.e-7
            assembly = perf_counter() - start
            start = perf_counter()
            cold = np.random.default_rng(1841).normal(size=k.shape[0])
            initialization = {"cold": perf_counter() - start}
            old = previous[patch]
            initial = {"cold": cold}
            if old is not None:
                started = perf_counter()
                initial["warm"] = old / np.linalg.norm(old) + .01 * cold / np.linalg.norm(cold)
                initialization["warm"] = initialization["cold"] + perf_counter() - started
            methods = list(initial)
            if (patch + record.step) % 2 == 0:
                methods.reverse()
            checked = {name: solve(k, g, factor, initial[name]) for name in methods}
            previous[patch] = checked.get("warm", checked["cold"])[1]
            if old is None:
                continue
            np.testing.assert_allclose(checked["warm"][0], checked["cold"][0], rtol=1.e-8)
            for method in methods:
                value, _, eig_time, inverses, eig_residual = checked[method]
                results.append(dict(case=case.name, scenario=scenario, target=target, division=division,
                                    step=record.step, patch=patch, method=method, assembly_s=assembly,
                                    eigen_s=eig_time, initialization_s=initialization[method],
                                    inverse_calls=inverses, residual=eig_residual,
                                    normalized_buckling=value/reference[2]))
    return results


class WarmModes:
    """Reuse the preceding mode of the same softening mask for adjacent layouts."""

    def __init__(self):
        self.last = {}
        self.warm_starts = self.cold_starts = self.fallbacks = 0

    def __call__(self, key, patch, reference, engine, stiffness, compression, factor):
        previous = self.last.get(patch)
        layout = np.frombuffer(key, dtype=bool)
        result = None
        if previous is not None and np.count_nonzero(layout != previous[0]) == 2:
            self.warm_starts += 1
            vector = previous[1]
            random = np.random.default_rng(1841).normal(size=len(vector))
            start = vector / np.linalg.norm(vector) + .01 * random / np.linalg.norm(random)
            try:
                value, vector, _, _, error = solve(stiffness, compression, factor, start)
                margin = min(abs(value / reference - cut) for cut in (BUCKLING_FLOOR, FINAL_BUCKLING_FLOOR))
                if margin > 1.e-6:
                    result = np.array([value]), np.array([error]), vector[:, None]
            except (ArpackNoConvergence, AssertionError):
                pass
            if result is None:
                self.fallbacks += 1
        if result is None:
            self.cold_starts += 1
            result = engine.spectrum(stiffness, compression, factor, 1)
        self.last[patch] = layout, result[2][:, 0].copy()
        return result


def run_search_audit():
    indexed = {(physical[0].name, scene): (physical, scene, bias, span, prior)
               for physical, scene, bias, span, prior in freeze_search_cases()}
    records = []
    for index, key in enumerate(TIMING_CASES):
        physical, scenario, bias, span, prior = indexed[key]
        outputs = {}
        methods = ("cold", "warm") if index % 2 == 0 else ("warm", "cold")
        for sequence, method in enumerate(methods, 1):
            warm = WarmModes() if method == "warm" else None
            start = perf_counter()
            outcome = search_catalogue((physical, scenario, False, False), support_span=span, bias=bias,
                                       method_filter=("adaptive_prior",), policies=("original_q",),
                                       prior_targets=prior, adaptive_prior=True, widen_routes=True,
                                       suffix_ranking="original_q", spectrum_solver=warm)
            elapsed = perf_counter() - start
            outputs[method] = outcome
            records.append(dict(**outcome[1][0], sequence=sequence, method=method, elapsed_s=elapsed,
                                warm_starts=warm.warm_starts if warm else 0,
                                cold_starts=warm.cold_starts if warm else None,
                                fallbacks=warm.fallbacks if warm else 0))
        cold, warm = outputs["cold"], outputs["warm"]
        assert cold[1] == warm[1]
        fields = ["layout_sha256", "target", "role", "passed"]
        exact, seeded = pd.DataFrame(cold[2]), pd.DataFrame(warm[2])
        pd.testing.assert_frame_equal(exact[fields], seeded[fields])
        np.testing.assert_allclose(exact.buckling, seeded.buckling, rtol=1.e-8)
        route_fields = ["target", "step", "removed", "added"]
        pd.testing.assert_frame_equal(pd.DataFrame(cold[3])[route_fields], pd.DataFrame(warm[3])[route_fields])
    save(pd.DataFrame(records), TAG + "search_audit")


def run_path_audit():
    set_solver()
    registry = {(case.name, scene): ((case, scales), bias, span) for (case, scales), scene, bias, span, _ in freeze()}
    output = []
    for case, scenario, target, source, division, cutoff in SAMPLES:
        rows = pd.read_csv(path(STEM + source)).query("case == @case and scenario == @scenario and target == @target")
        rows = rows.sort_values("step")
        assert rows.step.to_list() == list(range(len(rows))) and len(rows) > 1
        if cutoff is not None:
            rows = rows[rows.step.le(cutoff)]
        physical, bias, span = registry[case, scenario]
        output.extend(evaluate(physical, scenario, bias, span, target, rows, division))
        print(f"Completed {case} on {division}x grid", flush=True)
    results = pd.DataFrame(output)
    save(results, TAG + "timing")
    print(results.groupby(["division", "method"])[["eigen_s", "inverse_calls"]].sum().to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual-search", action="store_true")
    if parser.parse_args().actual_search:
        run_search_audit()
    else:
        run_path_audit()
