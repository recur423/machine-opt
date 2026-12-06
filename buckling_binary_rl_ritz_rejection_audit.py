"""Pair full 8x verification with modal screening on frozen material layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd

from buckling_binary_rl_exchange_order_audit import SOURCES
from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_relabel import REF, STEM, path, save
from buckling_binary_rl_ritz_rejection import (
    SAFETY_MARGIN, assemble_candidate, reference_modes, trial_upper_bounds,
)
from buckling_paired_exchange_transitions import CAP, BUCKLING_FLOOR


def frozen_panels():
    keys = ["case", "target", "removed", "added"]
    raw = pd.concat(pd.read_csv(path(STEM + source)) for source in SOURCES[1:])
    unique = raw.drop_duplicates(keys).query("step > 0").copy()
    unique["flexibility"] = unique[["axial", "lateral"]].max(axis=1)
    for (case, target), archive in unique.groupby(["case", "target"]):
        screen = archive[archive.flexibility.le(CAP)]
        failures = screen[screen.buckling.lt(BUCKLING_FLOOR)].sort_values(["step", "removed", "added"])
        if failures.empty:
            continue
        remaining = {(int(r.removed), int(r.added)): r
                     for r in screen[screen.passed].itertuples(index=False)}
        matched = []
        for failure in failures.itertuples(index=False):
            def distance(key):
                record = remaining[key]
                return (abs(record.step - failure.step),
                        (key[0] ^ int(failure.removed)).bit_count()
                        + (key[1] ^ int(failure.added)).bit_count(), key)
            best = min(remaining, key=distance)
            matched.append(remaining.pop(best)._asdict())
        excluded = archive[archive.flexibility.gt(CAP)].nsmallest(1, "flexibility")
        candidates = pd.concat([failures.assign(category4="modal_only"),
                                pd.DataFrame(matched).assign(category4="pass_control"),
                                excluded.assign(category4="static_control")])
        yield case, target, candidates


def probe_candidate(model, node):
    started = perf_counter()
    systems, axial, lateral = assemble_candidate(model, node)
    return systems, axial, lateral, perf_counter() - started


def full_spectrum(model, systems):
    loads, costs = [], []
    for (k, g, factor, ref), (engine, *_) in zip(systems, model.models, strict=True):
        start = perf_counter()
        values, residual, _ = engine.spectrum(k, g, factor, 1)
        assert residual.item() < 1.e-6
        loads.append(values.item() / ref)
        costs.append(perf_counter() - start)
    return np.array(loads), np.array(costs)


def evaluate_candidate(model, modes, candidate):
    node = int(candidate.removed), int(candidate.added)
    systems, axial, lateral, duration = probe_candidate(model, node)
    result = dict(case=candidate.case, target=candidate.target, category4=candidate.category4,
                  step=candidate.step, removed=node[0], added=node[1], axial4=candidate.axial,
                  lateral4=candidate.lateral, buckling4=candidate.buckling,
                  axial=axial, lateral=lateral, steady_seconds=duration)
    if max(axial, lateral) > CAP * (1. + 1.e-10):
        return dict(**result, passed=False, rejection="static", direct_eigen_calls=0,
                    direct_eigen_seconds=0.)
    exact, eigen_seconds = full_spectrum(model, systems)
    projections = [list(trial_upper_bounds(k, g, factor, basis, ref, 2))
                   for (k, g, factor, ref), basis in zip(systems, modes, strict=True)]
    upper, incremental = np.asarray(projections).transpose(2, 1, 0)
    assert np.all(upper + SAFETY_MARGIN >= exact)
    assert np.all(np.diff(upper, axis=0) <= SAFETY_MARGIN)
    first_failure = np.flatnonzero(exact < BUCKLING_FLOOR)
    compliant = not len(first_failure)
    direct_calls = len(exact) if compliant else int(first_failure[0] + 1)
    direct_cost = float(eigen_seconds[:direct_calls].sum())
    for depth in range(3):
        evaluated = upper[:depth + 1]
        times = incremental[:depth + 1].ravel()
        certified_index = np.flatnonzero(evaluated.ravel() < BUCKLING_FLOOR - SAFETY_MARGIN)
        reject = len(certified_index) > 0
        assert not (reject and compliant)
        elapsed = times[:int(certified_index[0]) + 1].sum() if reject else times.sum()
        result.update({f"upper_{depth}": float(evaluated[-1].min()),
                       f"ritz_reject_{depth}": reject,
                       f"ritz_seconds_{depth}": float(elapsed),
                       f"cascade_eigen_calls_{depth}": 0 if reject else direct_calls,
                       f"cascade_eigen_seconds_{depth}": 0. if reject else direct_cost})
    return dict(**result, passed=compliant, buckling=float(exact.min()),
                rejection="none" if compliant else "modal", direct_eigen_calls=direct_calls,
                direct_eigen_seconds=direct_cost)


def evaluate_panel(job):
    case, target, candidates, division, basis_division = job
    set_solver()
    model = Model(case, REF, target, division)
    begin = perf_counter()
    coarse = Model(case, REF, target, basis_division) if basis_division != division else None
    modes = reference_modes(model, coarse)
    setup = perf_counter() - begin
    results = [evaluate_candidate(model, modes, row) for row in candidates.itertuples(index=False)]
    print(case, division, len(results), "candidates; modal failures and two-step rejections:",
          sum(r["rejection"] == "modal" for r in results),
          sum(r.get("ritz_reject_2", False) for r in results), flush=True)
    return results, dict(case=case, target=target, division=division,
                         basis_division=basis_division, reference_seconds=setup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--division", choices=(4, 8), type=int, default=8)
    parser.add_argument("--basis-division", choices=(1, 2, 4, 8), type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    basis_division = args.basis_division or args.division
    if basis_division > args.division:
        parser.error("The mode basis cannot be finer than the evaluation mesh.")
    panels = list(frozen_panels())
    tag = f"ritz_rejection_{args.division}x"
    if basis_division != args.division:
        tag += f"_basis{basis_division}"
    save(pd.concat([candidate for _, _, candidate in panels], ignore_index=True), tag + "_panel")
    tasks = [(*panel, args.division, basis_division) for panel in panels]
    if args.workers == 1:
        output = list(map(evaluate_panel, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            output = list(pool.map(evaluate_panel, tasks))
    frame = pd.DataFrame(row for rows, _ in output for row in rows)
    save(frame, tag + "_queries")
    save(pd.DataFrame([one for _, one in output]), tag + "_setup")
    print(frame.groupby(["case", "category4", "rejection"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
