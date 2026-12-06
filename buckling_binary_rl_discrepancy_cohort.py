"""Freeze and test discrepancy search on new paired material configurations."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_delayed_branch_audit import first_choices
from buckling_binary_rl_discrepancy import discrepancy_search
from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import order
from buckling_binary_rl_radius_bidirectional import neighbors
from buckling_binary_rl_reflection import operations
from buckling_binary_rl_reflection_experiment import WEIGHTS
from buckling_binary_rl_relabel import REF, STEM, path, save
from buckling_latent_sensing import calibrate, model, patches, probe_load
from buckling_paired_exchange_transitions import BUCKLING_FLOOR, CAP
from buckling_q4 import Buckling
from buckling_single_rail import HEIGHT, Case, force


TARGET = "s200000"
RADIUS = 1
DIVISION = 4
TAG = "discrepancy_cb_"
FULL_BUDGET = 24

# Fixed local perturbations of the earlier CA04 geometry. No outcomes enter this table.
DESIGNS = (
    (18, .41, 2, .079, .59, .29, .73, 7, 8),
    (18, .41, 3, .091, .59, .29, .73, 7, 8),
    (18, .44, 2, .097, .55, .30, .74, 7, 8),
    (21, .41, 2, .091, .59, .29, .73, 7, 8),
    (18, .41, 2, .091, .59, .29, .73, 8, 7),
    (21, .38, 2, .097, .61, .27, .71, 7, 8),
    (18, .38, 1, .067, .62, .33, .67, 7, 7),
    (24, .43, 2, .085, .56, .31, .71, 8, 8),
)
MATERIALS = ("Shore70", "Shore95")


def assigned_cases():
    for i, (span, position, width, skew, reserve, xlo, xhi, hlo, hhi) in enumerate(DESIGNS, 1):
        for material in MATERIALS:
            name = f"CB{i:02d}_{material}"
            yield Case(name, "discrepancy_holdout", span, position, width, skew,
                       material, reserve, xlo, xhi, hlo, hhi)


def restrict_support(engine, support_span):
    mesh = engine.mesh
    rows = np.arange(mesh.ny + 1)
    left = 2 * rows * (mesh.nx + 1)
    lower, upper = np.asarray(support_span) * engine.division
    release = left[(rows < lower) | (rows > upper)]
    mesh.free[release] = mesh.free[release + 1] = True
    mesh.fixed[release] = mesh.fixed[release + 1] = False


class CalibratedModel(Model):
    """Build a new case from its frozen record, reusing the Q4 measures and action features."""

    def __init__(self, case, scales, division, *, phases=None, support_span=None, target=TARGET):
        self.cap, self.floor = CAP, BUCKLING_FLOOR
        self.length = case.length
        self.base, _, self.operations = operations(case, REF, target)
        self.tags = np.asarray(self.operations, dtype=int)
        self.width = len(self.operations)
        self.required = (1 << self.width) - 1
        self.geometry = np.array([case.length, case.link_position, case.link_width, case.bias,
                                  case.reserve_lower, case.reserve_x_lower, case.reserve_x_upper,
                                  case.lower_height, case.upper_height, case.tag == "Shore95"])
        self.visited = {}
        self.static_solves = self.spectrum_solves = self.projection_checks = 0
        self.projection_seconds = 0.
        engine = (model(case, division) if phases is None
                  else Buckling(case.length, HEIGHT, division, phases, domain=case.region))
        if support_span is not None:
            restrict_support(engine, support_span)
        axial = force(engine, case.bias, case.heights)
        lateral = probe_load(engine, case)[engine.free]
        self.models = []
        for patch, multiplier in zip(patches(case, engine), scales, strict=True):
            weak = np.where(patch, multiplier, 1.)
            k, g, factor, u, *_ = engine.assemble(self.base, axial, soft_scale=weak)
            first = engine.spectrum(k, g, factor, 1)[0].item()
            reference = np.array([axial @ u, lateral @ factor.solve(lateral), first])
            self.models.append((engine, axial, weak, lateral, reference))


def freeze():
    table = pd.DataFrame(calibrate(case, validation_rtol=1.e-9) for case in assigned_cases())
    table["radius"] = RADIUS
    table["division"] = DIVISION
    table["target"] = TARGET
    destination = path(STEM + TAG + "manifest")
    if destination.exists():
        pd.testing.assert_frame_equal(table, pd.read_csv(destination), check_dtype=False)
    else:
        save(table, TAG + "manifest")
    print("Frozen cases", len(table), flush=True)


def make_graph(choices, start, end):
    adjacency = defaultdict(set)
    for first, second in choices.items():
        adjacency[start].add(first)
        adjacency[first].update(second)
        for middle in second:
            adjacency[middle].add(end)
    return adjacency


def direct(start, finish, ranked, measure, budget=None):
    """Chronological backtracking under the same candidate rank and cache rule."""
    observed = {start: True, finish: True}
    expanded, queried = set(), []
    exhausted = False

    def visit(node):
        nonlocal exhausted
        if node == finish:
            return [node]
        if node in expanded:
            return None
        expanded.add(node)
        for k in ranked(node):
            if k not in observed:
                if budget is not None and len(queried) == budget:
                    exhausted = True
                    return None
                observed[k] = measure(k)
                queried.append(k)
            if observed[k]:
                tail = visit(k)
                if tail is not None:
                    return [node, *tail]
                if exhausted:
                    return None
        return None

    return visit(start), queried, exhausted


def bank(item):
    case, scales = item
    set_solver()
    exact = CalibratedModel(case, scales, DIVISION)
    columns = {1 << i: int(action[1]) for i, action in enumerate(exact.operations)}
    entry = (0, 0)
    # All consecutive groups of three target columns define a window.
    exits = [(7 << index,) * 2 for index in range(exact.width - 2)]
    windows, physical = [], []
    for index, endpoint in enumerate(exits):
        possible = first_choices(entry, endpoint, columns, RADIUS)
        graph = make_graph(possible, entry, endpoint)
        candidates = {entry, endpoint} | set(graph) | set().union(*graph.values())
        responses = {k: exact.visited[k] if k in exact.visited else exact.measure(k, full=True)
                     for k in sorted(candidates)}
        assert all(v["force"] < 1.e-7 and v["eigen"] < 1.e-6 for v in responses.values())
        accepted = lambda k: bool(responses[k]["passed"])
        if not accepted(entry):
            raise ValueError(f"{case.name}: original layout failed its own reference thresholds.")
        base = dict(case=case.name, geometry=case.name.split("_")[0], material=case.tag,
                    division=DIVISION, window=index, end_removed=endpoint[0], end_added=endpoint[1],
                    anchor_passed=accepted(endpoint))
        end_paths = {first for first, middle in possible.items()
                     if accepted(first) and any(accepted(z) for z in middle)}
        immediate = {first for first in possible if accepted(first)}
        windows.append(dict(**base, route_exists=accepted(endpoint) and bool(end_paths),
                            passed_first_choices=len(immediate), viable_first_choices=len(end_paths),
                            immediately_safe_dead_ends=len(immediate - end_paths)))
        for k, value in responses.items():
            physical.append(dict(**base, removed=k[0], added=k[1], **value))
    print(case.name, len(exits), "windows", len(exact.visited), "fine layouts", flush=True)
    return windows, physical


def cases_from_manifest():
    manifest = pd.read_csv(path(STEM + TAG + "manifest")).set_index("name")
    cases = list(assigned_cases())
    assert manifest.index.is_unique and set(manifest.index) == {item.name for item in cases}
    return {case.name: (case, manifest.loc[case.name, ["scale_lower", "scale_upper"]].to_numpy(float))
            for case in cases}


def measure(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(bank, cases_from_manifest().values()))
    save(pd.DataFrame(r for group, _ in out for r in group), TAG + "windows")
    save(pd.DataFrame(r for _, group in out for r in group), TAG + "physics")


def replay():
    set_solver()
    cases = cases_from_manifest()
    info = pd.read_csv(path(STEM + TAG + "windows"))
    physics = pd.read_csv(path(STEM + TAG + "physics"))
    weights = joblib.load(WEIGHTS)
    scores, queries = [], []
    for name, windows in info.groupby("case"):
        case, scales = cases[name]
        coarse = CalibratedModel(case, scales, 1)
        columns = {1 << i: int(action[1]) for i, action in enumerate(coarse.operations)}
        observed = {}
        for win in windows.itertuples(index=False):
            if not win.anchor_passed:
                continue
            labels = {(int(x.removed), int(x.added)): x._asdict() for x in
                      physics[physics.case.eq(name) & physics.window.eq(win.window)].itertuples(index=False)}
            entry, endpoint = (0, 0), (int(win.end_removed), int(win.end_added))
            graph = make_graph(first_choices(entry, endpoint, columns, RADIUS), entry, endpoint)

            def from_parent(node):
                if node not in observed:
                    coarse.visited[node] = labels[node]
                    assert labels[node]["passed"]
                    observed[node] = coarse.edges(node, include_all=True)[0]
                return [row for row in observed[node] if row[0] in graph[node]]

            def passes(node):
                return bool(labels[node]["passed"])

            for policy, algorithm in product(("energy", "original_immediate", "original_q"), ("dfs", "lds")):
                def ranked(node):
                    return [row[0] for row in order(from_parent(node), policy, weights)]
                start = perf_counter()
                if algorithm == "dfs":
                    route, tests, _ = direct(entry, endpoint, ranked, passes)
                else:
                    trial = discrepancy_search(entry, endpoint, ranked, passes)
                    route, tests = trial.route, trial.queries
                duration = perf_counter() - start
                assert bool(route) == win.route_exists and len(set(tests)) == len(tests)
                if route:
                    assert all(b in graph[a] and passes(b) for a, b in zip(route, route[1:]))
                result = dict(**win._asdict(), policy=policy, algorithm=algorithm, queries=len(tests),
                              reached=bool(route), replay_seconds=duration)
                for cost in (2, 3, 4, 6, 8, 12, 16):
                    result[f"within_{cost}"] = bool(route and len(tests) <= cost)
                scores.append(result)
                queries.extend(dict(case=name, window=win.window, policy=policy, algorithm=algorithm,
                                    attempt=i + 1, removed=k[0], added=k[1], passed=passes(k))
                               for i, k in enumerate(tests))
    report = pd.DataFrame(scores)
    save(report, TAG + "scores")
    save(pd.DataFrame(queries), TAG + "queries")
    reachable = report[report.reached]
    print(info[["anchor_passed", "route_exists", "immediately_safe_dead_ends"]].sum().to_dict())
    print(reachable.groupby(["policy", "algorithm"])[["queries", "within_2", "within_4"]].sum().to_string(),
          flush=True)


def full_case(item, *, support_span=None, schedulers=("dfs", "lds")):
    case, scales, known = item
    set_solver()
    exact = CalibratedModel(case, scales, DIVISION, support_span=support_span)
    coarse = CalibratedModel(case, scales, 1, support_span=support_span)
    entry, goal = (0, 0), (exact.required,) * 2
    anchor = dict(case=case.name, geometry=case.name.split("_")[0], material=case.tag,
                  target=TARGET, division=DIVISION, radius=RADIUS,
                  steps=exact.width, budget=FULL_BUDGET)
    reused, paid = set(), set()

    def measure_layout(node):
        if node not in exact.visited:
            if node in known:
                verdict = known[node].copy()
                if max(verdict["axial"], verdict["lateral"]) > CAP * (1. + 1.e-10):
                    # The search's direct check exits after a failed compliance test.
                    verdict["eigen"] = verdict["buckling"] = np.nan
                exact.visited[node] = verdict
                reused.add(node)
            else:
                verdict = exact.measure(node)
                paid.add(node)
            assert verdict["force"] < 1.e-7
            if np.isfinite(verdict["eigen"]):
                assert verdict["eigen"] < 1.e-6
            else:
                assert not verdict["passed"] and max(verdict["axial"], verdict["lateral"]) > CAP
        return exact.visited[node]["passed"]

    assert measure_layout(entry)
    anchor["anchor_passed"] = measure_layout(goal)
    if not anchor["anchor_passed"]:
        anchor.update(reused_layouts=len(reused), newly_solved_layouts=len(paid))
        print(case.name, "terminal fails exact verification", flush=True)
        return anchor, [], []
    weights = joblib.load(WEIGHTS)
    choices = {}
    result, history = [], []
    for policy, algorithm in product(("energy", "original_immediate", "original_q"), schedulers):
        def ranked(node):
            if node not in choices:
                coarse.visited[node] = exact.visited[node]
                feasible = neighbors(coarse, {node}, RADIUS, True)
                choices[node] = [row for row in coarse.edges(node, include_all=True)[0] if row[0] in feasible]
                assert {x[0] for x in choices[node]} == set(feasible)
            return [row[0] for row in order(choices[node], policy, weights)]

        if algorithm == "dfs":
            route, tests, timed_out = direct(entry, goal, ranked, measure_layout, FULL_BUDGET)
        else:
            trial = discrepancy_search(entry, goal, ranked, measure_layout, budget=FULL_BUDGET)
            route, tests, timed_out = trial.route, trial.queries, trial.budget_exhausted
        assert len(set(tests)) == len(tests) <= FULL_BUDGET
        if route:
            assert len(route) == exact.width + 1
            assert all(exact.visited[k]["passed"] for k in route)
        result.append(dict(**anchor, policy=policy, algorithm=algorithm,
                           reached=bool(route), exhausted_graph=not (route or timed_out),
                           budget_exhausted=timed_out, queries=len(tests),
                           with_eigensolves=sum(np.isfinite(exact.visited[node]["eigen"]) for node in tests)))
        history.extend(dict(**anchor, policy=policy, algorithm=algorithm, query=i + 1,
                            removed=k[0], added=k[1], **exact.visited[k]) for i, k in enumerate(tests))
    print(case.name, "reused", len(reused), "newly solved", len(paid),
          [(r["policy"], r["algorithm"], r["reached"], r["queries"]) for r in result], flush=True)
    anchor.update(reused_layouts=len(reused), newly_solved_layouts=len(paid))
    return anchor, result, history


def full(workers):
    prior = pd.read_csv(path(STEM + TAG + "physics")).drop_duplicates(["case", "removed", "added"])
    fields = ("axial", "lateral", "buckling", "force", "eigen", "passed")
    jobs = [(case, scales, {(int(r.removed), int(r.added)): {k: getattr(r, k) for k in fields}
                            for r in prior[prior.case.eq(name)].itertuples(index=False)})
            for name, (case, scales) in cases_from_manifest().items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(full_case, jobs))
    save(pd.DataFrame(base for base, _, _ in out), TAG + "full_anchors")
    results = pd.DataFrame(row for _, batch, _ in out for row in batch)
    save(results, TAG + "full_scores")
    save(pd.DataFrame(row for _, _, batch in out for row in batch), TAG + "full_queries")
    print(results.groupby(["policy", "algorithm"])[["reached", "queries", "with_eigensolves"]]
          .sum().to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "measure", "replay", "full"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "measure":
        measure(args.workers)
    elif args.stage == "replay":
        replay()
    else:
        full(args.workers)
