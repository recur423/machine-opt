"""Compare fixed and diversified target catalogues under changed support conditions."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
from itertools import combinations, product

import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_condition_transfer import GEOMETRIES, LOAD_BIAS, SUPPORT_SPAN
from buckling_binary_rl_discrepancy_cohort import (
    DIVISION, FULL_BUDGET, RADIUS, TARGET, CalibratedModel, cases_from_manifest, direct,
)
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import order
from buckling_binary_rl_radius_bidirectional import neighbors
from buckling_binary_rl_reflection_experiment import WEIGHTS
from buckling_binary_rl_relabel import save
from buckling_single_rail import Layout, ZERO, children, decode, encode


CATALOGUE = tuple(encode(node) for node in children(ZERO))
PORTFOLIO_SIZE = 3
TARGET_BUDGET = 12
FINAL_BUCKLING_FLOOR = 1.
HOLDOUT_GEOMETRIES = ("CB02", "CB06", "CB07")


class LayoutCache(CalibratedModel):
    def layout(self, key):
        return np.frombuffer(key, dtype=bool)


class BudgetExhausted(Exception):
    pass


def endpoint_passes(record):
    return record["passed"] and record["buckling"] >= FINAL_BUCKLING_FLOOR - 1.e-9


def performance_ranking(coarse):
    return sorted(coarse, key=lambda code: (
        not endpoint_passes(coarse[code]), -np.nan_to_num(coarse[code]["buckling"], nan=-np.inf),
        max(coarse[code]["axial"], coarse[code]["lateral"]), code,
    ))


def portfolios(layouts, coarse):
    ranked = performance_ranking(coarse)
    diverse = [ranked[0]]
    remaining = ranked[1:]
    while len(diverse) < PORTFOLIO_SIZE:
        code = min(remaining, key=lambda k: (
            not endpoint_passes(coarse[k]),
            -min(np.count_nonzero(layouts[k] != layouts[old]) for old in diverse), ranked.index(k),
        ))
        diverse.append(code)
        remaining.remove(code)
    return {"fixed": [TARGET], "ranked": ranked[:PORTFOLIO_SIZE], "diverse": diverse}


def ordered_neighbors(env, node, policy, weights):
    allowed = neighbors(env, {node}, RADIUS, True)
    options = [row for row in env.edges(node, include_all=True)[0] if row[0] in allowed]
    assert {row[0] for row in options} == set(allowed)
    return [row[0] for row in order(options, policy, weights)]


def rollout_targets(case, scales, support_span, coarse, anchors, policy, weights):
    preferred, remaining = [], []
    queries = 0
    for code in performance_ranking(anchors):
        if not endpoint_passes(anchors[code]):
            remaining.append(code)
            continue
        env = CalibratedModel(case, scales, 1, support_span=support_span, target=code)
        node = (0, 0)
        finish = (env.required,) * 2
        while node != finish:
            parent = env.layout(node).tobytes()
            queries += parent not in coarse.visited
            env.visited[node] = coarse.measure(parent)
            choices = ordered_neighbors(env, node, policy, weights)
            if not choices:
                break
            child = choices[0]
            key = env.layout(child).tobytes()
            queries += key not in coarse.visited
            if not coarse.measure(key)["passed"]:
                break
            node = child
        (preferred if node == finish else remaining).append(code)
    return preferred, remaining, queries


def evaluate(job, *, support_span=SUPPORT_SPAN, bias=None, policies=None, method_filter=None,
             prior_targets=None, adaptive_prior=False, widen_routes=False, query_budget=FULL_BUDGET,
             physics_cache=None, rollout_policy=None, suffix_ranking=None, spectrum_solver=None,
             fine_division=DIVISION):
    (case, scales), scenario, fine_screen, immediate = job
    set_solver()
    if bias is not None or scenario == "joint":
        case = replace(case, bias=LOAD_BIAS if bias is None else bias)
    weights = joblib.load(WEIGHTS)
    design = Layout(case)
    layouts = {code: design.design(decode(code)).ravel() for code in CATALOGUE}
    assert len({layout.tobytes() for layout in layouts.values()}) == len(CATALOGUE)
    if physics_cache is None:
        physics_cache = {}
    support_key = None if support_span is None else tuple(support_span)
    physics_key = case, tuple(scales), support_key, fine_division, spectrum_solver
    if physics_key not in physics_cache:
        physics_cache[physics_key] = LayoutCache(case, scales, fine_division, support_span=support_span)
    fine = physics_cache[physics_key]
    start = (0, 0)
    root_key = fine.base.tobytes()
    assert fine.measure(root_key,spectrum_solver=spectrum_solver)["passed"]
    context = dict(case=case.name, geometry=case.name.split("_")[0], material=case.tag,
                   scenario=scenario, bias=case.bias, division=fine_division,
                   query_budget=query_budget, endpoint_floor=FINAL_BUCKLING_FLOOR)
    bank = []
    rollout_queries = 0
    if fine_screen:
        methods = {"fine_ranked": ()}
    elif prior_targets is not None:
        methods = {"adaptive_prior" if adaptive_prior else "prior_ranked": prior_targets}
    else:
        coarse = LayoutCache(case, scales, 1, support_span=support_span)
        anchors = {code: coarse.measure(layout.tobytes(), full=True) for code, layout in layouts.items()}
        methods = portfolios(layouts, anchors)
        if rollout_policy is not None:
            preferred, remaining, rollout_queries = rollout_targets(case, scales, support_span, coarse, anchors,
                                                                       rollout_policy, weights)
            methods = {"coarse_rollout": (preferred + remaining)[:PORTFOLIO_SIZE]}
        if immediate:
            methods = {"ranked": methods["ranked"]}
        bank = [dict(**context, target=code, **value) for code, value in anchors.items()]
    if method_filter is not None:
        methods = {method: methods[method] for method in method_filter}
    scores, queries, routes = [], [], []
    simulators = {}
    if policies is None:
        policies = ("original_immediate",) if immediate else ("energy", "original_q")
    for (method, codes), policy in product(methods.items(), policies):
        charged = {root_key}
        paid_by_goal = Counter()
        verified = []
        qualified = set()
        first_solution_queries = None
        suffix_terminal_checks = suffix_rollout_checks = 0
        group = dict(**context, portfolio=method, policy=policy)

        def response(layout, role):
            key = layout.tobytes()
            if key not in charged:
                if len(charged) - 1 == query_budget:
                    raise BudgetExhausted
                charged.add(key)
                paid_by_goal[code] += 1
                row = fine.measure(key,spectrum_solver=spectrum_solver)
                assert row["force"] < 1.e-7 and (not np.isfinite(row["eigen"]) or row["eigen"] < 1.e-6)
                queries.append(dict(**group, target=code, role=role, query=len(charged) - 1,
                                    layout_sha256=hashlib.sha256(key).hexdigest(), **row))
            return fine.visited[key]

        if fine_screen:
            anchors = {}
            for code in CATALOGUE:
                anchors[code] = response(layouts[code], "terminal_screen")
            codes = portfolios(layouts, anchors)["ranked"]
            if not bank:
                bank = [dict(**context, target=code, **value) for code, value in anchors.items()]
        widths = (1, None) if widen_routes else (None,)
        schedule = deque(product(widths, codes))
        while schedule:
            branch_width, code = schedule.popleft()
            if code in verified:
                continue
            if adaptive_prior and len(qualified) == PORTFOLIO_SIZE and code not in qualified:
                continue
            try:
                terminal = response(layouts[code], "terminal")
                if not endpoint_passes(terminal):
                    continue
                qualified.add(code)
                if code not in simulators:
                    simulators[code] = CalibratedModel(case, scales, 1, support_span=support_span, target=code)
                env = simulators[code]
                assert np.array_equal(env.base, fine.base)
                finish = (env.required,) * 2
                assert np.array_equal(env.layout(finish), layouts[code])

                def ranked(node):
                    env.visited[node] = fine.visited[env.layout(node).tobytes()]
                    return ordered_neighbors(env, node, policy, weights)[:branch_width]

                def accepts(node):
                    return response(env.layout(node), "internal")["passed"]

                route, _, _ = direct(start, finish, ranked, accepts,
                                     query_budget if method == "fixed" else TARGET_BUDGET)
                if route:
                    verified.append(code)
                    assert len(route) == env.width + 1
                    found_after_queries = len(charged) - 1
                    if first_solution_queries is None:
                        first_solution_queries = found_after_queries
                        if suffix_ranking is not None:
                            available = query_budget - first_solution_queries
                            pending = {target: layouts[target] for _, target in schedule
                                       if target not in verified and env.width - paid_by_goal[target] <= available
                                       and (len(qualified) < PORTFOLIO_SIZE or target in qualified)}
                            if len(pending) > 1:
                                coarse = LayoutCache(case, scales, 1, support_span=support_span)
                                anchors = {target: coarse.measure(layout.tobytes(), full=True)
                                           for target, layout in pending.items()}
                                suffix_terminal_checks = len(anchors)
                                if suffix_ranking == "terminal":
                                    preferred = performance_ranking(anchors)
                                else:
                                    preferred, _, suffix_rollout_checks = rollout_targets(
                                        case, scales, support_span, coarse, anchors, suffix_ranking, weights)
                                priorities = {target: rank for rank, target in enumerate(preferred)}
                                schedule = deque(sorted(schedule, key=lambda trial: (
                                    trial[0] is None, priorities.get(trial[1], len(priorities)))))
                    routes.extend(dict(**group, target=code, step=step, removed=node[0], added=node[1],
                                       found_after_queries=found_after_queries,
                                       **fine.visited[env.layout(node).tobytes()])
                                  for step, node in enumerate(route))
            except BudgetExhausted:
                break
        distances = [np.count_nonzero(layouts[a] != layouts[b]) for a, b in combinations(verified, 2)]
        scores.append(dict(**group, candidates="|".join(codes), qualified_targets=len(qualified),
                           verified_routes=len(verified), verified_targets="|".join(verified),
                           max_pairwise_difference=max(distances, default=0), exact_queries=len(charged) - 1,
                           first_solution_queries=first_solution_queries,
                           coarse_terminal_screen=(len(CATALOGUE) if method in ("ranked", "diverse", "coarse_rollout")
                                                   else suffix_terminal_checks),
                           coarse_rollout_queries=rollout_queries + suffix_rollout_checks))
    print(case.name, scenario, [(row["portfolio"], row["policy"], row["verified_targets"],
                                 row["exact_queries"]) for row in scores], flush=True)
    return bank, scores, queries, routes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--holdout", action="store_true")
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--fine-screen", action="store_true")
    control.add_argument("--immediate", action="store_true")
    args = parser.parse_args()
    selected = HOLDOUT_GEOMETRIES if args.holdout else GEOMETRIES
    tag = "goal_catalogue_cb_holdout_" if args.holdout else "goal_catalogue_cb_"
    if args.fine_screen:
        tag += "fine_screen_"
    if args.immediate:
        tag += "immediate_"
    cases = [value for name, value in cases_from_manifest().items() if name.split("_")[0] in selected]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        out = list(pool.map(evaluate, product(cases, ("support", "joint"), (args.fine_screen,), (args.immediate,))))
    for index, label in enumerate(("endpoints" if args.fine_screen else "coarse", "scores", "queries", "routes")):
        save(pd.DataFrame(row for result in out for row in result[index]), tag + label)
    scores = pd.DataFrame(row for result in out for row in result[1])
    print(scores.groupby(["portfolio", "policy"])[["qualified_targets", "verified_routes", "exact_queries"]]
          .sum().to_string(), flush=True)
