"""Compare depth-first and discrepancy-guided fine-grid query ordering."""
import argparse
from functools import lru_cache
from time import perf_counter

import pandas as pd

from buckling_binary_rl_discrepancy import discrepancy_search
from buckling_binary_rl_frontier_nodewise import best_first, build_graphs, train
from buckling_binary_rl_frontier_policy import ROOT, load
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_relabel import save


BUDGETS = (4, 6, 8, 12, 16, 24, 32)
TAG = "discrepancy_"


def rules(training):
    return {
        "elastic": lambda g, s: sorted(g.ordered[s], key=lambda k: (g.ordered[s][k][0], k)),
        "immediate": best_first(train(training, "immediate")),
        "fitted_q": best_first(train(training, "bellman")),
    }


def measured_search(graph, order, algorithm):
    if algorithm == "depth_first":
        tests, route = graph.search(lambda _, node: order(node))
        return tests, route, None, None
    result = discrepancy_search(ROOT, graph.panel.goal, order,
                                lambda node: graph.panel.raw[node]["passed"],
                                strengths=algorithm.removeprefix("discrepancy_"))
    return result.queries, result.route, result.expanded, result.largest_frontier


def audit(graph, order, algorithm, policy):
    start = perf_counter()
    tests, route, expanded, peak = measured_search(graph, order, algorithm)
    elapsed = perf_counter() - start
    panel = graph.panel
    assert bool(route) == panel.meta["route_exists"]
    assert len(tests) == len(set(tests))
    if route:
        assert len(route) == panel.steps + 1
        assert all(b in graph.ordered[a] and panel.raw[b]["passed"] for a, b in zip(route, route[1:]))
    else:
        assert set(tests) == set().union(*panel.queries[0])
    records = []
    expensive = 0
    for index, (removed, added) in enumerate(tests, 1):
        answer = panel.raw[removed, added]
        expensive += answer["source"] != "lower_bound"
        records.append(dict(case=panel.meta["case"], radius=panel.meta["radius"], policy=policy,
                            algorithm=algorithm, query=index, removed=removed, added=added,
                            passed=answer["passed"], source=answer["source"]))
    row = dict(**panel.meta, policy=policy, algorithm=algorithm, queried=len(tests), full=expensive,
               expanded=expanded, largest_frontier=peak, elapsed=elapsed)
    for budget in BUDGETS:
        row[f"within_{budget}"] = bool(route and len(tests) <= budget)
    return row, records


def evaluate(stage):
    set_solver()
    started = perf_counter()
    training = build_graphs(load(False)[0])
    if stage == "holdout":
        heldout = build_graphs(load(True)[0])
        assert {g.panel.meta["geometry"] for g in training}.isdisjoint(
            {g.panel.meta["geometry"] for g in heldout})
        folds = [(training, heldout)]
    else:
        groups = sorted({g.panel.meta["geometry"] for g in training})
        folds = [([g for g in training if g.panel.meta["geometry"] != name],
                  [g for g in training if g.panel.meta["geometry"] == name]) for name in groups]
    print("Graphs built in", round(perf_counter() - started, 2), "seconds", flush=True)
    scores, responses = [], []
    for fit, heldout in folds:
        for policy, rule in rules(fit).items():
            for graph in heldout:
                order = lru_cache(maxsize=None)(lambda node: tuple(rule(graph, node)))
                for search in ("depth_first", "discrepancy_ordinal", "discrepancy_binary"):
                    row, history = audit(graph, order, search, policy)
                    responses.extend(history)
                    scores.append(row)
        print("Completed", sorted({g.panel.meta["geometry"] for g in heldout}), flush=True)
    report = pd.DataFrame(scores)
    save(report, TAG + stage + "_scores")
    save(pd.DataFrame(responses), TAG + stage + "_queries")
    reachable = report[report.route_exists]
    print(reachable.groupby(["policy", "algorithm"])[["queried", "full", "within_8", "within_16"]]
          .sum().to_string(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "holdout"))
    evaluate(p.parse_args().stage)
