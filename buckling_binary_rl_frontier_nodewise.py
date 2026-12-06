"""Leave-geometry-out pilot for material-exchange ordering with exact backtracking."""
import argparse
from collections import Counter
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_binary_rl_frontier_policy import ROOT, TAG, load
from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_radius_bidirectional import neighbors
from buckling_binary_rl_relabel import REF, save


class ExchangeGraph:
    def __init__(self, panel, model):
        self.panel = panel
        self.ordered = {}
        self.reaches = {panel.goal}
        for depth in reversed(range(panel.steps)):
            for node in sorted(panel.active[0][depth]):
                eligible = neighbors(model, {node}, panel.meta["radius"], True)
                table = model.visited[node] = panel.raw[node]
                assert table["passed"]
                actions, removed = model.edges(node, include_all=True)
                assert removed == 0
                self.ordered[node] = {
                    child: (lower, structural, feature)
                    for child, lower, structural, feature in actions if child in eligible
                }
                assert self.ordered[node].keys() == eligible.keys()
                assert eligible.keys() <= panel.queries[0][depth]
                if self.reaches.intersection(eligible):
                    self.reaches.add(node)
        assert (ROOT in self.reaches) == panel.meta["route_exists"]

    def rows(self, remaining):
        depth = self.panel.steps - remaining
        if 0 <= depth < self.panel.steps:
            for parent in sorted(self.panel.active[0][depth]):
                for child, (_, _, feature) in self.ordered[parent].items():
                    yield child, feature

    def search(self, rule):
        visited = {ROOT, self.panel.goal}
        expanded = set()
        tests = []

        def dfs(node):
            if node == self.panel.goal:
                return [node]
            if node in expanded:
                return None
            expanded.add(node)
            for child in rule(self, node):
                if child not in visited:
                    visited.add(child)
                    tests.append(child)
                if self.panel.raw[child]["passed"]:
                    route = dfs(child)
                    if route is not None:
                        return [node, *route]
            return None

        route = dfs(ROOT)
        assert bool(route) == self.panel.meta["route_exists"]
        if route is None:
            assert visited - {ROOT, self.panel.goal} == set().union(*self.panel.queries[0])
        else:
            assert len(route) == self.panel.steps + 1
            assert all(b in self.ordered[a] for a, b in zip(route, route[1:]))
        return tests, route


def train(graphs, mode):
    models = {}
    for remaining in range(1, 1 + max(graph.panel.steps for graph in graphs)):
        data = [(graph, child, feature) for graph in graphs for child, feature in graph.rows(remaining)]
        if not data:
            continue
        n = Counter(graph.panel.meta["geometry"] for graph, _, _ in data)
        weights = [1. / n[graph.panel.meta["geometry"]] for graph, _, _ in data]
        values = []
        continuation = {}
        for graph, child, _ in data:
            qualified = graph.panel.raw[child]["passed"]
            if mode == "immediate" or not qualified or child == graph.panel.goal:
                value = float(qualified)
            else:
                key = graph, child
                if key not in continuation:
                    following = graph.ordered[child]
                    prediction = models[remaining - 1].predict([x[2] for x in following.values()]) if following else [0.]
                    continuation[key] = float(max(prediction))
                value = continuation[key]
            values.append(value)
        models[remaining] = ExtraTreesRegressor(
            n_estimators=48, max_features=.8, min_samples_leaf=4, random_state=91
        ).fit([feature for _, _, feature in data], values, sample_weight=weights)
    return models


def best_first(models):
    def order(graph, node):
        branches = graph.ordered[node]
        depth = graph.panel.steps - node[0].bit_count()
        model = models.get(depth)
        if model is None or not branches:
            return sorted(branches, key=lambda k: (branches[k][1], k))
        rank = dict(zip(branches, model.predict([r[2] for r in branches.values()])))
        return sorted(branches, key=lambda k: (-rank[k], branches[k][1], k))
    return order


def build_graphs(panels):
    return [ExchangeGraph(panel, Model(panel.meta["case"], REF, panel.meta["target"], 1)) for panel in panels]


def analyze(panels, independent):
    graphs = build_graphs(panels)
    if independent:
        exterior = build_graphs(independent)
        assert {g.panel.meta["geometry"] for g in graphs}.isdisjoint(g.panel.meta["geometry"] for g in exterior)
        folds = [(graphs, exterior)]
        stage = "independent"
    else:
        groups = sorted({graph.panel.meta["geometry"] for graph in graphs})
        folds = [
            ([g for g in graphs if g.panel.meta["geometry"] != group],
             [g for g in graphs if g.panel.meta["geometry"] == group])
            for group in groups
        ]
        stage = "pilot"
    summary, archive = [], []
    for train_set, test_set in folds:
        rules = {
            "lexicographic": lambda g, s: sorted(g.ordered[s]),
            "elastic_trial": lambda g, s: sorted(g.ordered[s], key=lambda k: (g.ordered[s][k][0], k)),
            "elastic_continuity": lambda g, s: sorted(g.ordered[s], key=lambda k: (g.ordered[s][k][1], k)),
            "immediate": best_first(train(train_set, "immediate")),
            "fitted_q": best_first(train(train_set, "bellman")),
            "oracle": lambda g, s: sorted(g.ordered[s], key=lambda k: (k not in g.reaches, k)),
        }
        for graph in test_set:
            for name, rule in rules.items():
                begin = perf_counter()
                tests, route = graph.search(rule)
                if route is not None and name == "oracle":
                    assert len(tests) == graph.panel.steps - 1
                row = dict(**graph.panel.meta, policy=name, evaluated=len(tests),
                           full=sum(graph.panel.raw[k]["source"] != "lower_bound" for k in tests),
                           replay_control_seconds=perf_counter() - begin)
                summary.append(row)
                for budget in (4, 6, 8, 12, 16, 24, 32):
                    row[f"success_budget_{budget}"] = bool(route and len(tests) <= budget)
                for step, (removed, added) in enumerate(tests, 1):
                    response = graph.panel.raw[(removed, added)]
                    archive.append(dict(**graph.panel.meta, policy=name, query=step, removed=removed,
                                        added=added, accepted=response["passed"], source=response["source"]))
    report = pd.DataFrame(summary)
    save(report, TAG + f"nodewise_{stage}_scores")
    save(pd.DataFrame(archive), TAG + f"nodewise_{stage}_queries")
    positive = report[report["route_exists"]]
    print(positive.pivot(index=["case", "radius"], columns="policy", values="evaluated").to_string())
    print(positive.groupby("policy")[["evaluated", "full", "success_budget_8", "success_budget_16"]]
          .sum().to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--independent", action="store_true")
    args = parser.parse_args()
    set_solver()
    train_panels, _ = load(False)
    exterior, _ = load(True) if args.independent else ([], [])
    if args.independent and len(exterior) != 8:
        raise ValueError("Independent test requires eight qualified frozen conditions")
    analyze(train_panels, exterior)
