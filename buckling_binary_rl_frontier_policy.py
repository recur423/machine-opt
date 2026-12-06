"""Finite-horizon direction policies on complete finite-element reachability layers."""
import argparse
from itertools import pairwise, product
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_binary_rl_frontier_bank import TAG
from buckling_binary_rl_features import Model
from buckling_binary_rl_radius_bidirectional import neighbors
from buckling_binary_rl_relabel import REF, STEM, path, save
from buckling_binary_rl_relabel_replay_locality import displacement


ROOT = (0, 0)
SIDES = (0, 1)
DIRECTIONS = ("root", "goal")


class Layers:
    def __init__(self, panel):
        self.meta = panel["meta"]
        self.steps = self.meta["steps"]
        self.goal = ((1 << self.steps) - 1,) * 2
        data = pd.read_csv(path(STEM + panel["header"] + "_layouts"))
        assert not data.duplicated(["removed", "added"]).any()
        self.raw = data.set_index(["removed", "added"]).to_dict("index")
        self.active, self.queries, self.prefix, self.margins = [], [], [], []
        for side, name in enumerate(("forward", "backward")):
            panels = panel[name]
            active = [frozenset(map(tuple, row)) for row in panels["active"]]
            queries = [frozenset(map(tuple, row)) for row in panels["queries"]]
            assert active[0] == {(ROOT, self.goal)[side]}
            assert len(active) == self.steps + 1 and len(queries) == self.steps
            known = [frozenset()]
            for depth, nodes in enumerate(queries):
                level = (depth + 1) if side == 0 else (self.steps - depth - 1)
                assert all(a.bit_count() == b.bit_count() == level for a, b in nodes)
                assert active[depth + 1] == {x for x in nodes if self.raw[x]["passed"]}
                known.append(known[-1] | nodes)
            self.active.append(active)
            self.queries.append(queries)
            self.prefix.append(known)
            self.margins.append([self.mechanics(row) for row in active])
        self.transitions = {}
        self.best = {}
        self.best_full = {}
        self.build(ROOT)

    def mechanics(self, front):
        if not front:
            return ()
        rows = [self.raw[node] for node in sorted(front)]
        fields = np.array([[x["axial"], x["lateral"], x["buckling"]] for x in rows])
        assert np.isfinite(fields).all()
        slack = (1.05 - fields[:, 0], 1.05 - fields[:, 1], fields[:, 2] - .95)
        return tuple(v for series in slack for v in (min(series), np.mean(series)))

    def terminal(self, state):
        i, j = state
        a, b = self.active[0][i], self.active[1][j]
        if not (a and b):
            return False
        if i + j == self.steps:
            return bool(a & b)
        return None

    def build(self, state):
        if state in self.best:
            return self.best[state]
        outcome = self.terminal(state)
        if outcome is not None:
            assert outcome == self.meta["route_exists"]
            self.best[state] = 0
            self.best_full[state] = 0
            return 0
        i, j = state
        known = self.prefix[0][i] | self.prefix[1][j] | {ROOT, self.goal}
        rows = []
        for side, depth in enumerate(state):
            nodes = self.queries[side][depth] - known
            after = (i + (side == 0), j + (side == 1))
            rows.append(dict(nodes=nodes, after=after, cost=len(nodes),
                             candidates=len(self.queries[side][depth]),
                             complete=sum(self.raw[x]["source"] != "lower_bound" for x in nodes)))
        self.transitions[state] = rows
        self.best[state] = min(row["cost"] + self.build(row["after"]) for row in rows)
        self.best_full[state] = min(row["complete"] + self.best_full[row["after"]] for row in rows)
        return self.best[state]

    def features(self, state, side, physical):
        i, j = state
        values = [self.steps, self.steps - i - j, self.meta["radius"], side]
        order = (side, 1 - side)
        for s in order:
            depth = state[s]
            width = len(self.active[s][depth])
            observed = len(self.queries[s][depth - 1]) if depth else 1
            row = self.transitions[state][s]
            values.extend((depth, np.log1p(width), np.log1p(row["cost"]),
                           np.log1p(row["candidates"]), width / observed))
        if physical:
            values.extend((self.meta["material"] == "Shore95", self.meta["span"], self.meta["bias"]))
            for s in order:
                values.extend(self.margins[s][state[s]])
        return np.asarray(values)

    def pressure(self, state, side):
        axial, _, lateral, _, buckling, _ = self.margins[side][state[side]]
        return min(axial / .05, lateral / .05, buckling / .05)

    def walk(self, rule):
        log = []
        state = ROOT
        while state in self.transitions:
            side = rule(self, state)
            row = self.transitions[state][side]
            log.append((state, side, row))
            state = row["after"]
        assert self.terminal(state) == self.meta["route_exists"]
        charges = [row["nodes"] for _, _, row in log]
        assert sum(map(len, charges)) == len(frozenset().union(*charges))
        return state, log


def load(independent):
    files = sorted(path(STEM + TAG + "targets").parent.glob("*relabel_frontier_[48]_*_r*.json"))
    qualified, excluded = [], []
    for name in files:
        frame = json.loads(name.read_text(encoding="utf-8"))
        if frame["meta"]["independent"] != independent:
            continue
        if frame["meta"]["anchor_qualified"]:
            qualified.append(Layers(frame))
        else:
            excluded.append(frame["meta"])
    return qualified, excluded


def rank(panel, s, score):
    rows = panel.transitions[s]
    return min(SIDES, key=lambda a: (score(a), rows[a]["cost"], rows[a]["candidates"], a))


def greedy(panel, state):
    return rank(panel, state, lambda a: panel.transitions[state][a]["cost"])


def oracle(panel, state):
    rows = panel.transitions[state]
    return rank(panel, state, lambda a: rows[a]["cost"] + panel.best[rows[a]["after"]])


RULES = {
    "forward": lambda p, s: 0,
    "reverse": lambda p, s: 1,
    "alternate": lambda p, s: sum(s) % 2,
    "frontier_size": lambda p, s: rank(p, s, lambda a: len(p.active[a][s[a]])),
    "new_layout_greedy": greedy,
    "greedy_margin": lambda p, s: rank(
        p, s, lambda a: (p.transitions[s][a]["cost"], p.pressure(s, a))),
    "oracle": oracle,
}


def predict(model, panel, state, physical):
    x = [panel.features(state, action, physical) for action in SIDES]
    current = np.array([row["cost"] for row in panel.transitions[state]])
    return current + np.expm1(model.predict(x))


def samples(panels, remaining, physical):
    for panel in panels:
        for state, rows in sorted(panel.transitions.items()):
            if panel.steps - sum(state) == remaining:
                for side, row in enumerate(rows):
                    yield panel.features(state, side, physical), panel, row


def train(panels, physical, backup):
    models = {}
    for remaining in range(1, max(p.steps for p in panels) + 1):
        data = list(samples(panels, remaining, physical))
        if not data:
            continue
        x, values, groups = [], [], []
        for feature, panel, row in data:
            after = row["after"]
            future = 0.
            if after in panel.transitions:
                nxt = panel.transitions[after]
                if backup == "two_steps":
                    future = min(r["cost"] for r in nxt)
                elif backup == "bellman":
                    key = remaining - 1
                    future = min(predict(models[key], panel, after, physical))
            x.append(feature)
            values.append(np.log1p(future))
            groups.append(panel.meta["geometry"])
        frequency = pd.Series(groups).value_counts()
        weight = [1. / frequency[group] for group in groups]
        models[remaining] = ExtraTreesRegressor(
            n_estimators=64, min_samples_leaf=3, max_features=.85, random_state=813
        ).fit(x, values, sample_weight=weight)
    return models


def learned(models, physical):
    def select(panel, state):
        estimator = models.get(panel.steps - sum(state))
        if estimator is None:
            return greedy(panel, state)
        costs = predict(estimator, panel, state, physical)
        return rank(panel, state, lambda a: costs[a])
    return select


def witness(panel, stop):
    case, target, radius = (panel.meta[k] for k in ("case", "target", "radius"))
    env = Model(case, REF, target, 1)
    i, j = stop
    center = min(panel.active[0][i] & panel.active[1][j])
    branches = []
    for side, depth in enumerate(stop):
        node = center
        trace = [node]
        for layer in reversed(range(depth)):
            node = neighbors(env, panel.active[side][layer], radius, side == 0)[node]
            trace.append(node)
        branches.append(trace)
    route = branches[0][::-1] + branches[1][1:]
    assert route[0] == ROOT and route[-1] == panel.goal and len(route) == panel.steps + 1
    movements = [(0, 0)] + [displacement(env, a, b) for a, b in pairwise(route)]
    for (a, b), (dx, dy) in zip(route, movements):
        row = panel.raw[(a, b)]
        assert dx <= radius and row["passed"] and row["source"] != "lower_bound"
        assert max(row["axial"], row["lateral"]) <= 1.05 * (1. + 1.e-10)
        assert row["buckling"] >= .95 and row["force"] < 1.e-7 and row["eigen"] < 1.e-6
        yield {**panel.meta, **row, "removed": a, "added": b, "dx": dx, "dy": dy}


def export(panels, rules, tag, routes=False):
    output, history, paths, transitions = [], [], [], []
    for panel in panels:
        for state, by_side in panel.transitions.items():
            for side, row in enumerate(by_side):
                transitions.append(dict(
                    **panel.meta, i=state[0], j=state[1], side=DIRECTIONS[side],
                    cost=row["cost"], complete=row["complete"], candidates=row["candidates"],
                    exact_total=row["cost"] + panel.best[row["after"]],
                    features=json.dumps(panel.features(state, side, True).tolist())))
        for name, policy in rules.items():
            stop, log = panel.walk(policy)
            cost = sum(row["cost"] for _, _, row in log)
            if name == "oracle":
                assert cost == panel.best[ROOT]
            output.append(dict(**panel.meta, policy=name, evaluated=cost,
                               full=sum(row["complete"] for _, _, row in log),
                               regret=cost - panel.best[ROOT], exact_min_full=panel.best_full[ROOT],
                               root_expansions=stop[0],
                               goal_expansions=stop[1]))
            for n, (state, side, row) in enumerate(log):
                history.append(dict(**panel.meta, policy=name, round=n, side=DIRECTIONS[side],
                                    i=state[0], j=state[1], cost=row["cost"], full=row["complete"],
                                    candidates=row["candidates"], margin=panel.pressure(state, side)))
            if routes and name in ("new_layout_greedy", "fitted_q_physics", "oracle") and panel.terminal(stop):
                paths.extend(dict(policy=name, **row) for row in witness(panel, stop))
    prefix = TAG + "policy_" + tag
    for suffix, rows in (("scores", output), ("actions", history), ("transitions", transitions), ("witnesses", paths)):
        if rows:
            save(pd.DataFrame(rows), prefix + "_" + suffix)
    if not output:
        raise ValueError(f"No mechanically admissible endpoints in {tag}")
    results = pd.DataFrame(output)
    print(results.pivot(index=["case", "radius", "route_exists"], columns="policy",
                        values="evaluated").to_string(), flush=True)
    print(results.groupby("policy")[["evaluated", "full", "regret"]].sum().to_string(), flush=True)


def model_path():
    return path(STEM + TAG + "policy_frozen").with_suffix(".joblib")


def main(stage):
    rules = dict(RULES)
    if stage == "evaluate":
        panels, excluded = load(True)
        bundle = joblib.load(model_path())
        assert set(p.meta["geometry"] for p in panels).isdisjoint(bundle["groups"])
    else:
        panels, excluded = load(False)
        bundle = {"groups": sorted({p.meta["geometry"] for p in panels}), "models": {}}
    if stage == "fit":
        for label, physical, backup in (
                ("fitted_two_step", True, "two_steps"),
                ("fitted_q_geometry", False, "bellman"),
                ("fitted_q_physics", True, "bellman")):
            bundle["models"][label] = (train(panels, physical, backup), physical)
        joblib.dump(bundle, model_path())
    rules.update({name: learned(models, physical) for name, (models, physical) in bundle["models"].items()})
    if excluded:
        save(pd.DataFrame(excluded), TAG + "policy_" + stage + "_excluded")
    export(panels, rules, stage, routes=stage == "evaluate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "fit", "evaluate"))
    main(parser.parse_args().stage)

