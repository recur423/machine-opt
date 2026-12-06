"""Find equal-endpoint windows where a passing first exchange can still be a dead end."""
import argparse
from collections import defaultdict
from itertools import permutations, product

import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_data import CONFIG
from buckling_binary_rl_features import Model
from buckling_binary_rl_frontier_policy import load
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_radius_bidirectional import neighbors
from buckling_binary_rl_reflection import Reflection, score_orientations
from buckling_binary_rl_reflection_experiment import WEIGHTS
from buckling_binary_rl_relabel import REF, STEM, path, save
from buckling_paired_exchange_transitions import BUCKLING_FLOOR, CAP


def bits(value):
    return tuple(1 << index for index in range(value.bit_length()) if value & (1 << index))


def first_choices(parent, goal, columns, radius):
    """Map each locally admissible first layout to its possible second layouts."""
    remove, add = (bits(left ^ right) for left, right in zip(parent, goal))
    choices = defaultdict(set)
    for moves in product(permutations(remove), permutations(add)):
        if any(abs(columns[a] - columns[b]) > radius for a, b in zip(*moves)):
            continue
        start = tuple(value | order[0] for value, order in zip(parent, moves))
        second = tuple(value | order[1] for value, order in zip(start, moves))
        choices[start].add(second)
    return choices


def audit(panel):
    meta = panel.meta
    model = Model(meta["case"], REF, meta["target"])
    columns = {1 << i: int(action[1]) for i, action in enumerate(model.operations)}
    radius = meta["radius"]
    forward = panel.active[0]
    # Only exact geometric neighbours that have passed physical verification can extend a route.
    adjacency = {node: set(neighbors(model, {node}, radius, True)) & forward[level + 1]
                 for level, layer in enumerate(forward[:-1]) for node in layer}
    results, pairs = [], []
    for level, layer in enumerate(forward[:-3]):
        for parent in sorted(layer):
            terminals = {parent}
            for _ in range(3):
                terminals = {candidate for node in terminals for candidate in adjacency[node]}
            for goal in sorted(terminals):
                choices = first_choices(parent, goal, columns, radius)
                successes, dead_ends = [], []
                for first, second in sorted(choices.items()):
                    if not panel.raw.get(first, {}).get("passed", False):
                        continue
                    known = [panel.raw[node] for node in sorted(second) if node in panel.raw]
                    if any(item["passed"] for item in known):
                        successes.append(first)
                    elif len(known) == len(second):
                        dead_ends.append(first)
                if not dead_ends:
                    continue
                assert successes
                results.append(dict(case=meta["case"], target=meta["target"], radius=radius,
                                    division=meta["division"], independent=meta["independent"],
                                    stage=level, entry_removed=parent[0], entry_added=parent[1],
                                    end_removed=goal[0], end_added=goal[1],
                                    viable_first_moves=len(successes), dead_end_first_moves=len(dead_ends)))
                for node in (*successes, *dead_ends):
                    label = panel.raw[node]
                    follow = [panel.raw[k] for k in choices[node] if k in panel.raw]
                    flexible = sum(row["source"] == "lower_bound"
                                   or max(row["axial"], row["lateral"]) > CAP for row in follow)
                    buckling = sum(row["source"] != "lower_bound"
                                   and max(row["axial"], row["lateral"]) <= CAP
                                   and row["buckling"] < BUCKLING_FLOOR for row in follow)
                    pairs.append(dict(**results[-1], removed=node[0], added=node[1], viable=node in successes,
                                      axial=label["axial"], lateral=label["lateral"], buckling=label["buckling"],
                                      possible_seconds=len(choices[node]), observed_seconds=len(follow),
                                      compliance_failed_seconds=flexible, modal_only_failed_seconds=buckling))
    return results, pairs


def mine():
    set_solver()
    panels = [panel for independent in (False, True) for panel in load(independent)[0]]
    output = [audit(panel) for panel in panels]
    windows = pd.DataFrame(row for batch, _ in output for row in batch)
    cases = pd.DataFrame(row for _, batch in output for row in batch)
    print(len(panels), "labelled conditions checked", flush=True)
    print(len(windows), "windows with an immediately accepted dead end", flush=True)
    if not windows.empty:
        save(windows, "delayed_branch_windows")
        save(cases, "delayed_branch_candidates")
        print(windows.groupby(["case", "division", "radius"]).size().to_string(), flush=True)


def score():
    set_solver()
    archive = pd.read_csv(path(STEM + "delayed_branch_candidates"))
    policies = joblib.load(WEIGHTS)
    fields = ["case", "target", "radius", "division", "independent", "stage",
              "entry_removed", "entry_added", "end_removed", "end_added"]
    output = []
    for (case, target), records in archive.groupby(["case", "target"]):
        env = Model(case, REF, target)
        transform = Reflection(CONFIG[case], REF, target)
        available = {}
        for id_, local in records.groupby(fields):
            parent = int(local.entry_removed.iloc[0]), int(local.entry_added.iloc[0])
            if parent not in available:
                available[parent] = {node: (bound, feature) for node, bound, _, feature
                                     in env.edges(parent, include_all=True)[0]} if env.measure(parent)["passed"] else {}
            all_options = available[parent]
            keys = [(int(row.removed), int(row.added)) for row in local.itertuples(index=False)]
            if not all(node in all_options for node in keys):
                continue
            elastic, features = zip(*(all_options[node] for node in keys), strict=True)
            physical = np.minimum.reduce([1.05 - local.axial.to_numpy(), 1.05 - local.lateral.to_numpy(),
                                          local.buckling.to_numpy() - .95])
            axis_score = score_orientations(policies, np.stack(features), transform)
            ranking = {"elastic": -np.asarray(elastic), "measured_first_margin": physical,
                       **{name: scores[0] for name, scores in axis_score.items()}}
            viable = local.viable.to_numpy(bool)
            for method, values in ranking.items():
                order = np.lexsort((np.arange(len(elastic)), elastic, -values))
                accepted = np.flatnonzero(viable[order])
                output.append(dict(zip(fields, id_), method=method, viable_first=bool(viable[order[0]]),
                                   accepted_first_layouts_to_test=int(accepted[0]) + 1))
    report = pd.DataFrame(output)
    save(report, "delayed_branch_scores")
    print(report.groupby(["independent", "method"]).viable_first.agg(["sum", "size"]).to_string(),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mine", "score"), nargs="?", default="mine")
    args = parser.parse_args()
    (mine if args.stage == "mine" else score)()
