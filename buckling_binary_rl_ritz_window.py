"""Compare frozen action orders on two-exchange windows with 8x validation."""
from collections import defaultdict
from types import SimpleNamespace

import joblib
import pandas as pd

from buckling_binary_rl_exchange_order_audit import SOURCES, intermediate_layouts, is_step
from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import order
from buckling_binary_rl_relabel import REF, STEM, path, save
from buckling_binary_rl_relabel_replay_fit import WEIGHTS
from buckling_binary_rl_ritz_rejection import reference_modes
from buckling_binary_rl_ritz_rejection_audit import evaluate_candidate
from buckling_paired_exchange_transitions import CAP, BUCKLING_FLOOR


POLICIES = ("energy", "archive_immediate", "archive_q")


def freeze_windows():
    raw = pd.concat(pd.read_csv(path(STEM + source)) for source in SOURCES[1:])
    raw = raw.drop_duplicates(["case", "target", "removed", "added"])
    windows = []
    for (case, target), frame in raw.groupby(["case", "target"]):
        archived = defaultdict(set)
        for row in frame[frame.passed].itertuples():
            archived[row.step].add((int(row.removed), int(row.added)))
        modal_only = frame[(frame[["axial", "lateral"]].max(axis=1) <= CAP)
                           & (frame.buckling < BUCKLING_FLOOR)]
        for row in modal_only.itertuples():
            bad = int(row.removed), int(row.added)
            for parent in sorted(archived[row.step - 1]):
                if is_step(parent, bad):
                    windows.extend((case, target, parent, end) for end in archived[row.step + 1]
                                   if is_step(bad, end))
    return sorted(set(windows))


def trial(task):
    index, (case, target, parent, endpoint) = task
    set_solver()
    coarse = Model(case, REF, target, 1)
    reference = Model(case, REF, target, 2)
    exact = Model(case, REF, target, 8)
    part = dict(window=index, case=case, target=target,
                start_removed=parent[0], start_added=parent[1],
                end_removed=endpoint[0], end_added=endpoint[1])
    ends = []
    for role, node in (("entry", parent), ("exit", endpoint)):
        response = exact.measure(node, full=True)
        ends.append(dict(**part, role=role, removed=node[0], added=node[1], **response))
    state = coarse.measure(parent, full=True)
    if not state["passed"] or not all(row["passed"] for row in ends):
        return ends, [], []
    candidates = intermediate_layouts(parent, endpoint)
    options, removed = coarse.edges(parent, include_all=True)
    assert removed == 0
    allowed = [edge for edge in options if edge[0] in candidates]
    assert len(allowed) == 4
    basis = reference_modes(exact, reference)
    responses = {node: evaluate_candidate(
        exact, basis, SimpleNamespace(case=case, target=target, category4="window",
                                     step=node[0].bit_count(), removed=node[0], added=node[1],
                                     axial=float("nan"), lateral=float("nan"), buckling=float("nan"))
    ) for node in candidates}
    weights = joblib.load(WEIGHTS)
    scores = []
    for policy in POLICIES:
        ranked = order(allowed, policy, weights)
        queries = []
        for node, *_ in ranked:
            query = responses[node]
            queries.append(query)
            if query["passed"]:
                break
        won = queries[-1]["passed"]
        scores.append(dict(**part, policy=policy, passed_first=queries[0]["passed"], complete=won,
                           queries=len(queries), direct_eigen=sum(q["direct_eigen_calls"] for q in queries),
                           ritz_eigen=sum(q.get("cascade_eigen_calls_2", 0) for q in queries),
                           first_removed=queries[0]["removed"], first_added=queries[0]["added"],
                           selected_removed=queries[-1]["removed"] if won else -1,
                           selected_added=queries[-1]["added"] if won else -1))
    return ends, [dict(window=index, **row) for row in responses.values()], scores


def main():
    windows = freeze_windows()
    results = list(map(trial, enumerate(windows, start=1)))
    tag = "ritz_window_8x"
    for position, suffix in enumerate(("endpoints", "candidates", "policies")):
        frame = pd.DataFrame(row for result in results for row in result[position])
        save(frame, f"{tag}_{suffix}")
        if suffix == "policies" and not frame.empty:
            print(frame[["case", "window", "policy", "queries", "complete",
                         "direct_eigen", "ritz_eigen"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
