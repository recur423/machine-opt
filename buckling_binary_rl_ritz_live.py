"""Run the existing fitted-Q search with exact or Ritz-assisted fine-grid gates."""
import argparse
from time import perf_counter

import joblib
import pandas as pd

from buckling_binary_rl_exchange_order_audit import archived_branches
from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import order, search
from buckling_binary_rl_relabel import REF, save
from buckling_binary_rl_relabel_replay_fit import WEIGHTS
from buckling_binary_rl_ritz_rejection import BucklingGate
from buckling_binary_rl_ritz_window import freeze_windows


def run_window(job):
    (case, target, parent, end), screening_limit, repetition = job
    set_solver()
    weights = joblib.load(WEIGHTS)
    low = Model(case, REF, target, 1)
    if not low.measure(parent, full=True)["passed"]:
        return [], []
    # The original search applies its own coarse checks before calling this gate.
    reference = Model(case, REF, target, 8)
    anchor = reference.measure(parent, full=True)
    if not anchor["passed"]:
        return [], []
    options, _ = low.edges(parent, include_all=True)
    common = dict(case=case, target=target, entry_removed=parent[0], entry_added=parent[1],
                  exit_removed=end[0], exit_added=end[1], repetition=repetition)

    def within_window(_env, _parent, node):
        return all(current & target_bits == current for current, target_bits in zip(node, end))

    ranked = order([row for row in options if within_window(low, parent, row[0])],
                   "archive_q", weights)
    assert len(ranked) == 4
    summaries, queries, comparison = [], [], []
    methods = ("direct", "ritz") if repetition % 2 == 0 else ("ritz", "direct")
    for method in methods:
        started = perf_counter()
        coarse = None
        if method == "ritz":
            if screening_limit is None:
                coarse = Model(case, REF, target, 2)
            else:
                coarse = lambda: Model(case, REF, target, 2)
        gate = BucklingGate(reference, coarse, screening_limit=screening_limit)
        report, route = search(case, target, "archive_q", 4, 4, weights, start=parent,
                               gate=gate, candidate_filter=within_window)
        elapsed = perf_counter() - started
        acceptance = [(key, result["passed"]) for key, result in gate.results.items()]
        comparison.append((acceptance, route))
        summaries.append(dict(**common, method=method, reaches_window_end=route[-1] == end,
                              coarse_candidates=report["trial_layouts"],
                              fine_candidates=len(gate.results), first_ranked_removed=ranked[0][0][0],
                              first_ranked_added=ranked[0][0][1],
                              full_candidate_eigen_calls=sum(
                                  result["full_eigen_calls"] for result in gate.results.values()),
                              ritz_rejections=sum(result["verdict_source"] == "ritz"
                                                  for result in gate.results.values()),
                              elapsed_including_basis=elapsed))
        queries.extend(dict(**common, method=method, query=index,
                            removed=node[0], added=node[1], **result)
                       for index, (node, result) in enumerate(gate.results.items(), start=1))
    assert comparison[0] == comparison[1]
    return summaries, queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screening-limit", type=float)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("At least one paired measurement is required.")
    historical = [(case, target, parent, end)
                  for case, target, parent, _, _, end in archived_branches()]
    results = [run_window((window, args.screening_limit, repeat))
               for window in historical + freeze_windows() for repeat in range(args.repeats)]
    tag = "ritz_live_8x"
    if args.screening_limit is not None:
        tag += f"_screen_{args.screening_limit:.3f}".replace(".", "p")
    if args.repeats > 1:
        tag += f"_repeat{args.repeats}"
    for index, suffix in enumerate(("summary", "queries")):
        table = pd.DataFrame(row for result in results for row in result[index])
        save(table, f"{tag}_{suffix}")
        if suffix == "summary":
            print(table[["case", "method", "reaches_window_end", "fine_candidates",
                         "full_candidate_eigen_calls", "ritz_rejections",
                         "elapsed_including_basis"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
