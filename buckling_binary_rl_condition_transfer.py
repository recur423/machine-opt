"""Test frozen action rankers under independent changes in load share and support span."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from buckling_binary_rl_discrepancy_cohort import TARGET, cases_from_manifest, full_case
from buckling_binary_rl_reflection import operations
from buckling_binary_rl_relabel import REF, save


GEOMETRIES = ("CB01", "CB04", "CB08")
LOAD_BIAS = -.15
SUPPORT_SPAN = (4, 14)
SCENARIOS = (("load", True, False), ("support", False, True), ("joint", True, True))


def evaluate(job):
    (base, scales), (scenario, change_load, change_support) = job
    changed = replace(base, bias=LOAD_BIAS) if change_load else base
    if change_load:
        root, goal, steps = operations(base, REF, TARGET)
        other_root, other_goal, other_steps = operations(changed, REF, TARGET)
        assert np.array_equal(root, other_root) and np.array_equal(goal, other_goal)
        assert steps == other_steps
    span = SUPPORT_SPAN if change_support else None
    metadata = dict(scenario=scenario, load_bias=changed.bias,
                    support_lower=span[0] if span else 0, support_upper=span[1] if span else 18)
    anchor, scores, history = full_case((changed, scales, {}), support_span=span, schedulers=("dfs",))
    return (dict(**metadata, **anchor), [dict(**metadata, **row) for row in scores],
            [dict(**metadata, **row) for row in history])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cases = [value for name, value in cases_from_manifest().items() if name.split("_")[0] in GEOMETRIES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(evaluate, product(cases, SCENARIOS)))
    anchors = pd.DataFrame(anchor for anchor, _, _ in results)
    scores = pd.DataFrame(row for _, part, _ in results for row in part)
    queries = pd.DataFrame(row for _, _, part in results for row in part)
    for label, frame in (("anchors", anchors), ("scores", scores), ("queries", queries)):
        save(frame, "condition_transfer_cb_" + label)
    print(anchors.groupby("scenario").anchor_passed.agg(["sum", "size"]).to_string(), flush=True)
    print(scores.groupby(["scenario", "policy"])[["reached", "queries", "with_eigensolves"]]
          .sum().to_string(), flush=True)
