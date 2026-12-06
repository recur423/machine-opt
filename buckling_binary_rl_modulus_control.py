"""Isolate the soft-phase modulus in the first three-step CB exchange window."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from buckling_binary_rl_delayed_branch_audit import first_choices
from buckling_binary_rl_discrepancy_cohort import CalibratedModel, RADIUS, cases_from_manifest
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_relabel import save
from credit_control import MATERIALS_FRESH


MODULI = (5.02, 15., 46.)
FINE_CASES = ("CB02", "CB07", "CB08")
START, FINISH = (0, 0), (7, 7)


def evaluate(job):
    case, scales, division, modulus = job
    set_solver()
    hard, (_, poisson) = MATERIALS_FRESH["VeroWhite–Shore70"]
    phases = (hard, (modulus, poisson))
    exact = CalibratedModel(case, scales, division, phases=phases)
    columns = {1 << i: int(action[1]) for i, action in enumerate(exact.operations)}
    choices = first_choices(START, FINISH, columns, RADIUS)
    candidates = {START, FINISH, *choices} | set().union(*choices.values())
    responses = {node: exact.measure(node, full=True) for node in sorted(candidates)}
    assert all(row["force"] < 1.e-7 and row["eigen"] < 1.e-6 for row in responses.values())
    assert responses[START]["passed"]
    endpoint_passed = responses[FINISH]["passed"]
    passed = {node for node, row in responses.items() if row["passed"]}
    viable = {node for node, second in choices.items() if node in passed and passed.intersection(second)}
    dead = passed.intersection(choices) - viable
    dead_seconds = set().union(*(choices[node] for node in dead))
    metadata = dict(
        geometry=case.name.split("_")[0], division=division, soft_modulus_mpa=modulus,
        soft_poisson=poisson, patch_lower=scales[0], patch_upper=scales[1],
    )
    summary = dict(
        **metadata, end_passed=endpoint_passed, route_exists=endpoint_passed and bool(viable),
        passed_first_choices=len(passed.intersection(choices)), viable_first_choices=len(viable),
        dead_first_choices=len(dead), second_layouts_after_dead_first=len(dead_seconds),
        failed_compliance_after_dead_first=sum(
            max(responses[node]["axial"], responses[node]["lateral"]) > exact.cap * (1. + 1.e-10)
            for node in dead_seconds
        ),
        failed_buckling_after_dead_first=sum(responses[node]["buckling"] < exact.floor for node in dead_seconds),
        end_axial=responses[FINISH]["axial"], end_lateral=responses[FINISH]["lateral"],
        end_buckling=responses[FINISH]["buckling"],
    )
    print(metadata["geometry"], division, modulus, endpoint_passed, len(viable), len(dead), flush=True)
    layouts = [dict(**metadata, removed=node[0], added=node[1], dead_first=node in dead,
                    follows_dead_first=node in dead_seconds, **row)
               for node, row in responses.items()]
    return summary, layouts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--division", type=int, default=4, choices=(4, 8))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cases = cases_from_manifest()
    jobs = [(case, scales, args.division, modulus) for case, scales in cases.values()
            if case.tag == "Shore70" and (args.division == 4 or case.name.split("_")[0] in FINE_CASES)
            for modulus in MODULI]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        out = list(pool.map(evaluate, jobs))
    prefix = f"discrepancy_cb_modulus_{args.division}x_"
    save(pd.DataFrame(row for row, _ in out), prefix + "summary")
    save(pd.DataFrame(row for _, layouts in out for row in layouts), prefix + "physics")
