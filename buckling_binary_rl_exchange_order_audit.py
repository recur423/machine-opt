"""Find and verify equal-endpoint exchange-order differences in the historical archive."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from buckling_binary_rl_data import CONFIG, MASKS
from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_relabel import REF, STEM, path, save
from buckling_binary_rl_relabel_eval import CASES as BW_CASES
from buckling_binary_rl_relabel_replay_eval import CASES as BX_CASES
from buckling_paired_exchange_transitions import CAP, BUCKLING_FLOOR


SOURCES = ("mesh4", "holdout_paths_4x", "holdout_q4_paths_4x", "repair_holdout_paths_4x")


def is_step(parent, child):
    return all(before & after == before and (before ^ after).bit_count() == 1
               for before, after in zip(parent, child))


def archived_branches():
    keys = ["case", "target", "removed", "added"]
    archive = pd.concat(pd.read_csv(path(STEM + source)) for source in SOURCES)
    assert all(set(cases) & set(archive.case) for cases in (BW_CASES, BX_CASES))
    unique = archive.drop_duplicates(keys)
    for (case, target), records in unique.groupby(["case", "target"]):
        passed = defaultdict(set)
        for row in records.itertuples():
            node = int(row.removed), int(row.added)
            assert node[0].bit_count() == node[1].bit_count() == row.step
            if row.passed:
                passed[row.step].add(node)
        failures = records[(records[["axial", "lateral"]].max(axis=1) <= CAP)
                           & (records.buckling < BUCKLING_FLOOR)]
        for row in failures.itertuples():
            failed = int(row.removed), int(row.added)
            for parent in sorted(passed[row.step - 1]):
                if not is_step(parent, failed):
                    continue
                for other in sorted(passed[row.step]):
                    if not is_step(parent, other):
                        continue
                    endpoint = tuple(a | b for a, b in zip(failed, other))
                    if is_step(failed, endpoint) and is_step(other, endpoint):
                        yield case, target, parent, failed, other, endpoint


def intermediate_layouts(parent, endpoint):
    changes = [tuple(1 << index for index in range(after.bit_length())
                     if (before ^ after) & (1 << index))
               for before, after in zip(parent, endpoint)]
    assert [len(bits) for bits in changes] == [2, 2]
    return [(parent[0] | remove, parent[1] | add) for remove, add in product(*changes)]


def measure(task):
    branch, division = task
    set_solver()
    case, target, parent, failed, other, endpoint = branch
    model = Model(case, REF, target, division)
    definition = CONFIG[case]
    states = {"parent": parent, "historical_fail": failed, "historical_pass": other,
              "endpoint": endpoint}
    for index, node in enumerate(intermediate_layouts(parent, endpoint), start=1):
        if node not in states.values():
            states[f"cross_pair_{index}"] = node
    assert len(states) == 6
    output = []
    for condition, (engine, axial, scales, lateral, reference) in zip(MASKS, model.models):
        mesh = engine.mesh
        lower = mesh.y < definition.lower_height * division
        upper = mesh.y >= mesh.ny - definition.upper_height * division
        for role, node in states.items():
            k, g, factor, u, force, _ = engine.assemble(model.layout(node), axial, soft_scale=scales)
            values, residuals, modes = engine.spectrum(k, g, factor, 3)
            assert force < 1.e-7 and residuals.max() < 1.e-6
            mode = np.zeros(mesh.n)
            mode[engine.free] = modes[:, 0]
            transverse = mode[mesh.dof[:, 1::2]]
            upper_power = np.square(transverse[upper]).sum()
            lower_power = np.square(transverse[lower]).sum()
            output.append(dict(case=case, target=target, division=division, softening=condition,
                               role=role, step=node[0].bit_count(), removed=node[0], added=node[1],
                               axial=axial @ u / reference[0],
                               lateral=lateral @ factor.solve(lateral) / reference[1],
                               first=values[0] / reference[2], second=values[1] / reference[2],
                               third=values[2] / reference[2], gap_21=values[1] / values[0],
                               first_upper_share=upper_power / (upper_power + lower_power),
                               force_residual=force, eigen_residual=residuals.max()))
    return output


def summarize(raw):
    grouped = raw.groupby(["case", "target", "division", "role", "step", "removed", "added"])
    overview = grouped.agg(axial=("axial", "max"), lateral=("lateral", "max"),
                           buckling=("first", "min")).reset_index()
    overview["passed"] = (overview[["axial", "lateral"]].max(axis=1) <= CAP * (1. + 1.e-10)
                          ) & (overview.buckling >= BUCKLING_FLOOR)
    return overview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--divisions", nargs="+", type=int, default=[4, 8])
    args = parser.parse_args()
    if any(division <= 0 for division in args.divisions):
        parser.error("Mesh divisions must be positive.")
    if len(set(args.divisions)) != len(args.divisions):
        parser.error("Specify each mesh division once.")
    suffix = "" if args.divisions == [4, 8] else "_" + "_".join(f"{d}x" for d in args.divisions)
    branches = list(archived_branches())
    if not branches:
        raise ValueError("No equal-endpoint branch candidates in the current archive.")
    details, summaries = [], []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for index, branch in enumerate(branches, start=1):
            raw = pd.DataFrame(row for batch in pool.map(measure, product([branch], args.divisions))
                               for row in batch)
            overview = summarize(raw)
            details.append(raw.assign(branch=index))
            summaries.append(overview.assign(branch=index))
    result = pd.concat(summaries, ignore_index=True)
    save(pd.concat(details, ignore_index=True), f"exchange_order_audit_modes{suffix}")
    save(result, f"exchange_order_audit_layouts{suffix}")
    print(result.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
