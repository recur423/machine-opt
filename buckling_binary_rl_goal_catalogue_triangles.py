"""Independent T3 static checks of the recorded Q4 catalogue witnesses."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from buckling_binary_rl_condition_transfer import LOAD_BIAS, SUPPORT_SPAN
from buckling_binary_rl_discrepancy_cohort import CalibratedModel, cases_from_manifest, restrict_support
from buckling_binary_rl_goal_catalogue_verify import TAG
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_relabel import STEM, path, save
from buckling_latent_sensing import model, patches, probe_load
from buckling_paired_exchange_transitions import CAP
from buckling_single_rail import force
from robustness import independent_triangles


def evaluate(job):
    case, scales, (scenario, target, witness), division, route = job
    set_solver()
    case = replace(case, bias=LOAD_BIAS) if scenario == "joint" else case
    layout = CalibratedModel(case, scales, 1, support_span=SUPPORT_SPAN, target=target)
    engine = model(case, division)
    restrict_support(engine, SUPPORT_SPAN)
    loads = np.column_stack((force(engine, case.bias, case.heights), probe_load(engine, case)))
    weak = [np.where(region, scale, 1.) for region, scale in zip(patches(case, engine), scales, strict=True)]

    def stiffness_response(node):
        phase = layout.layout(node)[engine.parent]
        return np.stack([independent_triangles(engine.mesh, phase, engine.phase, soft_scale=scale,
                                               loads=loads) for scale in weak])

    baseline = stiffness_response((0, 0))
    rows = []
    for point in route.itertuples(index=False):
        axial, lateral = (stiffness_response((point.removed, point.added)) / baseline).max(axis=0)
        rows.append(dict(case=case.name, scenario=scenario, target=target, witness=witness, division=division,
                         step=point.step, removed=point.removed, added=point.added,
                         q4_axial=point.axial, q4_lateral=point.lateral, t3_axial=axial, t3_lateral=lateral,
                         t3_static_passed=bool(max(axial, lateral) <= CAP * (1. + 1.e-10))))
    print(case.name, target, witness, division, max(r["t3_axial"] for r in rows), flush=True)
    return rows


if __name__ == "__main__":
    cases = cases_from_manifest()
    initial = pd.read_csv(path(STEM + TAG + "8x_layouts")).assign(witness="original")
    repaired = pd.read_csv(path(STEM + TAG + "8x_repair_paths")).query("policy == 'original_q'").assign(witness="repaired")
    paths = pd.concat([initial, repaired], ignore_index=True)
    grouped = paths.groupby(["case", "scenario", "target", "witness"])
    jobs = [(*cases[name], (scenario, target, witness), division, route)
            for ((name, scenario, target, witness), route), division in product(grouped, (8, 12))]
    with ProcessPoolExecutor(max_workers=2) as pool:
        output = list(pool.map(evaluate, jobs))
    table = pd.DataFrame(record for rows in output for record in rows)
    save(table, TAG + "t3_static_layouts")
    print(table.groupby(["case", "target", "witness", "division"])[["t3_axial", "t3_lateral"]]
          .max().to_string(), flush=True)
