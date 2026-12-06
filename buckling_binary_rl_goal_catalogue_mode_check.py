"""Separate clamp and load effects on the two root goals of the unlinked geometry."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from buckling_binary_rl_discrepancy_cohort import restrict_support
from buckling_binary_rl_goal_catalogue_transfer import TAG, frozen_inputs
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_relabel import REF, save
from buckling_latent_sensing import model, patches, probe_load
from buckling_single_rail import Layout, decode, force, mode_share


LAYOUTS = (REF, "s200000", "s000200")


def measure(job):
    original, scales, bias, span, web_width = job
    set_solver()
    case = replace(original, bias=bias, secondary_start=12 if web_width else original.secondary_start,
                   secondary_width=web_width)
    engine = model(case, 4)
    restrict_support(engine, span)
    f = force(engine, bias, case.heights)
    q = probe_load(engine, case)[engine.free]
    layout = Layout(original)
    rows = []
    for location, (region, multiplier) in enumerate(zip(patches(case, engine), scales, strict=True)):
        scale = np.where(region, multiplier, 1.)
        for code in LAYOUTS:
            density = layout.design(decode(code)).ravel()
            k, g, factor, u, residual, _ = engine.assemble(density, f, soft_scale=scale)
            eigenvalues, eig_error, modes = engine.spectrum(k, g, factor, 2)
            assert residual < 1.e-7 and eig_error.max() < 1.e-6
            values = np.array([f @ u, q @ factor.solve(q), eigenvalues[0]])
            if code == REF:
                reference = values
            axial, lateral, buckling = values / reference
            share = mode_share(engine, modes, case.heights)
            rows.append(dict(case=case.name, material=case.tag, division=4, bias=bias, web_width=web_width,
                             hard_count=int(density.sum()), absolute_buckling=eigenvalues[0],
                             support_lower=span[0], support_upper=span[1], patch=("lower", "upper")[location],
                             target=code, axial=axial, lateral=lateral, buckling=buckling,
                             upper_mode_share=share[0], second_to_first=eigenvalues[1] / eigenvalues[0]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web-control", action="store_true")
    args = parser.parse_args()
    cases = {case.name: (case, scales) for (case, scales), *_ in frozen_inputs() if case.name.startswith("CE02_")}
    widths = (0, 3) if args.web_control else (0,)
    jobs = [(*physical, bias, span, width) for physical, bias, span, width in
            product(cases.values(), (-.18, .18), ((2, 11), (7, 16)), widths)]
    with ProcessPoolExecutor(max_workers=1) as pool:
        result = [row for group in pool.map(measure, jobs) for row in group]
    table = pd.DataFrame(result)
    save(table, TAG + ("soft_web_control" if args.web_control else "clamp_load_factorial"))
    print(table.groupby(["material", "web_width", "support_lower", "bias", "target"])
          .buckling.min().round(6).to_string(), flush=True)
