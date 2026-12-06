"""Repeat archived modal-only layout rejections and report their first three modes."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

# Import the frozen BX case registry as well as the default DS and EF definitions.
from buckling_binary_rl_relabel_replay_eval import CASES as BX_CASES
from buckling_binary_rl_data import CONFIG, MASKS
from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_relabel import REF, STEM, path, save


KEY = ["case", "target", "step", "removed", "added"]
SOURCES = {"DS05": "mesh4", "EF07": "mesh4", "BX02": "repair_holdout_paths_4x"}


def select():
    for case, source in SOURCES.items():
        archive = pd.read_csv(path(STEM + source))
        frame = archive[archive.case == case].drop_duplicates(KEY).copy()
        span = frame[["axial", "lateral"]].max(axis=1)
        failures = frame[(span <= 1.05) & (frame.buckling < .95)].copy()
        failures["distance"] = abs(failures.buckling - .95)
        bad = failures.sort_values(["distance", "step", "removed", "added"]).iloc[0]
        passes = frame[(frame.step > 0) & frame.passed].copy()
        passes["bit_distance"] = [
            (int(bad.removed) ^ int(r)).bit_count() + (int(bad.added) ^ int(a)).bit_count()
            for r, a in zip(passes.removed, passes.added)
        ]
        passes["step_distance"] = abs(passes.step - bad.step)
        good = passes.sort_values(["step_distance", "bit_distance", "removed", "added"]).iloc[0]
        yield case, bad.target, (bad.to_dict(), good.to_dict())


def audit(job):
    set_solver()
    case, target, pair = job
    definition = CONFIG[case]
    outcome = []
    for division in (4, 8):
        model = Model(case, REF, target, division)
        for condition, (engine, axial, scales, lateral, ref) in zip(MASKS, model.models):
            mesh = engine.mesh
            lower = mesh.y < definition.lower_height * division
            upper = mesh.y >= mesh.ny - definition.upper_height * division
            root_vectors = None
            for role, original in zip(("root", "reject4", "control4"), (None, *pair)):
                node = (0, 0) if original is None else (int(original["removed"]), int(original["added"]))
                z = model.layout(node)
                k, g, factor, u, force, _ = engine.assemble(z, axial, soft_scale=scales)
                values, errors, modes = engine.spectrum(k, g, factor, 3)
                if root_vectors is None:
                    root_vectors, _ = np.linalg.qr(modes)
                component = np.zeros((mesh.n, 3))
                component[engine.free] = modes
                transverse = component[mesh.dof][:, 1::2]
                lower_mass = np.sum(transverse[lower] ** 2, axis=(0, 1))
                upper_mass = np.sum(transverse[upper] ** 2, axis=(0, 1))
                overlap = (root_vectors.T @ modes) ** 2 / np.sum(modes ** 2, axis=0)
                normalized = values / ref[2]
                outcome.append(dict(case=case, target=target, role=role, division=division,
                                    softening=condition, removed=node[0], added=node[1], step=node[0].bit_count(),
                                    axial=axial @ u / ref[0], lateral=lateral @ factor.solve(lateral) / ref[1],
                                    first=normalized[0], second=normalized[1], third=normalized[2],
                                    gap_21=values[1] / values[0],
                                    first_upper_share=upper_mass[0] / (upper_mass[0] + lower_mass[0]),
                                    second_upper_share=upper_mass[1] / (upper_mass[1] + lower_mass[1]),
                                    first_in_root_3=overlap[:, 0].sum(),
                                    force_residual=force, eigen_residual=max(errors)))
    result = pd.DataFrame(outcome)
    for role, original in zip(("reject4", "control4"), pair):
        states = result[(result.division == 4) & (result.role == role)]
        for field, actual in (("axial", states.axial.max()), ("lateral", states.lateral.max()),
                              ("buckling", states["first"].min())):
            assert abs(original[field] - actual) < 2.e-6, (case, role, field, original[field], actual)
    return outcome


if __name__ == "__main__":
    assert "BX02" in BX_CASES
    jobs = list(select())
    with ProcessPoolExecutor(max_workers=3) as pool:
        data = pd.DataFrame(row for chunk in pool.map(audit, jobs) for row in chunk)
    save(data, "frontier_archive_modal_mesh_audit")
    print(data.groupby(["case", "role", "division"]).agg(
        axial=("axial", "max"), lateral=("lateral", "max"), buckling=("first", "min"),
        gap=("gap_21", "min"), min_upper=("first_upper_share", "min"),
        max_upper=("first_upper_share", "max"), overlap=("first_in_root_3", "min")
    ).round(5).to_string(), flush=True)
