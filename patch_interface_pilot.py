"""Measure mean interfacial tensile and shear traction on archived search paths."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import save_rows
from exchange_interaction_expanded import modified
from fixed_patch_rollout import ready
from multiload_planning import layout_key
from patch_uncertainty import PADS, pad_operator
from patch_verification import COARSE, FINE, edits
from strain_exchange import ElasticStrain, ID


CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
GAUSS = np.array([-1., 1.]) / np.sqrt(3.)


def edge_gradient(axis, side, division):
    points = np.broadcast_to(GAUSS[:, None], (2, 2)).copy()
    points[:, axis] = side
    result = np.zeros((2, 3, 8))
    dx = division * CORNERS[:, 0] * (1 + points[:, 1, None] * CORNERS[:, 1]) / 2
    dy = division * CORNERS[:, 1] * (1 + points[:, 0, None] * CORNERS[:, 0]) / 2
    result[:, 0, 0::2] = dx
    result[:, 1, 1::2] = dy
    result[:, 2, 0::2] = dy
    result[:, 2, 1::2] = dx
    return result


def plane_stress(phase, reference_modulus):
    modulus, nu = phase
    return (modulus / reference_modulus) / (1 - nu**2) * np.array(
        [[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]
    )


def edge_stress(gradient, nodal_u, constitutive):
    strain = np.einsum("qki,esil->esqkl", gradient, nodal_u, optimize=True)
    return np.einsum("ejk,esqkl->esqjl", constitutive, strain, optimize=True)


def affine_check():
    laws = np.asarray([plane_stress(p, 9.) for p in ((9., .29), (1., .48))])
    target = np.array([.37, -.21])
    for division, axis in product((1, 2, 4, 8), (0, 1)):
        for phase, side in product((0, 1), (-1, 1)):
            expected = np.zeros(3)
            expected[[axis, 2]] = target
            eps = np.zeros(3)
            eps[[axis, 2]] = expected[[axis, 2]] / laws[phase, [axis, 2], [axis, 2]]
            x, y = (CORNERS.T - 1) / (2 * division)
            u = np.c_[eps[0] * x + eps[2] * y, eps[1] * y].reshape(1, 1, 8, 1)
            stress = edge_stress(edge_gradient(axis, side, division), u, laws[phase:phase+1])
            np.testing.assert_allclose(stress[0, 0][:, [axis, 2], 0],
                                       np.tile(target, (2, 1)), atol=1e-14)


class Interface:
    def __init__(self, coarse, mesh, division, phase, initial, parent):
        self.mesh = mesh
        self.parent = parent
        self.division = division
        self.laws = np.asarray([plane_stress(p, phase[0][0]) for p in phase[::-1]])
        self.faces = [self.face_pairs(coarse, axis) for axis in (0, 1)]
        self.gradients = [[edge_gradient(axis, side, division) for side in (1, -1)]
                          for axis in (0, 1)]
        self.tail = int(np.ceil(.10 * sum(np.sum(initial[a] != initial[b])
                                         for a, b, *_ in self.faces)))
        assert self.tail > 0

    def face_pairs(self, coarse, axis):
        division = self.division
        x, y = coarse.x, coarse.y
        dx, dy = 1 - axis, axis
        a = np.flatnonzero((x + dx < coarse.nx) & (y + dy < coarse.ny))
        b = coarse.cell_map[y[a] + dy, x[a] + dx]
        a, b = a[b >= 0], b[b >= 0]
        offsets = np.arange(division)[None, :]
        fx = division * (x[a, None] + dx) - dx + dy * offsets
        fy = division * (y[a, None] + dy) - dy + dx * offsets
        find = self.mesh.cell_map
        left, right = find[fy, fx], find[fy + dy, fx + dx]
        assert (left >= 0).all() and (right >= 0).all()
        return a, b, left, right

    def equilibrated(self, layout, displacement):
        assert self.division >= 2
        element_dofs = displacement[self.mesh.dof]
        hard = layout[self.parent]
        stiffness = np.where(hard[:, None, None], self.mesh.k1, self.mesh.k0)
        elemental = (stiffness @ element_dofs).reshape(len(hard), 4, 2, -1)
        face_average = []
        imbalance = []
        for axis, (a, b, left, right) in enumerate(self.faces):
            active = layout[a] != layout[b]
            left_force = elemental[left[active]]
            right_force = elemental[right[active]]
            lo_left, hi_left = (1, 2) if axis == 0 else (3, 2)
            lo_right, hi_right = (0, 3) if axis == 0 else (0, 1)
            p = left_force[:, :-1, hi_left] + left_force[:, 1:, lo_left]
            q = right_force[:, :-1, hi_right] + right_force[:, 1:, lo_right]
            assert np.max(np.abs(p + q), initial=0.) < 1e-7
            mean = self.division * (p - q) / 2
            face_average.append(np.stack((np.maximum(mean[..., axis, :], 0.),
                                          np.abs(mean[..., 1-axis, :])), axis=-2).mean(axis=1))
            imbalance.append(np.abs(p + q).reshape(-1, 2, displacement.shape[1]))
        values = np.concatenate(face_average)
        tail = np.partition(values, -self.tail, axis=0)[-self.tail:].mean(axis=0)
        maximum = np.concatenate(imbalance).max(axis=0)
        return tail, maximum

    def measures(self, layout, displacement):
        face_average = []
        jump = []
        for axis, (a, b, left, right) in enumerate(self.faces):
            active = layout[a] != layout[b]
            side_stress = []
            for j, (owner, cells) in enumerate(((a, left), (b, right))):
                u = displacement[self.mesh.dof[cells[active]]]
                material = self.laws[layout[owner[active]].astype(int)]
                stress = edge_stress(self.gradients[axis][j], u, material)
                side_stress.append(stress[..., [axis, 2], :])
            mean = (side_stress[0] + side_stress[1]) / 2
            face_average.append(np.stack((np.maximum(mean[..., 0, :], 0.),
                                          np.abs(mean[..., 1, :])), axis=-2).mean(axis=(1, 2)))
            jump.append(np.abs(side_stress[0] - side_stress[1]).mean(axis=(1, 2)))
        traction = np.concatenate(face_average)
        assert len(traction) >= self.tail
        tail = np.partition(traction, -self.tail, axis=0)[-self.tail:].mean(axis=0)
        return tail, np.concatenate(jump).mean(axis=0), len(traction)


def run(key, rows, division, equilibrated):
    family, material, warm, scenario = key
    z, _, phase, patch, c_envs, f_envs = ready(
        family, material, int(warm), int(rows.seed.iloc[0]), division,
        initial_training=rows.split.iloc[0] == "train",
    )
    mesh = f_envs[0].fine
    pads = pad_operator(mesh, division, PADS[scenario])
    model = ElasticStrain(f_envs, division, phase, patch, protected=patch, boundary_operator=pads)
    metric = Interface(c_envs[0].coarse, mesh, division, phase, z, f_envs[0].parent)
    cache = {}
    output = []
    for _, row in rows.sort_values(["first", "second"]).iterrows():
        add, drop = edits(row)
        trial = modified(z, (list(add), list(drop), None))
        identity = layout_key(trial)
        if identity not in cache:
            response, displacement = model.solve(trial, displacements=True)
            nodal = metric.equilibrated(trial, displacement) if equilibrated else (None, None)
            cache[identity] = response, *metric.measures(trial, displacement), *nodal
        response, traction, jump, face_count, nodal, imbalance = cache[identity]
        if row["first"] == 0 and row.second == 0:
            base_response, base_traction = response, traction
            assert np.all(base_traction > 0)
            if equilibrated:
                base_nodal = nodal
                assert np.all(base_nodal > 0)
        relative = response / base_response
        if division in (1, row.division):
            source_columns = COARSE if division == 1 else FINE
            np.testing.assert_allclose(relative, row[list(source_columns)].to_numpy(dtype=float),
                                       rtol=1e-8, atol=1e-10)
        output.append(dict(zip([*ID, "scenario"], key), division=division,
                           first=int(row["first"]), second=int(row.second),
                           hard_cells=int(trial.sum()), interface_faces=face_count, tail_faces=metric.tail,
                           g_a=relative[0], g_b=relative[1], r_a=relative[2], r_b=relative[3],
                           tension_a=traction[0,0], tension_b=traction[0,1],
                           shear_a=traction[1,0], shear_b=traction[1,1],
                           tension_ratio_a=traction[0,0]/base_traction[0,0],
                           tension_ratio_b=traction[0,1]/base_traction[0,1],
                           shear_ratio_a=traction[1,0]/base_traction[1,0],
                           shear_ratio_b=traction[1,1]/base_traction[1,1],
                           jump_n_a=jump[0,0], jump_n_b=jump[0,1], jump_t_a=jump[1,0], jump_t_b=jump[1,1]))
        if equilibrated:
            output[-1].update(nodal_tension_a=nodal[0,0], nodal_tension_b=nodal[0,1],
                              nodal_shear_a=nodal[1,0], nodal_shear_b=nodal[1,1],
                              nodal_tension_ratio_a=nodal[0,0]/base_nodal[0,0],
                              nodal_tension_ratio_b=nodal[0,1]/base_nodal[0,1],
                              nodal_shear_ratio_a=nodal[1,0]/base_nodal[1,0],
                              nodal_shear_ratio_b=nodal[1,1]/base_nodal[1,1],
                              max_nodal_imbalance=float(imbalance.max()))
    return output, model.calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--division", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--material", default="VeroWhite–Shore70")
    parser.add_argument("--split", choices=("train", "external"), default="external")
    parser.add_argument("--all-supports", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--chosen", action="store_true")
    selection.add_argument("--value-choices", action="store_true")
    selection.add_argument("--load-baseline-choices", action="store_true")
    parser.add_argument("--equilibrated", action="store_true")
    args = parser.parse_args()
    if args.equilibrated and args.division == 1:
        parser.error("Equilibrated traction needs interior nodes on each design face")
    affine_check()
    path = Path("results")
    reference_mesh = 2 if args.split == "train" else 4
    data = pd.read_csv(path / f"patch_uncertainty_{args.split}_{reference_mesh}x_pads.csv")
    use = data if args.material == "all" else data[data.material.eq(args.material)]
    if not args.all_supports:
        use = use[use.scenario.eq(0)]
    if args.chosen or args.value_choices or args.load_baseline_choices:
        if args.load_baseline_choices:
            choices = pd.read_csv(path / "patch_interface_load_baselines_4x.csv")
        elif args.value_choices:
            choices = pd.read_csv(path / "patch_interface_value_external_continuation2x.csv")
            keep = ("coarse_one", "coarse_additive", "fitted_one", "fitted_return", "two_x_full_tree")
            choices = choices[choices.policy.isin(keep)]
        else:
            choices = pd.read_csv(path / "patch_interface_path_decisions.csv").query("cap == 1")
        keys = [*ID, "scenario", "first", "second"]
        picks = choices[keys].drop_duplicates()
        # Include observed first-step states and all initial references.
        starts = picks.assign(second=0)
        init = picks.assign(first=0, second=0)
        selected = pd.concat([picks, starts, init]).drop_duplicates()
        if args.load_baseline_choices:
            known_files = sorted(path.glob("patch_interface_8x_*_balanced_valuechoices_equilibrated.csv"))
            known = pd.concat([pd.read_csv(file, usecols=keys) for file in known_files]).drop_duplicates()
            pending = selected.merge(known.assign(done=True), on=keys, how="left")
            pending = pending[pending.done.isna()][keys]
            reference = pending.assign(first=0, second=0)
            selected = pd.concat([pending, reference]).drop_duplicates()
        use = use.merge(selected, on=keys, validate="one_to_one")
    responses = []
    for key, group in use.groupby([*ID, "scenario"], sort=False):
        values, solves = run(key, group, args.division, args.equilibrated)
        print(key, "paths", len(values), "factorizations", solves, flush=True)
        responses.extend(values)
    support = "all" if args.all_supports else "balanced"
    if args.chosen:
        support += "_chosen"
    if args.value_choices:
        support += "_valuechoices"
    if args.load_baseline_choices:
        support += "_loadbaselinechoices"
    if args.equilibrated:
        support += "_equilibrated"
    if args.split == "train":
        support += "_train"
    tag = args.material.rsplit("–", 1)[-1]
    save_rows(path / f"patch_interface_{args.division}x_{tag}_{support}.csv", responses)


if __name__ == "__main__":
    main()








