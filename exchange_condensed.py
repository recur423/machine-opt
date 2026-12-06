"""Validate fine-grid reanalysis of two disjoint constant-volume phase exchanges."""
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.stats import rankdata

from credit_control import FRESH, FRESH_SHAPES, MATERIALS_FRESH, STARTS, save_rows
from credit_control_pcg import IncrementalSystem
from exchange_interaction_expanded import all_cells, modified
from rl_redesign import BASE_LOAD
from rl_topology import Problem


def phase_interfaces(mesh, division, *, with_lift=False):
    y, x = np.indices((division + 1, division + 1))
    node = np.arange(x.size).reshape(x.shape)
    corners = np.stack((node[:-1, :-1], node[:-1, 1:], node[1:, 1:], node[1:, :-1]), axis=-1)
    dofs = (2 * corners[..., None] + np.arange(2)).reshape(-1, 8)
    rows, cols = np.repeat(dofs, 8, axis=1).ravel(), np.tile(dofs, (1, 8)).ravel()
    boundary = (x == 0) | (x == division) | (y == 0) | (y == division)
    edge = np.repeat(boundary.ravel(), 2)
    matrices, lifts = [], []
    for phase in (mesh.k0, mesh.k1):
        full = np.zeros((2*x.size, 2*x.size))
        np.add.at(full, (rows, cols), np.tile(phase.ravel(), division**2))
        coupling = full[~edge, :][:, edge]
        inner = -np.linalg.solve(full[~edge, :][:, ~edge], coupling)
        schur = full[edge, :][:, edge] + coupling.T @ inner
        matrices.append((schur + schur.T) / 2)
        if with_lift:
            lift = np.empty((len(edge), edge.sum()))
            lift[edge] = np.eye(edge.sum())
            lift[~edge] = inner
            lifts.append(lift)
    result = x[boundary], y[boundary], np.stack(matrices)
    return (*result, np.stack(lifts), dofs) if with_lift else result


class Condensed:
    def __init__(self, env, initial, division, *, loads=None, boundary_operator=None):
        fine, coarse = env.fine, env.coarse
        x, y, stiffness = phase_interfaces(fine, division)
        origins = division * (coarse.y * (fine.nx + 1) + coarse.x)
        nodes = origins[:, None] + (fine.nx + 1) * y + x
        global_dof = (2 * nodes[..., None] + np.arange(2)).reshape(len(origins), -1)
        on_interface = np.zeros(fine.n, dtype=bool)
        on_interface[global_dof] = True
        forces = fine.f if loads is None else np.asarray(loads)
        assert forces.ndim in (1, 2) and forces.shape[0] == fine.n
        loaded = forces != 0 if forces.ndim == 1 else np.any(forces != 0, axis=1)
        assert np.all(on_interface[fine.fixed | loaded])
        free = fine.free & on_interface
        index = np.full(fine.n, -1)
        index[free] = np.arange(free.sum())
        self.cells = index[global_dof]
        dimension = self.cells.shape[1]
        rows = np.repeat(self.cells, dimension, axis=1).ravel()
        cols = np.tile(self.cells, (1, dimension)).ravel()
        active = (rows >= 0) & (cols >= 0)
        values = stiffness[initial.astype(np.intp)].ravel()[active]
        matrix = coo_matrix((values, (rows[active], cols[active])), shape=(free.sum(), free.sum())).tocsc()
        if boundary_operator is not None:
            pad_rows,pad_cols=boundary_operator.nonzero()
            assert np.all(on_interface[pad_rows]) and np.all(on_interface[pad_cols])
            matrix=matrix+boundary_operator[free,:][:,free]
        self.factor = splu(matrix)
        forces = forces[free]
        self.u = self.factor.solve(forces)
        self.c = np.sum(forces * self.u, axis=0)
        assert np.linalg.norm(matrix @ self.u - forces) < 1e-7
        vals, vectors = np.linalg.eigh(stiffness[1] - stiffness[0])
        cutoff = 1e-11 * vals.max()
        assert np.count_nonzero(vals <= cutoff) == 3 and vals[0] > -cutoff
        self.delta = vectors[:, vals > cutoff] * np.sqrt(vals[vals > cutoff])

    def build_transfer(self, actions, readout_cells=()):
        used_cells = np.unique(np.concatenate([all_cells(action) for action in actions]+
                                              [np.asarray(readout_cells,dtype=int)]))
        support = np.unique(self.cells[used_cells])
        support = support[support >= 0]
        self.interface_u = self.u[support]
        self.interface_positions = np.full(self.u.shape[0], -1)
        self.interface_positions[support] = np.arange(support.size)
        self.transfer = np.empty((support.size, support.size))
        for start in range(0, support.size, 32):
            section = support[start:start+32]
            rhs = np.zeros((self.u.shape[0], section.size), order="F")
            rhs[section, np.arange(section.size)] = 1
            self.transfer[:, start:start+32] = self.factor.solve(rhs)[support]
        self.transfer = (self.transfer + self.transfer.T) / 2

    def evaluate(self, *actions, readout_cells=None):
        changes = np.concatenate([all_cells(action) for action in actions])
        assert np.unique(changes).size == changes.size
        local_dof = self.cells[changes]
        mapped = np.full(local_dof.shape, -1)
        free = local_dof >= 0
        mapped[free] = self.interface_positions[local_dof[free]]
        assert np.all(mapped[free] >= 0)
        active = np.unique(mapped[free])
        positions = np.searchsorted(active, mapped)
        rank = self.delta.shape[1]
        update = np.zeros((active.size, len(changes) * rank))
        polarity = np.concatenate([np.r_[np.ones(len(add)), -np.ones(len(remove))]
                                   for add, remove, _ in actions])
        for i, free_in_cell in enumerate(free):
            update[positions[i, free_in_cell], i*rank:(i+1)*rank] = self.delta[free_in_cell]
        block = update.T @ self.transfer[np.ix_(active, active)] @ update
        block.flat[::block.shape[0]+1] += np.repeat(polarity, rank)
        rhs = update.T @ self.interface_u[active]
        weights=np.linalg.solve(block,rhs)
        compliance=self.c-np.sum(rhs*weights,axis=0)
        if readout_cells is None:
            return compliance
        indices=self.cells[readout_cells]
        valid=indices>=0
        locations=self.interface_positions[indices[valid]]
        assert np.all(locations>=0)
        observed=np.zeros(indices.shape+self.u.shape[1:])
        observed[valid]=self.interface_u[locations]-self.transfer[np.ix_(locations,active)]@(update@weights)
        return compliance,observed


def catalogue(family, load, shape):
    reference = MATERIALS_FRESH["VeroWhite–Shore70"]
    env = Problem(family, load, reference, 4, shape=shape)
    initial, _ = Problem(family, BASE_LOAD[family], reference, 4, shape=shape).initial(*STARTS["fresh"][0])
    state = env.state(initial)
    actions = env.actions(state, 0)
    order = np.argsort(-IncrementalSystem(env, state).scores(actions, 4), kind="stable")
    selected = [actions[i] for i in order[:8]]
    pairs = []
    for i, anchor in enumerate(selected[:3]):
        eligible = env.actions(state, 0, excluded=all_cells(anchor))
        assert eligible
        best = np.argmax(IncrementalSystem(env, state).scores(eligible, 4))
        pairs.append((i, len(selected)))
        selected.append(eligible[best])
    return initial, selected, pairs


def validate(family, load, shape, material, division, initial, actions, pairs):
    env = Problem(family, load, MATERIALS_FRESH[material], division, shape=shape)
    layouts = [initial, *(modified(initial, action) for action in actions)]
    layouts.extend(modified(initial, actions[i], actions[j]) for i, j in pairs)
    assert all(z.sum() == env.n1 for z in layouts)
    begin = perf_counter()
    direct = np.array([env.fine.solve(z[env.parent])[0] for z in layouts])
    direct_time = perf_counter() - begin
    begin = perf_counter()
    system = Condensed(env, initial, division)
    factor_time = perf_counter() - begin
    system.build_transfer(actions)
    setup_time = perf_counter() - begin
    reduced = [system.c, *(system.evaluate(action) for action in actions)]
    reduced.extend(system.evaluate(actions[i], actions[j]) for i, j in pairs)
    reduced_time = perf_counter() - begin
    reduced = np.array(reduced)
    error = np.abs(reduced / direct - 1)
    assert error.max() < 1e-8, (family, material, division, error.max())
    group = dict(family=family, load_center=load[0], horizontal_force=load[1], material=material,
                 division=division)
    rows = []
    for k, (expected, observed) in enumerate(zip(direct, reduced)):
        action, partner = (-1, -1) if k == 0 else (
            (k-1, -1) if k <= len(actions) else pairs[k-len(actions)-1]
        )
        exchange_a = actions[action] if action >= 0 else ([], [], None)
        exchange_b = actions[partner] if partner >= 0 else ([], [], None)
        for prefix, exchange in (("a", exchange_a), ("b", exchange_b)):
            assert len(exchange[0]) == len(exchange[1]), prefix
        chi_direct = chi_reduced = np.nan
        if partner >= 0:
            chi_direct = (expected - direct[action+1] - direct[partner+1] + direct[0]) / direct[0]
            chi_reduced = (observed - reduced[action+1] - reduced[partner+1] + reduced[0]) / reduced[0]
        rows.append(dict(**group, action=action, partner=partner,
                         hard_cells_a=" ".join(map(str, exchange_a[0])),
                         soft_cells_a=" ".join(map(str, exchange_a[1])),
                         hard_cells_b=" ".join(map(str, exchange_b[0])),
                         soft_cells_b=" ".join(map(str, exchange_b[1])),
                         hard_count=int(initial.sum()), direct=expected, condensed=observed,
                         relative_error=error[k], chi_direct=chi_direct, chi_condensed=chi_reduced))
    metrics = dict(**group, layouts=len(direct), fine_free=env.fine.free.sum(),
                   interface_free=system.u.size, transfer_size=system.transfer.shape[0],
                   max_relative_error=error.max(), rank_equal=np.array_equal(
                       rankdata(direct[1:]), rankdata(reduced[1:])),
                   direct_seconds=direct_time, factor_seconds=factor_time, setup_seconds=setup_time,
                   condensed_seconds=reduced_time)
    return rows, metrics


def main():
    records, timings = [], []
    for family, loads in FRESH.items():
        load, shape = loads[0], FRESH_SHAPES[family]
        initial, actions, pairs = catalogue(family, load, shape)
        for material in MATERIALS_FRESH:
            for division in (4, 8):
                rows, metrics = validate(family, load, shape, material, division, initial, actions, pairs)
                records.extend(rows)
                timings.append(metrics)
                print(f"{family} {material} {division}x error={metrics['max_relative_error']:.3e}", flush=True)
    save_rows(Path("results")/"exchange_condensed.csv", records)
    save_rows(Path("results")/"exchange_condensed_timing.csv", timings)


if __name__ == "__main__":
    main()

