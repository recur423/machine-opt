"""Incremental material-exchange baselines using PCG re-equilibration."""
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix

from credit_control import BUDGET, FRESH, FRESH_SHAPES, MATERIALS_FRESH, STARTS, save_rows
from finite_variation import scores as original_scores
from rl_redesign import BASE_LOAD
from rl_topology import ROOT, Problem


ITERATIONS = (1, 2, 4, 8)


class IncrementalSystem:
    """Fine-grid operator at a solved layout with a local stiffness update per move."""

    def __init__(self, env, state):
        self.env = env
        self.state = state
        grid = env.fine
        self.phase = state["layout"][env.parent]
        self.delta = grid.k1 - grid.k0
        self.free = grid.free
        self.cell_dof = grid.dof
        self.n = grid.n
        self.stiffness = coo_matrix(
            ((grid.k0 + self.phase[:, None, None] * self.delta).ravel(), (grid.rows, grid.cols)),
            shape=(grid.n, grid.n),
        ).tocsr()
        self.diagonal = self.stiffness.diagonal()
        self.cell_load = (state["gf"] @ env.hdiff.T) @ ROOT.T
        self.fine_support = [np.flatnonzero(env.parent==i) for i in range(env.n)]

    def scatter(self, dofs, entries):
        return np.bincount(dofs.ravel(), weights=entries.ravel(), minlength=self.n)

    def correction(self, action, iterations):
        add, remove, _ = action
        plus = np.concatenate([self.fine_support[e] for e in add])
        minus = np.concatenate([self.fine_support[e] for e in remove])
        changed = np.r_[plus, minus]
        dofs = self.cell_dof[changed]
        signs = np.r_[np.ones(len(plus)), -np.ones(len(minus))][:, None]
        residual = self.scatter(dofs, -signs * self.cell_load[changed])
        residual[~self.free] = 0.
        diagonal = self.diagonal + self.scatter(dofs, signs*self.delta.diagonal())
        inverse = np.divide(1., diagonal, out=np.zeros(self.n), where=self.free)
        scaled = inverse * residual
        direction = scaled.copy()
        rz = float(residual @ scaled)
        correction = 0.
        for _ in range(iterations):
            if rz <= 1.e-28:
                break
            local = signs * (direction[dofs] @ self.delta)
            image = self.stiffness @ direction + self.scatter(dofs, local)
            alpha = rz / (direction @ image)
            correction += alpha * rz
            residual -= alpha * image
            residual[~self.free] = 0.
            scaled = residual * inverse
            rz_next = float(residual @ scaled)
            direction = scaled + (rz_next/rz)*direction
            rz = rz_next
        return correction / self.state["cf"]

    def scores(self, actions, iterations):
        return np.asarray([a[2][1]-self.correction(a, iterations) for a in actions])


def validate():
    """One PCG step equals the old baseline and further steps tighten its estimate."""
    env = Problem("cantilever", FRESH["cantilever"][0], MATERIALS_FRESH["VeroWhite–Shore70"], 2)
    start, _ = env.initial(16, 37)
    state = env.state(start)
    actions = env.actions(state, 0)
    system = IncrementalSystem(env, state)
    arrays = [system.scores(actions, k) for k in ITERATIONS]
    np.testing.assert_allclose(arrays[0], original_scores(env, state, actions), atol=5.e-10, rtol=1.e-8)
    assert (np.diff(arrays, axis=0) <= 5.e-10).all()
    for i in range(min(10, len(actions))):
        gain = 1-env.apply(state, actions[i])["cf"]/state["cf"]
        assert arrays[-1][i] >= gain-5.e-9


def evaluate(env, start, iterations):
    begin = perf_counter()
    used = env.f_calls
    current = best = start
    for step in range(BUDGET):
        actions = env.actions(current, step)
        if not actions:
            break
        system = IncrementalSystem(env, current)
        action = actions[int(np.argmax(system.scores(actions, iterations)))]
        current = env.apply(current, action)
        if current["cf"] < best["cf"]:
            best = current
    return best, env.f_calls-used, perf_counter()-begin


def main():
    validate()
    rows = []
    for family, loads in FRESH.items():
        for case, load in enumerate(loads):
            for material, phases in MATERIALS_FRESH.items():
                shape = FRESH_SHAPES[family]
                env = Problem(family, load, phases, 4, shape=shape)
                prior = Problem(family, BASE_LOAD[family], phases, 4, shape=shape)
                for warm, seed in STARTS["fresh"]:
                    layout, _ = prior.initial(warm, seed)
                    start = env.state(layout)
                    for iterations in ITERATIONS:
                        best, used, seconds = evaluate(env, start, iterations)
                        assert used <= BUDGET and best["layout"].sum()==layout.sum()
                        rows.append(dict(family=family, case=case, material=material, warm=warm,
                                         iterations=iterations, budget=BUDGET, used=used, seconds=seconds,
                                         initial=start["cf"], final=best["cf"],
                                         gain=1-best["cf"]/start["cf"]))
                print(family, case, material, "done", len(rows), flush=True)
    save_rows(Path("results")/"credit_control_pcg.csv", rows)


if __name__ == "__main__":
    main()

