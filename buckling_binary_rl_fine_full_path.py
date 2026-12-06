"""Verify the frozen fitted-Q path on the eightfold mesh with restartable per-step output."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

import buckling_q4

from buckling_binary_rl_features import Model
from buckling_binary_rl_policy import REF, path


TAG = "binary_search_rl_BT09_online_guard"
ENGINE = None


def initialize(target):
    global ENGINE
    buckling_q4.splu = partial(splu, permc_spec="MMD_AT_PLUS_A")
    ENGINE = Model("BT09", REF, target, 8)


def solve(state):
    started = perf_counter()
    values = ENGINE.measure(state, full=True)
    assert values["force"] < 1.e-7 and values["eigen"] < 1.e-6
    return values, perf_counter() - started


def verify(frozen):
    stem = "binary_search_rl_BT09_frozen_q12" if frozen else TAG
    preliminary = pd.read_csv(path(stem + "_8x")).rename(columns={"added": "installed"})
    expected = 3 if frozen else 9
    if len(preliminary) != expected:
        raise ValueError("Complete the planned eightfold audit before the full path.")
    target = preliminary.target.unique().item()
    if frozen:
        coarse = pd.read_csv(path("binary_search_rl_paths_1x"))
        rows = coarse[(coarse.case == "BT09") & (coarse.quota == 12) & (coarse.method == "fitted_q")]
        measured = pd.read_csv(path("binary_search_rl_checkpoint_4x_BT09"))
        raw = rows.merge(measured, on=["case", "target", "removed", "added"], validate="many_to_one")
        raw = raw.rename(columns={"added": "installed", "method": "policy"})
    else:
        raw = pd.read_csv(path(TAG + "_path"))
        raw = raw[raw.policy.eq("fitted_q")]
    raw = raw.sort_values("buckling")
    prior = {(int(row.removed), int(row.installed)):
             dict(axial=row.axial_8x, lateral=row.lateral_8x, buckling=row.buckling_8x,
                  passed=bool(row.passed_8x), force=row.force_8x, eigen=row.eigen_8x)
             for row in preliminary.itertuples()}
    out = path(stem + ("_path_8x" if frozen else "_fitted_q_path_8x"))
    checked = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {int(row["step"]) for row in checked}
    assert len(done) == len(checked)
    draft = out.with_suffix(".csv.tmp")

    def record(row, state, values, seconds, reused):
        checked.append(dict(case=row.case, target=target, policy=row.policy, step=int(row.step),
                            removed=state[0], installed=state[1], axial_4x=row.axial,
                            lateral_4x=row.lateral, buckling_4x=row.buckling, from_audit=reused,
                            seconds=seconds, **values))
        table = pd.DataFrame(checked).sort_values("step")
        table.to_csv(draft, index=False)
        draft.replace(out)
        if len(checked) % 8 == 0 or not values["passed"]:
            print("eightfold path",len(checked),"/",len(raw),table.buckling.min(),
                  int((~table.passed).sum()),flush=True)

    with ProcessPoolExecutor(max_workers=1, initializer=initialize, initargs=(target,)) as pool:
        reference_state = next(iter(prior))
        reference_values, _ = pool.submit(solve, reference_state).result()
        np.testing.assert_allclose([reference_values[k] for k in ("axial", "lateral", "buckling")],
                                   [prior[reference_state][k] for k in ("axial", "lateral", "buckling")],
                                   rtol=2.e-8, atol=1.e-10)
        submitted = {}
        for row in raw.itertuples():
            if int(row.step) in done:
                continue
            state = (int(row.removed), int(row.installed))
            if state in prior:
                record(row, state, prior[state], 0., True)
            else:
                submitted[pool.submit(solve, state)] = (row, state)
        for future in as_completed(submitted):
            row, state = submitted[future]
            values, seconds = future.result()
            record(row, state, values, seconds, False)
    assert len(checked) == 49 and {row["step"] for row in checked} == set(range(49))
    table = pd.DataFrame(checked).sort_values("step")
    print(table[["step","axial","lateral","buckling","passed"]].agg(
          {"step":"max","axial":"max","lateral":"max","buckling":"min","passed":"all"}).to_string(),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-q12", action="store_true")
    verify(parser.parse_args().frozen_q12)
