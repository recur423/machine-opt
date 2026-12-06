"""Recompute BT09 terminal and most restrictive frozen online layouts on an eightfold mesh."""
from time import perf_counter

import pandas as pd

from buckling_binary_rl_features import Model
from buckling_binary_rl_policy import REF, path


def check():
    tag = "binary_search_rl_BT09_online_guard"
    raw = pd.read_csv(path(tag + "_path"))
    criteria = (("min_buckling", "buckling", "idxmin"),
                ("max_axial", "axial", "idxmax"),
                ("max_lateral", "lateral", "idxmax"))
    selected = []
    for policy, part in raw[raw.step.gt(0)].groupby("policy"):
        for label, field, choose in criteria:
            row = raw.loc[getattr(part[field], choose)()]
            selected.append((policy, label, row, "installed"))
        selected.append((policy, "endpoint", part.loc[part.step.idxmax()], "installed"))

    wide = pd.read_csv(path("binary_search_rl_wide_reference_path_4x"))
    failure = wide[(wide.case == "BT09") & ~wide.passed].sort_values("step").iloc[0]
    selected.append(("wide_mechanics", "first_failure_4x", failure, "added"))

    engine = Model("BT09", REF, raw.target.iloc[0] if "target" in raw else failure.target, 8)
    reports = []
    for policy, label, row, installed in selected:
        state = (int(row.removed), int(row[installed]))
        before = perf_counter()
        physical = engine.measure(state, full=state not in engine.visited)
        assert physical["force"] < 1.e-7 and physical["eigen"] < 1.e-6
        reports.append(dict(case="BT09", target=failure.target, policy=policy, selection=label,
                            step=int(row.step), removed=state[0], installed=state[1],
                            axial_4x=row.axial, lateral_4x=row.lateral, buckling_4x=row.buckling, passed_4x=bool(row.passed),
                            axial_8x=physical["axial"], lateral_8x=physical["lateral"], buckling_8x=physical["buckling"],
                            passed_8x=physical["passed"], force_8x=physical["force"], eigen_8x=physical["eigen"],
                            seconds=perf_counter()-before))
        pd.DataFrame(reports).to_csv(path(tag + "_8x"), index=False)
        print(policy, label, int(row.step), f"{physical['buckling']:.7f}", physical["passed"], flush=True)


if __name__ == "__main__":
    check()
