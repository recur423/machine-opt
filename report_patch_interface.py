"""Compare one- and two-step material choices on the measured interface paths."""
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import save_rows
from strain_exchange import ID


KEY = [*ID, "scenario"]
OBJECTIVES = {
    "strain": ["r_a", "r_b"],
    "tension": ["tension_ratio_a", "tension_ratio_b"],
    "joint": ["r_a", "r_b", "tension_ratio_a", "tension_ratio_b"],
}
TOL = 1e-8


def risk(d, objective):
    return d[OBJECTIVES[objective]].max(axis=1)


def compliance(d):
    return d[["g_a", "g_b"]].max(axis=1)


def select(d, objective, cap):
    r = risk(d, objective)
    v = r > cap + TOL
    return d.assign(violates=v, excess=(r - cap).clip(lower=0)*v, g=compliance(d)).sort_values(
        ["violates", "excess", "g", "first", "second"]
    ).iloc[0]


def read_pilot(path, division):
    source = pd.read_csv(path/f"patch_interface_{division}x_Shore70_balanced.csv")
    assert not source.duplicated([*KEY, "first", "second"]).any()
    assert source.groupby(KEY + ["first"]).second.min().eq(0).all()
    assert source.groupby(KEY).hard_cells.nunique().eq(1).all()
    assert source.groupby(KEY).tail_faces.nunique().eq(1).all()
    return source


def main():
    base = Path("results")
    fine = read_pilot(base, 4)
    records, checks = [], []
    for division in (1, 2, 4):
        source = fine if division == 4 else read_pilot(base, division)
        paired = fine.merge(source, on=[*KEY, "first", "second"], suffixes=("_4x", "_source"),
                            validate="one_to_one")
        assert len(paired) == len(source) == len(fine)
        for key, group in source.groupby(KEY, sort=False):
            truth = fine.set_index(KEY).loc[[key]].reset_index()
            assert len(group) == len(truth)
            lookup = truth.set_index(["first", "second"])
            for cap in (1., 1.02, 1.05):
                for goal in OBJECTIVES:
                    greedy_first = select(group[group.second.eq(0)], goal, cap)
                    step = select(group[group["first"].eq(greedy_first["first"])], goal, cap)
                    plan = select(group, goal, cap)
                    for policy, choice in (("one_step", step), ("two_step", plan)):
                        a, b = int(choice["first"]), int(choice.second)
                        realized = lookup.loc[[(a, b)]]
                        tr = float(risk(realized, goal).iloc[0])
                        records.append(dict(zip(KEY, key), source_division=division, cap=cap,
                                            objective=goal, policy=policy, first=a, second=b,
                                            g=float(compliance(realized).iloc[0]), risk=tr,
                                            feasible=tr<=cap+TOL,
                                            strain=float(risk(realized,"strain").iloc[0]),
                                            tension=float(risk(realized,"tension").iloc[0])))
                    state = truth[truth["first"].gt(0) | truth.second.gt(0)]
                    sr, tn = risk(state,"strain"), risk(state,"tension")
                    group_source = group.set_index(["first","second"]).loc[
                        pd.MultiIndex.from_frame(state[["first","second"]])
                    ]
                    rs = risk(group_source,goal).to_numpy()
                    rf = risk(state,goal).to_numpy()
                    checks.append(dict(zip(KEY,key),source_division=division,cap=cap,objective=goal,
                                       n=len(state),only_strain= int(((sr>cap+TOL) & (tn<=cap+TOL)).sum()),
                                       only_tension=int(((tn>cap+TOL) & (sr<=cap+TOL)).sum()),
                                       both=int(((tn>cap+TOL) & (sr>cap+TOL)).sum()),
                                       mae_ratio=float(np.abs(rs-rf).mean()),
                                       false_safe=int(((rs<=cap+TOL)&(rf>cap+TOL)).sum()),
                                       false_unsafe=int(((rs>cap+TOL)&(rf<=cap+TOL)).sum())))
    save_rows(base/"patch_interface_path_decisions.csv", records)
    save_rows(base/"patch_interface_path_agreement.csv", checks)
    s = pd.DataFrame(records)
    for cap in (1., 1.02, 1.05):
        summary = s[s.cap.eq(cap)].groupby(["objective", "source_division", "policy"])[["g","feasible"]]
        print("cap",cap)
        print(summary.agg({"g":"mean","feasible":"sum"}).round(5).to_string())
    audit=pd.DataFrame(checks)
    print(audit[audit.cap.eq(1.)].groupby(["source_division","objective"])[
        ["n","only_strain","only_tension","both","false_safe","false_unsafe"]
    ].sum().to_string())


if __name__ == "__main__":
    main()

