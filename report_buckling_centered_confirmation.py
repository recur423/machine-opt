"""Frozen candidate paths and mesh checks for the H/J confirmation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_budget_policy import KEY, WIDTHS, geometry, reduced_table, route, train
from buckling_centered_confirmation import TEST, stratum
from buckling_recourse_cohort import GROUPS, file
from buckling_recourse_cohort_policy import rows
from buckling_recourse_postreveal import templates
from buckling_single_rail import ZERO, children, decode, encode, level, states
from buckling_single_rail_adaptive import FIRST
from buckling_single_rail_policy import CAPS, EPS, best, merit, utility
from report_buckling_budget_regret import diagnose


ROOT = Path("results")
PREFIX = "buckling_centered_test"
SITE = ["case", "scenario", "state"]
OUTPUT = ("q_centered", "one_centered", "q_absolute", "physical", "projection", "greedy_all", "templates")


def path(name):
    return ROOT / f"{PREFIX}_{name}.csv"


def freeze():
    training = [geometry(ROOT, c, b, True) for c, b in GROUPS.values() if c.split == "train"]
    assert {c.problem.case.length for c in training}.isdisjoint(c.length for c, b in TEST.values())
    absolute = train(training)
    centered = train(training, centered=True)
    matched = {
        "one_absolute": ("one_probe", absolute),
        "q_absolute": ("q_probe", absolute),
        "one_centered": ("one_probe", centered),
        "q_centered": ("q_probe", centered),
        "physical": ("physical", None),
        "projection": ("projection", None),
    }
    paths, counts = [], []
    for name, (c, b) in TEST.items():
        bank = geometry(ROOT, c, b)
        for low in bank.problem.coarse:
            assert set(low) == set(states())
            assert len({r.hard_cells for r in low.values()}) == 1
            assert all(r.mode1 > 0 and r.mode2 >= r.mode1 for r in low.values())
            assert low[ZERO].critical_ratio == low[ZERO].compliance_ratio == 1
        first = FIRST[int(bank.problem.modal().argmax())]
        projected = reduced_table(c, b)
        for scenario in (0, 1):
            for cap in CAPS:
                runs = {(m, width): route(bank, scenario, first, cap, width, method, model, projected)
                        for m, (method, model) in matched.items() for width in WIDTHS}
                runs["greedy_all", 0] = route(bank, scenario, first, cap, 0, "greedy_all", None, None)
                runs["templates", 0] = templates(first), set()
                for (method, width), (visited, queries) in runs.items():
                    key = dict(case=name, scenario=scenario, cap=cap, policy=method, width=width)
                    paths.extend(dict(key, state=encode(state), stage=level(state)) for state in [ZERO, *visited])
                    counts.append(dict(key, coarse_queries=len(queries),
                                       queried_states=" ".join(map(encode, sorted(queries)))))
        print("frozen", name, flush=True)
    plans = pd.DataFrame(paths)
    budgets = pd.DataFrame(counts)
    selection = plans[SITE].drop_duplicates()
    assert len(budgets) == 1344 and not budgets.duplicated(KEY).any()
    assert plans.groupby(KEY).state.nunique().eq(4).all()
    plans.to_csv(path("paths"), index=False)
    budgets.to_csv(path("queries"), index=False)
    selection.to_csv(path("4x_selection"), index=False)
    print("4x layout rows", len(selection), flush=True)


def check_four():
    plans = pd.read_csv(path("paths"))
    budgets = pd.read_csv(path("queries"))
    fine = {(name, j): rows(file(ROOT, name, 4, j, "_centered_test"))
            for name in TEST for j in (0, 1)}
    output = []
    for (name, j, cap, policy, width), sub in plans.groupby(KEY):
        truth = fine[name, j]
        pool = list(map(decode, sub.state))
        chosen = best(truth, pool, cap)
        r = truth[chosen]
        assert r.compliance_ratio <= cap + EPS
        output.append(dict(case=name, scenario=j, cap=cap, policy=policy, width=width,
                           stratum=stratum(name), state=encode(chosen), gain_4x=utility(r, cap),
                           compliance_ratio_4x=r.compliance_ratio, mode1_4x=r.mode1,
                           mode1_upper_share_4x=r.mode1_upper_share,
                           eligible_4x=sum(truth[s].compliance_ratio <= cap + EPS for s in pool if s != ZERO)))
    table = pd.DataFrame(output).merge(budgets, on=KEY, validate="one_to_one")
    assert len(table) == 1344
    table.to_csv(path("4x"), index=False)
    primary = table[table.cap.eq(1.10) & table.width.isin((0, 3)) & table.policy.isin(OUTPUT)]
    assert len(primary) == 224
    primary.to_csv(path("8x_manifest"), index=False)
    baseline = primary[SITE].drop_duplicates().assign(state=encode(ZERO))
    selection = pd.concat([primary[SITE], baseline]).drop_duplicates()
    selection.to_csv(path("8x_selection"), index=False)
    print(table.groupby(["stratum", "cap", "policy", "width"]).gain_4x.mean().mul(100).round(3).to_string())
    print("8x layout rows", len(selection), flush=True)


def check_eight():
    table = pd.read_csv(path("8x_manifest"))
    fine = {(name, j): rows(file(ROOT, name, 8, j, "_centered_test"))
            for name in TEST for j in (0, 1)}
    audit = []
    for r in table.itertuples(index=False):
        checked = fine[r.case, r.scenario][decode(r.state)]
        audit.append(dict(case=r.case, scenario=r.scenario, cap=r.cap, policy=r.policy, width=r.width,
                          gain_8x=utility(checked, r.cap), compliance_ratio_8x=checked.compliance_ratio,
                          mode1_8x=checked.mode1, mode1_upper_share_8x=checked.mode1_upper_share,
                          feasible_8x=checked.compliance_ratio <= r.cap + EPS))
    combined = table.merge(pd.DataFrame(audit), on=KEY, validate="one_to_one")
    assert len(combined) == 224
    combined.to_csv(path("8x"), index=False)
    print(combined.groupby(["stratum", "policy"])[["gain_4x", "gain_8x", "feasible_8x"]].mean().round(6).to_string())


def contrasts():
    rng = np.random.default_rng(1048)
    output = []
    comparisons = [
        ("q_centered", "one_centered"),
        ("q_centered", "q_absolute"),
        ("q_centered", "physical"),
        ("q_centered", "projection"),
        ("q_centered", "greedy_all"),
        ("q_centered", "templates"),
        ("q_absolute", "one_absolute"),
    ]
    for division in (4, 8):
        metric = f"gain_{division}x"
        data = pd.read_csv(path(f"{division}x"))
        for (group, cap), subset in data.groupby(["stratum", "cap"]):
            table = subset.pivot_table(index="case", columns=["policy", "width"], values=metric)
            for w in WIDTHS:
                for left, right in comparisons:
                    a = (left, w)
                    b = (right, 0 if right in ("greedy_all", "templates") else w)
                    if a not in table or b not in table:
                        continue
                    delta = (table[a] - table[b]).to_numpy() * 100
                    assert len(delta) == 8
                    simulated = rng.choice(delta, (20000, len(delta))).mean(axis=1)
                    lo, hi = np.quantile(simulated, [.025, .975])
                    output.append(dict(division=division, stratum=group, cap=cap, width=w, left=left, right=right,
                                       difference_pp=delta.mean(), low_pp=lo, high_pp=hi,
                                       wins=int((delta > 1e-7).sum()), losses=int((delta < -1e-7).sum()),
                                       ties=int((abs(delta) <= 1e-7).sum())))
    result = pd.DataFrame(output)
    result.to_csv(path("contrasts"), index=False)
    print(result[result.left.eq("q_centered") & result.right.eq("one_centered")].round(4).to_string(index=False))


def perfect_information(paths, bank):
    output = []
    firsts = paths[paths.stage.eq(1)][SITE].drop_duplicates()
    assert len(firsts) == 32
    for case, scenario, encoded in firsts.itertuples(index=False, name=None):
        truth = bank[case, scenario]
        first = decode(encoded)
        for cap in CAPS:
            instant = first
            route = [ZERO, first]
            for _ in range(2):
                instant = max(children(instant), key=lambda s: merit(truth[s], cap))
                route.append(instant)
            greedy = best(truth, route, cap)
            optimal = best(truth, list(truth), cap)
            greedy_gain = utility(truth[greedy], cap)
            optimal_gain = utility(truth[optimal], cap)
            assert optimal_gain >= greedy_gain
            alternatives = [s for s in children(first)
                            if level(optimal) < 2 or all(not x or x == y for x, y in zip(s, optimal))]
            output.append(dict(case=case, scenario=scenario, stratum=stratum(case), cap=cap,
                               greedy_state=encode(greedy), optimal_state=encode(optimal),
                               greedy_gain=greedy_gain, optimal_gain=optimal_gain,
                               potential=optimal_gain-greedy_gain,
                               greedy_second=encode(route[2]), greedy_last=encode(route[3]),
                               optimal_second=" ".join(map(encode, alternatives)) if level(optimal) > 1 else ""))
    return pd.DataFrame(output)


def branch_diagnostics():
    plans = pd.read_csv(path("paths"))
    budgets = pd.read_csv(path("queries"))
    bank = {(name, j): rows(file(ROOT, name, 2, j, "_centered_test"))
            for name in TEST for j in (0, 1)}
    for truth in bank.values():
        assert len(truth) == 52
    audit = diagnose(plans, budgets, bank)
    audit["stratum"] = audit.case.map(stratum)
    audit.to_csv(path("2x_regret"), index=False)
    perfect = perfect_information(plans, bank)
    assert len(perfect) == 96
    perfect.to_csv(path("2x_perfect_information"), index=False)
    print(perfect.groupby(["stratum", "cap"])[["greedy_gain", "optimal_gain", "potential"]]
          .mean().mul(100).round(3).to_string())

    target = audit[audit.cap.eq(1.10) & audit.width.eq(3)]
    cols = ["oracle", "observed", "shortlist_loss", "ranking_loss", "last_step_loss"]
    print(target.groupby(["stratum", "policy"])[cols].mean().mul(100).round(3).to_string())


def witness():
    manifest = pd.read_csv(ROOT / "buckling_centered_witness_manifest.csv")
    coherent = manifest[SITE].drop_duplicates()
    response = []
    for (name, scenario), group in coherent.groupby(["case", "scenario"]):
        for division in (1, 2, 8):
            tag = {1: "", 2: "_centered_test", 8: "_centered_witness"}[division]
            data = pd.read_csv(file(ROOT, name, division, scenario, tag))
            subset = group.merge(data, on=SITE, validate="one_to_one")
            assert len(subset) == len(group)
            response.append(subset)
    raw = pd.concat(response, ignore_index=True)
    report = manifest.merge(raw, on=SITE, validate="many_to_many")
    assert len(report) == 3 * len(manifest)
    report["feasible"] = report.compliance_ratio.le(report.cap + EPS)
    report["gain"] = (report.critical_ratio - 1).clip(lower=0).where(report.feasible, 0)
    report.to_csv(ROOT / "buckling_centered_witness_responses.csv", index=False)
    cols = ["case", "scenario", "cap", "role", "state", "division", "gain", "critical_ratio",
            "compliance_ratio", "mode1_upper_share", "spanning_arms"]
    print(report[report.division.eq(8)][cols].round(5).to_string(index=False))


def verify():
    counts = {}
    for division in (1, 2, 4, 8):
        pieces = [
            pd.read_csv(file(ROOT, name, division, scenario, "" if division == 1 else "_centered_test"))
            for name in TEST for scenario in (0, 1)
        ]
        raw = pd.concat(pieces, ignore_index=True)
        assert not raw.duplicated(SITE).any()
        assert raw.groupby("case").hard_cells.nunique().eq(1).all()
        assert raw.force_residual.lt(1e-6).all() and raw.eigen_residual.lt(1e-6).all()
        assert raw.mode1_upper_share.between(0., 1.).all()
        assert raw.mode2_upper_share.between(0., 1.).all()
        if division == 1:
            assert raw.groupby(["case", "scenario"]).size().eq(233).all()
        else:
            selected = pd.read_csv(path(f"{division}x_selection"))
            check = raw[SITE].merge(selected, on=SITE, how="outer", indicator=True, validate="one_to_one")
            assert check["_merge"].eq("both").all()
        counts[division] = len(raw)
        print(division, len(raw), raw.force_residual.max(), raw.eigen_residual.max())
    assert counts[1] == 7456 and counts[2] == 1664


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "four", "eight", "contrasts", "branch", "witness", "verify"])
    args = parser.parse_args()
    {"freeze": freeze, "four": check_four, "eight": check_eight, "contrasts": contrasts,
     "branch": branch_diagnostics, "witness": witness, "verify": verify}[args.stage]()

