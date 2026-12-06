"""Test a fitted Bellman continuation residual on identical measured candidates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_bellman_cohort import TEST
from buckling_budget_policy import geometry, route, with_measurements
from buckling_centered_confirmation import TEST as PREVIOUS
from buckling_recourse_cohort import GROUPS, file
from buckling_recourse_cohort_policy import rows
from buckling_recourse_postreveal import features
from buckling_single_rail import ZERO, children, decode, encode, level
from buckling_single_rail_adaptive import FIRST
from buckling_single_rail_policy import CAPS, EPS, best, merit, utility


ROOT = Path("results")
POLICIES = ("coarse", "local", "fixed_bellman", "selected_bellman")
KEY = ["case", "scenario", "cap", "width", "policy"]
SITE = ["case", "scenario", "state"]
WEIGHTS = (0., .125, .25, .50, 1.)
PRIMARY_CAP = 1.05
PRIMARY_WIDTH = 3
EPSILON = 1e-10


def path(name):
    return ROOT / f"buckling_bellman_{name}.csv"


def group(name):
    return name[:-1] if name.startswith("K") else name


def data_for_training(bank):
    result = {key: [] for key in ("first", "future", "measured", "local", "delayed", "last", "terminal")}
    for j, truth in enumerate(bank.problem.truth):
        low = bank.problem.coarse[j]
        for cap in CAPS:
            for state in truth:
                depth = level(state)
                if depth not in (1, 2):
                    continue
                actions = list(children(state))
                x = features(bank, j, state, actions, cap)
                present = np.asarray([utility(truth[action], cap) for action in actions])
                if depth == 2:
                    result["last"].extend(x)
                    result["terminal"].extend(present - present.mean())
                    continue
                long = np.asarray([
                    max([present[i], *(utility(truth[t], cap) for t in children(action))])
                    for i, action in enumerate(actions)
                ])
                coarse = np.asarray([utility(low[action], cap) for action in actions])
                result["first"].extend(x)
                result["future"].extend(long - long.mean())
                result["measured"].extend(with_measurements(x, low, actions))
                result["local"].extend(present - coarse)
                result["delayed"].extend(long - present)
    return {key: np.asarray(values) for key, values in result.items()}


def fit(blocks):
    data = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
    models = {}
    targets = {"future": "first", "terminal": "last", "local": "measured", "delayed": "measured"}
    for response, predictors in targets.items():
        regressor = ExtraTreesRegressor(n_estimators=100, max_depth=10, min_samples_leaf=8,
                                        n_jobs=2, random_state=510)
        models[response] = regressor.fit(data[predictors], data[response])
        models[response].n_jobs = 1
    return models


def rank(bank, j, state, cap, width, model):
    actions = list(children(state))
    x = np.asarray(features(bank, j, state, actions, cap))
    order = np.argsort(-model.predict(x), kind="stable")[:width]
    return [actions[i] for i in order], x[order]


def candidates(bank, scenario, first, cap, width, models):
    coarse = bank.problem.coarse[scenario]
    actions, raw = rank(bank, scenario, first, cap, width, models["future"])
    x = with_measurements(raw, coarse, actions)
    baseline = np.asarray([utility(coarse[action], cap) for action in actions])
    immediate = baseline + models["local"].predict(x)
    delayed = models["delayed"].predict(x)
    return actions, baseline, immediate, delayed


def follow(bank, scenario, second, cap, width, model):
    ends, _ = rank(bank, scenario, second, cap, width, model)
    coarse = bank.problem.coarse[scenario]
    return max(ends, key=lambda a: merit(coarse[a], cap)), ends


def choose(available, coarse, cap, weight):
    actions, _, present, delayed = available
    if weight is None:
        return max(range(len(actions)), key=lambda i: merit(coarse[actions[i]], cap))
    scores = present + weight * delayed
    return max(range(len(actions)), key=lambda i: (scores[i], merit(coarse[actions[i]], cap)))


def tuned_weight(training, data):
    lengths = [b.problem.case.length for b in training]
    output = []
    for held in sorted(set(lengths)):
        models = fit([block for length, block in zip(lengths, data) if length != held])
        for sample in (s for s in training if s.problem.case.length == held):
            first = FIRST[int(sample.problem.modal().argmax())]
            for j in (0, 1):
                cap = PRIMARY_CAP
                coarse, truth = sample.problem.coarse[j], sample.problem.truth[j]
                available = candidates(sample, j, first, cap, PRIMARY_WIDTH, models)
                actions, _, _, _ = available
                for weight in (None, *WEIGHTS):
                    second = actions[choose(available, coarse, cap, weight)]
                    last, _ = follow(sample, j, second, cap, PRIMARY_WIDTH, models["terminal"])
                    retained = best(truth, [ZERO, first, second, last], cap)
                    output.append(dict(case=sample.problem.case.name, length=held, scenario=j,
                                       weight="coarse" if weight is None else str(weight),
                                       gain_2x=utility(truth[retained], cap), second=encode(second),
                                       retained=encode(retained)))
        print("training fold", held, flush=True)
    audit = pd.DataFrame(output)
    assert len(audit) == 144
    means = audit.groupby("weight").gain_2x.mean()
    optimum = means[[str(w) for w in WEIGHTS]].max()
    weight = next(w for w in WEIGHTS if means[str(w)] >= optimum - EPSILON)
    audit["selected"] = audit.weight.eq(str(weight))
    audit.to_csv(path("training_cv"), index=False)
    print(means.mul(100).round(4).to_string(), "selected", weight, flush=True)
    return weight


def primary_configuration(cap, width):
    return cap == PRIMARY_CAP and width == PRIMARY_WIDTH


def freeze():
    training = [geometry(ROOT, c, b, True) for c, b in GROUPS.values() if c.split == "train"]
    arrays = [data_for_training(bank) for bank in training]
    assert sum(len(a["future"]) + len(a["terminal"]) for a in arrays) == 43200
    weight = tuned_weight(training, arrays)
    models = fit(arrays)
    traces, probe_log, ranking = [], [], []
    for name, (c, b) in {**PREVIOUS, **TEST}.items():
        bank = geometry(ROOT, c, b)
        first = FIRST[int(bank.problem.modal().argmax())]
        cohort = "fresh" if name in TEST else "previous"
        for j in (0, 1):
            coarse = bank.problem.coarse[j]
            for cap in CAPS:
                for width in (2, 3):
                    available = candidates(bank, j, first, cap, width, models)
                    actions, immediate_coarse, immediate, delayed = available
                    protocol = dict(case=name, group=group(name), material=c.tag, cohort=cohort,
                                    scenario=j, cap=cap, width=width)
                    choices = dict(zip(POLICIES, (None, 0., 1., weight)))
                    for policy, increment in choices.items():
                        index = choose(available, coarse, cap, increment)
                        second = actions[index]
                        last, checked = follow(bank, j, second, cap, width, models["terminal"])
                        queried = {first, *actions, *checked}
                        assert len(queried) == 1 + 2 * width
                        trial = dict(protocol, policy=policy)
                        traces.extend(dict(trial, state=encode(s), stage=level(s))
                                      for s in (ZERO, first, second, last))
                        probe_log.append(dict(trial, coarse_queries=len(queried),
                                              shared_candidates=" ".join(map(encode, actions)),
                                              queried_states=" ".join(map(encode, sorted(queried)))))
                        for i, candidate in enumerate(actions):
                            ranking.append(dict(trial, candidate=encode(candidate),
                                                coarse_gain=immediate_coarse[i], learned_immediate=immediate[i],
                                                learned_delayed=delayed[i], chosen=(i == index),
                                                weight=increment))
                    for control in ("physical", "greedy_all"):
                        if control == "greedy_all" and not primary_configuration(cap, width):
                            continue
                        visited, query = route(bank, j, first, cap, width, control, None, None)
                        trial = dict(protocol, policy=control)
                        traces.extend(dict(trial, state=encode(s), stage=level(s)) for s in [ZERO, *visited])
                        probe_log.append(dict(trial, coarse_queries=len(query),
                                              shared_candidates="",
                                              queried_states=" ".join(map(encode, sorted(query)))))
        print("frozen", name, flush=True)
    plans, counts, ranks = map(pd.DataFrame, (traces, probe_log, ranking))
    assert not counts.duplicated(KEY).any() and len(plans) == 4 * len(counts)
    assert plans.groupby(KEY).state.nunique().eq(4).all()
    assert counts[counts.policy.isin(POLICIES)].groupby(KEY[:-1]).shared_candidates.nunique().eq(1).all()
    plans.to_csv(path("paths"), index=False)
    counts.to_csv(path("queries"), index=False)
    ranks.to_csv(path("candidate_scores"), index=False)
    selected = plans[SITE].drop_duplicates()
    selected[selected.case.isin(TEST)].to_csv(path("4x_selection"), index=False)
    print("fresh finer layouts", selected.case.isin(TEST).sum(), flush=True)


def branches():
    data = []
    for name, (case, other) in TEST.items():
        problem = geometry(ROOT, case, other).problem
        first = FIRST[int(problem.modal().argmax())]
        for j in (0, 1):
            data.extend(dict(case=name, scenario=j, state=encode(s))
                        for s in (ZERO, *problem.descendants[first]))
    table = pd.DataFrame(data)
    assert len(table) == 1664 and not table.duplicated().any()
    table.to_csv(path("2x_selection"), index=False)
    print("intermediate mesh layouts", len(table), flush=True)


def crossover_selection():
    native = pd.read_csv(path("2x_selection"))
    first = native[native.state.str.fullmatch(r"s0*[12]0*")].drop(columns="scenario").drop_duplicates()
    by_case = dict(first.itertuples(index=False, name=None))
    extra = []
    for name, (case, other) in TEST.items():
        partner = name[:-1] + ("b" if name.endswith("a") else "a")
        its_first = by_case[name]
        opposite_first = by_case[partner]
        if its_first == opposite_first:
            continue
        bank = geometry(ROOT, case, other).problem
        elsewhere = set(bank.descendants[decode(opposite_first)])
        outgoing = set(bank.descendants[decode(its_first)])
        for scenario in (0, 1):
            extra.extend(dict(case=name, scenario=scenario, state=encode(z))
                         for z in sorted({ZERO, *(elsewhere - outgoing)}))
    table = pd.DataFrame(extra)
    table.to_csv(path("cross_selection"), index=False)
    print("crossover layouts", len(table), flush=True)


def crossover():
    native = pd.read_csv(path("2x_selection"))
    full_paths = pd.read_csv(path("cross_selection"))
    first = native[native.state.str.fullmatch(r"s0*[12]0*")].drop(columns="scenario").drop_duplicates()
    by_case = dict(first.itertuples(index=False, name=None))
    outputs = []
    for name, (case, other) in TEST.items():
        bank = geometry(ROOT, case, other).problem
        partner = name[:-1] + ("b" if name.endswith("a") else "a")
        applied = {by_case[name], by_case[partner]}
        for j in (0, 1):
            truth = rows(file(ROOT, name, 2, j, "_bellman_test"))
            if name in set(full_paths.case):
                new = rows(file(ROOT, name, 2, j, "_bellman_cross"))
                np.testing.assert_allclose([new[ZERO].mode1, new[ZERO].compliance],
                                           [truth[ZERO].mode1, truth[ZERO].compliance], rtol=1e-8)
                truth.update(new)
            for code in sorted(applied):
                start = decode(code)
                alternatives = [ZERO, *bank.descendants[start]]
                assert len(alternatives) == 52 and set(alternatives).issubset(truth)
                for cap in CAPS:
                    second = max(children(start), key=lambda z: merit(truth[z], cap))
                    last = max(children(second), key=lambda z: merit(truth[z], cap))
                    greedy = best(truth, [ZERO, start, second, last], cap)
                    optimum = best(truth, alternatives, cap)
                    g = utility(truth[greedy], cap)
                    o = utility(truth[optimum], cap)
                    assert o >= g
                    outputs.append(dict(case=name, group=group(name), material=case.tag,
                                        scenario=j, first=code, native=(code == by_case[name]), cap=cap,
                                        greedy_state=encode(greedy), optimum_state=encode(optimum),
                                        greedy_gain=g, optimum_gain=o, delayed_gap=o-g))
    table = pd.DataFrame(outputs)
    assert len(table) == 132
    table.to_csv(path("material_crossover"), index=False)
    target = table[table.cap.eq(PRIMARY_CAP)]
    print(target.groupby("material")[["greedy_gain", "optimum_gain", "delayed_gap"]]
          .mean().mul(100).round(4).to_string())
    print(target[target.delayed_gap.gt(.005)].round(6).to_string(index=False))


def evaluate(plans, counts, fine, division):
    output = []
    for key, trial in plans.groupby(KEY):
        name, j, cap, _, _ = key
        truth = fine[name, j]
        states = list(map(decode, trial.sort_values("stage").state))
        assert states[0] == ZERO and list(map(level, states)) == [0, 1, 2, 3]
        retained = best(truth, states, cap)
        r = truth[retained]
        output.append(dict(zip(KEY, key), state=encode(retained), second=encode(states[2]),
                           gain=utility(r, cap), compliance=r.compliance_ratio,
                           critical_ratio=r.critical_ratio, division=division))
    return pd.DataFrame(output).merge(counts, on=KEY, validate="one_to_one")


def run_four():
    plans, counts = pd.read_csv(path("paths")), pd.read_csv(path("queries"))
    primary = plans[plans.cohort.eq("fresh")]
    checked = {(name, j): rows(file(ROOT, name, 4, j, "_bellman_test")) for name in TEST for j in (0, 1)}
    archived = {(name, j): rows(file(ROOT, name, 2, j, "_centered_test")) for name in PREVIOUS for j in (0, 1)}
    branches = {(name, j): rows(file(ROOT, name, 2, j, "_bellman_test")) for name in TEST for j in (0, 1)}
    result = evaluate(primary, counts, checked, 4)
    a = evaluate(plans[plans.cohort.eq("previous")], counts, archived, 2)
    b = evaluate(primary, counts, branches, 2)
    pd.concat([a, b]).to_csv(path("2x"), index=False)
    result.to_csv(path("4x"), index=False)
    target = result[result.cap.eq(PRIMARY_CAP) & result.width.eq(PRIMARY_WIDTH)]
    baseline = target[SITE].drop_duplicates().assign(state=encode(ZERO))
    selection = pd.concat([target[SITE], baseline]).drop_duplicates()
    target.to_csv(path("8x_manifest"), index=False)
    selection.to_csv(path("8x_selection"), index=False)
    print("8x frozen candidates", len(selection), "primary policy records", len(target), flush=True)
    print(target.groupby(["material", "policy"]).gain.mean().mul(100).round(3).to_string())
    diagnose(plans, a, archived)
    diagnose(plans, b, branches)


def diagnose(plans, recorded, fine):
    design = plans[plans.stage.eq(1)][SITE].drop_duplicates()
    after_first = {(n, j): decode(s) for n, j, s in design.itertuples(index=False, name=None)}
    terms = []
    for record in recorded.itertuples(index=False):
        if record.policy not in POLICIES:
            continue
        truth = fine[record.case, record.scenario]
        first = after_first[record.case, record.scenario]
        utility_at = {s: utility(r, record.cap) for s, r in truth.items()}
        baseline = utility_at[first]
        def value(s):
            return max([baseline, utility_at[s], *(utility_at[t] for t in children(s))])
        ours = value(decode(record.second))
        accessible = max(value(decode(a)) for a in record.shared_candidates.split())
        oracle = max(utility_at.values())
        assert oracle + EPSILON >= accessible and accessible + EPSILON >= ours
        row = {key: getattr(record, key) for key in KEY}
        terms.append(dict(row, group=record.group, material=record.material, cohort=record.cohort,
                          hindsight=oracle, shortlist_loss=oracle - accessible,
                          screening_loss=accessible - ours, final_loss=ours - record.gain))
    d = pd.DataFrame(terms)
    assert d[["shortlist_loss", "screening_loss", "final_loss"]].min().min() >= -EPSILON
    d.to_csv(path(f"2x_{d.cohort.iloc[0]}_loss"), index=False)


def eight():
    target = pd.read_csv(path("8x_manifest"))
    tables = {(name, j): rows(file(ROOT, name, 8, j, "_bellman_test")) for name in TEST for j in (0, 1)}
    output = []
    for r in target.itertuples(index=False):
        response = tables[r.case, r.scenario][decode(r.state)]
        fields = {k: getattr(r, k) for k in KEY}
        output.append(dict(fields, gain_8x=utility(response, r.cap),
                           compliance_8x=response.compliance_ratio,
                           feasible_8x=response.compliance_ratio <= r.cap + EPS))
    data = target.merge(pd.DataFrame(output), on=KEY, validate="one_to_one")
    data.to_csv(path("8x"), index=False)
    rng = np.random.default_rng(1502)
    pairings = (("local", "coarse"), ("fixed_bellman", "local"), ("selected_bellman", "local"),
                ("selected_bellman", "physical"), ("fixed_bellman", "physical"))
    records = []
    for mesh, key in ((4, "gain"), (8, "gain_8x")):
        for material in ("both", "Shore95", "Shore70"):
            block = data if material == "both" else data[data.material.eq(material)]
            table = block.pivot_table(index="group", columns="policy", values=key)
            assert len(table) == 8
            for left, right in pairings:
                d = (table[left] - table[right]).to_numpy() * 100
                lo, hi = np.quantile(rng.choice(d, size=(20000, len(d))).mean(axis=1), [.025, .975])
                records.append(dict(mesh=mesh, material=material, left=left, right=right,
                                    difference_pp=d.mean(), low_pp=lo, high_pp=hi,
                                    wins=int((d > 1e-7).sum()), losses=int((d < -1e-7).sum())))
    paired = pd.DataFrame(records)
    paired.to_csv(path("paired"), index=False)
    print(data.groupby(["material", "policy"])[["gain", "gain_8x", "feasible_8x"]].mean().round(6).to_string())
    print(paired[paired.mesh.eq(8)].round(4).to_string(index=False))


def witness():
    target = pd.read_csv(path("material_witness_manifest"))
    selection = pd.read_csv(path("material_witness_selection"))
    raw = pd.concat([pd.read_csv(file(ROOT, name, 8, j, "_bellman_witness"))
                     for name in target.case.unique() for j in (0, 1)], ignore_index=True)
    assert len(raw) == len(selection) == 40
    compared = selection.merge(raw, on=SITE, validate="one_to_one")
    assert len(compared) == len(selection)
    compared["feasible"] = compared.compliance_ratio.le(PRIMARY_CAP + EPS)
    compared["gain_8x"] = (compared.critical_ratio-1).clip(lower=0).where(compared.feasible, 0)
    detail = compared.merge(target[["case", "scenario", "greedy_state", "optimum_state"]],
                            on=["case", "scenario"], validate="many_to_one")
    detail["is_own_greedy"] = detail.state.eq(detail.greedy_state)
    detail["is_own_optimum"] = detail.state.eq(detail.optimum_state)
    detail.to_csv(path("material_witness_responses"), index=False)
    pair = []
    for r in target.itertuples(index=False):
        rows = detail[detail.case.eq(r.case)&detail.scenario.eq(r.scenario)].set_index("state")
        a, b = rows.loc[r.greedy_state], rows.loc[r.optimum_state]
        pair.append(dict(case=r.case, group=r.group, scenario=r.scenario, material=r.material,
                         greedy_state=r.greedy_state, optimum_state=r.optimum_state,
                         greedy_gain=a.gain_8x, optimum_gain=b.gain_8x, difference=b.gain_8x-a.gain_8x,
                         greedy_compliance=a.compliance_ratio, optimum_compliance=b.compliance_ratio,
                         greedy_feasible=a.feasible, optimum_feasible=b.feasible))
    paired = pd.DataFrame(pair)
    paired.to_csv(path("material_witness_8x"), index=False)
    print(paired.round(6).to_string(index=False))


def verify():
    common = (("1x", 1, "", None, list(TEST)),
              ("2x", 2, "_bellman_test", "2x_selection", list(TEST)),
              ("2x cross", 2, "_bellman_cross", "cross_selection",
               sorted(pd.read_csv(path("cross_selection")).case.unique())),
              ("4x", 4, "_bellman_test", "4x_selection", list(TEST)),
              ("8x", 8, "_bellman_test", "8x_selection", list(TEST)),
              ("8x material", 8, "_bellman_witness", "material_witness_selection",
               sorted(pd.read_csv(path("material_witness_selection")).case.unique())))
    for label, division, tag, expected, cases in common:
        raw = pd.concat([pd.read_csv(file(ROOT, n, division, j, tag))
                         for n in cases for j in (0, 1)], ignore_index=True)
        assert not raw.duplicated(SITE).any()
        assert raw.assign(group=raw.case.map(group)).groupby("group").hard_cells.nunique().eq(1).all()
        assert raw.force_residual.lt(1e-7).all() and raw.eigen_residual.lt(1e-6).all()
        if expected:
            check = raw[SITE].merge(pd.read_csv(path(expected)), how="outer", on=SITE,
                                    indicator=True, validate="one_to_one")
            assert check["_merge"].eq("both").all()
        else:
            assert raw.groupby(["case", "scenario"]).size().eq(233).all()
        print(label, len(raw), raw.force_residual.max(), raw.eigen_residual.max(), flush=True)
    q = pd.read_csv(path("queries"))
    screen = q[q.policy.isin(POLICIES)]
    assert screen.groupby(KEY[:-1]).shared_candidates.nunique().eq(1).all()
    assert screen.coarse_queries.eq(1+2*screen.width).all()
    assert q[q.policy.eq("physical")].coarse_queries.eq(1+2*q[q.policy.eq("physical")].width).all()
    assert q[q.policy.eq("greedy_all")].coarse_queries.eq(19).all()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "branch", "four", "eight", "cross_select", "cross", "witness", "verify"))
    args = cli.parse_args()
    {"freeze": freeze, "branch": branches, "four": run_four, "eight": eight,
     "cross_select": crossover_selection, "cross": crossover,
     "witness": witness, "verify": verify}[args.stage]()

