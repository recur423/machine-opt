"""Compare offline value-guided branch allocation at a fixed FEM budget."""
import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_bellman_cohort import TEST as PAIRED_TRAINING
from buckling_bellman_rerank import SITE, rank
from buckling_branch_cohort import TEST
from buckling_budget_policy import geometry, route, structural_order
from buckling_recourse_cohort import GROUPS, file
from buckling_recourse_cohort_policy import rows
from buckling_recourse_postreveal import features, response
from buckling_single_rail import ZERO, children, decode, encode, level
from buckling_single_rail_adaptive import FIRST
from buckling_single_rail_policy import CAPS, EPS, best, merit, utility
from credit_control import MATERIALS_FRESH


ROOT = Path("results")
KEY = ["case", "scenario", "cap", "policy"]
CAP = 1.05
WIDTH = 3
NO_PROBES = (0,) * WIDTH
STRATEGIES = ("q_focused", "q_spread", "one_spread", "one_adaptive", "q_adaptive",
              "physical_focus", "physical_spread", "greedy_all")


def path(tag):
    return ROOT / f"buckling_branch_{tag}.csv"


def tree(x, y, *, depth=10):
    model = ExtraTreesRegressor(n_estimators=100, max_depth=depth, min_samples_leaf=8,
                                n_jobs=2, random_state=510)
    model.fit(x, y)
    model.n_jobs = 1
    return model


def screens(training):
    data = {k: [] for k in ("x_first", "x_last", "one", "q", "last")}
    for bank in training:
        for j, truth in enumerate(bank.problem.truth):
            for cap in CAPS:
                for state in truth:
                    stage = level(state)
                    if stage not in (1, 2):
                        continue
                    actions = list(children(state))
                    x = features(bank, j, state, actions, cap)
                    one = [utility(truth[a], cap) for a in actions]
                    if stage == 2:
                        data["x_last"].extend(x)
                        data["last"].extend(np.asarray(one) - np.mean(one))
                        continue
                    long = [max([u, *(utility(truth[t], cap) for t in children(a))])
                            for a, u in zip(actions, one)]
                    centered = np.c_[one, long]
                    centered -= centered.mean(axis=0)
                    data["x_first"].extend(x)
                    data["one"].extend(centered[:, 0])
                    data["q"].extend(centered[:, 1])
    assert len(data["one"]) + len(data["last"]) == 43200
    return {k: tree(data["x_last" if k == "last" else "x_first"], data[k])
            for k in ("q", "one", "last")}


def add(counts, i):
    return counts[:i] + (counts[i]+1,) + counts[i+1:]


def first_state(bank):
    return FIRST[int(bank.problem.modal().argmax())]


def selected_path(low, first, cap, eligible):
    def objective(pair):
        a, b = (merit(low[s], cap) for s in pair)
        return max(a, b), b
    second, terminal = max(eligible, key=objective)
    return [ZERO, first, second, terminal]


class Menu:
    def __init__(self, bank, scenario, first, cap, models, method):
        self.bank = bank
        self.j = scenario
        self.cap = cap
        self.first = first
        self.low = bank.problem.coarse[scenario]
        c = bank.problem.case
        hard, soft = MATERIALS_FRESH[f"VeroWhite–{c.tag}"]
        self.material = (np.log(hard[0]/soft[0]), soft[1], c.lower_height, c.upper_height)
        self.parents = self.candidates(first, models, method)
        method_at_end = "physical" if method == "physical" else "last"
        ranked = [self.candidates(s, models, method_at_end, limit=8) for s in self.parents]
        self.leaves = [[] for _ in range(WIDTH)]
        assigned = set()
        for _ in range(WIDTH):
            for queue, options in zip(self.leaves, ranked):
                next_layout = next(state for state in options if state not in assigned)
                queue.append(next_layout)
                assigned.add(next_layout)
        self.inputs = np.asarray(features(bank, scenario, first, self.parents, cap))

    def candidates(self, state, models, method, *, limit=WIDTH):
        if method == "physical":
            return structural_order(state, list(children(state)), self.bank, self.j)[:limit]
        return rank(self.bank, self.j, state, self.cap, limit, models[method])[0]

    def eligible(self, counts):
        return [(parent, endpoint) for parent, leaves, used in zip(self.parents, self.leaves, counts)
                for endpoint in leaves[:used]]

    def chosen_path(self, counts):
        return selected_path(self.low, self.first, self.cap, self.eligible(counts))

    def vector(self, counts, selected):
        cap = self.cap
        observed = self.eligible(counts)
        pool = [self.first, *self.parents, *(b for a, b in observed)]
        high = max(utility(self.low[r], cap) for r in pool)
        per_branch = []
        for i, (current, leaves, used) in enumerate(zip(self.parents, self.leaves, counts)):
            visible = leaves[:used]
            current_gain = utility(self.low[current], cap)
            achieved = max([current_gain, *(utility(self.low[x], cap) for x in visible)])
            per_branch.append((used, self.low[current].compliance_ratio, current_gain, achieved))
        parent = self.parents[selected]
        last_known = self.low[self.leaves[selected][counts[selected]-1]] if counts[selected] else self.low[parent]
        predicted = self.leaves[selected][counts[selected]]
        slot = next(k for k, pair in enumerate(zip(parent, predicted)) if pair[0] != pair[1])
        return np.r_[self.inputs[selected], self.material, cap, sum(counts), high,
                     selected, counts[selected], response(self.low[parent]), response(last_known),
                     slot//3, slot%3, predicted[slot], np.asarray(per_branch).ravel()]


def oracle(menu, truth):
    @lru_cache(None)
    def reward(counts):
        retained = best(truth, menu.chosen_path(counts), menu.cap)
        return utility(truth[retained], menu.cap)

    @lru_cache(None)
    def cumulative(counts):
        if sum(counts) == WIDTH:
            return reward(counts)
        return max(cumulative(add(counts, i)) for i in range(WIDTH))

    return reward, cumulative


def allocation_models(train_d, trained_screens, *, shortlist="q"):
    x, immediate, long = [], [], []
    train_k = [(geometry(ROOT, c, b), [rows(file(ROOT, n, 2, j, "_bellman_test")) for j in (0, 1)])
               for n, (c, b) in PAIRED_TRAINING.items()]
    sources = [(b, b.problem.truth) for b in train_d] + train_k
    for bank, truth_by_load in sources:
        first = first_state(bank)
        for j, truth in enumerate(truth_by_load):
            for cap in CAPS:
                menu = Menu(bank, j, first, cap, trained_screens, shortlist)
                reward, cumulative = oracle(menu, truth)
                states = {NO_PROBES}
                for _ in range(WIDTH):
                    onward = set()
                    for counts in sorted(states):
                        options = [add(counts, i) for i in range(WIDTH)]
                        instant = np.asarray([reward(s) for s in options])
                        future = np.asarray([cumulative(s) for s in options])
                        x.extend(menu.vector(counts, i) for i in range(WIDTH))
                        immediate.extend(instant-instant.mean())
                        long.extend(future-future.mean())
                        onward.update(options)
                    states = onward
    assert len(x) == 5040
    print("allocation transitions", len(x), flush=True)
    return {k: tree(x, y, depth=8) for k, y in (("one", immediate), ("q", long))}


def allocation(menu, mode, models):
    if mode == "focused":
        i = max(range(WIDTH), key=lambda k: merit(menu.low[menu.parents[k]], menu.cap))
        return [i] * WIDTH
    if mode == "spread":
        return list(range(WIDTH))
    counts = NO_PROBES
    trajectory = []
    for _ in range(WIDTH):
        x = [menu.vector(counts, i) for i in range(WIDTH)]
        i = int(models[mode].predict(x).argmax())
        trajectory.append(i)
        counts = add(counts, i)
    return trajectory


def freeze():
    d = [geometry(ROOT, c, b, True) for c, b in GROUPS.values() if c.split == "train"]
    s = screens(d)
    models = allocation_models(d, s)
    paths, queries, menus = [], [], []
    for name, (c, b) in TEST.items():
        bank = geometry(ROOT, c, b)
        first = first_state(bank)
        for j in (0, 1):
            for cap in CAPS:
                protocol = dict(case=name, group=name[:-1], material=c.tag, scenario=j, cap=cap)
                options = {k: Menu(bank, j, first, cap, s, k) for k in ("q", "one", "physical")}
                methods = {
                    "q_focused": ("q", "focused"),
                    "q_spread": ("q", "spread"),
                    "one_spread": ("one", "spread"),
                    "one_adaptive": ("q", "one"),
                    "q_adaptive": ("q", "q"),
                    "physical_focus": ("physical", "focused"),
                    "physical_spread": ("physical", "spread"),
                }
                for method, base in options.items():
                    for index, (parent, leaves) in enumerate(zip(base.parents, base.leaves)):
                        for order, leaf in enumerate(leaves):
                            menus.append(dict(protocol, shortlist=method, first=encode(first), branch=index,
                                              parent=encode(parent), order=order, candidate=encode(leaf)))
                for policy, (kind, mode) in methods.items():
                    menu = options[kind]
                    trajectory = allocation(menu, mode, models)
                    counts = NO_PROBES
                    probed = []
                    for i in trajectory:
                        probed.append(menu.leaves[i][counts[i]])
                        counts = add(counts, i)
                    total = len({first, *menu.parents, *probed})
                    assert total == 7
                    visited = menu.chosen_path(counts)
                    trial = dict(protocol, policy=policy)
                    paths.extend(dict(trial, state=encode(t), stage=level(t)) for t in visited)
                    queries.append(dict(trial, coarse_queries=total, scheduled=7, branches=sum(n>0 for n in counts),
                                        allocation=" ".join(map(str, trajectory)),
                                        visits=" ".join(map(encode, probed)),
                                        shortlist=" ".join(map(encode, menu.parents))))
                visited, checked = route(bank, j, first, cap, WIDTH, "greedy_all", None, None)
                reference = dict(protocol, policy="greedy_all")
                paths.extend(dict(reference, state=encode(t), stage=level(t)) for t in [ZERO, *visited])
                queries.append(dict(reference, coarse_queries=len(checked), scheduled=19, branches=1,
                                    allocation="", visits="", shortlist=""))
        print("frozen", name, flush=True)
    plans, counts, guides = map(pd.DataFrame, (paths, queries, menus))
    assert not counts.duplicated(KEY).any()
    assert plans.groupby(KEY).state.nunique().eq(4).all()
    assert set(counts.policy) == set(STRATEGIES)
    assert len(counts) == 768 and len(plans) == 4 * len(counts)
    same = counts[counts.policy.isin(("q_focused", "q_spread", "one_adaptive", "q_adaptive"))]
    assert same.groupby(KEY[:-1]).shortlist.nunique().eq(1).all()
    plans.to_csv(path("paths"), index=False)
    counts.to_csv(path("queries"), index=False)
    guides.to_csv(path("menus"), index=False)
    selected = plans[SITE].drop_duplicates()
    selected.to_csv(path("4x_selection"), index=False)
    print("frozen 4x layouts", len(selected), flush=True)


def add_reference():
    traces, counts = [], []
    method = "physical_sequential"
    for name, (case, other) in TEST.items():
        bank = geometry(ROOT, case, other)
        first = first_state(bank)
        for scenario in (0, 1):
            for cap in CAPS:
                visited, checked = route(bank, scenario, first, cap, WIDTH, "physical", None, None)
                protocol = dict(case=name, group=name[:-1], material=case.tag,
                                scenario=scenario, cap=cap, policy=method)
                traces.extend(dict(protocol, state=encode(z), stage=level(z)) for z in [ZERO, *visited])
                counts.append(dict(protocol, coarse_queries=len(checked), scheduled=7, branches=1,
                                   allocation="", visits="", shortlist=""))
    old_paths = pd.read_csv(path("paths"))
    old_costs = pd.read_csv(path("queries"))
    plans = pd.concat([old_paths[~old_paths.policy.eq(method)], pd.DataFrame(traces)], ignore_index=True)
    audit = pd.concat([old_costs[~old_costs.policy.eq(method)], pd.DataFrame(counts)], ignore_index=True)
    assert not audit.duplicated(KEY).any() and len(audit) == 864
    plans.to_csv(path("paths"), index=False)
    audit.to_csv(path("queries"), index=False)
    selection = plans[SITE].drop_duplicates()
    selection.to_csv(path("4x_selection"), index=False)
    print("including the sequential physical reference", len(selection), flush=True)


def branch_table():
    data = []
    for name, (case, other) in TEST.items():
        bank = geometry(ROOT, case, other)
        first = first_state(bank)
        for j in (0, 1):
            data.extend(dict(case=name, scenario=j, state=encode(s))
                        for s in [ZERO, *bank.problem.descendants[first]])
    table = pd.DataFrame(data)
    assert len(table) == 1664 and not table.duplicated().any()
    table.to_csv(path("2x_selection"), index=False)


def data_at(division):
    return {(name, j): rows(file(ROOT, name, division, j, "_branch_test"))
            for name in TEST for j in (0, 1)}


def evaluate(plans, counts, fine):
    output = []
    for key, trial in plans.groupby(KEY):
        name, j, cap, _ = key
        truth = fine[name, j]
        visited = list(map(decode, trial.sort_values("stage").state))
        retained = best(truth, visited, cap)
        r = truth[retained]
        output.append(dict(zip(KEY, key), state=encode(retained), second=encode(visited[2]),
                           terminal=encode(visited[3]), gain=utility(r, cap),
                           compliance=r.compliance_ratio, critical_ratio=r.critical_ratio))
    return pd.DataFrame(output).merge(counts, on=KEY, validate="one_to_one")


def four():
    plans = pd.read_csv(path("paths"))
    counts = pd.read_csv(path("queries"))
    medium = evaluate(plans, counts, data_at(2))
    medium.to_csv(path("2x"), index=False)
    data = evaluate(plans, counts, data_at(4))
    data.to_csv(path("4x"), index=False)
    primary = data[data.cap.eq(CAP)]
    primary.to_csv(path("8x_manifest"), index=False)
    control = primary[SITE].drop_duplicates().assign(state=encode(ZERO))
    selection = pd.concat([primary[SITE], control]).drop_duplicates()
    selection.to_csv(path("8x_selection"), index=False)
    print("8x verification layouts", len(selection), "records", len(primary), flush=True)
    print(primary.groupby(["material", "policy"])[["gain", "branches", "coarse_queries"]].mean()
          .round(6).to_string())


def eight():
    selected = pd.read_csv(path("8x_manifest"))
    fine = data_at(8)
    report = []
    for r in selected.itertuples(index=False):
        chosen = fine[r.case, r.scenario][decode(r.state)]
        keys = {k: getattr(r, k) for k in KEY}
        report.append(dict(keys, gain_8x=utility(chosen, r.cap), compliance_8x=chosen.compliance_ratio,
                           feasible_8x=chosen.compliance_ratio <= r.cap + EPS))
    table = selected.merge(pd.DataFrame(report), on=KEY, validate="one_to_one")
    table.to_csv(path("8x"), index=False)
    print(table.groupby(["material", "policy"])[["gain", "gain_8x", "feasible_8x", "branches"]]
          .mean().round(6).to_string())
    rng = np.random.default_rng(605)
    comparisons = [
        ("q_adaptive", "one_adaptive"), ("q_adaptive", "q_spread"), ("q_spread", "q_focused"),
        ("q_spread", "one_spread"), ("q_adaptive", "physical_focus"),
        ("q_adaptive", "physical_spread"), ("q_spread", "physical_spread"),
        ("physical_spread", "physical_focus"), ("q_adaptive", "greedy_all"), ("q_adaptive", "physical_sequential"),
    ]
    output = []
    for material in ("both", "Shore95", "Shore70"):
        frame = table if material == "both" else table[table.material.eq(material)]
        for divide, field in ((4, "gain"), (8, "gain_8x")):
            p = frame.pivot_table(index="group", columns="policy", values=field)
            assert len(p) == 8
            for left, right in comparisons:
                diff = (p[left]-p[right]).to_numpy()*100
                lo, hi = np.quantile(rng.choice(diff, size=(20000, len(diff))).mean(axis=1), [.025, .975])
                output.append(dict(divide=divide, material=material, left=left, right=right,
                                   difference_pp=diff.mean(), low_pp=lo, high_pp=hi,
                                   wins=int((diff>1e-7).sum()), losses=int((diff < -1e-7).sum())))
    contrast = pd.DataFrame(output)
    contrast.to_csv(path("paired"), index=False)
    print(contrast[(contrast["divide"].eq(8))&contrast.material.isin(("both","Shore95"))].round(5).to_string(index=False))


def diagnostic():
    medium = data_at(2)
    menus = pd.read_csv(path("menus"))
    score = pd.read_csv(path("2x"))
    budget_vectors = [s for s in product(range(WIDTH+1), repeat=WIDTH) if sum(s) == WIDTH]
    assert len(budget_vectors) == 10
    low = {(name, j): rows(file(ROOT, name, 1, j)) for name in TEST for j in (0, 1)}
    result = []
    for (name, j, cap, policy), raw in menus.groupby(["case", "scenario", "cap", "shortlist"]):
        truth = medium[name, j]
        coarse = low[name, j]
        candidate_lists = raw.sort_values(["branch", "order"])
        root = decode(candidate_lists["first"].iloc[0])
        parents = list(map(decode, candidate_lists.parent.unique()))
        queues = [list(map(decode, g.candidate)) for _, g in candidate_lists.groupby("branch")]
        available = [ZERO, root, *parents, *(s for queue in queues for s in queue)]
        assert len(available) == len(set(available)) == 14
        full = max(utility(r, cap) for r in truth.values())
        menu = max(utility(truth[s], cap) for s in available)
        oracle = 0.
        for counts in budget_vectors:
            covered = [(a, b) for a, queue, k in zip(parents, queues, counts) for b in queue[:k]]
            emitted = selected_path(coarse, root, cap, covered)
            oracle = max(oracle, *(utility(truth[state], cap) for state in emitted))
        assert full + 1e-10 >= menu and menu + 1e-10 >= oracle
        result.append(dict(case=name, scenario=j, cap=cap, shortlist=policy,
                           material=candidate_lists.material.iloc[0],
                           full_2x=full, menu_2x=menu, best_allocation_2x=oracle))
    bounds = pd.DataFrame(result)
    bounds.to_csv(path("2x_limits"), index=False)
    q = bounds[bounds.shortlist.eq("q")].drop(columns=["shortlist", "material"])
    same = score[score.policy.isin(("q_focused", "q_spread", "one_adaptive", "q_adaptive"))]
    checked = same.merge(q, on=KEY[:-1], validate="many_to_one")
    checked["available_gain"] = checked.best_allocation_2x - checked.gain
    assert checked.available_gain.ge(-1e-10).all()
    checked.to_csv(path("2x_allocation_losses"), index=False)
    print(checked[checked.cap.eq(CAP)].groupby(["material", "policy"])[
          ["gain", "best_allocation_2x", "available_gain", "menu_2x", "full_2x"]]
          .mean().mul(100).round(3).to_string())


def physical_trial():
    training = [geometry(ROOT, c, b, True) for c, b in GROUPS.values() if c.split == "train"]
    models = allocation_models(training, None, shortlist="physical")
    traces, queries = [], []
    for name, (c, b) in TEST.items():
        bank = geometry(ROOT, c, b)
        first = first_state(bank)
        for j in (0, 1):
            for cap in CAPS:
                menu = Menu(bank, j, first, cap, None, "physical")
                for horizon in ("q", "one"):
                    k = dict(case=name, group=name[:-1], material=c.tag, scenario=j, cap=cap,
                             policy=f"physical_{horizon}")
                    trace = allocation(menu, horizon, models)
                    counts = NO_PROBES
                    probes = []
                    for i in trace:
                        probes.append(menu.leaves[i][counts[i]])
                        counts = add(counts, i)
                    assert len({first, *menu.parents, *probes}) == 7
                    plans = menu.chosen_path(counts)
                    traces.extend(dict(k, state=encode(z), stage=level(z)) for z in plans)
                    queries.append(dict(k, coarse_queries=7, scheduled=7, branches=sum(n>0 for n in counts),
                                        allocation=" ".join(map(str, trace)), visits=" ".join(map(encode, probes)),
                                        shortlist=" ".join(map(encode, menu.parents))))
    f, log = pd.DataFrame(traces), pd.DataFrame(queries)
    results = evaluate(f, log, data_at(2))
    results.to_csv(path("physical_exploratory_2x"), index=False)
    f.to_csv(path("physical_exploratory_paths"), index=False)
    log.to_csv(path("physical_exploratory_queries"), index=False)
    assert len(results) == 192
    previous = pd.read_csv(path("2x"))
    baseline = previous[previous.policy.isin(("physical_focus", "physical_spread", "physical_sequential"))]
    subset = pd.concat([results, baseline], ignore_index=True)
    print(subset[subset.cap.eq(CAP)].groupby(["material", "policy"])[["gain","branches"]]
          .mean().round(6).to_string())
    history = pd.read_csv(path("4x_selection"))
    target = f[f.cap.eq(CAP)][SITE].drop_duplicates()
    supplemental = target.merge(history, on=SITE, how="left", validate="one_to_one", indicator=True)
    necessary = supplemental[supplemental["_merge"].eq("left_only")][SITE]
    if not necessary.empty:
        roots = necessary[["case", "scenario"]].drop_duplicates().assign(state=encode(ZERO))
        necessary = pd.concat([necessary, roots], ignore_index=True)
    necessary.to_csv(path("physical_exploratory_4x_selection"), index=False)
    print("additional layouts including references", len(necessary), flush=True)


def supplemental_bank(scale):
    base = data_at(scale)
    chosen = pd.read_csv(path(f"physical_exploratory_{scale}x_selection"))
    for name in chosen.case.unique():
        for j in (0, 1):
            extra = rows(file(ROOT, name, scale, j, "_branch_extra"))
            expected = set(map(decode, chosen[chosen.case.eq(name)&chosen.scenario.eq(j)].state))
            assert set(extra) == expected
            present = base[name, j][ZERO]
            np.testing.assert_allclose([present.mode1, present.compliance],
                                       [extra[ZERO].mode1, extra[ZERO].compliance], rtol=1e-8)
            base[name, j].update(extra)
    return base


def supplemental_four():
    plan = pd.read_csv(path("physical_exploratory_paths"))
    probes = pd.read_csv(path("physical_exploratory_queries"))
    selected = evaluate(plan[plan.cap.eq(CAP)], probes, supplemental_bank(4))
    assert len(selected) == 64
    selected.to_csv(path("physical_exploratory_4x"), index=False)
    once = selected[SITE].drop_duplicates().merge(pd.read_csv(path("8x_selection")), on=SITE, how="left",
                                                  validate="one_to_one", indicator=True)
    needed = once[once["_merge"].eq("left_only")][SITE]
    refs = [dict(case=n, scenario=j, state=encode(ZERO)) for n in needed.case.unique() for j in (0, 1)]
    selection = pd.concat([needed, pd.DataFrame(refs, columns=SITE)], ignore_index=True).drop_duplicates()
    selection.to_csv(path("physical_exploratory_8x_selection"), index=False)
    print(selected.groupby(["material","policy"]).gain.mean().mul(100).round(3).to_string())
    print("Supplemental 8x layouts", len(selection), ", ".join(selection.case.unique()), flush=True)


def supplemental_eight():
    fine = supplemental_bank(8)
    data = pd.read_csv(path("physical_exploratory_4x"))
    checked = []
    for r in data.itertuples(index=False):
        truth = fine[r.case,r.scenario][decode(r.state)]
        checked.append(dict(gain_8x=utility(truth,CAP), compliance_8x=truth.compliance_ratio,
                            feasible_8x=truth.compliance_ratio <= CAP+EPS))
    data = data.join(pd.DataFrame(checked))
    data.to_csv(path("physical_exploratory_8x"), index=False)
    ref = pd.read_csv(path("8x"))
    both = pd.concat([ref, data], ignore_index=True)
    rng = np.random.default_rng(2718)
    effects = []
    for mat in ("Shore95","Shore70","both"):
        group = both if mat=="both" else both[both.material.eq(mat)]
        summary = group.pivot_table(index="group",columns="policy",values="gain_8x")
        assert len(summary) == 8
        for other in ("physical_one","physical_focus","physical_sequential","physical_spread"):
            d = 100*(summary.physical_q-summary[other]).to_numpy()
            lo, hi = np.quantile(rng.choice(d,(20000,len(d))).mean(axis=1),[.025,.975])
            effects.append(dict(material=mat, other=other, difference_pp=d.mean(), low_pp=lo, high_pp=hi,
                                wins=int((d>1e-7).sum()), losses=int((d < -1e-7).sum())))
    paired = pd.DataFrame(effects)
    paired.to_csv(path("physical_exploratory_paired"),index=False)
    print(data.groupby(["material","policy"])[["gain","gain_8x","branches","feasible_8x"]]
          .mean().round(6).to_string())
    print(paired.round(5).to_string(index=False))


def verify():
    for scale in (1, 2, 4, 8):
        raw = pd.concat([pd.read_csv(file(ROOT, name, scale, j, "" if scale == 1 else "_branch_test"))
                         for name in TEST for j in (0, 1)], ignore_index=True)
        assert not raw.duplicated(SITE).any()
        assert raw.assign(group=raw.case.str[:-1]).groupby("group").hard_cells.nunique().eq(1).all()
        assert raw.force_residual.lt(1e-7).all() and raw.eigen_residual.lt(1e-6).all()
        if scale == 1:
            assert raw.groupby(["case", "scenario"]).size().eq(233).all()
        else:
            check = raw[SITE].merge(pd.read_csv(path(f"{scale}x_selection")), on=SITE, how="outer",
                                    indicator=True, validate="one_to_one")
            assert check["_merge"].eq("both").all()
        print(scale, len(raw), raw.force_residual.max(), raw.eigen_residual.max(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "branch", "four", "eight", "verify", "diagnostic", "reference", "physical_trial", "extra_four", "extra_eight"))
    args = cli.parse_args()
    {"freeze": freeze, "branch": branch_table, "four": four, "eight": eight, "verify": verify,
     "diagnostic": diagnostic, "reference": add_reference, "physical_trial": physical_trial,
     "extra_four": supplemental_four, "extra_eight": supplemental_eight}[args.stage]()

