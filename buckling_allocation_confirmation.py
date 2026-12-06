"""Independent replication of learned query allocation on fixed mechanical menus."""
import argparse

import numpy as np
import pandas as pd

from buckling_allocation_confirmation_cohort import TEST
from buckling_bellman_rerank import SITE
from buckling_branch_allocation import (
    CAP, KEY, NO_PROBES, ROOT, WIDTH, Menu, add, allocation, allocation_models,
    evaluate, first_state, oracle,
)
from buckling_branch_cohort import TEST as EXPLORATORY
from buckling_budget_policy import geometry, route
from buckling_recourse_cohort import GROUPS, file
from buckling_recourse_cohort_policy import rows
from buckling_single_rail import ZERO, decode, encode, level
from buckling_single_rail_policy import CAPS, EPS, utility


PRIMARY = ("physical_q", "physical_sequential")
COHORT = "Shore95"
ALLOCATORS = {"physical_q": "q", "physical_one": "one", "physical_spread": "spread",
              "physical_focus": "focused"}
SAVED = "_branch_confirmation"


def path(name):
    return ROOT / f"buckling_allocation_confirmation_{name}.csv"


def bank_at(scale):
    return {(name, j): rows(file(ROOT, name, scale, j, SAVED)) for name in TEST for j in (0, 1)}


def learned_trace(menu, name, models):
    trajectory = allocation(menu, name, models)
    counts = NO_PROBES
    probed = []
    for branch in trajectory:
        probed.append(menu.leaves[branch][counts[branch]])
        counts = add(counts, branch)
    assert len({menu.first, *menu.parents, *probed}) == 7
    return menu.chosen_path(counts), dict(
        coarse_queries=7, scheduled=7, branches=sum(v > 0 for v in counts),
        allocation=" ".join(map(str, trajectory)), visits=" ".join(map(encode, probed)),
        shortlist=" ".join(map(encode, menu.parents)),
    )


def rows_for(cases, models, policies, caps):
    traces, counts = [], []
    for name, (c, other) in cases.items():
        bank = geometry(ROOT, c, other)
        first = first_state(bank)
        for j in (0, 1):
            for cap in caps:
                menu = Menu(bank, j, first, cap, None, "physical")
                for policy in policies:
                    case = dict(case=name, group=name[:-1], material=c.tag, scenario=j, cap=cap, policy=policy)
                    if policy in ALLOCATORS:
                        visited, query = learned_trace(menu, ALLOCATORS[policy], models)
                    else:
                        rule = "greedy_all" if policy == "greedy_all" else "physical"
                        states, checked = route(bank, j, first, cap, WIDTH, rule, None, None)
                        visited = [ZERO, *states]
                        expected = 19 if rule == "greedy_all" else 7
                        assert len(checked) == expected
                        query = dict(coarse_queries=len(checked), scheduled=expected, branches=1,
                                     allocation="", visits="", shortlist="")
                    traces.extend(dict(case, state=encode(z), stage=level(z)) for z in visited)
                    counts.append(dict(case, **query))
        print("frozen", name, flush=True)
    return pd.DataFrame(traces), pd.DataFrame(counts)


def verify_previous(models):
    replay, audit = rows_for(EXPLORATORY, models, ("physical_q", "physical_one"), CAPS)
    stored = pd.read_csv(ROOT / "buckling_branch_physical_exploratory_queries.csv")
    compared = audit.merge(stored, on=KEY, validate="one_to_one", suffixes=("_repeat","_saved"))
    assert len(compared) == len(audit) == len(stored) == 192
    for field in ("allocation", "visits", "shortlist", "coarse_queries"):
        assert compared[f"{field}_repeat"].eq(compared[f"{field}_saved"]).all(), field
    states = pd.read_csv(ROOT / "buckling_branch_physical_exploratory_paths.csv")
    match = replay.merge(states, on=KEY+["stage"], validate="one_to_one", suffixes=("_repeat","_saved"))
    assert len(match) == len(replay) == len(states) == 768
    assert match.state_repeat.eq(match.state_saved).all()
    print("pilot schedules reproduced", len(audit), "states", len(states), flush=True)


def freeze():
    training = [geometry(ROOT, c, b, True) for c, b in GROUPS.values() if c.split == "train"]
    assert not set(TEST).intersection(EXPLORATORY)
    models = allocation_models(training, None, shortlist="physical")
    verify_previous(models)
    options = (*ALLOCATORS, "physical_sequential", "greedy_all")
    plans, counts = rows_for(TEST, models, options, CAPS)
    assert len(counts) == 864 and not counts.duplicated(KEY).any()
    assert plans.groupby(KEY).state.nunique().eq(4).all()
    fixed = counts[counts.policy.isin(ALLOCATORS)]
    assert fixed.groupby(KEY[:-1]).shortlist.nunique().eq(1).all()
    plans.to_csv(path("paths"), index=False)
    counts.to_csv(path("queries"), index=False)
    selection = plans[SITE].drop_duplicates()
    selection.to_csv(path("4x_selection"), index=False)
    print("4x frozen responses", len(selection), flush=True)


def branches():
    selection = []
    for name, (c, other) in TEST.items():
        bank = geometry(ROOT, c, other)
        first = first_state(bank)
        for j in (0, 1):
            selection.extend(dict(case=name, scenario=j, state=encode(s))
                             for s in [ZERO, *bank.problem.descendants[first]])
    table = pd.DataFrame(selection)
    assert len(table) == 2496 and not table.duplicated().any()
    table.to_csv(path("2x_selection"), index=False)


def four():
    plans = pd.read_csv(path("paths"))
    counts = pd.read_csv(path("queries"))
    medium = bank_at(2)
    result = evaluate(plans, counts, medium)
    result.to_csv(path("2x"), index=False)
    upper_results(result, medium)
    data = evaluate(plans, counts, bank_at(4))
    data.to_csv(path("4x"), index=False)
    anchor = data[data.cap.eq(CAP)]
    assert len(anchor) == 288
    roots = anchor[SITE].drop_duplicates().assign(state=encode(ZERO))
    matched = []
    for (name, scenario), sub in anchor[anchor.policy.isin(PRIMARY)].groupby(["case","scenario"]):
        pair = sub.set_index("policy").state
        for tested_material in ("a","b"):
            matched.append(dict(anchor=name, case=name[:-1]+tested_material, geometry=name[:-1],
                                scenario=scenario, state_q=pair[PRIMARY[0]], state_ref=pair[PRIMARY[1]]))
    cross = pd.DataFrame(matched)
    assert len(cross) == 96
    switched = pd.concat([cross.rename(columns={label:"state"})[SITE]
                          for label in ("state_q","state_ref")], ignore_index=True)
    base = pd.concat([anchor[SITE], roots]).drop_duplicates()
    selection = pd.concat([base, switched]).drop_duplicates()
    anchor.to_csv(path("8x_manifest"), index=False)
    cross.to_csv(path("8x_cross_manifest"), index=False)
    selection.to_csv(path("8x_selection"), index=False)
    print("8x responses", len(selection), "additional crossed", len(selection)-len(base), flush=True)
    print(anchor.groupby(["material","policy"]).gain.mean().mul(100).round(4).to_string())


def upper_results(recorded, response):
    output = []
    for name, (c, other) in TEST.items():
        bank = geometry(ROOT,c,other)
        first = first_state(bank)
        for j in (0, 1):
            truth = response[name,j]
            assert len(truth) == 52
            for cap in CAPS:
                menu = Menu(bank,j,first,cap,None,"physical")
                _, optimum = oracle(menu, truth)
                upper = optimum(NO_PROBES)
                full = max(utility(r,cap) for r in truth.values())
                primary = recorded[recorded.case.eq(name) & recorded.scenario.eq(j) & recorded.cap.eq(cap)]
                for r in primary.itertuples(index=False):
                    if r.policy not in ALLOCATORS:
                        continue
                    assert full+1e-10 >= upper >= r.gain-1e-10
                    output.append(dict(case=name, scenario=j, cap=cap, policy=r.policy, material=c.tag,
                                       first=encode(first), gain=r.gain, same_menu_bound=upper,
                                       full_state_bound=full, loss_from_allocation=upper-r.gain,
                                       allocation=r.allocation))
    out = pd.DataFrame(output)
    out.to_csv(path("2x_bounds"), index=False)
    print(out[out.cap.eq(CAP)].groupby(["material","policy"])[
          ["gain","same_menu_bound","full_state_bound"]].mean().mul(100).round(4).to_string())


def crossed(fine):
    table = pd.read_csv(path("8x_cross_manifest"))
    output = []
    for r in table.itertuples(index=False):
        truth = fine[r.case,r.scenario]
        learned = truth[decode(r.state_q)]
        base = truth[decode(r.state_ref)]
        good = max(learned.compliance_ratio,base.compliance_ratio) <= CAP + EPS
        output.append(dict(dict(zip(table.columns, r)),
                           material=learned.material, feasible_both=good,
                           stiffness_q=learned.compliance_ratio, stiffness_ref=base.compliance_ratio,
                           lambda_q=learned.critical_ratio, lambda_ref=base.critical_ratio,
                           difference_pp=100*(learned.critical_ratio-base.critical_ratio)))
    measured = pd.DataFrame(output)
    summary = measured.pivot(index=["anchor","geometry","scenario","state_q","state_ref"],columns="material",
                             values=["feasible_both","difference_pp"])
    comparable = summary[summary["feasible_both"].all(axis=1)]
    diffs = comparable["difference_pp"].astype(float)
    counted = diffs[np.abs(diffs).max(axis=1) > 1e-7].reset_index()
    counted["layout_pair"] = [" ".join(sorted((a,b))) for a,b in zip(counted.state_q,counted.state_ref)]
    counted = counted.drop_duplicates(["geometry","scenario","layout_pair"])
    reversal = (counted.Shore95*counted.Shore70 < -1e-12).sum()
    measured.to_csv(path("8x_cross_responses"), index=False)
    counted.to_csv(path("8x_cross_distinct"), index=False)
    print("material same-layout checks", len(summary), "both feasible unique differences", len(counted),
          "ranking reversals", reversal, flush=True)


def eight():
    anchor = pd.read_csv(path("8x_manifest"))
    fine = bank_at(8)
    output = []
    for r in anchor.itertuples(index=False):
        item = fine[r.case,r.scenario][decode(r.state)]
        keys = {k: getattr(r,k) for k in KEY}
        output.append(dict(keys, gain_8x=utility(item,r.cap), compliance_8x=item.compliance_ratio,
                           feasible_8x=item.compliance_ratio<=r.cap+EPS))
    checked = anchor.merge(pd.DataFrame(output),on=KEY,validate="one_to_one")
    checked.to_csv(path("8x"),index=False)
    print(checked.groupby(["material","policy"])[["gain","gain_8x","feasible_8x","branches"]]
          .mean().round(6).to_string())
    paired(checked)
    crossed(fine)


def paired(checked):
    rng = np.random.default_rng(1207)
    out = []
    comparisons = ("physical_sequential","physical_one","physical_focus","physical_spread","greedy_all")
    for scale, field in ((4,"gain"),(8,"gain_8x")):
        effect = {}
        for material in ("Shore95","Shore70","both"):
            use = checked if material=="both" else checked[checked.material.eq(material)]
            mat = use.pivot_table(index="group",columns="policy",values=field)
            assert len(mat) == 12
            for reference in comparisons:
                delta = 100*(mat[PRIMARY[0]]-mat[reference]).to_numpy()
                lo, hi = np.quantile(rng.choice(delta, (25000,len(delta))).mean(axis=1), [.025,.975])
                out.append(dict(scale=scale, material=material, policy=PRIMARY[0], reference=reference,
                                primary=(material==COHORT and reference==PRIMARY[1]),
                                difference_pp=delta.mean(), lower=lo, upper=hi,
                                wins=int((delta>1e-7).sum()), losses=int((delta < -1e-7).sum()),
                                ties=int((abs(delta)<=1e-7).sum())))
                if reference==PRIMARY[1]:
                    effect[material]=delta
        delta=effect["Shore95"]-effect["Shore70"]
        lo, hi = np.quantile(rng.choice(delta,(25000,len(delta))).mean(axis=1),[.025,.975])
        out.append(dict(scale=scale,material="paired_material_effect",policy=PRIMARY[0],
                        reference=PRIMARY[1],primary=False,difference_pp=delta.mean(),lower=lo,upper=hi,
                        wins=int((delta>1e-7).sum()),losses=int((delta < -1e-7).sum()),ties=int((abs(delta)<=1e-7).sum())))
    frame = pd.DataFrame(out)
    frame.to_csv(path("paired"),index=False)
    print(frame[frame["scale"].eq(8)].round(5).to_string(index=False))


def verify():
    for scale in (1,2,4,8):
        frames = [pd.read_csv(file(ROOT,name,scale,j,"" if scale==1 else SAVED))
                  for name in TEST for j in (0,1)]
        data = pd.concat(frames,ignore_index=True)
        assert not data.duplicated(SITE).any()
        assert data.assign(geometry=data.case.str[:-1]).groupby("geometry").hard_cells.nunique().eq(1).all()
        assert data.force_residual.lt(1e-7).all() and data.eigen_residual.lt(1e-6).all()
        if scale==1:
            assert len(data)==11184 and data.groupby(["case","scenario"]).size().eq(233).all()
        else:
            shown=pd.read_csv(path(f"{scale}x_selection"))
            assert len(shown)==len(data)==len(shown.merge(data[SITE],on=SITE,validate="one_to_one"))
        print(scale,len(data),data.force_residual.max(),data.eigen_residual.max(),flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("freeze","branches","four","eight","verify"))
    args=cli.parse_args()
    {"freeze":freeze,"branches":branches,"four":four,"eight":eight,"verify":verify}[args.stage]()

