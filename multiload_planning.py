"""Compare exact first-action and two-step choices for one or two load cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from credit_control import FRESH, FRESH_SHAPES, MATERIALS_FRESH, STARTS, save_rows
from exchange_condensed import Condensed
from exchange_interaction_expanded import modified
from rl_redesign import BASE_LOAD
from rl_topology import Problem


OBJECTIVES = ("load_a", "load_b", "mean_relative", "max_relative", "max_absolute")
WIDTH = 4
MARGIN = 1e-4


def objective(values, initial):
    relative = values / initial
    return np.column_stack((relative, relative.mean(axis=1), relative.max(axis=1),
                            values.max(axis=1) / initial.max()))


def layout_key(z):
    return np.packbits(z).tobytes()


def action_fields(action, prefix):
    a, r, _ = action
    assert len(a) == len(r)
    return {prefix+"_hard": " ".join(map(str, a)), prefix+"_soft": " ".join(map(str, r))}


def expand(envs, division, loads, layout, step, blocked, *, exchange_size=None):
    states = [env.state(layout) for env in envs]
    by_move = {}
    for env, state in zip(envs, states):
        for a, r, _ in env.actions(state, step):
            if exchange_size is not None and len(a) != exchange_size:
                continue
            key = (tuple(a), tuple(r))
            by_move.setdefault(key, (a, r, None))
    actions, layouts = [], []
    seen = {layout_key(layout), blocked}
    for act in by_move.values():
        child = modified(layout, act)
        key = layout_key(child)
        if key in seen:
            continue
        seen.add(key)
        actions.append(act)
        layouts.append(child)
    model = Condensed(envs[0], layout, division, loads=loads)
    np.testing.assert_allclose(model.c, [s["cf"] for s in states], atol=0, rtol=2e-8)
    if actions:
        model.build_transfer(actions)
        values = np.stack([model.evaluate(act) for act in actions])
        assert np.isfinite(values).all() and (values > 0).all()
    else:
        values = np.empty((0, len(envs)))
    return model.c, actions, layouts, values


def active_load(values, initial):
    a, b = values / initial
    return -1 if abs(a-b) <= MARGIN else int(b > a)


def run_case(job):
    family, material, warm, seed, division, width = job
    begin = perf_counter()
    phases = MATERIALS_FRESH[material]
    shape = FRESH_SHAPES[family]
    envs = [Problem(family, load, phases, division, shape=shape) for load in FRESH[family]]
    loads = np.column_stack([env.fine.f for env in envs])
    assert np.array_equal(envs[0].fine.free, envs[1].fine.free)
    initial, _ = Problem(family, BASE_LOAD[family], phases, division, shape=shape).initial(warm, seed)
    base, acts, layouts, first = expand(envs, division, loads, initial, 0, None)
    assert len(acts) >= width
    first_scores = objective(first, base)
    first_rank = np.argsort(first_scores, axis=0, kind="stable")
    first_level = np.stack([np.argsort(first_rank[:, col]) for col in range(len(OBJECTIVES))], axis=1)
    allowed = np.unique(first_rank[:width, :])
    tag = dict(family=family, material=material, warm=warm, seed=seed, division=division,
               initial_hard=int(initial.sum()), initial_a=base[0], initial_b=base[1])
    branch_logs = []
    branches = {}
    initial_id = layout_key(initial)
    for i in allowed:
        actual, next_actions, next_layouts, next_values = expand(envs, division, loads, layouts[i], 1, initial_id)
        np.testing.assert_allclose(actual, first[i], rtol=2e-8, atol=0)
        branches[i] = (next_actions, next_layouts, next_values)
        for j, (act, value) in enumerate(zip(next_actions, next_values)):
            branch_logs.append(dict(**tag, first=int(i), second=j, **action_fields(act, "step2"),
                                    compliance_a=value[0], compliance_b=value[1]))
    first_logs = []
    for i, (act, value) in enumerate(zip(acts, first)):
        first_logs.append(dict(**tag, first=i, searched=i in branches, **action_fields(act, "step1"),
                               **{name+"_rank": int(first_level[i, j]+1) for j, name in enumerate(OBJECTIVES)},
                               compliance_a=value[0], compliance_b=value[1]))

    def best_after(i, col):
        _, children, two = branches[i]
        end_values = np.vstack((base, first[i], two))
        end_layouts = [initial, layouts[i], *children]
        end_scores = objective(end_values, base)[:, col]
        pos = int(np.argmin(end_scores))
        return end_scores[pos], end_values[pos], end_layouts[pos], pos-2

    summaries = []
    checked = {}
    for col, name in enumerate(OBJECTIVES):
        i_greedy = int(first_rank[0, col])
        greedy, _, _, j_greedy = best_after(i_greedy, col)
        depth = [best_after(i, col)[0] for i in allowed]
        i_best = int(allowed[np.argmin(depth)])
        best, best_value, best_layout, j_best = best_after(i_best, col)
        assert best <= greedy + 1e-12
        pair_regrets = []
        for n in range(1, width+1):
            # Every objective branches the same union of its n best exact single actions.
            pool = np.unique(first_rank[:n, :])
            pair_regrets.append(100*(min(best_after(k, col)[0] for k in pool)-best))
        first_difference = first_scores[i_best, col]-first_scores[i_greedy, col]
        if name in ("max_relative", "mean_relative"):
            k = layout_key(best_layout)
            if k not in checked:
                checked[k] = np.array([env.fine.solve(best_layout[env.parent])[0] for env in envs])
            np.testing.assert_allclose(checked[k], best_value, atol=0, rtol=2e-8)
        parent_active = active_load(first[i_best], base)
        end_active = active_load(best_value, base)
        summaries.append(dict(
            **tag, objective=name, candidate_count=len(acts), searched_first=len(allowed),
            second_count=len(branch_logs), greedy_first=i_greedy, greedy_second=j_greedy,
            best_first=i_best, best_second=j_best, first_greedy_ratio=first_scores[i_greedy, col],
            first_best_ratio=first_scores[i_best, col], greedy_ratio=greedy, best_ratio=best,
            two_step_gain_pp=100*(greedy-best), first_gap_pp=100*first_difference,
            delayed_opportunity=first_difference>MARGIN and greedy-best>MARGIN,
            best_a=best_value[0], best_b=best_value[1], parent_active=parent_active,
            terminal_active=end_active, active_switch=j_best>=0 and min(parent_active, end_active)>=0 and parent_active!=end_active,
            regret_union_one_pp=pair_regrets[0], regret_union_two_pp=pair_regrets[1],
            state_load_solves=sum(env.f_calls for env in envs),
        ))
    elapsed = perf_counter()-begin
    for record in summaries:
        record["seconds"] = elapsed
        record["independent_validation_solves"] = 2*len(checked)
    return summaries, first_logs, branch_logs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--division", type=int, default=2)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.width < 2 or args.division < 2:
        parser.error('width and division must be at least 2')
    jobs = [(family, material, warm, seed, args.division, args.width)
            for family, material, (warm, seed) in product(FRESH, MATERIALS_FRESH, STARTS["fresh"])]
    if args.pilot:
        jobs = [job for job in jobs if job[1]=="VeroWhite–Shore70" and job[2]==27]
    summaries, first, second = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for job, (summary, r1, r2) in zip(jobs, executor.map(run_case, jobs)):
            summaries.extend(summary)
            first.extend(r1)
            second.extend(r2)
            print(job[:3], len(r1), len(r2),
                  "max-relative advantage", summary[3]["two_step_gain_pp"],
                  "seconds", round(summary[3]["seconds"], 1), flush=True)
    suffix = f"_{args.division}x_width{args.width}" + ("_pilot" if args.pilot else "")
    root = Path("results")
    save_rows(root/("multiload_planning"+suffix+".csv"), summaries)
    save_rows(root/("multiload_first"+suffix+".csv"), first)
    save_rows(root/("multiload_second"+suffix+".csv"), second)


if __name__ == "__main__":
    main()

