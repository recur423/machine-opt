"""Compare immediate and delayed rewards with the same pairwise policy and FEA budget."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from finite_variation import scores
from rl_pairwise import NEW, TEST, classifiers, relative_choice
from rl_redesign import BASE_LOAD, branch_rollouts
from rl_topology import FEATURES, MATERIALS, Problem, get_training, regressor


MATERIALS_REPLAY = {**MATERIALS, **NEW}
MATERIALS_FRESH = {**MATERIALS, "VeroWhite–Shore70": ((2085., .340), (5.02, .480))}
FRESH = {
    "cantilever": ((.344, -.155), (.672, .180)),
    "mbb": ((.151, -.065), (.307, .114)),
    "bracket": ((.615, .160), (.887, -.155)),
    "threepoint": ((.426, 0.), (.584, 0.)),
}
FRESH_SHAPES = {
    "cantilever": (24, 14), "mbb": (24, 14),
    "bracket": (24, 18), "threepoint": (24, 12),
}
STARTS = {"replay": ((24, None), (50, 146)), "fresh": ((27, 321), (54, 629))}
MODES = (
    "one-step-regression", "pairwise-one-step", "pairwise-signed-one-step",
    "pairwise-multistep", "shortlisted-multistep-regression", "finite-variation",
)
BUDGET = 6


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def acquire(output):
    features, gains, _, pilot_calls = get_training(quick=True)
    behavior = regressor().fit(features, gains)
    x, returns, branch_calls, groups, immediate = branch_rollouts(
        behavior, include_groups=True, include_immediate=True
    )
    assert np.isfinite(x).all() and np.isfinite(returns).all()
    assert np.allclose(np.clip(immediate, 0., 40.), returns[:, 0])
    assert (np.diff(returns, axis=1) >= -1e-12).all()
    np.savez_compressed(
        output / "credit_control_training.npz", features=x, returns=returns, groups=groups,
        signed_immediate=immediate, pilot_calls=pilot_calls, branch_calls=branch_calls
    )
    return behavior, x, returns, groups, immediate


def choose(env, state, actions, features, immediate, horizon, mode, models, single, signed, absolute):
    if mode == "finite-variation":
        return int(np.argmax(scores(env, state, actions)))
    if mode == "pairwise-multistep":
        return relative_choice(features, immediate, horizon, models, FEATURES)
    if mode == "pairwise-one-step":
        return relative_choice(features, immediate, horizon, (single, single), FEATURES)
    if mode == "pairwise-signed-one-step":
        return relative_choice(features, immediate, horizon, (signed, signed), FEATURES)
    if mode == "shortlisted-multistep-regression" and horizon > 1:
        eligible = np.flatnonzero(immediate >= immediate.max() - 2.)
        top = eligible[np.argsort(-immediate[eligible], kind="stable")[:5]]
        return int(top[np.argmax(absolute[min(horizon, 3) - 1].predict(features[top]))])
    return int(np.argmax(immediate))


def run_policy(env, start, mode, models, single, signed, absolute, *, pool=None):
    current = best = start
    start_count = env.f_calls
    begin = perf_counter()
    steps = []
    seen = {start["layout"].tobytes()}
    for step in range(BUDGET):
        actions,extra = (env.actions(current, step),0) if pool is None else pool(env,current,step)
        if not actions:
            break
        features = np.stack([a[2] for a in actions])
        immediate = absolute[0].predict(features)
        index = choose(env, current, actions, features, immediate, BUDGET-step,
                       mode, models, single, signed, absolute)
        add, remove, metrics = actions[index]
        new = env.apply(current, actions[index])
        actual_immediate = 1 - new["cf"] / current["cf"]
        penalty = metrics[1] - actual_immediate
        # Exact compliance correction from re-equilibration is nonnegative.
        assert penalty >= -3.e-8
        fingerprint = new["layout"].tobytes()
        repeated = fingerprint in seen
        seen.add(fingerprint)
        steps.append(dict(step=step+1, coarse_pre=current["cc"], coarse_post=new["cc"],
                          fine_pre=current["cf"], fine_post=new["cf"],
                          tangent_gain=metrics[1], actual_gain=actual_immediate,
                          relaxation_penalty=max(0., penalty), added_mesh_energy=metrics[8],
                          removed_mesh_energy=metrics[9], action_switch=index!=np.argmax(immediate),
                          adds=":".join(map(str, add)), removes=":".join(map(str, remove)),
                          repeated_layout=repeated, hard_count=int(new["layout"].sum()),
                          pool_added=extra))
        if new["cf"] < best["cf"]:
            best = new
        current = new
    return best, steps, env.f_calls-start_count, perf_counter()-begin


def diagnostic(env, start, behavior, immediate_model):
    """Replay every shortlisted first action under a common fixed continuation."""
    actions = env.actions(start, 0)
    immediate = immediate_model.predict(np.stack([a[2] for a in actions]))
    valid = np.flatnonzero(immediate >= immediate.max() - 2.)
    top = valid[np.argsort(-immediate[valid], kind="stable")[:5]]
    records = []
    for index in top:
        act = actions[index]
        current = env.apply(start, act)
        compliance = [current["cf"]]
        for step in (1, 2):
            further = env.actions(current, step)
            if further:
                rank = behavior.predict(np.stack([a[2] for a in further]))
                current = env.apply(current, further[int(np.argmax(rank))])
            compliance.append(current["cf"])
        records.append(dict(action_index=int(index), empirical_gain_1=1-compliance[0]/start["cf"],
                            empirical_best_gain_3=1-min(start["cf"],*compliance)/start["cf"],
                            c1=compliance[0],c2=compliance[1],c3=compliance[2],
                            tangent_gain=act[2][1], added_mesh_energy=act[2][8],
                            removed_mesh_energy=act[2][9]))
    first = int(np.argmin([r["c1"] for r in records]))
    third = int(np.argmax([r["empirical_best_gain_3"] for r in records]))
    for index, record in enumerate(records):
        record.update(best_immediate=int(index == first), best_three_step=int(index == third))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["replay", "fresh", "both"], default="both")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    specification = dict(
        budget=BUDGET, modes=MODES, training_geometries="original redesign training set",
        starts=STARTS, moderate_sample_source="Ubaid et al. Table S1",
        fresh_shapes=FRESH_SHAPES, fresh_boundaries=FRESH, fresh_materials=MATERIALS_FRESH,
        replay_boundaries=TEST, replay_materials=MATERIALS_REPLAY,
        primary="fresh, pairwise-multistep minus pairwise-one-step, grouped by family/load/material",
    )
    (output / "credit_control_spec.json").write_text(json.dumps(specification, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    behavior, x, returns, groups, immediate = acquire(output)
    models = classifiers(x, returns, groups, FEATURES)
    single, = classifiers(x, returns, groups, FEATURES, spans=(0,))
    signed, = classifiers(x, immediate[:, None], groups, FEATURES, spans=(0,))
    absolute = [regressor().fit(x, returns[:, j]) for j in range(3)]
    for cohort in ("replay", "fresh"):
        if args.cohort not in ("both", cohort):
            continue
        rows, traces, checks = [], [], []
        cases, material_pool = (FRESH, MATERIALS_FRESH) if cohort == "fresh" else (TEST, MATERIALS_REPLAY)
        for family, loads in cases.items():
            shape = FRESH_SHAPES[family] if cohort == "fresh" else None
            for case, load in enumerate(loads):
                for material, phases in material_pool.items():
                    env = Problem(family, load, phases, 4, shape=shape)
                    previous = Problem(family, BASE_LOAD[family], phases, 4, shape=shape)
                    for warm, seed in STARTS[cohort]:
                        layout, _ = previous.initial(warm, seed)
                        start = env.state(layout)
                        tag = dict(cohort=cohort, family=family, case=case, material=material, warm=warm,
                                   load_center=load[0], horizontal_force=load[1],
                                   nx=env.coarse.nx, ny=env.coarse.ny, n_hard=int(layout.sum()))
                        for mode in MODES:
                            best, events, used, elapsed = run_policy(
                                env, start, mode, models, single, signed, absolute
                            )
                            assert used == len(events) <= BUDGET
                            assert all(event["hard_count"] == tag["n_hard"] for event in events)
                            rows.append(dict(**tag, mode=mode, budget=BUDGET, used=used, seconds=elapsed,
                                             initial=start["cf"], final=best["cf"],
                                             gain=1-best["cf"]/start["cf"]))
                            traces.extend(dict(**tag, mode=mode, **step) for step in events)
                        if cohort == "fresh":
                            before = env.f_calls
                            branch = diagnostic(env, start, behavior, absolute[0])
                            checks.extend(dict(**tag, diagnostic_solves=env.f_calls-before, **row)
                                          for row in branch)
                    print(cohort, family, case, material, "done", len(rows), flush=True)
        save_rows(output / f"credit_control_{cohort}.csv", rows)
        save_rows(output / f"credit_control_{cohort}_steps.csv", traces)
        if checks:
            save_rows(output / "credit_control_counterfactual.csv", checks)


if __name__ == "__main__":
    main()

