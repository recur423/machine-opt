"""Evaluate material-exchange policies that select actions using only the design mesh."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from credit_control import FRESH, FRESH_SHAPES, MATERIALS_FRESH, STARTS, save_rows
from exchange_condensed import Condensed
from multiload_planning import action_fields, expand, layout_key
from multiload_value import fit
from rl_redesign import BASE_LOAD
from rl_topology import Problem


TEST_LOAD = {
    "cantilever": ((.301, -.234), (.721, .226)),
    "mbb": ((.133, -.146), (.281, .197)),
    "bracket": ((.630, .211), (.902, -.205)),
    "threepoint": ((.382, 0.), (.616, 0.)),
}
TEST_SHAPE = {
    "cantilever": (28, 16), "mbb": (28, 16),
    "bracket": (28, 20), "threepoint": (28, 14),
}
TEST_STARTS = ((31, 149), (57, 256))
ID = ["family", "material", "warm"]

FEATURES = [
    "immediate_a", "immediate_b", "sorted_a", "sorted_b", "spread", "additive_score",
    "disjoint_fraction", "hard_x", "hard_y", "soft_x", "soft_y", "exchange_distance",
    "cells", "log_contrast", "log_initial_b_over_a", "nx_over_ny",
    "load_a_x", "load_a_horizontal", "load_b_x", "load_b_horizontal",
]


def coarse_features(env, actions, values, initial, loads):
    relative = values / initial
    chosen = [set(np.r_[a,r]) for a,r,_ in actions]
    disjoint = np.array([[a.isdisjoint(b) for b in chosen] for a in chosen])
    summed = relative[:, None, :] + relative[None, :, :] - 1
    additive = np.where(disjoint, summed.max(axis=2), np.inf).min(axis=1)
    immediate = relative.max(axis=1)
    additive = np.clip(np.minimum(immediate, additive), 0., 1.)
    add = np.stack([env.xy[a].mean(axis=0) for a,_,_ in actions])
    remove = np.stack([env.xy[r].mean(axis=0) for _,r,_ in actions])
    count = len(actions)
    invariant = (env.contrast*np.log(10), np.log(initial[1]/initial[0]), env.coarse.nx/env.coarse.ny,
                 *loads[0], *loads[1])
    feats = np.c_[relative, np.sort(relative, axis=1), np.abs(relative[:,0]-relative[:,1]),
                  additive, disjoint.mean(axis=1), add, remove, np.linalg.norm(add-remove,axis=1),
                  [len(a) for a,_,_ in actions], np.tile(invariant,(count,1))]
    assert feats.shape==(count,len(FEATURES)) and np.isfinite(feats).all()
    return feats


def replay_fine(first, final, layout, envs, division, forces):
    fine = Condensed(envs[0],layout,division,loads=forces)
    key0 = layout_key(layout)
    candidate_layouts = {layout_key(z):z for z in (*first,*final)}
    candidate_layouts.pop(key0,None)
    moves = {key:(np.flatnonzero(z & ~layout),np.flatnonzero(layout & ~z),None)
             for key,z in candidate_layouts.items()}
    assert all(len(a)==len(r) for a,r,_ in moves.values())
    fine.build_transfer(list(moves.values()))
    evaluations = {key:fine.evaluate(action) for key,action in moves.items()}
    assert all(np.isfinite(c).all() and (c>0).all() for c in evaluations.values())
    evaluations[key0] = fine.c
    steps1 = np.stack([evaluations[layout_key(z)] for z in first])
    steps2 = np.stack([evaluations[layout_key(z)] for z in final])
    return fine.c, steps1, steps2, candidate_layouts


def run_case(job):
    split, family, material, warm, seed, division, exchange_size = job
    phases = MATERIALS_FRESH[material]
    shape, case_loads = ((FRESH_SHAPES[family], FRESH[family]) if split=="train"
                         else (TEST_SHAPE[family],TEST_LOAD[family]))
    prior = Problem(family,BASE_LOAD[family],phases,1,shape=shape)
    layout,_ = prior.initial(warm,seed)
    coarse = [Problem(family,load,phases,1,shape=shape) for load in case_loads]
    fine = [Problem(family,load,phases,division,shape=shape) for load in case_loads]
    coarse_forces = np.column_stack([env.fine.f for env in coarse])
    fine_forces = np.column_stack([env.fine.f for env in fine])
    assert np.array_equal(coarse[0].fine.free,coarse[1].fine.free)
    assert np.array_equal(fine[0].fine.free,fine[1].fine.free)
    started = perf_counter()
    c0, actions, first, c1 = expand(coarse,1,coarse_forces,layout,0,None,exchange_size=exchange_size)
    assert len(first)>1
    feats = coarse_features(coarse[0],actions,c1,c0,case_loads)
    root_time = perf_counter()-started
    terminal, second, after_twice, second_times, second_sizes = [], [], [], [], []
    for z in first:
        step_start = perf_counter()
        current, possible, candidates, next_scores = expand(coarse,1,coarse_forces,z,1,layout_key(layout),exchange_size=exchange_size)
        if candidates:
            k = int(np.argmin((next_scores/c0).max(axis=1)))
            terminal.append(candidates[k])
            second.append(possible[k])
            after_twice.append(next_scores[k])
        else:
            terminal.append(z)
            second.append(([],[],None))
            after_twice.append(current)
        second_times.append(perf_counter()-step_start)
        second_sizes.append(len(candidates))
    np.testing.assert_allclose([(z.sum()) for z in (*first,*terminal)],layout.sum())
    started = perf_counter()
    f0,f1,f2,unique = replay_fine(first,terminal,layout,fine,division,fine_forces)
    replay_time = perf_counter()-started
    c2 = np.stack(after_twice)
    coarse_one = (c1/c0).max(axis=1)
    coarse_two = np.minimum(np.minimum(1.,coarse_one),(c2/c0).max(axis=1))
    fine_one = np.minimum(1.,(f1/f0).max(axis=1))
    fine_two = np.minimum(fine_one,(f2/f0).max(axis=1))
    physical_best = int(np.argmin(coarse_one))
    fine_best = int(np.argmin(fine_two))
    independently = {layout_key(layout):(layout,f0)}
    for i in {physical_best, fine_best}:
        independently[layout_key(first[i])] = (first[i],f1[i])
        independently[layout_key(terminal[i])] = (terminal[i],f2[i])
    errors = []
    for z, expected in independently.values():
        actual = np.array([env.fine.solve(z[env.parent])[0] for env in fine])
        np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=0)
        errors.append(np.max(np.abs(actual/expected-1)))
    meta = dict(split=split,family=family,material=material,warm=warm,seed=seed,division=division,
                nx=shape[0],ny=shape[1],hard_count=int(layout.sum()), root_eval_seconds=root_time,
                fine_replay_seconds=replay_time, fine_replay_layouts=len(unique),
                direct_validation_rhs=2*len(independently),max_relative_fine_error=max(errors),
                c0_coarse_a=c0[0],c0_coarse_b=c0[1],c0_fine_a=f0[0],c0_fine_b=f0[1])
    return [dict(**meta,action=j,**action_fields(act,"step1"),**action_fields(act2,"step2"),
                 **dict(zip(FEATURES,feat)),coarse_one=coarse_one[j],coarse_two=coarse_two[j],
                 fine_one=fine_one[j],fine_two=fine_two[j],
                 c1_fine_a=f1[j,0],c1_fine_b=f1[j,1],c2_fine_a=f2[j,0],c2_fine_b=f2[j,1],
                 c2_coarse_a=c2[j,0],c2_coarse_b=c2[j,1],second_eval_seconds=second_times[j],
                 second_options=second_sizes[j])
            for j,(act,act2,feat) in enumerate(zip(actions,second,feats))]


def size_suffix(size):
    return f'_size{size}' if size is not None else ''


def build(args):
    choices = {"train":STARTS["fresh"],"test":TEST_STARTS}
    jobs = [(args.stage,family,material,warm,seed,args.division,args.exchange_size)
            for family,material,(warm,seed) in product(FRESH,MATERIALS_FRESH,choices[args.stage])]
    if args.pilot:
        jobs = [j for j in jobs if j[2]=="VeroWhite–Shore70" and j[3]==choices[args.stage][0][0]]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for job, records in zip(jobs,executor.map(run_case,jobs)):
            rows.extend(records)
            greedy = min(records,key=lambda row:row["coarse_one"])
            best = min(records,key=lambda row:row["fine_two"])
            print(job[1:4],len(records),"upper gap",round(100*(greedy["fine_two"]-best["fine_two"]),4),flush=True)
    tag = ("_pilot" if args.pilot else "") + size_suffix(args.exchange_size)
    save_rows(Path("results")/f"multiload_coarse_{args.stage}_{args.division}x{tag}.csv",rows)


def evaluate(args):
    output = Path("results")
    train = pd.read_csv(output/f"multiload_coarse_train_2x{size_suffix(args.exchange_size)}.csv")
    tag = ("_pilot" if args.pilot else "") + size_suffix(args.exchange_size)
    test = pd.read_csv(output/f"multiload_coarse_test_{args.division}x{tag}.csv")
    assert train.split.eq("train").all() and test.split.eq("test").all()
    assert set(map(tuple,train[["family","warm","seed",*FEATURES[-4:]]].drop_duplicates().to_numpy())).isdisjoint(
        set(map(tuple,test[["family","warm","seed",*FEATURES[-4:]]].drop_duplicates().to_numpy())))
    results, models = [], {}
    for label,group in test.groupby(ID,sort=False):
        family,material,_ = label
        fine_limit = group.fine_two.min()
        coarse = group.loc[group.coarse_one.idxmin()]
        for restriction,held_out,training in (
            ("new_load_and_mesh","",train),
            ("new_load_mesh_and_family",family,train[train.family.ne(family)]),
            ("new_load_mesh_and_material",material,train[train.material.ne(material)]),
        ):
            key = (restriction, held_out)
            if key not in models:
                sample = training[FEATURES].to_numpy()
                targets = (training.fine_one,training.fine_two,training.fine_two-training.additive_score)
                models[key] = [fit(sample,y) for y in targets]
            feats = group[FEATURES].to_numpy()
            immediate, horizon, residual = [model.predict(feats) for model in models[key]]
            x = [
                group.coarse_one,
                group.additive_score,
                group.coarse_two,
                immediate,
                horizon,
                group.additive_score + residual,
                group.fine_two,
            ]
            strategies = ["coarse_greedy","coarse_additive","coarse_rollout","fitted_one","fitted_two",
                          "fitted_additive_residual","fine_search"]
            for scores,method in zip(x,strategies):
                idx = int(np.argmin(np.asarray(scores)))
                selected = group.iloc[idx]
                results.append(dict(zip(ID,label),division=args.division,restriction=restriction,
                                    method=method, action=int(selected.action), group_size=len(group),
                                    training_states=training.groupby(ID).ngroups,
                                    training_actions=len(training), c1_fine_a=selected.c1_fine_a,
                                    c1_fine_b=selected.c1_fine_b,c2_fine_a=selected.c2_fine_a,
                                    c2_fine_b=selected.c2_fine_b,final_ratio=selected.fine_two,
                                    gain_pp=100*(coarse.fine_two-selected.fine_two),
                                    regret_pp=100*(selected.fine_two-fine_limit)))
    result=pd.DataFrame(results)
    assert (result.regret_pp>=-1e-10).all()
    result.to_csv(output/f"multiload_coarse_policy_{args.division}x{tag}.csv",index=False)
    print(result.groupby(["restriction","method"],sort=False).agg(
        gain=("gain_pp","mean"),wins=("gain_pp",lambda r:(r>.01).sum()),
        losses=("gain_pp",lambda r:(r<-.01).sum()),regret=("regret_pp","mean")).round(4).to_string())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","test","evaluate"))
    parser.add_argument("--division",type=int,default=2)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--exchange-size",type=int,choices=(1,2))
    args=parser.parse_args()
    evaluate(args) if args.stage=="evaluate" else build(args)


if __name__ == "__main__":
    main()

