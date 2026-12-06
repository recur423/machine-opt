"""Replay the frozen rankers with a site-diverse material-exchange shortlist."""
from itertools import combinations
from pathlib import Path

import numpy as np

from credit_control import BUDGET, FRESH, FRESH_SHAPES, MATERIALS_FRESH, STARTS, run_policy, save_rows
from rl_pairwise import classifiers
from rl_redesign import BASE_LOAD
from rl_topology import FEATURES, Problem, regressor


def footprint(action):
    return frozenset(np.r_[action[0],action[1]])


def key(action):
    return tuple(action[0]),tuple(action[1])


def factory(immediate):
    def diverse(env,state,step):
        base = env.actions(state,step)
        if not base:
            return [],0
        predictions = immediate.predict(np.stack([a[2] for a in base]))
        selected = np.flatnonzero(predictions>=predictions.max()-2.)
        top = selected[np.argsort(-predictions[selected],kind="stable")[:5]]
        footprints = [footprint(base[i]) for i in top]
        if any(a.isdisjoint(b) for a,b in combinations(footprints,2)):
            return base,0
        seen = {key(a) for a in base}
        extra = [a for a in env.actions(state,step,excluded=list(footprints[0])) if key(a) not in seen]
        if not extra:
            return base,0
        value = immediate.predict(np.stack([a[2] for a in extra]))
        order = np.argsort(-value,kind="stable")[:5]
        return base+[extra[i] for i in order],len(order)
    return diverse


def main():
    root = Path("results")
    with np.load(root/"credit_control_training.npz") as archive:
        x,returns,groups,immediate = [archive[k] for k in ("features","returns","groups","signed_immediate")]
    models = classifiers(x,returns,groups,FEATURES)
    single, = classifiers(x,returns,groups,FEATURES,spans=(0,))
    signed, = classifiers(x,immediate[:,None],groups,FEATURES,spans=(0,))
    absolute = [regressor().fit(x,returns[:,j]) for j in range(3)]
    pool = factory(absolute[0])
    rows = []
    traces=[]
    for family,loads in FRESH.items():
        for case,load in enumerate(loads):
            for material,phases in MATERIALS_FRESH.items():
                shape = FRESH_SHAPES[family]
                env = Problem(family,load,phases,4,shape=shape)
                prior = Problem(family,BASE_LOAD[family],phases,4,shape=shape)
                for warm,seed in STARTS["fresh"]:
                    layout,_ = prior.initial(warm,seed)
                    start = env.state(layout)
                    tag = dict(family=family,case=case,material=material,warm=warm)
                    for mode in ("pairwise-one-step","pairwise-multistep","finite-variation"):
                        best,steps,used,seconds = run_policy(
                            env,start,mode,models,single,signed,absolute,pool=pool
                        )
                        assert used<=BUDGET and all(z["hard_count"]==layout.sum() for z in steps)
                        rows.append(dict(**tag,mode=mode,budget=BUDGET,used=used,seconds=seconds,
                                         initial=start["cf"],final=best["cf"],gain=1-best["cf"]/start["cf"],
                                         expanded_steps=sum(z["pool_added"]>0 for z in steps)))
                        traces.extend(dict(**tag,mode=mode,**event) for event in steps)
                print(family,case,material,"done",len(rows),flush=True)
    save_rows(root/"credit_control_diverse.csv",rows)
    save_rows(root/"credit_control_diverse_steps.csv",traces)


if __name__=="__main__":
    main()

