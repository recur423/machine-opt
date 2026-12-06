"""Equal-budget finite-variation baseline for material-exchange policies."""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from rl_topology import Problem, MATERIALS, ROOT, TEST as ORIGINAL
from rl_redesign import TEST as CHANGED, start_case


def scores(env, state, actions):
    grid=env.fine
    phase=state["layout"][env.parent]
    fine_support=[np.flatnonzero(env.parent==i) for i in range(env.n)]
    dof=grid.dof
    flat=dof.ravel()
    current_diagonal=np.bincount(flat,
        weights=np.where(phase[:,None],grid.k1.diagonal(),grid.k0.diagonal()).ravel(),
        minlength=grid.n)
    ddiag=(grid.k1-grid.k0).diagonal()
    dh=env.h1-env.h0
    residual_per_cell=(state["gf"] @ dh.T) @ ROOT.T
    candidates=[]
    for add,remove,x in actions:
        plus=np.concatenate([fine_support[i] for i in add])
        minus=np.concatenate([fine_support[i] for i in remove])
        changed=np.r_[plus,minus]
        columns=dof[changed].ravel()
        signs=np.r_[np.ones(len(plus)),-np.ones(len(minus))]
        delta_diag=np.bincount(columns,weights=(signs[:,None]*ddiag).ravel(),minlength=grid.n)
        r=np.bincount(columns,weights=(-signs[:,None]*residual_per_cell[changed]).ravel(),minlength=grid.n)
        r[~grid.free]=0
        p=np.zeros(grid.n)
        p[grid.free]=r[grid.free]/(current_diagonal+delta_diag)[grid.free]
        relphase=phase.copy()
        relphase[plus]=True
        relphase[minus]=False
        g=(p[dof] @ ROOT)
        norm=np.where(relphase,env.quadratic(g,env.h1),env.quadratic(g,env.h0)).sum()
        lift=(r@p)**2/norm if norm>0 else 0.
        candidates.append(x[1]-lift/state["cf"])
    return np.asarray(candidates)


def run(label):
    rows=[]
    definitions=ORIGINAL if label=="direct" else CHANGED
    for family,locations in definitions.items():
        for i,load in enumerate(locations):
            for material,phases in MATERIALS.items():
                env=Problem(family,load,phases,4)
                starts=((15,None),(38,117)) if label=="direct" else ((24,None),(50,119))
                for stage,seed in starts:
                    if label=="direct":
                        init,_=env.initial(stage,seed)
                    else:
                        init,_=start_case(family,material,4,stage,seed)
                    reference=env.state(init)
                    incumbent=s=reference
                    before=env.f_calls
                    tick=perf_counter()
                    for j in range(1,7):
                        actions=env.actions(s,j-1)
                        if actions:
                            s=env.apply(s,actions[int(np.argmax(scores(env,s,actions)))])
                            if s["cf"]<incumbent["cf"]:
                                incumbent=s
                        if j in (2,4,6):
                            rows.append(dict(family=family,case=i,material=material,initial=stage,budget=j,
                                used=env.f_calls-before,gain=1-incumbent["cf"]/reference["cf"],
                                time_s=perf_counter()-tick, initial_c=reference["cf"],final=incumbent["cf"],
                                changed=int((init!=incumbent["layout"]).sum())))
                    print(label,family,i,material,stage,"gain",f"{100*rows[-1]['gain']:.3f}",flush=True)
    with (Path("results")/f"{label}_finite_variation.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


if __name__=="__main__":
    for label in ("direct","redesign"):
        run(label)

