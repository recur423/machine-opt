"""Train frozen policy variants on the elastic re-equilibration of each possible move."""
from pathlib import Path
from time import perf_counter

import numpy as np

from credit_control import BUDGET, FRESH, FRESH_SHAPES, MATERIALS_FRESH, STARTS, save_rows
from credit_control_pcg import IncrementalSystem
from rl_pairwise import classifiers, relative_choice
from rl_redesign import BASE_LOAD, branch_rollouts
from rl_topology import Problem, get_training, regressor


def features(env, state, actions):
    system = IncrementalSystem(env,state)
    initial = np.stack([a[2] for a in actions])
    relaxation = np.asarray([[system.correction(a,k) for k in (1,2,4)] for a in actions])
    assert (np.diff(relaxation,axis=1) >= -5.e-10).all()
    tangent = initial[:,1]
    more = np.column_stack((
        np.arcsinh(100*(tangent-relaxation[:,2])),
        np.arcsinh(100*relaxation[:,0]),
        np.arcsinh(100*(relaxation[:,2]-relaxation[:,0])),
        np.arcsinh(100*(relaxation[:,2]-relaxation[:,1])),
    ))
    return np.column_stack((initial,more))


def run(env, start, mode, one, signed, follow):
    initial_count=env.f_calls
    tick=perf_counter()
    state=best=start
    moves=[]
    for step in range(BUDGET):
        actions=env.actions(state,step)
        if not actions:
            break
        x=features(env,state,actions)
        dimensions=np.arange(x.shape[1])
        immediate=one.predict(x)
        if mode=="physics-pairwise-multistep":
            index=relative_choice(x,immediate,BUDGET-step,follow,dimensions)
        elif mode=="physics-pairwise-one-step":
            index=relative_choice(x,immediate,BUDGET-step,(signed,signed),dimensions)
        else:
            index=int(np.argmax(immediate))
        new=env.apply(state,actions[index])
        observed=1-new["cf"]/state["cf"]
        predicted=np.sinh(x[index,-4])*.01
        assert predicted+3.e-8 >= observed
        moves.append(dict(step=step+1,gain_actual=observed,gain_pcg4_upper=predicted,
                          tangent_gain=x[index,1],count=int(new["layout"].sum())))
        if new["cf"]<best["cf"]:
            best=new
        state=new
    return best,moves,env.f_calls-initial_count,perf_counter()-tick


def main():
    root=Path("results")
    train_x,train_y,_,pre=get_training(quick=True)
    behavior=regressor().fit(train_x,train_y)
    x,y,solves,groups=branch_rollouts(behavior,include_groups=True,features_callback=features)
    np.savez_compressed(root/"credit_control_elastic_training.npz",
                        features=x,returns=y,groups=groups,branch_solves=solves,initial_solves=pre)
    dimensions=np.arange(x.shape[1])
    one=regressor().fit(x,y[:,0])
    follow=classifiers(x,y,groups,dimensions)
    single, = classifiers(x,y,groups,dimensions,spans=(0,))
    print("trained",len(x),x.shape[1],solves,flush=True)
    rows=[]
    steps=[]
    for family,loads in FRESH.items():
        for case,load in enumerate(loads):
            for material,phases in MATERIALS_FRESH.items():
                shape=FRESH_SHAPES[family]
                env=Problem(family,load,phases,4,shape=shape)
                previous=Problem(family,BASE_LOAD[family],phases,4,shape=shape)
                for warm,seed in STARTS["fresh"]:
                    layout,_=previous.initial(warm,seed)
                    start=env.state(layout)
                    tag=dict(family=family,case=case,material=material,warm=warm)
                    for mode in ("physics-regression","physics-pairwise-one-step","physics-pairwise-multistep"):
                        best,moves,used,seconds=run(env,start,mode,one,single,follow)
                        assert used==len(moves)<=BUDGET and all(row["count"]==layout.sum() for row in moves)
                        rows.append(dict(**tag,mode=mode,budget=BUDGET,used=used,seconds=seconds,
                                         initial=start["cf"],final=best["cf"],
                                         gain=1-best["cf"]/start["cf"]))
                        steps.extend(dict(**tag,mode=mode,**row) for row in moves)
                print(family,case,material,"done",len(rows),flush=True)
    save_rows(root/"credit_control_elastic.csv",rows)
    save_rows(root/"credit_control_elastic_steps.csv",steps)


if __name__=="__main__":
    main()

