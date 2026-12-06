"""Measure elastic interaction between disjoint material exchanges."""
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from credit_control import FRESH, FRESH_SHAPES, MATERIALS_FRESH, STARTS, save_rows
from credit_control_pcg import IncrementalSystem
from rl_redesign import BASE_LOAD
from rl_topology import Problem


def all_cells(action):
    return np.r_[action[0],action[1]]


def modified(layout, *actions):
    result = layout.copy()
    for add,remove,_ in actions:
        assert not result[add].any() and result[remove].all()
        result[add] = True
        result[remove] = False
    assert result.sum() == layout.sum()
    return result


def residual(system, action):
    plus, minus = [np.concatenate([system.fine_support[e] for e in cells])
                   for cells in action[:2]]
    changed = np.r_[plus, minus]
    signs = np.r_[np.ones(len(plus)), -np.ones(len(minus))][:,None]
    return system.scatter(system.cell_dof[changed],-signs*system.cell_load[changed])[system.free]


def pair_catalogue(env, actions, rank, original, base_rank):
    anchors = np.argsort(-base_rank,kind="stable")[:3]
    order = np.argsort(-rank,kind="stable")
    cells = [all_cells(a) for a in actions]
    xy = np.column_stack((env.coarse.x,env.coarse.y))
    bins = {"near": [], "mid": [], "far": []}
    for i,j in ((i,j) for i in anchors for j in order if i!=j and (j not in anchors or i<j)):
        if np.intersect1d(cells[i],cells[j]).size:
            continue
        separation = np.linalg.norm(xy[cells[i],None,:]-xy[cells[j]][None,:,:],axis=-1).min()
        category = "near" if separation<=1.5 else "mid" if separation<=3.5 else "far"
        bins[category].append((i,j,float(separation)))
    return [(tag,i,j,d) for tag,pairs in bins.items() for i,j,d in pairs[:4]]


def probe(env, state, tag):
    before=env.f_calls
    actions = env.actions(state,0)
    system = IncrementalSystem(env,state)
    base_rank = system.scores(actions,4)
    original = len(actions)
    index_by_action = {(tuple(a),tuple(r)):i for i,(a,r,_) in enumerate(actions)}
    for idx in np.argsort(-base_rank,kind="stable")[:3]:
        for act in env.actions(state,0,excluded=all_cells(actions[idx])):
            a,r,_=act
            identity=(tuple(a),tuple(r))
            if identity not in index_by_action:
                index_by_action[identity]=len(actions)
                actions.append(act)
    pcg4 = system.scores(actions,4)
    pairs = pair_catalogue(env,actions,pcg4,original,base_rank)
    if not pairs:
        return []
    indices = sorted(set(i for _,a,b,_ in pairs for i in (a,b)))
    base = state["cf"]
    cache = {i:env.state(modified(state["layout"],actions[i]))["cf"] for i in indices}
    direct = {i:residual(system,actions[i]) for i in indices}
    a = system.stiffness[system.free,:][:,system.free].tocsc()
    lu = splu(a)
    relaxation = lu.solve(np.column_stack([direct[i] for i in indices]))
    restored = dict(zip(indices,relaxation.T))
    pcg8 = system.scores(actions,8)
    rows = []
    for group,i,j,d in pairs:
        ai,aj = actions[i],actions[j]
        compound = (np.r_[ai[0],aj[0]],np.r_[ai[1],aj[1]],None)
        together = env.state(modified(state["layout"],ai,aj))["cf"]
        first,second = cache[i],cache[j]
        interaction = (together-first-second+base)/base
        tangent = ai[2][1]+aj[2][1]
        single_penalty = [act[2][1] - (1.-cache[k]/base) for act,k in ((ai,i),(aj,j))]
        combined_penalty = (together/base-1.)+tangent
        assert min(*single_penalty,combined_penalty) >= -3.e-8
        np.testing.assert_allclose(interaction,combined_penalty-sum(single_penalty),atol=1.e-10)
        low4 = system.correction(compound,4)
        low8 = system.correction(compound,8)
        assert low8<=combined_penalty+3.e-8 and low4<=low8+3.e-8
        rows.append(dict(**tag, distance_band=group, nearest_cells=d, action_i=i, action_j=j,
                         extra_action=j>=original, first_gain=1-first/base, second_gain=1-second/base,
                         combined_gain=1-together/base, interaction=interaction,
                         linear_cross=float(2.*direct[i]@restored[j]/base),
                         pcg4_interaction=low4-(tangent-pcg4[i]-pcg4[j]),
                         pcg8_interaction=low8-(tangent-pcg8[i]-pcg8[j]),
                         fine_initial=base, hard_count=int(state["layout"].sum())))
    solves = env.f_calls-before
    for row in rows:
        row["diagnostic_fine_solves_for_start"] = solves
    return rows


def main():
    rows=[]
    covered=[]
    for family,loads in FRESH.items():
        for case,load in enumerate(loads):
            for material,phases in MATERIALS_FRESH.items():
                shape=FRESH_SHAPES[family]
                env=Problem(family,load,phases,4,shape=shape)
                previous=Problem(family,BASE_LOAD[family],phases,4,shape=shape)
                for warm,seed in STARTS["fresh"]:
                    layout,_=previous.initial(warm,seed)
                    state=env.state(layout)
                    key=dict(family=family,case=case,material=material,warm=warm)
                    candidates=probe(env,state,key)
                    rows.extend(candidates)
                    covered.append(dict(**key,pairs=len(candidates)))
                print(family,case,material,"done",len(rows),flush=True)
    save_rows(Path("results")/"exchange_interaction_expanded.csv",rows)
    save_rows(Path("results")/"exchange_interaction_expanded_coverage.csv",covered)


if __name__ == "__main__":
    main()

