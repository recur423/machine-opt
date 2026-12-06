"""Change Young's modulus contrast while fixing layouts, exchanges and Poisson's ratio."""
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from credit_control import FRESH, FRESH_SHAPES, MATERIALS_FRESH, STARTS, save_rows
from credit_control_pcg import IncrementalSystem
from exchange_interaction_expanded import all_cells, modified, pair_catalogue, residual
from rl_redesign import BASE_LOAD
from rl_topology import Problem


CONTRASTS = (1.1, 2., 5., 10., 45., 415., 3300.)
NU = .340


def fixed_case(family, case, load, *, contrasts=CONTRASTS, factor=4, one_pair=False):
    shape = FRESH_SHAPES[family]
    reference = MATERIALS_FRESH["VeroWhite–Shore70"]
    env = Problem(family,load,reference,4,shape=shape)
    prior = Problem(family,BASE_LOAD[family],reference,4,shape=shape)
    layout,_ = prior.initial(*STARTS["fresh"][0])
    base = env.state(layout)
    actions = env.actions(base,0)
    original = len(actions)
    system = IncrementalSystem(env,base)
    base_rank = system.scores(actions,4)
    identities = {(tuple(a),tuple(r)) for a,r,_ in actions}
    for idx in np.argsort(-base_rank,kind="stable")[:3]:
        for act in env.actions(base,0,excluded=all_cells(actions[idx])):
            a,r,_ = act
            identity = tuple(a),tuple(r)
            if identity not in identities:
                actions.append(act)
                identities.add(identity)
    candidates = pair_catalogue(env,actions,system.scores(actions,4),original,base_rank)
    pairs = {}
    for band,a,b,distance in candidates:
        pairs.setdefault(band,(a,b,distance))
    if one_pair:
        band=next(k for k in ('near','mid','far') if k in pairs)
        pairs={band:pairs[band]}
    rows = []
    for contrast in contrasts:
        mats = ((2085.,NU),(2085./contrast,NU))
        actual = Problem(family,load,mats,factor,shape=shape)
        state = actual.state(layout)
        stiffness = IncrementalSystem(actual,state)
        indices = sorted({k for i,j,_ in pairs.values() for k in (i,j)})
        c = {i:actual.state(modified(layout,actions[i]))["cf"] for i in indices}
        r = {i:residual(stiffness,actions[i]) for i in indices}
        k_free = stiffness.stiffness[stiffness.free,:][:,stiffness.free].tocsc()
        lu = splu(k_free)
        ups = dict(zip(indices,lu.solve(np.column_stack([r[i] for i in indices])).T))
        c0 = state["cf"]
        for band,(i,j,distance) in pairs.items():
            ai,aj = actions[i],actions[j]
            ab = np.r_[ai[0],aj[0]],np.r_[ai[1],aj[1]],None
            combined = actual.state(modified(layout,ai,aj))["cf"]
            interaction = (combined-c[i]-c[j]+c0)/c0
            linear = float(2*r[i]@ups[j]/c0)
            iteration = stiffness.correction(ab,8)-sum(stiffness.correction(t,8) for t in (ai,aj))
            rows.append(dict(family=family,case=case,load_center=load[0],horizontal_force=load[1],
                             contrast=contrast,poisson_ratio=NU,distance_band=band,distance=distance,
                             i=i,j=j,interaction=interaction,reference_linear_cross=linear,
                             pcg8_correction=iteration, initial=c0,initial_hard=int(layout.sum())))
    return rows


def main():
    data=[]
    for family,loads in FRESH.items():
        for case,load in enumerate(loads):
            data.extend(fixed_case(family,case,load))
            print(family,case,"done",len(data),flush=True)
    save_rows(Path("results")/"exchange_contrast_sweep.csv",data)


if __name__=="__main__":
    main()

