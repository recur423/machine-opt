"""Generate independent two-exchange paths with all four load cases active."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import FRESH_SHAPES, save_rows
from exchange_interaction_expanded import modified
from fixed_patch_rollout import ready
from multiload_planning import action_fields, layout_key
from patch_adjoint import interface_blocks
from patch_four_load_values import loss
from patch_four_loads import EXTRA, LOADS, measures
from patch_interface_pilot import Interface
from patch_uncertainty import PADS, pad_operator
from rl_topology import Problem
from strain_exchange import EXTERNAL_SHAPE, ElasticStrain, ID


NO_MOVE = (np.empty(0, dtype=int), np.empty(0, dtype=int), None)
FIRST_COUNT = 10
SECOND_COUNT = 7


class StructuralResponse:
    def __init__(self, row, division, initial, patch, shape, loads, phase, coarse):
        models = [Problem(row.family, load, phase, division, shape=shape) for load in loads]
        mesh = models[0].fine
        pad = pad_operator(mesh, division, PADS[row.scenario])
        self.sim = ElasticStrain(models, division, phase, patch, protected=patch,
                                 adjoint=division == 1, boundary_operator=pad)
        self.interface = Interface(coarse, mesh, division, phase, initial, models[0].parent)
        self.reference = measures(self.sim, self.interface, initial)[0]
        assert np.all(self.reference > 0)
        self.visited = {layout_key(initial):np.ones_like(self.reference)}

    def value(self, layout):
        key = layout_key(layout)
        if key not in self.visited:
            self.visited[key] = measures(self.sim, self.interface, layout)[0] / self.reference
        return self.visited[key]


def rank_columns(values):
    g, r, t = values[:,0,:], values[:,1,:], values[:,2,:]
    return np.column_stack((loss(values[:,:3]), g.max(axis=1), g.mean(axis=1), g.min(axis=1),
                            r.max(axis=1), t.max(axis=1), g, r, t))


def unique_top(scores, count, exclude=()):
    ranks = np.argsort(scores, axis=0, kind="stable")
    blocked = set(exclude)
    keep = []
    for index in ranks.ravel():
        if index in blocked:
            continue
        keep.append(int(index))
        blocked.add(index)
        if len(keep) == count:
            break
    return keep


def proposal(coarse, patch, layout, count):
    state, _, states = coarse.sim.solve(layout, states=True)
    adds, drops = interface_blocks(coarse.sim.env, patch, layout)
    if not len(adds) or not len(drops):
        return []
    ref = coarse.reference[:2].ravel()
    assert len(state) == len(ref)
    base = state / ref
    derivative = np.c_[np.stack([-s["sf"] for s in states],axis=1),
                       np.stack([s["ds"] for s in states],axis=1)] / ref
    a = derivative[adds].sum(axis=1)
    b = -derivative[drops].sum(axis=1)
    predicted = base[None,None,:] + a[:,None,:] + b[None,:,:]
    upper_a = np.stack([s["upper_add"][adds].sum(axis=1) for s in states],axis=1) / ref[:len(LOADS)]
    upper_b = np.stack([s["upper_remove"][drops].sum(axis=1) for s in states],axis=1) / ref[:len(LOADS)]
    upper = base[:len(LOADS)][None,None,:] + upper_a[:,None,:] + upper_b[None,:,:]
    n = len(LOADS)
    g = predicted[:,:,:n]
    r = predicted[:,:,n:].max(axis=2)
    penalty = np.maximum(0.,r-1.)
    ranks = np.concatenate((g, upper, np.stack((g.max(axis=2),g.mean(axis=2),upper.max(axis=2),
                            upper.mean(axis=2),r,g.max(axis=2)+4*penalty,upper.max(axis=2)+4*penalty),axis=2)),axis=2)
    columns = ranks.shape[-1]
    selected = unique_top(ranks.reshape(-1,columns),max(24,4*count))
    results = []
    for k in selected:
        i,j = divmod(k,len(drops))
        action = (adds[i],drops[j],None)
        trial = modified(layout,action)
        results.append((action,trial,coarse.value(trial)))
    observed = np.stack([r[2] for r in results])
    scores = rank_columns(observed)
    return [results[i] for i in unique_top(scores,min(count,len(results)))]


def run(row, division):
    training = row.split == "train"
    z, active, phase, patch, coarse_envs, _ = ready(row.family,row.material,int(row.warm),int(row.seed),
                                                   1,initial_training=training)
    coarse_mesh = coarse_envs[0].coarse
    shape = (FRESH_SHAPES if training else EXTERNAL_SHAPE)[row.family]
    loads = (*active,*EXTRA[row.split][row.family])
    coarse = StructuralResponse(row,1,z,patch,shape,loads,phase,coarse_mesh)
    fine = StructuralResponse(row,division,z,patch,shape,loads,phase,coarse_mesh)
    root = (NO_MOVE,z,coarse.value(z))
    first = [root,*proposal(coarse,patch,z,FIRST_COUNT)]
    results = []
    for i,(move,intermediate,coarse_response) in enumerate(first):
        second = (first[1:SECOND_COUNT+1] if i==0 else proposal(coarse,patch,intermediate,SECOND_COUNT))
        second = [(NO_MOVE,intermediate,coarse_response),*second]
        for j,(follow,z2,c2) in enumerate(second):
            f2 = fine.value(z2)
            tag = dict(family=row.family,material=row.material,warm=row.warm,seed=row.seed,
                       scenario=row.scenario,split=row.split,division=division,first=i,second=j,
                       **action_fields(move,"stage1"),**action_fields(follow,"stage2"))
            for prefix,levels in (("coarse",c2),("fine",f2)):
                for measure,values in zip(("g","r","t","s"),levels):
                    tag.update({f"{prefix}_{measure}_{load}":value for load,value in zip(LOADS,values)})
            results.append(tag)
    for r in results:
        r.update(coarse_factorizations=coarse.sim.calls,fine_factorizations=fine.sim.calls)
    return results


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--split", choices=("train","external"), default="external")
    cli.add_argument("--division", type=int, choices=(2,4), default=2)
    cli.add_argument("--material", default="all")
    cli.add_argument("--both-starts", action="store_true")
    args = cli.parse_args()
    path = Path("results")
    archived = 2 if args.split=="train" else 4
    ts = pd.read_csv(path/f"patch_uncertainty_{args.split}_{archived}x_pads.csv")
    ts = ts[(ts.scenario.eq(0))&(ts["first"].eq(0))&(ts.second.eq(0))]
    if not args.both_starts:
        ts = ts[ts.warm.eq(ts.warm.min())]
    if args.material != "all":
        ts = ts[ts.material.eq(args.material)]
    rows = []
    for row in ts.itertuples(index=False):
        cases = run(row,args.division)
        print(row.family,row.material,row.warm,"paths",len(cases),
              "factorizations", cases[0]["coarse_factorizations"],cases[0]["fine_factorizations"],flush=True)
        rows.extend(cases)
    tag = args.material.rsplit("–",1)[-1]
    size = "both" if args.both_starts else "one"
    save_rows(path/f"patch_native_four_{args.split}_{args.division}x_{tag}_{size}.csv",rows)


if __name__ == "__main__":
    main()

