"""Compare equally sized shared global and localized buckling subspaces."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from buckling_spectral_shortlist_data import MASKS, REF, TEST, TRAIN, Projection, add_modes, graph, path
from buckling_single_rail import ROOT


class ModalLibrary(Projection):
    def __init__(self, name, softening, expansion):
        self.expansion = expansion
        super().__init__(name, softening)

    def modal_space(self, case, engine, stiffness, compression, factor, modes, directions):
        if self.expansion == "global":
            _, _, extra = engine.spectrum(stiffness, compression, factor, 15)
            return add_modes(extra, directions, 9)

        base = add_modes(modes, directions, 9)
        mesh = engine.mesh
        indices = np.flatnonzero(engine.free)
        x = ((indices // 2) % (mesh.nx + 1)) / engine.division
        y = ((indices // 2) // (mesh.nx + 1)) / engine.division
        arm_masks = (y <= case.lower_height, y >= mesh.ny / engine.division - case.upper_height)
        edges = np.linspace(0., case.length, 4)
        extra = []
        for arm in arm_masks:
            for left, right in zip(edges[:-1], edges[1:]):
                dx = right - left
                x_weight = np.clip(np.minimum((x-left)/dx+.2, (right-x)/dx+.2) / .3, 0., 1.)
                w = arm * x_weight * (x >= ROOT)
                y_vertical = w * (indices % 2)
                seed = np.column_stack((y_vertical, y_vertical * (x-(left+right)/2.)/dx))
                v = factor.solve(seed)
                for _ in range(2):
                    v = factor.solve(w[:, None] * (compression @ (w[:, None] * v)))
                    v /= np.maximum(np.linalg.norm(v, axis=0), 1.e-30)
                extra.append(v)
        return add_modes(base,np.column_stack(extra),12)


def generate(job):
    name, hypothesis, expansion = job
    dest = path(f"{name}_{hypothesis}_reference_ritz_{expansion}24")
    p = ModalLibrary(name, hypothesis, expansion) if not dest.exists() else None
    if p is None:
        assert len(pd.read_csv(dest)) == 51
        return
    states = graph(p.first)
    out = []
    for state in states:
        if state == REF:
            continue
        c, lam, old, work, seconds = p.values(state)
        out.append(dict(case=name,h=hypothesis,state=state,compliance_lb=c,projected=lam,
                        unexpanded=old,local_work=work,static_rank=p.n_static,modal_rank=p.n_modal,
                        shared_seconds=p.setup,increment_seconds=seconds))
    pd.DataFrame(out).to_csv(dest,index=False)
    print("expanded",expansion,name,hypothesis,p.n_modal,len(out),flush=True)


def audit(names, *, target="shortlist_modal_library_audit"):
    rows = []
    pooled = {"base":[], "global":[], "patch":[]}
    for name, hypothesis in product(names,MASKS):
        truth = pd.read_csv(path(f"{name}_{hypothesis}_2x_full")).set_index("state")
        reference = truth.loc[REF,"exact"]
        for variant, suffix in (("base",""),("global","_global24"),("patch","_patch24")):
            p = pd.read_csv(path(f"{name}_{hypothesis}_reference_ritz{suffix}")).set_index("state")
            actual = truth.loc[p.index,"exact"].to_numpy() / reference
            error = p.projected.to_numpy() / actual - 1.
            pooled[variant].extend(abs(error))
            rho = p.projected.rank().corr(pd.Series(actual,index=p.index).rank())
            rows.append(dict(case=name,h=hypothesis,variant=variant,spearman=rho,
                             median_absolute_pct=100*np.median(abs(error)),
                             p95_absolute_pct=100*np.quantile(abs(error),.95),
                             feature_seconds=p.shared_seconds.iloc[0]+p.increment_seconds.sum(),
                             exact_seconds=truth.static_cpu.sum()+truth.eigen_cpu.sum(),
                             modal_rank=p.modal_rank.iloc[0]))
    out = pd.DataFrame(rows)
    out.to_csv(path(target),index=False)
    print(out.drop(columns=["case","h"]).groupby("variant").mean().round(5).to_string())
    combined = [
        dict(variant=key,observations=len(v),pooled_median_pct=100*np.median(v),
             pooled_p95_pct=100*np.quantile(v,.95),mean_spearman=out[out.variant==key].spearman.mean())
        for key,v in pooled.items()
    ]
    frame = pd.DataFrame(combined)
    frame.to_csv(path(target+"_pooled"),index=False)
    print(frame.round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--all",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    selected = (*TRAIN,*TEST) if a.all else tuple(TEST)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(generate,product(selected,MASKS,("global","patch"))))
    audit(TEST)
