"""Batch selection by primal and complementary energy on nested Q4 meshes."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import null_space

from pilot import K0, ROOT, Mesh, density_filter, nested, update


class LocalBounds:
    def __init__(self, fine):
        self.fine = fine
        self.patches = []
        for oy, ox in ((1, 1), (1, 0), (0, 1)):
            y, x = np.meshgrid(np.arange(oy, fine.ny-1, 2),
                               np.arange(ox, fine.nx-1, 2), indexing="ij")
            blocks = fine.cell_map[y[...,None]+[0,0,1,1],
                                   x[...,None]+[0,1,0,1]].reshape(-1,4)
            self.patches.append(blocks[np.all(blocks>=0, axis=1)])
        size = ROOT.shape[1]
        operator = np.zeros((4*size,18))
        for i, base in enumerate((0,1,3,4)):
            nodes = 2*(base+np.array([0,1,4,3]))
            dofs = (nodes[:,None]+[0,1]).ravel()
            operator[i*size:(i+1)*size,dofs] = ROOT.T
        self.z = null_space(operator.T)
        assert np.max(abs(operator.T @ self.z)) < 1e-12
        self.nodes = fine.dof[:,::2]//2
        self.node_count = fine.n//2
        self.node_diagonal = K0.diagonal().reshape(4,2)
        self.node_cross = K0[::2,1::2].diagonal()
        y,x = np.indices((fine.ny+1,fine.nx+1))
        free = fine.free.reshape(-1,2)
        diag_nodes = free.any(axis=1)
        self.free = free[diag_nodes]
        self.kept = diag_nodes
        self.color = ((y%2)*2+x%2).reshape(-1)[diag_nodes]

    def color_gain(self, e, g):
        internal = (g @ ROOT.T)*e[:,None]
        residual = self.fine.f-np.bincount(self.fine.dof.ravel(),
                       weights=internal.ravel(),minlength=self.fine.n)
        rx, ry = (residual.reshape(-1,2)[self.kept]*self.free).T
        diag = []
        for weights in (*self.node_diagonal.T, self.node_cross):
            diag.append(np.bincount(self.nodes.ravel(), weights=(e[:,None]*weights).ravel(),
                                   minlength=self.node_count)[self.kept])
        xx, yy, xy = diag
        xy = xy*self.free.all(axis=1)
        gain = (yy*rx**2 - 2*xy*rx*ry + xx*ry**2)/(xx*yy-xy**2)
        return float(np.bincount(self.color, weights=gain, minlength=4).max())

    def equilibrate(self, e, stress, sweeps=1):
        stress = stress.copy()
        z = self.z
        for _ in range(sweeps):
            for blocks in self.patches:
                if not blocks.size:
                    continue
                w = np.repeat(1/e[blocks], ROOT.shape[1], axis=1)
                h = np.einsum("pi,bp,pj->bij",z,w,z,optimize=True)
                right = (w*stress[blocks].reshape(len(blocks),-1)) @ z
                coeff = np.linalg.solve(h, right[...,None])[...,0]
                stress[blocks] -= (coeff @ z.T).reshape(len(blocks),4,-1)
        return stress

    def interval(self, anchor, candidate, e, mode):
        l0 = 2*anchor["cf"]-np.sum(e[:,None]*anchor["gf"]**2)
        stress = anchor["stress"]
        u0 = (1/e) @ np.square(stress).sum(axis=1)
        if mode == "global":
            return max(l0,candidate["c"]), u0
        dg = candidate["gc"]-anchor["gc"]
        curvature = np.sum(e[:,None]*dg**2)
        fdelta = candidate["c"]-anchor["c"]
        linear = fdelta-np.sum(e[:,None]*anchor["gf"]*dg)
        scale = linear/curvature if curvature > 1e-24 else 0.
        g = anchor["gf"]+scale*dg
        low = max(candidate["c"], l0+scale*linear+self.color_gain(e,g))
        if mode == "primal":
            return low, u0
        corrected = self.equilibrate(e,stress)
        upper = min(u0,(1/e) @ np.square(corrected).sum(axis=1))
        return low, upper


def designs(mesh, factor, fine, contrast, discretization, iterations, stride, radius=1.8, move=.12, seed=None):
    parents, prolongation = nested(mesh,fine,factor)
    h = density_filter(mesh,radius)
    vol = .42
    x = np.full(h.shape[0],vol)
    dv = np.asarray(h.mean(axis=0)).ravel()
    if seed is not None:
        rng = np.random.default_rng(seed)
        x += rng.normal(0,.07,size=len(x))
        x += vol-dv @ x
        assert 0 < min(x) and max(x) < 1
    low = 1/contrast
    candidates = []
    for i in range(iterations+1):
        p = h @ x
        e = low+(1-low)*p**3
        c,u,g = mesh.solve(e)
        dc = -3*(1-low)*p**2*np.sum(g*g,axis=1)
        x = update(x,p,h.T @ dc,dv,vol,move)
        if i % stride:
            continue
        if discretization == "binary":
            cells = round(vol*len(p))
            e = np.full(len(p),low)
            e[np.argsort(p,kind="stable")[-cells:]] = 1.
            c,u,g = mesh.solve(e)
        fine_field = (prolongation @ u)[fine.dof] @ ROOT
        energy = np.sum(e[parents,None]*fine_field**2)
        assert abs(energy-c) < 5e-7*c
        candidates.append(dict(i=i,c=c,e=e[parents],gc=fine_field))
    return candidates


def select(candidates,fine,estimator,mode,batch,relative_tolerance=0.,capture=None):
    calls, skipped, bound_calls, time_fine, time_bounds = 0,0,0,0.,0.
    min_width, total_width = 0.,0.

    def exact(candidate):
        nonlocal calls,time_fine
        start = perf_counter()
        c,_,g = fine.solve(candidate["e"])
        state = dict(candidate,cf=c,gf=g,stress=candidate["e"][:,None]*g)
        time_fine += perf_counter()-start
        calls += 1
        return state

    anchor = exact(candidates[0])
    def screen(anchor,candidate,kind):
        nonlocal time_bounds,bound_calls
        start = perf_counter()
        answer = estimator.interval(anchor,candidate,candidate["e"],kind)
        time_bounds += perf_counter()-start
        bound_calls += 1
        return answer

    for i in range(1,len(candidates),batch):
        group = candidates[i:i+batch]
        if mode.startswith("lazy-"):
            for c in sorted(group,key=lambda item:item["c"]):
                threshold = anchor["cf"] * (1+5e-7)/(1+relative_tolerance)
                if c["c"] > threshold:
                    skipped += 1
                    continue
                lo,_ = screen(anchor,c,"global")
                if lo <= threshold and mode == "lazy-primal":
                    lo,_ = screen(anchor,c,"primal")
                if lo > threshold:
                    skipped += 1
                    continue
                verified = exact(c)
                if verified["cf"] < anchor["cf"]:
                    anchor = verified
            continue
        if mode == "coarse":
            group = [min(group,key=lambda c:c["c"])]
        if mode in ("all","coarse"):
            for c in group:
                verified = exact(c)
                if verified["cf"] < anchor["cf"]:
                    anchor = verified
            continue
        intervals = []
        for c in group:
            start = perf_counter()
            lo,hi = estimator.interval(anchor,c,c["e"],mode)
            assert lo <= hi+5e-7*anchor["cf"], (lo,hi)
            time_bounds += perf_counter()-start
            bound_calls += 1
            total_width += (hi-lo)/anchor["cf"]
            if hi < anchor["cf"]:
                min_width += 1
            intervals.append((lo,hi,c))
        # Prioritize the best guaranteed upper bound, then prune with the
        # updated verified incumbent. Numerical slack weakens pruning.
        intervals.sort(key=lambda a:a[1])
        for lo,hi,c in intervals:
            if lo > anchor["cf"]*(1+5e-7):
                skipped += 1
                continue
            verified = exact(c)
            slack = 5e-7*max(verified["cf"],anchor["cf"])
            assert lo <= verified["cf"]+slack and hi+slack >= verified["cf"], (mode,lo,hi,verified["cf"])
            if verified["cf"] < anchor["cf"]:
                anchor = verified
    if capture is not None:
        capture.update(anchor)
    return dict(mode=mode, fine_calls=calls, skipped=skipped,
                certificate_calls=bound_calls, mean_width=total_width/max(1,bound_calls),
                certain_improvements=int(min_width), fine_s=time_fine,
                certificate_s=time_bounds, final=anchor["cf"], best_iteration=anchor["i"])


def run(output,factor,full,iterations):
    cases = {"cantilever": ((.26,0.),(.73,-.20)),
             "mbb": ((.10,0.),(.28,-.20)),
             "bracket": ((.61,0.),(.87,-.20))}
    contrasts = (10,100,1000,1_000_000) if full else (10,1000)
    rows = []
    for family, placements in cases.items():
        for case, location in enumerate(placements if full else placements[:1]):
            nx,ny = (24,12) if family != "bracket" else (20,16)
            mesh,fine = Mesh(nx,ny,family,location), Mesh(nx,ny,family,location,factor)
            estimator = LocalBounds(fine)
            setup = perf_counter()
            for contrast in contrasts:
                for discretization in ("relaxed","binary"):
                    start = perf_counter()
                    candidates = designs(mesh,factor,fine,contrast,discretization,iterations,stride=3)
                    coarse = perf_counter()-start
                    # Validate all intervals against exhaustive results before
                    # benchmarking the actual lazy branch-and-bound modes.
                    truth = []
                    for c in candidates:
                        cf,_,gf = fine.solve(c["e"])
                        truth.append(dict(c,cf=cf,gf=gf,stress=c["e"][:,None]*gf))
                    for j in range(1,len(truth)):
                        a,b = truth[max(0,j-2)], truth[j]
                        if j == len(truth)-1:
                            a = truth[0]
                        for mode in ("global","patch"):
                            lo,hi = estimator.interval(a,b,b["e"],mode)
                            tol = 5e-7*max(a["cf"],b["cf"])
                            assert lo <= b["cf"]+tol and hi >= b["cf"]-tol
                    common = dict(factor=factor,family=family,case=case,contrast=contrast,
                                  discretization=discretization,coarse_s=coarse)
                    reference = {}
                    for mode in ("all","coarse","global","primal","patch"):
                        result = select(candidates,fine,estimator,mode,5)
                        if mode == "all":
                            reference = result
                        elif mode != "coarse":
                            assert abs(reference["final"]-result["final"])<1e-8*reference["final"]
                        relative = result["final"]/reference["final"]-1
                        rows.append(dict(**common, **result, relative_gap=relative))
                    print(f"{factor} {family} {case} {contrast} {discretization} calls",
                          [r["fine_calls"] for r in rows[-5:]],"gap",f'{rows[-4]["relative_gap"]:.4f}',
                          flush=True)
            print(f"{factor} {family} {case} finished in {perf_counter()-setup:.1f}s",flush=True)
    output.mkdir(exist_ok=True,parents=True)
    with (output/f"batch_{factor}.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("results"))
    p.add_argument("--factor",type=int,choices=(2,4),default=2)
    p.add_argument("--iterations",type=int,default=60)
    p.add_argument("--full",action="store_true")
    args = p.parse_args()
    run(args.output,args.factor,args.full,args.iterations)

