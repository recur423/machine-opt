"""Nested Q4 pilot for ranking candidate two-phase layouts."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.stats import rankdata


def q4(nu=0.3):
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    d = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]])/(1-nu**2)
    stiffness = np.zeros((8, 8))
    for a in (-1/np.sqrt(3), 1/np.sqrt(3)):
        for b in (-1/np.sqrt(3), 1/np.sqrt(3)):
            dx = signs[:, 0]*(1+signs[:, 1]*b)/2
            dy = signs[:, 1]*(1+signs[:, 0]*a)/2
            strain = np.zeros((3, 8))
            strain[0, ::2], strain[1, 1::2] = dx, dy
            strain[2, ::2], strain[2, 1::2] = dy, dx
            stiffness += strain.T @ d @ strain / 4
    return stiffness


K0 = q4()
LAM, V = np.linalg.eigh(K0)
ROOT = V[:, LAM > 1e-12] * np.sqrt(LAM[LAM > 1e-12])


def segment_load(nd, coord, lo, hi, vector, f):
    cell = coord[1]-coord[0]
    for i in range(len(nd)-1):
        a, b = max(lo, coord[i]), min(hi, coord[i+1])
        if b > a:
            w = (b-a)*((a+b)/2-coord[i])/cell/(hi-lo)
            f[nd[i+1], :] += w*vector
            f[nd[i], :] += ((b-a)/(hi-lo)-w)*vector


class Mesh:
    def __init__(self, nx, ny, family, case, ratio=1):
        nx, ny = nx*ratio, ny*ratio
        self.nx, self.ny = nx, ny
        y, x = np.indices((ny, nx))
        active = (x < nx//2) | (y >= ny//2) if family == "bracket" else np.ones_like(x, bool)
        self.x, self.y = x[active], y[active]
        self.cell_map = np.full((ny, nx), -1)
        self.cell_map[active] = np.arange(len(self.x))
        node = np.arange((ny+1)*(nx+1)).reshape(ny+1, nx+1)
        n0 = node[self.y, self.x]
        elem = np.column_stack([n0, n0+1, n0+nx+2, n0+nx+1])
        self.dof = np.stack((2*elem, 2*elem+1), axis=2).reshape(-1, 8)
        free = np.zeros(node.size*2, dtype=bool)
        free[self.dof] = True
        active_dofs = free.copy()
        f = np.zeros((node.size, 2))
        h = ny/ratio
        shift, fx = case
        if family == "threepoint":
            left = ((nx//ratio)//8)*ratio
            right = nx-left
            free[2*node[0,left]+np.arange(2)] = False
            free[2*node[0,right]+1] = False
            length = nx/ratio
            center = shift*length
            segment_load(node[-1,:], np.arange(nx+1)/ratio, center-.04*length,
                         center+.04*length, np.array([fx,-1.]), f)
        elif family == "mbb":
            free[2*node[:, 0]] = False
            free[2*node[0, nx]+1] = False
            length = nx/ratio
            center = shift*length
            segment_load(node[-1, :], np.arange(nx+1)/ratio, center-.06*length,
                         center+.06*length, np.array([fx, -1.]), f)
        else:
            free[2*node[:, 0]] = False
            free[2*node[:, 0]+1] = False
            center = shift*h
            segment_load(node[:, -1], np.arange(ny+1)/ratio, center-.08*h,
                         center+.08*h, np.array([fx, -1.]), f)
        assert np.max(np.abs(f.reshape(-1)[~free])) < 1e-13
        assert np.max(np.abs(f.sum(axis=0)-[fx,-1])) < 1e-12
        self.f, self.free = f.ravel(), free
        self.fixed = active_dofs & ~free
        self.rows = np.repeat(self.dof, 8, axis=1).ravel()
        self.cols = np.tile(self.dof, (1, 8)).ravel()
        self.n = len(self.f)

    def solve(self, moduli):
        values = (moduli[:, None, None]*K0).ravel()
        k = coo_matrix((values, (self.rows, self.cols)), shape=(self.n, self.n)).tocsc()
        u = np.zeros(self.n)
        kff = k[self.free, :][:, self.free]
        u[self.free] = spsolve(kff, self.f[self.free])
        residual = np.linalg.norm(kff @ u[self.free]-self.f[self.free])
        assert residual <= 1e-6, residual
        return self.f @ u, u, u[self.dof] @ ROOT


def nested(coarse, fine, ratio):
    y, x = np.indices((fine.ny+1, fine.nx+1))
    x, y = x.ravel()/ratio, y.ravel()/ratio
    a, b = np.minimum(x.astype(int), coarse.nx-1), np.minimum(y.astype(int), coarse.ny-1)
    t, s = x-a, y-b
    lower = b*(coarse.nx+1)+a
    columns = np.column_stack((lower, lower+1, lower+coarse.nx+2, lower+coarse.nx+1))
    weights = np.column_stack(((1-t)*(1-s), t*(1-s), t*s, (1-t)*s))
    rows = np.repeat(np.arange(len(x)), 4)
    same = np.tile(np.arange(2), len(rows))
    prolongation = coo_matrix((np.repeat(weights.ravel(), 2),
        (2*np.repeat(rows, 2)+same, 2*np.repeat(columns.ravel(), 2)+same)),
        shape=(fine.n, coarse.n)).tocsr()
    parents = coarse.cell_map[fine.y//ratio, fine.x//ratio]
    assert np.all(parents >= 0)
    assert np.max(np.abs(prolongation.T @ fine.f-coarse.f)) < 1e-12
    return parents, prolongation


def density_filter(mesh, radius=1.8):
    x, y = mesh.x, mesh.y
    indices = np.arange(len(x))
    rows, cols, weights = [], [], []
    reach = int(np.ceil(radius))
    for dy in range(-reach+1, reach):
        for dx in range(-reach+1, reach):
            w = radius-np.hypot(dx, dy)
            if w <= 0:
                continue
            a, b = x+dx, y+dy
            valid = (a >= 0) & (a < mesh.nx) & (b >= 0) & (b < mesh.ny)
            neighbors = mesh.cell_map[b[valid], a[valid]]
            inside = neighbors >= 0
            rows.extend(indices[valid][inside])
            cols.extend(neighbors[inside])
            weights.extend(np.repeat(w, inside.sum()))
    h = coo_matrix((weights, (rows, cols)), shape=(len(x), len(x))).tocsc()
    return h.multiply(1/np.asarray(h.sum(axis=1))).tocsr()


def update(x, p, dc, dv, vol, move=0.12):
    w = np.sqrt(np.maximum(-dc/dv, 0))
    lo, hi = 0, float(w.max()/max(vol, 1e-12))*2
    for _ in range(46):
        mid = (lo+hi)/2
        trial = np.clip(x*w/mid, np.maximum(.001, x-move), np.minimum(1., x+move))
        if dv @ trial > vol:
            lo = mid
        else:
            hi = mid
    return trial


def fields(mesh, fine, factor, contrast, steps, vol=.42):
    parent, prolong = nested(mesh, fine, factor)
    smooth = density_filter(mesh)
    x = np.full(len(mesh.x), vol)
    dv = np.asarray(smooth.mean(axis=0)).ravel()
    low = 1/contrast
    out = []
    times = []
    for _ in range(steps+1):
        p = smooth @ x
        e = low+(1-low)*p**3
        c, u, g = mesh.solve(e)
        dc = -3*(1-low)*p**2*np.square(g).sum(axis=1)
        x = update(x, p, smooth.T @ dc, dv, vol)
        t = perf_counter()
        ef = e[parent]
        cf, uf, gf = fine.solve(ef)
        times.append(perf_counter()-t)
        uc = prolong @ u
        assert np.max(np.abs(uc[fine.fixed])) < 1e-12
        gc = uc[fine.dof] @ ROOT
        check = np.sum(ef[:,None]*gc*gc)
        assert abs(check-c) <= 5e-7*c, (c, check)
        assert cf+1e-8*cf >= c
        assert abs(p.mean()-vol) <= 5e-10
        out.append(dict(p=p, e=e, c=c, ecell=e*np.square(g).sum(axis=1),
                   cf=cf, gf=gf, gc=gc, tr=ef[:,None]*gf))
    return out, parent, np.array(times)


def bounds(a, b, eb, old):
    ea = np.square(a["gf"]).sum(axis=1)
    l0 = 2*a["cf"]-eb @ ea
    u0 = (1/eb) @ np.square(a["tr"]).sum(axis=1)
    gdelta = b["gc"]-a["gc"]
    d2 = np.sum(eb[:, None]*gdelta*gdelta)
    residual = b["c"]-a["c"]-np.sum(eb[:, None]*a["gf"]*gdelta)
    lower = max(b["c"], l0+(residual**2/d2 if d2>1e-25 else 0.))
    upper = u0
    if old:
        z = np.stack([(i["tr"]-a["tr"]).ravel() for i in old], axis=1)
        w = np.repeat(1/eb, a["tr"].shape[1])
        h = z.T @ (w[:, None]*z)
        right = z.T @ (w*a["tr"].ravel())
        coeff = -np.linalg.lstsq(h, right, rcond=1e-10)[0]
        trial = a["tr"].ravel()+z @ coeff
        upper = min(u0, w @ np.square(trial))
    return max(l0,b["c"]), u0, lower, upper


def auc(y, score):
    y = np.asarray(y, bool)
    n = y.sum()
    if n == 0 or n == len(y):
        return None
    ranks = rankdata(score)
    return float((ranks[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def run(output, steps, quick):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    replay = []
    contrasts = (10, 100, 1000, 1_000_000) if not quick else (10, 100, 1000)
    variants = {"cantilever": ((.26, 0.), (.48, .20), (.73,-.20)),
                "mbb": ((.10, 0.), (.18, .20), (.28,-.20)),
                "bracket": ((.61, 0.), (.72, .20), (.87,-.20))}
    for family, cases in variants.items():
        nx, ny = (30, 14) if family != "bracket" else (24, 20)
        for ic, case in enumerate(cases):
            for contrast in contrasts:
                mesh, fine = Mesh(nx,ny,family,case), Mesh(nx,ny,family,case,2)
                traj, parent, ftimes = fields(mesh, fine, 2, contrast, steps)
                tag = dict(family=family, case=ic, contrast=contrast)
                for i, a in enumerate(traj[:-1]):
                    keys = [k for k in (i-4, i-8, i-12) if k>=0]
                    old = [traj[k] for k in keys]
                    for lag in (1, 3, 6, 12):
                        j = i+lag
                        if j >= len(traj):
                            continue
                        b = traj[j]
                        e = b["e"][parent]
                        t = perf_counter()
                        l0, u0, lower, upper = bounds(a,b,e,old)
                        spent = perf_counter()-t
                        cf = b["cf"]
                        slack = 5e-7 * max(a["cf"],cf)
                        assert l0 <= cf+slack and lower <= cf+slack and cf <= upper+slack and cf <= u0+slack, (tag,i,j,l0,lower,cf,upper,u0)
                        scale = a["cf"]
                        dp = abs(b["p"]-a["p"])
                        rows.append(dict(**tag, i=i, j=j, lag=lag,
                            dc=(a["c"]-b["c"])/a["c"], df=(a["cf"]-cf)/scale,
                            drho=dp.mean(), s=(a["ecell"] @ dp)/a["c"],
                            single_l=(l0-scale)/scale, single_u=(u0-scale)/scale,
                            lower=(lower-scale)/scale, upper=(upper-scale)/scale,
                            fine_s=ftimes[j], bounds_s=spent))
                for stride in (2,4,8):
                    # Each opportunity uses the same precomputed candidate stream.
                    for mode in ("periodic","coarse","single","recycled"):
                        best, verified, rejected = 0, [0], 0
                        cost = ftimes[0]
                        for j in range(stride, len(traj), stride):
                            a,b = traj[best],traj[j]
                            if mode == "coarse" and b["c"] >= a["c"]:
                                rejected += 1
                                continue
                            if mode in ("single","recycled"):
                                older = [traj[k] for k in verified[-4:] if k != best]
                                t=perf_counter()
                                l0,_,lo,_ = bounds(a,b,b["e"][parent],
                                                   older if mode=="recycled" else [])
                                cost += perf_counter()-t
                                if (l0 if mode=="single" else lo) > a["cf"]*(1+5e-7):
                                    rejected += 1
                                    continue
                            cost += ftimes[j]
                            verified.append(j)
                            if traj[j]["cf"] < traj[best]["cf"]:
                                best = j
                        replay.append(dict(**tag, stride=stride, mode=mode, fine_calls=len(verified),
                                           rejected=rejected, best=best, final=traj[best]["cf"], evaluation_s=cost))
                print(f"{family:10} {ic} E contrast {contrast:7} | median fine {1e3*np.median(ftimes):.2f} ms",flush=True)
    for file, items in (("pairs.csv",rows),("replay.csv",replay)):
        with (output/file).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=items[0])
            writer.writeheader()
            writer.writerows(items)
    groups = []
    for con in contrasts:
        for family in variants:
            part = [r for r in rows if r["contrast"]==con and r["family"]==family and r["dc"]>1e-5]
            y = [r["df"] < -1e-5 for r in part]
            groups.append(dict(contrast=con,family=family,n=len(part),reversals=int(sum(y)),
                auc_margin=auc(y,[-r["dc"] for r in part]),auc_density=auc(y,[r["drho"] for r in part]),
                auc_energy=auc(y,[r["s"] for r in part]),auc_bound=auc(y,[r["lower"] for r in part]),
                cert_reject=int(sum(r["lower"]>1e-5 for r in part)),
                cert_improve=int(sum(r["upper"] < -1e-5 for r in part))))
    info = dict(pair_count=len(rows),cases=len(variants)*len(variants["mbb"])*len(contrasts),groups=groups)
    (output/"pilot.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--quick", action="store_true")
    a = parser.parse_args()
    run(a.output,a.steps,a.quick)

