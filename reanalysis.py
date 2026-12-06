"""Certified compliance screening with incremental fine-grid reanalysis."""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from material import MATERIALS, ROOT, TensorMesh, generate, phase_matrices
from multistart import STARTS


MODES = (
    ("exhaustive",0,0.),
    ("coarse-choice",0,0.),
    ("coarse-bound",0,0.),
    ("reference",0,0.),
    ("warm-convergence",6,0.),
    ("pair-certificate",1,0.),
    ("pair-certificate",3,0.),
    ("pair-certificate",6,0.),
    ("pair-certificate",3,.005),
)
GEOMETRIES = (("cantilever",(.56,.12)),("mbb",(.23,-.12)),("bracket",(.76,-.12)))


class Evaluate:
    def __init__(self, mesh):
        self.mesh=mesh
        f=mesh.free
        self.force=mesh.f[f]
        self.metric=(mesh.h0,mesh.h1)
        self.zeros=np.zeros(len(f))
        self.unit=np.linalg.norm(self.force)
        self.factors=0
        self.cg_steps=0
        self.assembled=0
        self.pruned=0

    def local_energy(self, phase, field):
        e0=np.einsum("bi,ij,bj->b",field,self.metric[0],field)
        e1=np.einsum("bi,ij,bj->b",field,self.metric[1],field)
        return np.where(phase,e1,e0).sum()

    def assemble(self, phase):
        self.assembled+=1
        m=self.mesh
        values=np.where(phase[:,None,None],m.k1,m.k0).ravel()
        full=coo_matrix((values,(m.rows,m.cols)),shape=(m.n,m.n)).tocsc()
        return full[m.free,:][:,m.free]

    def exact(self, candidate, system=None):
        self.factors+=1
        if system is None:
            system=self.assemble(candidate["e"])
        factor=splu(system)
        u=factor.solve(self.force)
        assert np.linalg.norm(self.force-system @ u) < 1e-7*self.unit
        all_u=self.zeros.copy()
        all_u[self.mesh.free]=u
        g=all_u[self.mesh.dof] @ ROOT
        return dict(candidate,u=u,g=g,cf=self.force @ u,factor=factor)

    def early(self, candidate, anchor, system, capability, cap, limit):
        u=anchor["u"].copy()
        r=self.force-system@u
        q=anchor["factor"].solve(r)
        p=q.copy()
        rdot=r@q
        for _ in range(cap):
            if np.linalg.norm(r) <= 1e-9*self.unit:
                return bool(capability=="warm-convergence" and self.force@u>limit)
            v=system @ p
            alpha=rdot/(v @ p)
            u+=alpha*p
            r-=alpha*v
            self.cg_steps+=1
            if capability=="pair-certificate" and self.force@u+u@r>limit:
                # Confirm the bound with a freshly computed residual.
                if 2*(self.force@u)-u@(system@u)>limit:
                    return True
            q=anchor["factor"].solve(r)
            new=r@q
            p=q+(new/rdot)*p
            rdot=new
        if capability=="warm-convergence" and np.linalg.norm(r) <= 1e-9*self.unit:
            return bool(self.force@u>limit)
        return False

    def search(self,candidates,mode,cap,tolerance):
        incumbent=self.exact(candidates[0])
        for i in range(1,len(candidates),5):
            group=sorted(candidates[i:i+5],key=lambda d:d["c"])
            if mode=="coarse-choice":
                group=group[:1]
            for b in group:
                limit=incumbent["cf"]*(1+5e-7)/(1+tolerance)
                if mode not in ("exhaustive","coarse-choice","warm-convergence"):
                    if b["c"]>limit:
                        self.pruned+=1
                        continue
                if mode in ("reference","pair-certificate"):
                    lower=2*incumbent["cf"]-self.local_energy(b["e"],incumbent["g"])
                    if lower>limit:
                        self.pruned+=1
                        continue
                system=None
                if mode in ("warm-convergence","pair-certificate"):
                    system=self.assemble(b["e"])
                    if self.early(b,incumbent,system,mode,cap,limit):
                        self.pruned+=1
                        continue
                new=self.exact(b,system)
                if new["cf"] < incumbent["cf"]:
                    incumbent=new
        return incumbent


def build(nx,ny,family,load,factor,phases):
    phases=phase_matrices(phases)
    fine=TensorMesh(nx,ny,family,load,factor,phases)
    coarse=TensorMesh(nx,ny,family,load,1,phases)
    traces=[generate(coarse,fine,factor,*s) for s in STARTS]
    candidates=[dict(traces[2][0],i=0)]
    for stage in range(1,6):
        candidates.extend(dict(t[stage],i=(stage-1)*5+j+1) for j,t in enumerate(traces))
    return coarse,fine,candidates


def run():
    rows=[]
    for name,phases in MATERIALS.items():
        for family,load in GEOMETRIES:
            nx,ny=(26,14) if family!="bracket" else (22,18)
            start=perf_counter()
            coarse,fine,candidates=build(nx,ny,family,load,4,phases)
            setup=perf_counter()-start
            # Main timings use identical candidate opportunities in all
            # modes. The separate unique count describes this workload.
            distinct=len({np.packbits(c["phase"]).tobytes() for c in candidates})
            truth=None
            for mode,cap,tol in MODES:
                e=Evaluate(fine)
                start=perf_counter()
                result=e.search(candidates,mode,cap,tol)
                elapsed=perf_counter()-start
                if truth is None:
                    truth=result["cf"]
                regret=result["cf"]/truth-1
                if mode not in ("coarse-choice","warm-convergence"):
                    assert abs(regret) <= tol+1e-8,(family,mode,cap,tol,regret)
                rows.append(dict(material=name,family=family,factor=4,
                    contrast=phases[0][0]/phases[1][0],mode=mode,max_steps=cap,tol=tol,
                    distinct=distinct,n=len(candidates),assemblies=e.assembled,factorizations=e.factors,
                    steps=e.cg_steps,pruned=e.pruned,coarse_s=setup,evaluation_s=elapsed,
                    final=result["cf"],regret=regret,best=result["i"]))
            print(name,family,distinct,[x["factorizations"] for x in rows[-len(MODES):]],flush=True)
    dest=Path("results")
    dest.mkdir(exist_ok=True)
    with (dest/"reanalysis_4.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    run()

