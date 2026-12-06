"""Root-modal Galerkin estimates with phase-wise updates and two load states."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse.linalg import splu

from buckling_q4 import Buckling
from buckling_recourse_cohort import GROUPS, file
from buckling_single_rail import HEIGHT, ROOT, ZERO, Layout, children, encode, force, states
from credit_control import MATERIALS_FRESH, save_rows


def orthogonal(v, cutoff=1e-9):
    q,s,_=np.linalg.svd(v,full_matrices=False)
    return q[:,s>s[0]*cutoff]


class Projection:
    def __init__(self, case, bias, *, enriched=False):
        start=perf_counter()
        self.layout=Layout(case)
        phase=MATERIALS_FRESH[f"VeroWhite–{case.tag}"]
        self.engine=Buckling(case.length,HEIGHT,1,phase,domain=case.region)
        engine=self.engine
        self.loads=np.stack([force(engine,value,case.heights) for value in (case.bias,bias)],axis=1)
        self.root=self.layout.design(ZERO).ravel()
        roots=[engine.solve(self.root,f,modes=2,return_displacement=True) for f in self.loads.T]
        self.root_lam=np.asarray([r[0] for r in roots])
        self.root_c=np.asarray([r[1] for r in roots])
        snapshots=[r[-1] for r in roots]
        if enriched:
            for action in children(ZERO):
                phase_mask=self.layout.design(action).ravel()[engine.parent]
                k=engine.matrix(np.where(phase_mask[:,None,None],engine.k1,engine.k0))
                u=np.zeros_like(self.loads)
                u[engine.free]=splu(k).solve(self.loads[engine.free])
                snapshots.append(u)
        static=orthogonal(np.column_stack(snapshots))
        basis=orthogonal(np.column_stack([r[5] for r in roots]))
        phi=np.zeros((engine.mesh.n,basis.shape[1]))
        phi[engine.free]=basis
        self.f=static.T@self.loads
        self.nstatic=static.shape[1]
        self.nmodal=phi.shape[1]
        self.modal_basis=basis
        e=engine.mesh
        qe=static[e.dof]
        pe=phi[e.dof]
        se=np.einsum("qki,eis->eqks", engine.gradient,qe,optimize=True)
        shaped=pe.reshape(len(e.dof),4,2,self.nmodal).transpose(0,2,1,3)
        grad=np.einsum("qki,ecim->eqckm",engine.dn,shaped,optimize=True)
        self.modal_gradient=grad
        self.sides=np.asarray([self.arm_overlap(pe,e.y<case.lower_height),self.arm_overlap(pe,e.y>=HEIGHT-case.upper_height)])
        def terms(stiffness, law):
            k0=np.einsum("eia,ij,ejb->eab",qe,stiffness,qe,optimize=True)
            k1=np.einsum("eia,ij,ejb->eab",pe,stiffness,pe,optimize=True)
            ss=np.einsum("ij,eqjs->eqis",law,se,optimize=True)
            tensor=ss[:,:,[[0,2],[2,1]],:]
            g=np.einsum("eqcja,eqjks,eqckb->esab",grad,tensor,grad,optimize=True)/4
            return (k0,k1,g)
        soft=terms(engine.k0,engine.material_law[0])
        hard=terms(engine.k1,engine.material_law[1])
        delta=tuple(x-y for x,y in zip(hard,soft))
        select=(self.root[self.engine.parent]).astype(float)
        self.base=tuple(s.sum(axis=0)+np.tensordot(select,d,axes=1) for s,d in zip(soft,delta))
        self.updates={}
        for s in children(ZERO):
            updated=self.layout.design(s).ravel()[engine.parent].astype(float)
            j=next(k for k,v in enumerate(s) if v)
            self.updates[j,s[j]]=tuple(np.tensordot(updated-select,d,axes=1) for d in delta)
        for j in range(2):
            v=self.values(ZERO)[j]
            np.testing.assert_allclose(v[0][:2],self.root_lam[j],rtol=3e-7)
            np.testing.assert_allclose(v[1],self.root_c[j],rtol=3e-9)
        self.setup_seconds=perf_counter()-start

    def arm_overlap(self,pe,span):
        arr=pe[span&(self.engine.mesh.x>=ROOT),1::2].reshape(-1,self.nmodal)
        return arr.T@arr

    def values(self,state):
        pieces=[self.updates[i,v] for i,v in enumerate(state) if v]
        k0,k1,g=(base+sum(upd[j] for upd in pieces) for j,base in enumerate(self.base))
        amplitudes=np.linalg.solve(k0,self.f)
        count=[]
        for j in range(2):
            comp=float(self.f[:,j]@amplitudes[:,j])
            kg=np.tensordot(amplitudes[:,j],g,axes=1)
            ev,vec=eigh(-(kg+kg.T)/2,(k1+k1.T)/2)
            v=vec[:,-2:][:,::-1]
            assert ev[-2]>0
            overlaps=np.einsum('ki,akl,li->ai',v,self.sides,v)
            share=overlaps[1]/overlaps.sum(axis=0)
            count.append((1/ev[-2:][::-1],comp,share))
        return count


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cases",required=True)
    p.add_argument("--enriched",action="store_true")
    args=p.parse_args()
    root=Path("results")
    all_cases=[x for x,(c,_) in GROUPS.items() if c.split==args.cases]
    for name in (all_cases or args.cases.split(",")):
        case,bias=GROUPS[name]
        ref=Projection(case,bias,enriched=args.enriched)
        rows=[]
        for s in states():
            for j,(lam,comp,share) in enumerate(ref.values(s)):
                rows.append(dict(case=name,scenario=j,state=encode(s),mode1=lam[0],mode2=lam[1],
                                 compliance=comp,critical_ratio=lam[0]/ref.root_lam[j,0],
                                 compliance_ratio=comp/ref.root_c[j],
                                 mode1_upper_share=share[0],mode2_upper_share=share[1],
                                 setup_seconds=ref.setup_seconds,
                                 candidate_static_solves=12 if args.enriched else 0))
        table=pd.DataFrame(rows)
        for j,g in table.groupby("scenario"):
            exact=file(root,name,1,j)
            if exact.exists():
                merged=g.merge(pd.read_csv(exact),on=["case","scenario","state"],suffixes=("_rom","_fe"),
                               validate="one_to_one")
                assert len(merged)==233
                assert (merged.compliance_rom<=merged.compliance_fe+1e-7*merged.compliance_fe).all()
        suffix="_enriched" if args.enriched else ""
        save_rows(root/f"buckling_recourse_projection_{name}{suffix}.csv",rows)
        print(name,len(rows),ref.nstatic,ref.nmodal,round(ref.setup_seconds,3),flush=True)


if __name__=="__main__":
    main()




