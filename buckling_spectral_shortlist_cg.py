"""Stronger physics control using fixed matrix-free conjugate-gradient updates."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from buckling_spectral_shortlist_data import MASKS, REF, TEST, TRAIN, Projection, graph, path
from buckling_single_rail import decode


class Updated(Projection):
    def corrected(self,state):
        begin=perf_counter()
        e=self.e
        r0=decode(self.first)
        keys=[self.bybit[i,x] for i,x in enumerate(decode(state)) if x!=r0[i]]
        add=[self.update[s] for s in keys]
        KR,LR,GR=(v+sum(p[k] for p in add) for k,v in enumerate(self.base))
        a=np.linalg.solve(KR,self.rhs)
        c0=float(self.rhs@a)
        z=self.static_basis[e.free]@a
        f=self.force[e.free]
        diff=sum((self.diff[s] for s in keys),np.zeros(len(e.parent),dtype=int))
        active=np.where(diff!=0)[0]
        dof=e.mesh.dof[active]
        stiffness=self.delta_stiffness[active]*diff[active,None,None]
        def matvec(q):
            w=np.zeros(e.mesh.n)
            w[e.free]=q
            result=np.einsum("eij,ej->ei",stiffness,w[dof],optimize=True)
            inside=np.bincount(dof.ravel(),weights=result.ravel(),minlength=e.mesh.n)[e.free]
            return self.anchor_stiffness@q+inside

        r=f-matvec(z)
        p=self.anchor_factor.solve(r)
        q=r@p
        for _ in range(5):
            if np.linalg.norm(r)<=1.e-11*np.linalg.norm(f):
                break
            y=matvec(p)
            assert p@y>0.
            step=q/(p@y)
            z+=step*p
            r-=step*y
            u=self.anchor_factor.solve(r)
            v=r@u
            p=u+p*(v/q)
            q=v
        lower=max(c0,float(f@z+z@r))
        disp=np.zeros(e.mesh.n)
        disp[e.free]=z
        strain=np.einsum("qki,ei->eqk",e.gradient,disp[e.mesh.dof],optimize=True)
        constitutive=self.anchor_constitutive+self.delta_constitutive*diff[:,None,None]
        stress=np.einsum("eij,eqj->eqi",constitutive,strain,optimize=True)
        tensor=stress[:,:,[[0,2],[2,1]]]
        g=self.modal_gradient
        G=-np.einsum("eqcim,eqij,eqcjn->mn",g,tensor,g,optimize=True)/(4.*e.division**2)
        k=self.old_modes
        L=.5*(LR+LR.T)
        G=.5*(G+G.T)
        mode=eigh(G,L,eigvals_only=True)[-1]
        old=eigh(G[:k,:k],L[:k,:k],eigvals_only=True)[-1]
        assert mode>0. and old>0.
        return dict(compliance_lb=lower,projected=1./(mode*self.ref),unexpanded=1./(old*self.ref),
                    local_work=float(diff@self.delta_energy/self.c0),
                    static_rank=self.n_static,modal_rank=self.n_modal,
                    shared_seconds=self.setup,increment_seconds=perf_counter()-begin,
                    residual=np.linalg.norm(r)/np.linalg.norm(f))


def generate(item):
    n,h=item
    p=path(f"{n}_{h}_reference_ritz_cg5")
    if p.exists():
        return
    projection=Updated(n,h)
    a=[]
    for s in graph(projection.first):
        if s!=REF:
            a.append(dict(case=n,h=h,state=s,**projection.corrected(s)))
    pd.DataFrame(a).to_csv(p,index=False)
    print("matrix-free",n,h,len(a),flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(generate,product((*TRAIN,*TEST),MASKS)))