"""Assemble no candidate stiffness before shortlisting a layout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from os import environ
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from buckling_latent_sensing import REF, calibrate
from buckling_single_rail import HEIGHT, decode, encode, children
from buckling_spectral_depth import CONFIG, MASKS, build, calc, graph, path
from buckling_spectral_joint_data import FIT as PRIOR_TRAIN, HOLDOUT as PRIOR_VALIDATION, first, static


LAYOUTS=(
    (21,.36,3,-.063,.58,.40,.72,8,7,"Shore70"),
    (24,.67,2,.039,.49,.61,.24,6,8,"Shore95"),
    (27,.55,1,-.088,.62,.29,.66,7,8,"Shore95"),
    (30,.41,4,.057,.42,.68,.31,8,6,"Shore70"),
    (33,.53,3,-.044,.37,.33,.74,8,8,"Shore95"),
    (36,.35,2,.086,.61,.68,.28,7,6,"Shore70"),
    (42,.59,2,-.069,.55,.24,.71,8,7,"Shore95"),
    (45,.46,3,.035,.43,.76,.32,7,8,"Shore70"),
)
from buckling_single_rail import Case

TEST={}
for i,(length,tie,width,bias,reserve,xl,xu,lo,hi,material) in enumerate(LAYOUTS,1):
    n=f"FG{i:02d}"
    TEST[n]=Case(n,"shortlist",length,tie,width,bias,material,reserve,xl,xu,lo,hi)
assert not set(TEST)&set(CONFIG)
CONFIG.update(TEST)
TRAIN=PRIOR_TRAIN+tuple(PRIOR_VALIDATION)


@lru_cache
def first_table():
    return pd.read_csv(path(environ.get("SPECTRAL_SHORTLIST_FIRST","shortlist_first"))).set_index("case")


def freeze():
    p=path("shortlist_cohorts")
    data=pd.DataFrame(calibrate(x) for x in TEST.values())
    if p.exists():
        pd.testing.assert_frame_equal(data,pd.read_csv(p),check_dtype=False)
    else:
        data.to_csv(p,index=False)
    old=pd.read_csv(path("joint_first"))
    now=pd.DataFrame([first(n) for n in TEST],columns=list(old.columns))
    out=pd.concat([old,now],ignore_index=True)
    p=path("shortlist_first")
    if p.exists():
        pd.testing.assert_frame_equal(out,pd.read_csv(p),check_dtype=False)
    else:
        out.to_csv(p,index=False)


def banks(workers):
    entries=first_table().loc[list(TEST)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        j=[(n,h,2,graph(row["first"]),"full") for n,row in entries.iterrows() for h in MASKS]
        list(pool.map(calc,j))
        j=[(n,h,graph(row["first"])) for n,row in entries.iterrows() for h in MASKS]
        list(pool.map(static,j))


def add_modes(v,c,count):
    base,_=np.linalg.qr(v)
    extra=c-base@(base.T@c)
    u,s,_=np.linalg.svd(extra,full_matrices=False)
    keep=min(count,int(sum(s>max(s[0],1.e-20)*1.e-8)))
    return np.column_stack((base,u[:,:keep]))


def cross(K,psi):
    return np.einsum("eia,eij,ejb->ab",psi,K,psi,optimize=True)


class Projection:
    def __init__(self,n,h):
        tick=perf_counter()
        c,e,layout,f,weak=build(n,h,2)
        self.first=first_table().loc[n,"first"]
        self.e=e
        self.phase=layout.design(decode(self.first)).ravel()[e.parent]
        self.actions=[encode(s) for s in children(decode(self.first))]
        self.diff={s:layout.design(decode(s)).ravel()[e.parent].astype(int)-self.phase for s in self.actions}
        self.bybit={}
        for s in self.actions:
            a,b=decode(self.first),decode(s)
            i=next(i for i in range(6) if a[i]!=b[i])
            self.bybit[i,b[i]]=s
        original=layout.design(decode(REF)).ravel()
        self.ref=e.solve(original,f,2,soft_scale=weak)[0][0]
        z=layout.design(decode(self.first)).ravel()
        K,G,F,u,_,_=e.assemble(z,f,soft_scale=weak)
        lam,_,m=e.spectrum(K,G,F,3)
        self.c0=f@u
        x=np.zeros((e.mesh.n,m.shape[1]))
        x[e.free]=m
        k0=e.k0*weak[:,None,None]
        dk=e.k1-k0
        D0=e.material_law[0]*weak[:,None,None]
        dD=e.material_law[1]-D0
        local=k0+self.phase[:,None,None]*dk
        cons=D0+self.phase[:,None,None]*dD
        Q=np.column_stack((u,x))
        ue=Q[e.mesh.dof]
        rhs=[]
        for s in self.actions:
            active=np.flatnonzero(self.diff[s])
            dof=e.mesh.dof[active]
            force=self.diff[s][active,None,None]*np.einsum("eij,ejl->eil",dk[active],ue[active],
                                                           optimize=True)
            b=np.zeros_like(Q)
            np.add.at(b,dof.ravel(),force.reshape(-1,Q.shape[1]))
            rhs.append(b[e.free])
        B=np.concatenate(rhs,axis=1)
        Y=F.solve(B)
        svec=add_modes(u[e.free,None],Y[:,::Q.shape[1]],min(10,len(rhs)))
        M=np.hstack([Y[:,j::Q.shape[1]] for j in range(1,Q.shape[1])])
        mvec=self.modal_space(c,e,K,G,F,m,M)
        static=np.zeros((e.mesh.n,svec.shape[1]))
        modal=np.zeros((e.mesh.n,mvec.shape[1]))
        static[e.free]=svec
        modal[e.free]=mvec
        self.n_static=static.shape[1]
        self.n_modal=modal.shape[1]
        self.rhs=static.T@f
        self.ss=static[e.mesh.dof]
        self.mm=modal[e.mesh.dof]
        eps=np.einsum("qij,ejs->eqis",e.gradient,self.ss,optimize=True)
        grad=np.einsum("qki,ecim->eqckm",e.dn,
                       self.mm.reshape(len(e.parent),4,2,-1).transpose(0,2,1,3),
                       optimize=True)
        base=np.arange(len(e.parent))
        def geometric(indices,law):
            E=np.einsum("eij,eqjs->eqis",law,eps[indices],optimize=True)
            tensor=E[:,:,:, :][:,:,[[0,2],[2,1]],:]
            A=grad[indices]
            return -np.einsum("eqcim,eqijs,eqcjn->smn",A,tensor,A,optimize=True)/(4.*e.division**2)
        self.base=(cross(local,self.ss),cross(local,self.mm),geometric(base,cons))
        self.anchor_stiffness=K
        self.anchor_factor=F
        self.force=f
        self.static_basis=static
        self.modal_gradient=grad
        self.modal_basis=mvec
        self.anchor_constitutive=cons
        self.delta_stiffness=dk
        self.delta_constitutive=dD
        self.update={}
        for s in self.actions:
            a=np.flatnonzero(self.diff[s])
            q=self.diff[s][a,None,None]
            self.update[s]=(cross(dk[a]*q,self.ss[a]),cross(dk[a]*q,self.mm[a]),
                            geometric(a,dD[a]*q))
        self.old_modes=len(lam)
        self.first_load=lam[0]/self.ref
        self.delta_energy=np.einsum("ei,eij,ej->e",u[e.mesh.dof],dk,u[e.mesh.dof],optimize=True)
        self.setup=perf_counter()-tick
        check=self.values(self.first)
        np.testing.assert_allclose(check[0],self.c0,rtol=1.e-8)
        np.testing.assert_allclose(check[1],self.first_load,rtol=1.e-7)

    def modal_space(self, case, engine, stiffness, compression, factor, modes, directions):
        return add_modes(modes,directions,9)

    def values(self,s):
        t=perf_counter()
        st,fs=decode(s),decode(self.first)
        keys=[self.bybit[i,x] for i,x in enumerate(st) if x!=fs[i]]
        parts=[self.update[a] for a in keys]
        K,L,P=(d+sum(p[j] for p in parts) for j,d in enumerate(self.base))
        a=np.linalg.solve(K,self.rhs)
        f=float(self.rhs@a)
        G=np.tensordot(a,P,axes=1)
        modes=eigh((G+G.T)/2.,(L+L.T)/2.,eigvals_only=True)
        pure=eigh((G[:self.old_modes,:self.old_modes]+G[:self.old_modes,:self.old_modes].T)/2.,
                  L[:self.old_modes,:self.old_modes],eigvals_only=True)
        if modes[-1]<=0. or pure[-1]<=0.:
            raise RuntimeError(("approximate pressures produced no positive projection",s))
        phi=1./(modes[-1]*self.ref)
        blend=1./(pure[-1]*self.ref)
        d=sum((self.diff[k]@self.delta_energy for k in keys),0.)
        return f,phi,blend,float(d/self.c0),perf_counter()-t


def features(args):
    n,h=args
    p=path(f"{n}_{h}_reference_ritz")
    if p.exists():
        assert len(pd.read_csv(p))==len(graph(first_table().loc[n,"first"]))-1
        return
    m=Projection(n,h)
    result=[]
    for s in graph(m.first):
        if s==REF:
            continue
        f,lam,classic,work,seconds=m.values(s)
        result.append(dict(case=n,h=h,state=s,compliance_lb=f,projected=lam,unexpanded=classic,
                           local_work=work,static_rank=m.n_static,modal_rank=m.n_modal,
                           shared_seconds=m.setup,increment_seconds=seconds))
    pd.DataFrame(result).to_csv(p,index=False)
    print("reference projection",n,h,len(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","banks","features"))
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if a.stage=="freeze":
        freeze()
    elif a.stage=="banks":
        banks(a.workers)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(features,product((*TRAIN,*TEST),MASKS)))