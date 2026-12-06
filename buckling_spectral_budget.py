"""Ritz estimates and controlled-budget buckling queries under two material hypotheses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import process_time

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from buckling_latent_sensing import CASES, FIRST, PREVIEWS, REF, calibrate, model, patches, probe_load
from buckling_single_rail import Case, Layout, ZERO, children, decode, encode, force
from pathlib import Path


MASKS=("lower","upper")
TRAIN=tuple(n for n in CASES if CASES[n].split=="train")
FAMILIES=(
    (21,.44,2,-.073,.58,.32,.66,8,7,"Shore70"),
    (24,.62,3,.052,.47,.70,.26,7,8,"Shore95"),
    (27,.35,2,.088,.63,.25,.65,8,6,"Shore70"),
    (30,.53,1,-.043,.41,.68,.29,6,8,"Shore95"),
    (33,.66,3,.038,.60,.42,.70,7,7,"Shore70"),
    (36,.34,3,-.069,.50,.69,.35,8,6,"Shore95"),
    (39,.58,4,.067,.36,.26,.76,6,8,"Shore95"),
    (42,.45,2,-.034,.64,.71,.37,8,7,"Shore70"),
)
TEST={}
for i,(length,tie,width,bias,r,x0,x1,l,u,tag) in enumerate(FAMILIES,1):
    n=f"DE{i:02d}"
    TEST[n]=Case(n,"test",length,tie,width,bias,tag,r,x0,x1,l,u)
CONFIG={**{n:CASES[n] for n in TRAIN},**TEST}
CAP=1.05
NOISE=.012
GRIDS=(2,4)


def path(label):
    return Path("results")/f"buckling_spectral_budget_{label}.csv"


def freeze():
    p=path("cohorts")
    data=pd.DataFrame(calibrate(c) for c in CONFIG.values())
    if p.exists():
        pd.testing.assert_frame_equal(data,pd.read_csv(p),check_dtype=False)
    else:
        data.to_csv(p,index=False)
    old=pd.read_csv(Path("results")/"buckling_latent_sensing_cohorts.csv").set_index("name")
    vals=["scale_lower","scale_upper","common_c"]
    pd.testing.assert_frame_equal(data.set_index("name").loc[list(TRAIN),vals],
                                  old.loc[list(TRAIN),vals],check_dtype=False)


def environment(n,d,h):
    c=CONFIG[n]
    e=model(c,d)
    tab=pd.read_csv(path("cohorts")).set_index("name").loc[n]
    weak=np.where(patches(c,e)[MASKS.index(h)],tab[f"scale_{h}"],1.)
    return c,e,Layout(c),force(e,c.bias,c.heights),weak


def ritz(K,G,B,fac):
    # K-projected Rayleigh--Ritz eigenvalues bound the largest eigenvalue from below.
    reduced= B.T@(K@B)
    tangent= B.T@(G@B)
    vals,V=eigh((tangent+tangent.T)/2.,(reduced+reduced.T)/2.)
    mu=float(vals[-1])
    if mu<=0.:
        return np.inf,1.
    v=B@V[:,-1]
    r=G@v-mu*(K@v)
    return 1./mu,float(np.sqrt(max(0.,r@fac.solve(r)))/mu)


def proxy(job):
    n,h=job
    target=path(f"{n}_{h}_projections")
    if target.exists():
        assert len(pd.read_csv(target))==73
        return
    c,e,lay,load,weak=environment(n,2,h)
    z=lay.design(ZERO).ravel()
    start=process_time()
    critical,_,_,_,_,ref_modes=e.solve(z,load,4,soft_scale=weak)
    root_seconds=process_time()-start
    ref_K=e.assemble(z,load,soft_scale=weak)[0]
    q=probe_load(e,c)[e.free]
    rows=[]
    for s in PREVIEWS:
        design=lay.design(decode(s)).ravel()
        start=process_time()
        K,G,L,u,err,_=e.assemble(design,load,soft_scale=weak)
        static_seconds=process_time()-start
        start=process_time()
        v,_,_=np.linalg.svd(np.column_stack((ref_modes,L.solve(G@ref_modes))),full_matrices=False)
        old,resid=ritz(K,G,ref_modes,L)
        bound,res=ritz(K,G,v,L)
        if s==REF:
            np.testing.assert_allclose(bound,critical[0],rtol=2.e-8)
            assert res<1.e-6
        if np.isfinite(old):
            assert bound<=old*(1.+1.e-7)
        lateral=q@L.solve(q)
        ratio=np.diag(ref_modes.T@(K@ref_modes))/np.diag(ref_modes.T@(ref_K@ref_modes))
        rows.append(dict(case=n,h=h,state=s,root_load=critical[0],compliance=load@u,
                         lateral_c=lateral,static_error=err,ritz_old=old,ritz=bound,
                         residual_old=resid,residual=res,
                         c00=ratio[0],c01=ratio[1],c02=ratio[2],c03=ratio[3],
                         root_step_seconds=root_seconds,static_seconds=static_seconds,
                         reduce_seconds=process_time()-start,hard_cells=int(design.sum())))
    pd.DataFrame(rows).to_csv(target,index=False)
    print("proxy",n,h,len(rows),flush=True)


def exact(n,h,d,s,context=None):
    c,e,layout,load,weak=environment(n,d,h) if context is None else context
    z=layout.design(decode(s)).ravel()
    q=probe_load(e,c)[e.free]
    start=process_time()
    eig,C,r,rr,_,V,fac=e.solve(z,load,2,soft_scale=weak,return_factor=True)
    cpu=process_time()-start
    return dict(case=n,h=h,state=s,division=d,eigenload=eig[0],second=eig[1],
                compliance=C,lateral_c=q@fac.solve(q),static_error=r,eigen_error=rr[0],
                seconds=cpu,hard_cells=int(z.sum()))


def independent_bank(job):
    n,h,d,keys,*labels=job
    suffix=labels[0] if labels else ""
    p=path(f"{n}_{h}_{d}x_observations{suffix}")
    if p.exists():
        data=pd.read_csv(p)
        assert set(data.state)==set(keys)
        return
    args=environment(n,d,h)
    records=[exact(n,h,d,s,args) for s in keys]
    pd.DataFrame(records).to_csv(p,index=False)
    print("eig",n,h,d,len(records),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","proxy","exact2"))
    a=parser.parse_args()
    if a.stage=="freeze":
        freeze()
    elif a.stage=="proxy":
        with ProcessPoolExecutor(max_workers=6) as pool:
            list(pool.map(proxy,[(n,h) for n in CONFIG for h in MASKS]))
    else:
        with ProcessPoolExecutor(max_workers=6) as pool:
            list(pool.map(independent_bank,[(n,h,2,PREVIEWS) for n in TEST for h in MASKS]))