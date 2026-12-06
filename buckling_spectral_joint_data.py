"""Common finite-element banks for jointly buying a static or spectral response."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import process_time

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

from buckling_latent_sensing import FIRST, REF, calibrate
from buckling_single_rail import Case, ZERO, decode
from buckling_spectral_budget import MASKS
from buckling_spectral_depth import CAP, CONFIG, TEST as ARCHIVE, TRAIN, build, calc, graph, path, root_arm


GEOMETRIES=(
    (21,.42,3,.057,.42,.69,.24,6,8,"Shore95"),
    (24,.59,1,-.052,.62,.31,.71,8,7,"Shore70"),
    (27,.37,3,.071,.54,.69,.39,7,7,"Shore95"),
    (30,.52,2,-.068,.46,.33,.74,8,6,"Shore95"),
    (33,.63,3,.038,.64,.65,.23,8,7,"Shore70"),
    (36,.39,1,-.076,.50,.31,.70,6,8,"Shore95"),
    (42,.55,3,.063,.44,.69,.32,7,8,"Shore70"),
    (48,.47,4,-.037,.60,.29,.64,8,6,"Shore95"),
)
HOLDOUT={}
for i,(length,t,w,b,r,xl,xu,lo,hi,p) in enumerate(GEOMETRIES,1):
    key=f"EW{i:02d}"
    HOLDOUT[key]=Case(key,"joint",length,t,w,b,p,r,xl,xu,lo,hi)
assert not set(HOLDOUT)&set(CONFIG)
CONFIG.update(HOLDOUT)
FIT=tuple(TRAIN)+tuple(ARCHIVE)


def static_factor(model,layout,force,weak,state):
    z=layout.design(decode(state)).ravel()[model.parent]
    local=np.where(z[:,None,None],model.k1,model.k0*weak[:,None,None])
    K=model.matrix(local)
    f=force[model.free]
    fac=splu(K)
    u=fac.solve(f)
    return float(f@u),float(np.linalg.norm(K@u-f)/np.linalg.norm(f))


def first(n):
    roots=[]
    for h in MASKS:
        c,e,l,f,w=build(n,h,2)
        z=l.design(ZERO).ravel()
        vals,comp,_,_,_,v=e.solve(z,f,2,soft_scale=w)
        roots.append((root_arm(c,e,v[:,0]),comp,e,l,f,w))
    risk=np.mean([a[0] for a in roots])
    fav=int(risk>=.5)
    seg=min(int(CONFIG[n].link_position*3),2)
    def order(s):
        code=decode(s)
        i=next(j for j,q in enumerate(code) if q)
        return (i//3!=fav,abs(i%3-seg),code[i]!=1,i)
    checks=[]
    for h in MASKS:
        _,e,l,f,w=build(n,h,4)
        v0,_=static_factor(e,l,f,w,REF)
        checks.append((v0,e,l,f,w))
    examined=0
    for s in sorted((a for a in FIRST if a!=REF),key=order):
        preliminary=all(static_factor(e,l,f,w,s)[0]/v<=CAP for _,v,e,l,f,w in roots)
        if preliminary:
            actual=[static_factor(e,l,f,w,s)[0]/v for v,e,l,f,w in checks]
            examined+=2
            if max(actual)<=CAP:
                return n,s,risk,examined
    return n,REF,risk,examined


def static(job):
    n,h,states=job
    old=path(f"{n}_{h}_static_4x")
    target=path(f"{n}_{h}_joint_static_4x")
    if target.exists():
        assert set(pd.read_csv(target).state)==set(states)
        return
    if old.exists():
        copy=pd.read_csv(old)
        assert set(copy.state)==set(states)
        copy.to_csv(target,index=False)
        return
    _,e,l,f,w=build(n,h,4)
    out=[]
    for s in states:
        tick=process_time()
        comp,err=static_factor(e,l,f,w,s)
        out.append(dict(case=n,h=h,state=s,compliance=comp,relative_residual=err,
                        cpu=process_time()-tick))
    pd.DataFrame(out).to_csv(target,index=False)
    print("joint static",n,h,len(out),flush=True)


def freeze():
    p=path("joint_cohorts")
    table=pd.DataFrame(calibrate(c) for c in HOLDOUT.values())
    if p.exists():
        pd.testing.assert_frame_equal(table,pd.read_csv(p),check_dtype=False)
    else:
        table.to_csv(p,index=False)


def prepare(cores):
    with ProcessPoolExecutor(max_workers=cores) as pool:
        new=pd.DataFrame(list(pool.map(first,HOLDOUT)),
                         columns=["case","first","mode_upper","fine_initial_checks"])
        previous=pd.read_csv(path("common_first")).assign(fine_initial_checks=np.nan)
        fixed=pd.concat([previous,new],ignore_index=True)
        loc=path("joint_first")
        if loc.exists():
            pd.testing.assert_frame_equal(pd.read_csv(loc),fixed,check_dtype=False)
        else:
            fixed.to_csv(loc,index=False)
        jobs=[(n,h,2,graph(first_state),"full")
              for n,first_state in new[["case","first"]].itertuples(index=False,name=None) for h in MASKS]
        list(pool.map(calc,jobs))
        fs=[(n,h,graph(s)) for n,s in fixed[["case","first"]].itertuples(index=False,name=None) for h in MASKS]
        list(pool.map(static,fs))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","prepare"))
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    freeze() if a.stage=="freeze" else prepare(a.workers)