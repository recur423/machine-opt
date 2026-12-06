"""Finite-element banks for actual material modifications with stage-wise constraints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import process_time

import numpy as np
import pandas as pd

from buckling_latent_sensing import REF, calibrate, path as latent_path, probe_load
from buckling_single_rail import Case, ZERO, decode, encode, states
from buckling_spectral_depth import CONFIG, MASKS, TRAIN as DS, TEST as EF, build, calc, root_arm, path


SHAPES=(
    (24,.52,2,-.085,.42,.63,.30,6,8,"Shore70"),
    (27,.64,3,.071,.61,.38,.72,8,7,"Shore95"),
    (30,.31,1,-.038,.53,.75,.39,8,6,"Shore70"),
    (33,.52,4,.095,.40,.26,.64,7,8,"Shore95"),
    (36,.66,1,-.071,.60,.62,.31,7,7,"Shore70"),
    (39,.39,2,.059,.49,.37,.71,8,8,"Shore95"),
    (45,.58,3,-.047,.57,.74,.27,8,6,"Shore95"),
    (51,.32,2,.080,.45,.29,.69,6,8,"Shore70"),
)
HOLDOUT={}
for j,(span,at,w,b,m,xl,xu,lo,hi,tag) in enumerate(SHAPES,1):
    n=f"KD{j:02d}"
    HOLDOUT[n]=Case(n,"direct_stage",span,at,w,b,tag,m,xl,xu,lo,hi)
assert not set(HOLDOUT)&set(CONFIG)
CONFIG.update(HOLDOUT)

FIT=(*DS,*EF)
CAP_AXIAL=1.05
CAP_LATERAL=1.05
CODES=tuple(encode(s) for s in states())
VERSION="direct_stage"


def freeze():
    out=pd.DataFrame(calibrate(c,validation_rtol=1.e-9) for c in HOLDOUT.values())
    file=path("direct_stage_cohorts")
    if file.exists():
        pd.testing.assert_frame_equal(out,pd.read_csv(file),check_dtype=False)
    else:
        out.to_csv(file,index=False)


def read_existing(n,h,d):
    old=latent_path(f"{n}_{h}_{d}x")
    legacy=pd.read_csv(old).rename(columns={"eigenload":"exact","second_load":"second"}) if old.exists() else pd.DataFrame()
    if not legacy.empty:
        legacy=legacy.loc[:,["state","compliance","lateral_c","exact","second","mode_upper","force_error","eigen_error"]]
    parent=path(f"{n}_{h}_{d}x_full")
    if not parent.exists():
        return legacy
    d2=pd.read_csv(parent).loc[:,["state","compliance","lateral_c","exact","second","mode_upper","force_error","eigen_error"]]
    combo=pd.concat([legacy,d2],ignore_index=True)
    return combo.drop_duplicates("state")


def bank(job):
    n,h,d=job
    dest=path(f"{n}_{h}_{d}x_{VERSION}")
    if dest.exists():
        assert set(pd.read_csv(dest).state)==set(CODES)
        return
    c,e,layout,f,soft=build(n,h,d)
    q=probe_load(e,c)[e.free]
    base=read_existing(n,h,d)
    archive=base.set_index("state").to_dict("index") if len(base) else {}
    buf=[]
    axial0=lateral0=0.
    for state in CODES:
        reused=state in archive
        if reused:
            row=archive[state]
        else:
            tick=process_time()
            design=layout.design(decode(state)).ravel()
            K,G,F,u,residual,_=e.assemble(design,f,soft_scale=soft)
            axial=f@u
            lateral=q@F.solve(q)
            should_solve=(d==1 or state==REF or
                          (axial<=CAP_AXIAL*axial0*(1.+1.e-10) and lateral<=CAP_LATERAL*lateral0*(1.+1.e-10)))
            if should_solve:
                modes,errors,vec=e.spectrum(K,G,F,2)
                exact,second,share,err=modes[0],modes[1],root_arm(c,e,vec[:,0]),errors[0]
            else:
                exact=second=share=err=np.nan
            row=dict(compliance=axial,lateral_c=lateral,exact=exact,second=second,mode_upper=share,
                     force_error=residual,eigen_error=err,wall_cpu=process_time()-tick)
        if state==REF:
            axial0,lateral0=row["compliance"],row["lateral_c"]
        buf.append(dict(case=n,h=h,d=d,state=state,reused=reused,**row))
    out=pd.DataFrame(buf)
    if d==2:
        safe=(out.compliance<=CAP_AXIAL*axial0*(1.+1.e-10))&(out.lateral_c<=CAP_LATERAL*lateral0*(1.+1.e-10))
        assert out.loc[safe,"exact"].notna().all()
    else:
        assert out.exact.notna().all()
    out.to_csv(dest,index=False)
    print("direct bank",n,h,d,len(out),"reused",int(out.reused.sum()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("train","holdout"))
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    freeze()
    names=FIT if a.group=="train" else HOLDOUT
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(bank,product(names,MASKS,(1,2))))
