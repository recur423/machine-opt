"""Controlled material identification on a topology that is being redesigned."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.sparse.linalg import splu

from buckling_q4 import Buckling
from buckling_single_rail import HEIGHT, ZERO, Case, Layout, children, decode, encode, force, level, states
from credit_control import MATERIALS_FRESH


PREVIEWS=tuple(encode(s) for s in states() if level(s)<=2)
FIRST=tuple(encode(s) for s in (ZERO,*children(ZERO)))
REF=encode(ZERO)
TRAIN_GEO=(
    (21,.29,2,.071,.37,.73,.33,8,6,"Shore95"),
    (24,.55,1,-.062,.57,.21,.58,7,8,"Shore70"),
    (27,.67,3,.039,.61,.49,.64,7,6,"Shore95"),
    (30,.36,2,-.049,.47,.29,.69,6,8,"Shore70"),
    (33,.49,4,-.078,.55,.66,.31,8,7,"Shore95"),
    (36,.64,2,.061,.40,.27,.76,7,8,"Shore70"),
    (39,.37,3,-.043,.65,.71,.27,6,7,"Shore95"),
    (42,.58,2,.076,.49,.40,.55,8,6,"Shore70"),
)
TEST_GEO=(
    (21,.57,2,-.045,.59,.43,.74,6,8,"Shore70"),
    (24,.31,3,.064,.47,.76,.25,8,7,"Shore95"),
    (27,.49,2,-.082,.36,.54,.40,7,7,"Shore70"),
    (30,.62,1,.032,.58,.22,.64,8,6,"Shore95"),
    (33,.35,2,.077,.66,.63,.32,6,7,"Shore70"),
    (36,.56,3,-.051,.42,.33,.68,8,8,"Shore95"),
    (39,.66,3,.054,.60,.77,.26,7,8,"Shore70"),
    (42,.43,4,-.066,.45,.28,.59,8,7,"Shore95"),
)
CASES={}
for prefix,seq in (("DS",TRAIN_GEO),("DV",TEST_GEO)):
    for i,(length,p,w,bias,reserve,xl,xu,low,up,phase) in enumerate(seq,1):
        n=f"{prefix}{i:02d}"
        CASES[n]=Case(n,"train" if prefix=="DS" else "test",length,p,w,bias,phase,reserve,xl,xu,low,up)


def path(label):
    return Path("results")/f"buckling_latent_sensing_{label}.csv"


def model(case,d):
    phases=MATERIALS_FRESH[f"VeroWhite–{case.tag}"]
    return Buckling(case.length,HEIGHT,d,phases,domain=case.region)


def patches(case,engine):
    d=engine.division
    x=engine.mesh.x/d
    y=engine.mesh.y/d
    if engine.mesh.ny!=HEIGHT*d:
        raise ValueError("Patch coordinates assume the common reference height")
    # Manufacturing weakness is confined to one of two pre-specified arm patches.
    lo=(x>=round(.12*case.length))&(x<round(.57*case.length))
    hi=(x>=round(.18*case.length))&(x<round(.66*case.length))
    return ((y<case.lower_height)&lo,(y>=HEIGHT-case.upper_height)&hi)


def probe_load(engine,case):
    q=np.zeros(engine.mesh.n)
    q[1::2]=-force(engine,0.,case.heights)[::2]
    return q


def elastic_compliance(engine,load,layout,scale):
    hard=layout[engine.parent]
    a=np.where(hard[:,None,None],engine.k1,engine.k0*scale[:,None,None])
    k=engine.matrix(a)
    f=load[engine.free]
    return float(f@splu(k).solve(f))


def calibrate(c, *, validation_rtol=1.e-11):
    eng=model(c,1)
    load=probe_load(eng,c)
    z=Layout(c).design(ZERO).ravel()
    masks=patches(c,eng)
    root=elastic_compliance(eng,load,z,np.ones(len(eng.parent)))
    hard=z[eng.parent]
    responses=[]
    for mask in masks:
        responses.append(lambda sc,m=mask:elastic_compliance(eng,load,z,np.where(m,sc,1.)))
    alive=[float(f(.26)) for f in responses]
    target=min(1.105*root,root+.88*(min(alive)-root))
    assert target>root*(1.+1.e-6)
    fitted=[float(brentq(lambda s:r(s)-target,.26,1.,xtol=1.e-13)) for r in responses]
    assert all(np.isclose(r(s),target,rtol=validation_rtol) for r,s in zip(responses,fitted))
    return dict(vars(c),scale_lower=fitted[0],scale_upper=fitted[1],
                intact_c=root,common_c=target,hard_count=int(z.sum()),
                lower_patch_soft=int((masks[0]&~hard).sum()),upper_patch_soft=int((masks[1]&~hard).sum()))


def freeze():
    rows=pd.DataFrame(calibrate(c) for c in CASES.values())
    f=path("cohorts")
    if f.exists():
        pd.testing.assert_frame_equal(pd.read_csv(f),rows,check_dtype=False)
    else:
        rows.to_csv(f,index=False)
    print(rows[["name","scale_lower","scale_upper","intact_c","common_c"]].round(5).to_string(index=False),
          flush=True)


def bank_entry(job):
    n,d,group,selection,*label=job
    c=CASES[n]
    suffix=label[0] if label else ""
    fpath=path(f"{n}_{group}_{d}x{suffix}")
    if fpath.exists():
        previous=pd.read_csv(fpath)
        if not previous.state.is_unique or set(previous.state)!=set(selection):
            raise ValueError(f"Stored layout set differs from frozen input for {n}, {group}, {d}x")
        return n,group,len(previous)
    eng=model(c,d)
    lay=Layout(c)
    load=force(eng,c.bias,c.heights)
    probe=probe_load(eng,c)[eng.free]
    registry="screen_cohorts" if c.split=="screen" else "cohorts"
    entry=pd.read_csv(path(registry)).set_index("name").loc[n]
    factor=entry[f"scale_{group}"]
    scale=np.where(patches(c,eng)[("lower","upper").index(group)],factor,1.)
    data=[]
    for key in selection:
        z=lay.design(decode(key)).ravel()
        val,compliance,force_error,eigen_error,_,vec,fac=eng.solve(
            z,load,2,soft_scale=scale,return_factor=True)
        displacement=fac.solve(probe)
        lateral_c=float(probe@displacement)
        nnode=eng.mesh.n
        v=np.zeros(nnode)
        v[eng.free]=vec[:,0]
        lateral=v[1::2].reshape(eng.mesh.ny+1,-1)
        raw=lateral**2
        u=raw.sum(axis=1)
        share=u[-c.upper_height*d:].sum()/(u[-c.upper_height*d:].sum()+u[:c.lower_height*d].sum())
        row=dict(case=n,group=group,division=d,state=key,known_phase=c.tag,factor=factor,
                 eigenload=val[0],second_load=val[1],compliance=compliance,lateral_c=lateral_c,mode_upper=share,
                 force_error=force_error,eigen_error=eigen_error[0],hard_count=int(z.sum()))
        data.append(row)
    pd.DataFrame(data).to_csv(fpath,index=False)
    print("computed",n,group,d,len(data),flush=True)
    return n,group,len(data)


def audit_homogeneous():
    rows=[]
    for c in [next(iter(CASES.values())),list(CASES.values())[8]]:
        for d in (1,2):
            eng=model(c,d)
            lay=Layout(c)
            f=force(eng,c.bias,c.heights)
            for code in (REF,"s000020","s200002"):
                z=lay.design(decode(code)).ravel()
                a=eng.solve(z,f,2)
                b=eng.solve(z,f,2,soft_scale=np.ones(len(eng.parent)))
                np.testing.assert_allclose(np.r_[a[0],a[1]],np.r_[b[0],b[1]],rtol=1.e-11)
                rows.append(dict(case=c.name,division=d,state=code,
                                 max_absolute_difference=np.max(abs(np.r_[a[0]-b[0],a[1]-b[1]]))))
    pd.DataFrame(rows).to_csv(path("homogeneous_check"),index=False)


def run(d,subset,workers):
    names=[n for n in CASES if subset=="all" or n.startswith("DS" if subset=="train" else "DV")]
    jobs=[(n,d,group,PREVIEWS) for n in names for group in ("lower","upper")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items=list(pool.map(bank_entry,jobs))
    assert all(size==73 for n,g,size in items)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","bank"))
    p.add_argument("--division",type=int,default=1)
    p.add_argument("--subset",choices=("train","test","all"),default="all")
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    if a.stage=="freeze":
        freeze()
        audit_homogeneous()
    else:
        run(a.division,a.subset,a.workers)