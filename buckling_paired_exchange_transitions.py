"""Follow both interpolated and binary intermediate layouts during a two-zone exchange."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from buckling_latent_sensing import probe_load
from buckling_single_rail import decode, encode
from buckling_direct_sparse_data import VALIDATION
from buckling_direct_stage_data import MASKS, REF, build, path


GEOMETRIES=("EF04","LM01","LM03","LM05","LM07")
CAP=1.05
BUCKLING_FLOOR=.95
CURVES=("fraction","from_root_a","from_root_b","from_tip_a","from_tip_b","alternating_a","alternating_b")
FINE_STEP_CURVE="fraction"


def schedule(positions,mode):
    ordered=sorted(positions)
    if mode=="from_tip":
        ordered.reverse()
    if mode=="alternating":
        ordered=ordered[::2]+ordered[1::2][::-1]
    return ordered


def decomposition(l,source,target,*,maximum=2):
    first,last=decode(source),decode(target)
    base=l.design(first).ravel()
    finish=l.design(last).ravel()
    groups=[]
    deltas=[]
    for i,(a,b) in enumerate(zip(first,last)):
        if a==b:
            continue
        assert a==0 and b>0
        next_=first[:i]+(b,)+first[i+1:]
        patch=l.design(next_).ravel()
        lost=np.flatnonzero(base&~patch)
        gained=np.flatnonzero(patch&~base)
        origins={int(k%l.case.length):int(k) for k in lost}
        arrivals={int(k%l.case.length):int(k) for k in gained}
        assert origins.keys()==arrivals.keys() and len(origins)==len(lost)==len(gained)
        groups.append({col:(origins[col],arrivals[col]) for col in origins})
        deltas.append(patch.astype(float)-base)
    assert 1<=len(groups)<=maximum
    np.testing.assert_array_equal(base+np.sum(deltas,axis=0),finish)
    return base,finish,groups,deltas


def trace(l,source,target,mode):
    base,finish,groups,delta=decomposition(l,source,target)
    if mode=="fraction":
        for t in np.linspace(0.,1.,9):
            yield base.astype(float)+t*np.sum(delta,axis=0),t
        return
    order,lead=mode.rsplit("_",1)
    prepared=[schedule(a,order) for a in groups]
    rho=base.copy()
    total=sum(len(a) for a in groups)
    yield rho.copy(),0.
    n=0
    ordering=list(range(len(groups)))
    if lead=="b":
        ordering.reverse()
    for z in range(max(map(len,prepared))):
        for side in ordering:
            if z>=len(prepared[side]):
                continue
            position=prepared[side][z]
            remove,add=groups[side][position]
            assert rho[remove] and not rho[add]
            rho[remove]=False
            rho[add]=True
            n+=1
            yield rho.copy(),n/total
    np.testing.assert_array_equal(rho,finish)


def solver(job):
    name,h,d,selection=job
    c,e,l,f,weak=build(name,h,d)
    q=probe_load(e,c)[e.free]
    memorized={}
    def solve(layout):
        key=(layout.dtype.str,layout.tobytes())
        if key not in memorized:
            K,G,F,u,er,_=e.assemble(layout,f,soft_scale=weak)
            mode,ee,_=e.spectrum(K,G,F,2)
            memorized[key]=np.asarray([f@u,q@F.solve(q),mode[0],er,ee[0]])
        return memorized[key]
    root=l.design(decode(REF)).ravel()
    ref=solve(root)[:3]
    records=[]
    for source,target,mode in selection:
        for k,(rho,t) in enumerate(trace(l,source,target,mode)):
            assert abs(rho.sum()-root.sum())<1.e-9
            x=solve(rho)
            c_0,c_1,z=x[:3]/ref
            records.append(dict(case=name,material=h,d=d,source=source,target=target,curve=mode,step=k,
                                progress=t,axial=c_0,lateral=c_1,buckling=z,force_error=x[3],eigen_error=x[4],
                                same_hard_volume=float(rho.sum())))
    print("coordinated exchange",name,h,d,len(records),len(memorized),flush=True)
    return pd.DataFrame(records)


def summarize(frame):
    stats=frame.groupby(["case","d","source","target","curve"],as_index=False).agg(
        max_axial=("axial","max"),max_lateral=("lateral","max"),
        min_buckling=("buckling","min"),steps=("step","max"),
        force_error=("force_error","max"),eigen_error=("eigen_error","max"))
    stats["compliance_ok"]=(stats.max_axial<=CAP+1.e-10)&(stats.max_lateral<=CAP+1.e-10)
    stats["buckling_ok"]=stats.min_buckling>=BUCKLING_FLOOR
    return stats


def main():
    raw=pd.read_csv(path("paired_exchange_screen"))
    wanted=raw[raw.case.isin(GEOMETRIES)&raw.target.eq("robust")&raw.cap.eq(CAP)].set_index("case")
    chosen={n:[tuple(edge.split(">")) for edge in wanted.loc[n,"paired_path"].split("|")]
            for n in GEOMETRIES}
    jobs=[(n,h,2,[(s,t,mode) for s,t in chosen[n] for mode in CURVES])
          for n,h in product(GEOMETRIES,MASKS)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        stage2=pd.concat(pool.map(solver,jobs),ignore_index=True)
    stage2.to_csv(path("paired_exchange_transitions_2x"),index=False)
    w=summarize(stage2)
    chosen_high={}
    for n in GEOMETRIES:
        selected=[]
        a=w[w.case.eq(n)&w.curve.ne(FINE_STEP_CURVE)]
        for (s,t),compare in a.groupby(["source","target"]):
            ranked=compare.assign(okay=compare.compliance_ok&compare.buckling_ok).sort_values(
                ["okay","compliance_ok","min_buckling","max_lateral","max_axial"],
                ascending=[False,False,False,True,True],kind="stable")
            selected.extend(((s,t,FINE_STEP_CURVE),(s,t,ranked.iloc[0].curve)))
        chosen_high[n]=selected
    jobs4=[(n,h,4,chosen_high[n]) for n,h in product(GEOMETRIES,MASKS)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        stage4=pd.concat(pool.map(solver,jobs4),ignore_index=True)
    stage4.to_csv(path("paired_exchange_transitions_4x"),index=False)
    fine=summarize(stage4)
    final=pd.concat((w,fine),ignore_index=True)
    final.to_csv(path("paired_exchange_transitions_summary"),index=False)
    print(fine.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
