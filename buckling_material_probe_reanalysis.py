"""Check low-dimensional reanalysis of the elastic material perturbation queries."""
from copy import copy
from time import process_time

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

from buckling_interface_projection import Projection
from buckling_interface_service import Bond, ROOT
from buckling_material_branch import MID, MID_E, MID_NU, path, tape
from buckling_material_branch_policy import CASES, MATERIALS, PERTURB
from buckling_service_cohort import FORECASTS, LIMITS, Service, principal
from buckling_single_rail import children, decode, encode, ZERO
from buckling_joint_prospective import PREVIEWS


PROBES=(1./PERTURB,PERTURB)


def soft_stiffness(solver,model):
    m=model.model
    dx,dy=m.grad[...,0],m.grad[...,1]
    B=np.zeros((*dx.shape[:2],3,8))
    B[...,0,0::2]=dx
    B[...,1,1::2]=dy
    B[...,2,0::2]=dy
    B[...,2,1::2]=dx
    local=np.zeros((len(dx),8,8))
    soft=model.soft
    C=m.phase[soft]
    local[soft]=np.einsum("eqki,ekl,eqlj,eq->eij",B[soft],C,B[soft],m.weights[soft],
                          optimize=True)
    return solver.eng.matrix(local)


def scaled_faces(original,model,factor,soft):
    edges=[]
    face=copy(original)
    for dof,gradient,C,*rest in original.edges:
        nodes=dof[...,0]
        e=np.searchsorted(model.model.m.dof[:,0],nodes)
        np.testing.assert_array_equal(model.model.m.dof[e,0],nodes)
        scaled=C*np.where(soft[e],factor,1.)[...,None,None]
        edges.append((dof,gradient,scaled,*rest))
    face.edges=edges
    return face


def samples(solver,state,tail):
    z=solver.layout.design(decode(state)).ravel()
    model=Service(solver.eng,z,solver.xy,solver.f,solver.measure,solver.h)
    m=model.model
    edge=Bond(m,z)
    proj=Projection(m,z,solver.f)
    tail=.10*edge.total if tail is None else tail
    f=solver.f[m.free]
    zero=np.zeros(m.m.n)
    K=m.compute(zero).tangent
    tick=process_time()
    fac=splu(K)
    central=fac.solve(f)
    k_seconds=process_time()-tick
    tick=process_time()
    Ks=soft_stiffness(solver,model)
    columns=[central]
    for j in range(4):
        columns.append(fac.solve(Ks@columns[-1]))
    Q,s,_=np.linalg.svd(np.column_stack(columns),full_matrices=False)
    Q=Q[:,s>1.e-12*s[0]]
    rhs=Q.T@f
    QK=Q.T@(K@Q)
    QS=Q.T@(Ks@Q)
    approx=[]
    for factor in PROBES:
        v=Q@np.linalg.solve(QK+(factor-1.)*QS,rhs)
        approx.append(v)
    approx_seconds=process_time()-tick
    tick=process_time()
    changed=[K+(factor-1.)*Ks for factor in PROBES]
    exact=[splu(mat).solve(f) for mat in changed]
    direct_seconds=process_time()-tick

    def readings(u,face):
        vec=zero.copy()
        vec[m.free]=u
        g=model.gradient(vec)
        p=principal((g+g.swapaxes(-2,-1))/2.)
        gauges=[model.shape(vec)/model.height,model.average_highest(p),p.max()]
        result=dict(zip(FORECASTS,np.divide(list(LIMITS.values()),np.maximum(gauges,1.e-12))))
        pproj=proj.values(vec,tail,linear=True)[0]
        pface=face.values(vec,tail,linear=True)[0][1]
        return dict(**result,pred_bond1=1./pproj,pred_bond1_face=1./pface,initial_c=solver.f@vec)

    out=[]
    measurements=(*FORECASTS,"pred_bond1","pred_bond1_face","initial_c")
    for factor,Kf,x,u in zip(PROBES,changed,approx,exact):
        face=scaled_faces(edge,model,factor,model.soft)
        true=readings(u,face)
        estimate=readings(x,face)
        delta=x-u
        e=np.sqrt((delta@Kf@delta)/(u@Kf@u))
        row=dict(state=state,factor=factor,relative_energy_error=e,
                 relative_residual=np.linalg.norm(Kf@x-f)/np.linalg.norm(f),
                 k_cpu=k_seconds,approx_cpu=approx_seconds,direct_cpu=direct_seconds,
                 basis_dimension=Q.shape[1])
        for field in measurements:
            row[field]=true[field]
            row[field+"_approx"]=estimate[field]
            row[field+"_relative_error"]=abs(estimate[field]/true[field]-1.)
        out.append(row)
    return tail,out


def run():
    rows=[]
    for n,d,chosen in (("P01m",1,PREVIEWS),("P04m",1,PREVIEWS),("P07m",1,PREVIEWS),
                       ("Z10h",2,tuple(encode(s) for s in (ZERO,*children(ZERO))))):
        c,e,nu=(MID[n],MID_E,MID_NU) if n in MID else (CASES[n],*MATERIALS[n[-1]])
        solver=tape(c,d,e,nu)
        tail=None
        for state in chosen:
            tail,out=samples(solver,state,tail)
            rows.extend(dict(r,case=n,division=d) for r in out)
        print("linear reanalysis",n,d,len(chosen),flush=True)
    y=pd.DataFrame(rows)
    columns=[*FORECASTS,"pred_bond1","pred_bond1_face","initial_c"]
    for n in MID:
        a=y[y.case.eq(n)]
        if a.empty:
            continue
        b=pd.read_csv(path(f"{n}_linear_probes"))
        keys=["state","factor"]
        left=a.sort_values(keys).reset_index(drop=True)
        right=b.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(left[keys],right[keys])
        np.testing.assert_allclose(left[columns],right[columns],rtol=2.e-9,atol=1.e-12)
    y.to_csv(path("probe_reanalysis"),index=False)
    q=y[[*["relative_energy_error","relative_residual"],
         *[x+"_relative_error" for x in columns]]]
    print("relative errors",q.quantile([.5,.95,1.]).to_string(),flush=True)
    t=y.drop_duplicates(["case","state"])
    print("solve timings",t.groupby("division")[["k_cpu","approx_cpu","direct_cpu"]].sum(),flush=True)


if __name__=="__main__":
    run()