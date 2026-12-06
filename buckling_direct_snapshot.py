"""Test modal snapshots from the structural templates already evaluated at small cost."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from buckling_latent_sensing import probe_load
from buckling_single_rail import decode
from buckling_direct_sparse_policy import ROOT, TEMPLATES, CODES, MASKS, VALIDATION
from buckling_direct_stage_data import VERSION, build, path
from buckling_spectral_shortlist_data import cross


def orthogonal(columns,n):
    x=np.column_stack(columns)
    unit=x/np.linalg.norm(x,axis=0)
    u,s,_=np.linalg.svd(unit,full_matrices=False)
    return u[:,:min(n,int(np.sum(s>1.e-9*s[0])))]


def calculate(data):
    case,h=data
    c,e,layout,f,weak=build(case,h,1)
    q=probe_load(e,c)
    entry=[]
    anchor_seconds=0.
    for i in (ROOT,*TEMPLATES):
        tick=perf_counter()
        phase=layout.design(decode(CODES[i])).ravel()
        K,G,F,u,_,_=e.assemble(phase,f,soft_scale=weak)
        lat=F.solve(q[e.free])
        loads,_,vectors=e.spectrum(K,G,F,2)
        entry.append((f@u,q[e.free]@lat,loads,np.column_stack((u[e.free],lat)),vectors))
        anchor_seconds+=perf_counter()-tick
    root=entry[0]
    initial=layout.design(decode(CODES[ROOT])).ravel()
    K,G,F,*_=e.assemble(initial,f,soft_scale=weak)
    _,_,reference=e.spectrum(K,G,F,10)
    reference_basis=orthogonal([reference],10)
    gathered=orthogonal([a[-1] for a in entry],10)
    roots=orthogonal([root[3]],10)
    states=orthogonal([a[3] for a in entry],10)
    basephase=initial[e.parent].astype(int)
    one=e.k0*weak[:,None,None]
    delta=e.k1-one
    law=e.material_law[0]*weak[:,None,None]
    delta_law=e.material_law[1]-law
    local=one+delta*basephase[:,None,None]
    constit=law+delta_law*basephase[:,None,None]
    by_move={}
    for i in range(6):
        for t in (1,2):
            one_design=[0]*6
            one_design[i]=t
            phi=layout.design(tuple(one_design)).ravel()[e.parent].astype(int)-basephase
            active=np.flatnonzero(phi)
            by_move[i,t]=(active,phi[active,None,None])

    out=[]
    for stage,s,v in (("reference",roots,reference_basis),
                      ("snapshot_stress",states,reference_basis),
                      ("snapshot_both",states,gathered)):
        stamp=perf_counter()
        u=np.zeros((e.mesh.n,s.shape[1]))
        mode=np.zeros((e.mesh.n,v.shape[1]))
        u[e.free]=s
        mode[e.free]=v
        load=u.T@np.column_stack((f,q))
        fe=u[e.mesh.dof]
        me=mode[e.mesh.dof]
        eps=np.einsum("qij,ejs->eqis",e.gradient,fe,optimize=True)
        gradu=np.einsum("qki,ecim->eqckm",e.dn,
                        me.reshape(len(e.parent),4,2,-1).transpose(0,2,1,3),optimize=True)

        def geometric(j,coeffs):
            stress=np.einsum("eij,eqjs->eqis",coeffs,eps[j],optimize=True)
            tensor=stress[:,:,[[0,2],[2,1]],:]
            deriv=gradu[j]
            return -np.einsum("eqcim,eqijs,eqcjn->smn",deriv,tensor,deriv,optimize=True)/(4.*e.division**2)

        m0=(cross(local,fe),cross(local,me),geometric(np.arange(len(e.parent)),constit))
        contributions={}
        for key,(idx,scale) in by_move.items():
            linear=delta[idx]*scale
            contributions[key]=(cross(linear,fe[idx]),cross(linear,me[idx]),geometric(idx,delta_law[idx]*scale))
        prepared=perf_counter()-stamp
        sample=[]
        for i,state in enumerate(CODES):
            stamp=perf_counter()
            steps=[(j,x) for j,x in enumerate(decode(state)) if x]
            parts=[contributions[k] for k in steps]
            C,L,P=(w+sum(a[j] for a in parts) for j,w in enumerate(m0))
            coeff=np.linalg.solve((C+C.T)/2.,load)
            static=(coeff*load).sum(axis=0)
            G=np.tensordot(coeff[:,0],P,axes=1)
            values=eigh((G+G.T)/2.,(L+L.T)/2.,eigvals_only=True)[-1]
            assert values>0.
            value=1./values
            elapsed=perf_counter()-stamp
            if i==ROOT or (stage=="snapshot_both" and i in TEMPLATES):
                expected=entry[(ROOT,*TEMPLATES).index(i)]
                np.testing.assert_allclose([*static,value],[expected[0],expected[1],expected[2][0]],rtol=1.e-7)
            sample.append(dict(case=case,h=h,stage=stage,layout=state,axial_lb=static[0],lateral_lb=static[1],critical=value,
                               static_rank=s.shape[1],modal_rank=v.shape[1],precompute_seconds=prepared,
                               candidate_seconds=elapsed,shared_snapshot_seconds=anchor_seconds))
        out.extend(sample)
    truth=pd.read_csv(path(f"{case}_{h}_1x_{VERSION}")).set_index("state")
    result=pd.DataFrame(out)
    check=truth.loc[result.layout,["compliance","lateral_c","exact"]].to_numpy()
    assert (result[["axial_lb","lateral_lb"]].to_numpy()<=check[:,:2]*(1.+1.e-7)).all()
    assert np.isfinite(check).all()
    result["critical_relative_error"]=result.critical/check[:,2]-1.
    print("snapshot projection",case,h,len(result),flush=True)
    return result


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        result=pd.concat(pool.map(calculate,product(VALIDATION,MASKS)),ignore_index=True)
    result.to_csv(path("direct_sparse_snapshot_projection"),index=False)
    print((100.*result.groupby("stage").critical_relative_error.apply(lambda x:x.abs().quantile([.5,.95]))).round(3),flush=True)
